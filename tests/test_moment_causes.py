"""Tests for the attribution of a moment's drop."""

import functools
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from test_paths_adapter import CPU, DATA_CONFIG, setup  # noqa: F401  (module fixture)

from latent_trainer.evaluation.attribution import outcome_logits, remove_unit_events
from latent_trainer.evaluation.moment_causes import (
    Edit,
    _loop,
    block_bounds,
    crop_item,
    explain_moment,
    held_channels,
    player0_logits,
    summarise_moments,
)
from latent_trainer.features.data_utils import collate_event_sequences
from latent_trainer.features.type import EventSequenceDataset

COLLATE = functools.partial(
    collate_event_sequences, max_events_per_slice=DATA_CONFIG["max_events_per_slice"]
)
START_S, END_S = 50.0, 90.0


def _games(split, crop=None) -> EventSequenceDataset:
    return EventSequenceDataset(
        split,
        slice_ticks=DATA_CONFIG["slice_ticks"],
        drop_tail_frac=DATA_CONFIG["drop_tail_frac"],
        crop=crop,
    )


def test_a_masked_crop_reads_the_game_cut_there(setup):  # noqa: F811
    """Hiding every later slice equals cutting the game (the model is causal)."""
    split, model, _ = setup
    vae = model.model
    whole = _games(split)[0]
    cut = _games(split, crop=END_S)
    row = int((cut.replay_indices == 0).nonzero()[0, 0])
    expected = outcome_logits(vae, COLLATE([cut[row]])).numpy()
    masked = player0_logits(vae, [Edit(whole, _loop(END_S))], COLLATE, CPU)
    np.testing.assert_allclose(masked, expected, atol=1e-5)
    # Hiding slices after the crop changes nothing:
    later = [(p, _loop(END_S), _loop(END_S) + 10_000) for p in (0, 1)]
    after = player0_logits(vae, [Edit(whole, _loop(END_S), later)], COLLATE, CPU)
    np.testing.assert_allclose(after, masked, atol=1e-6)
    # Cutting the item itself keeps exactly the dataset crop's tensors:
    item = crop_item(whole, _loop(END_S))
    for mine, theirs in zip(item["players"], cut[row]["players"]):
        for key, value in theirs.items():
            torch.testing.assert_close(mine[key], value)
    cut_logits = player0_logits(vae, [Edit(item, _loop(END_S))], COLLATE, CPU)
    np.testing.assert_allclose(cut_logits, expected, atol=1e-5)


def test_held_channel_takes_its_window_start_value_inside_the_window(setup):  # noqa: F811
    """Inside the window the channel is its start value; elsewhere untouched."""
    split, model, _ = setup
    vae = model.model
    batch = COLLATE([_games(split)[0]])
    loops = batch["stat_loops"]
    low, high = _loop(START_S), _loop(END_S)
    plain = vae.transform(batch["stat_values"])
    with held_channels(vae, [(1, 2, low, high)], loops):
        held = vae.transform(batch["stat_values"])
    row_loops = loops[0, 1]
    window = (row_loops > low) & (row_loops <= high)
    before = int(((row_loops <= low) & (row_loops > 0)).sum()) - 1
    assert window.any()
    torch.testing.assert_close(
        held[0, 1, window, 2], plain[0, 1, before, 2].expand(int(window.sum()))
    )
    untouched = torch.ones_like(held, dtype=torch.bool)
    untouched[0, 1, window, 2] = False
    torch.testing.assert_close(held[untouched], plain[untouched])


def test_unit_removal_only_touches_the_window():
    """Events of the unit outside the loop range survive."""
    stream = {
        "evt_type": torch.tensor([1, 3, 3, 1]),
        "evt_unit": torch.tensor([5, 5, 5, 6]),
        "evt_loops": torch.tensor([100, 200, 400, 250]),
        "evt_slice": torch.tensor([0, 1, 2, 1]),
    }
    sample = {"players": [stream, stream]}
    edited, removed = remove_unit_events(sample, 5, 0, loop_range=(150, 300))
    assert removed == 1
    assert edited["players"][0]["evt_loops"].tolist() == [100, 400, 250]
    assert edited["players"][1] is stream


def test_window_split_adds_up_and_names_advice_channels_only():
    """The Shapley split of the window sums to its share; non-advice is skipped."""
    causes = pd.DataFrame(
        [
            {
                "sample_idx": 0,
                "kind": "time",
                "role": "both",
                "name": "window",
                "share": 1.0,
            },
            {
                "sample_idx": 0,
                "kind": "time",
                "role": "own",
                "name": "window",
                "share": 1.5,
            },
            {
                "sample_idx": 0,
                "kind": "time",
                "role": "opponent",
                "name": "window",
                "share": -0.3,
            },
            {
                "sample_idx": 0,
                "kind": "time",
                "role": "own",
                "name": "-0.5 min",
                "share": 0.2,
            },
            {
                "sample_idx": 0,
                "kind": "channel",
                "role": "own",
                "name": "workers",
                "share": 0.4,
            },
            {
                "sample_idx": 0,
                "kind": "channel",
                "role": "own",
                "name": "apm",
                "share": 0.9,
            },
        ]
    )
    moments = pd.DataFrame(
        {
            "sample_idx": [0],
            "kind": ["jump"],
            "fight": [False],
            "won": [False],
            "start_s": [60.0],
            "change": [-0.2],
        }
    )
    summary = summarise_moments(causes, moments, lambda name: name != "apm")
    row = summary.iloc[0]
    assert row["own_window_shapley"] + row["opponent_window_shapley"] == pytest.approx(
        1.0
    )
    assert row["own_window_shapley"] == pytest.approx(1.4)
    assert row["top_own_channel"] == "workers"
    assert row["before_share_max"] == pytest.approx(0.2)


def test_blocks_cover_the_time_before_the_window():
    """30 s blocks run back to 0, latest first."""
    assert block_bounds(75.0) == [(45.0, 75.0), (15.0, 45.0), (0.0, 15.0)]


def test_hiding_the_window_explains_the_whole_drop_for_either_player(setup):  # noqa: F811
    """Both players hidden in the window: share 1; the drop flips with the player."""
    split, model, _ = setup
    vae = model.model
    item = _games(split)[0]
    names = list(vae.transform.output_names)
    units = list(model.hparams["unit_vocab"])
    found = {}
    for player in (0, 1):
        moment = SimpleNamespace(
            sample_idx=player, player=player, start_s=START_S, end_s=END_S
        )
        found[player] = explain_moment(
            vae, item, moment, COLLATE, CPU, names, units, np.random.default_rng(0)
        )
    drops = [found[p]["drop"][0]["drop"] for p in (0, 1)]
    assert drops[0] == pytest.approx(-drops[1], abs=1e-6)
    for player in (0, 1):
        causes = found[player]["causes"]
        window = next(
            c
            for c in causes
            if c["kind"] == "time" and c["name"] == "window" and c["role"] == "both"
        )
        assert window["share"] == pytest.approx(1.0, abs=1e-4)
        assert {c["kind"] for c in causes} >= {"time", "channel"}
        deletion = found[player]["deletion"]
        nothing = [d["left"] for d in deletion if d["fraction"] == 0.0]
        np.testing.assert_allclose(nothing, 1.0, atol=1e-6)
        weights = np.array([a["weight"] for a in found[player]["attention"]])
        assert (weights >= 0).all() and weights.sum() <= 2.0 + 1e-5
