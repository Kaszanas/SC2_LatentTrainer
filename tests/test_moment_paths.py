"""Tests for the path comparison started at the moments where games turned."""

import numpy as np
import pandas as pd
import pytest
import torch
from test_paths_adapter import ANCHOR_S, CPU, setup  # noqa: F401  (module fixture)

from latent_trainer.paths.adapter import GRID_STEP_S
from latent_trainer.paths.compare.results import MethodSpec
from latent_trainer.paths.event_data import ReferenceStates, encode_at_anchor
from latent_trainer.paths.latents import encode_ticks
from latent_trainer.paths.moment_paths import (
    MOMENT_COLUMNS,
    analyse_moments,
    moment_anchor_s,
    moment_breakdown,
    select_moments,
)

LINEAR = MethodSpec(
    "linear_centroid", "Linear", "linear", {"method": "centroid", "k_opponents": 1}
)


@pytest.fixture(scope="module")
def exported(setup):  # noqa: F811
    """Export the test split's latents at every tick (train and val here)."""
    split, model, _ = setup
    ids = [f"pack/{i}.json" for i in range(len(split.labels))]
    return encode_ticks(model, split, ids, CPU, batch_size=5)


def _moments(games, players, start_s, **overrides) -> pd.DataFrame:
    n = len(games)
    frame = pd.DataFrame(
        {
            "seed": 45,
            "game": games,
            "replay_id": [f"pack/{g}.json" for g in games],
            "player": players,
            "won": [bool(p % 2) for p in players],
            "start_s": start_s,
            "end_s": np.asarray(start_s) + 20.0,
            "duration_s": 20.0,
            "p_start": 0.6,
            "p_end": 0.4,
            "change": -0.2,
            "own_fraction": 0.8,
            "kind": "jump",
            "fight": False,
            "n_seeds": 5,
            "early": True,
            "stable": True,
            "cause": "own",
            "full_horizon_s": 1000.0,
        },
        index=range(n),
    )
    for column, value in overrides.items():
        frame[column] = value
    return frame


def test_anchor_is_the_grid_step_on_the_right_side_of_the_drop():
    """Start anchors floor (before the drop), end anchors ceil (after it)."""
    seconds = np.array([30.0, 59.9, 60.0, 61.0, 125.0])
    before = moment_anchor_s(seconds, "start")
    np.testing.assert_allclose(before, [30.0, 30.0, 60.0, 60.0, 120.0])
    assert (before <= seconds).all()
    after = moment_anchor_s(seconds, "end")
    np.testing.assert_allclose(after, [30.0, 60.0, 60.0, 90.0, 150.0])
    assert (after >= seconds).all()
    for anchors in (before, after):
        assert (np.mod(anchors, GRID_STEP_S) == 0).all()
    with pytest.raises(ValueError):
        moment_anchor_s(seconds, "middle")


def test_end_anchors_are_after_the_window_and_inside_the_kept_game():
    """An end anchor never falls inside the window or past the kept game."""
    moments = pd.concat(
        [
            _moments([0], [0], [61.0]),  # window 61-81 s: end anchor 90 s
            _moments([1], [1], [975.0]),  # ends at 995 s: anchor 1020 s > 1000 s
        ],
        ignore_index=True,
    )
    kept = select_moments(moments, 45, n_samples=0, seed=0, anchor="end")
    assert kept["game"].tolist() == [0]
    assert kept["anchor_s"].tolist() == [90.0]
    assert (kept["anchor_s"] >= kept["end_s"]).all()


def test_selection_keeps_early_stable_own_moments_of_the_served_seed():
    """Other seeds, late, unstable, opponent-caused or too-early moments go."""
    moments = pd.concat(
        [
            _moments([0], [0], [90.0]),
            _moments([1], [1], [90.0], seed=44),
            _moments([2], [0], [90.0], early=False),
            _moments([3], [0], [90.0], stable=False),
            _moments([4], [0], [90.0], cause="opponent"),
            _moments([5], [0], [20.0]),  # anchors at 0 s: nothing to decode
            _moments([6], [1], [150.0]),
        ],
        ignore_index=True,
    )
    kept = select_moments(moments, model_seed=45, n_samples=0, seed=0)
    assert kept["game"].tolist() == [0, 6]
    assert kept["anchor_s"].tolist() == [90.0, 150.0]  # both on the grid
    assert kept["sample_idx"].tolist() == [0, 1]
    assert len(select_moments(moments, 45, n_samples=1, seed=0)) == 1


def test_reference_from_the_export_equals_encoding_at_the_anchor(
    setup,  # noqa: F811
    exported,
):
    """The causal export at the anchor tick is the encoded anchor state."""
    split, model, _ = setup
    encoded = ReferenceStates.from_anchor(encode_at_anchor(model, split, ANCHOR_S, CPU))
    from_export = ReferenceStates.from_export(exported, ANCHOR_S, CPU)
    np.testing.assert_array_equal(from_export.replay_indices, encoded.replay_indices)
    np.testing.assert_array_equal(from_export.labels, encoded.labels)
    np.testing.assert_array_equal(from_export.race, encoded.race)
    torch.testing.assert_close(from_export.mu, encoded.mu, atol=1e-5, rtol=1e-5)


def test_paths_start_from_the_moment_player_not_the_game_loser(
    setup,  # noqa: F811
    exported,
):
    """Each analysed moment runs for its own player, winner or loser."""
    split, model, _ = setup
    games = list(range(len(split.labels)))
    # Both players of every game lose ground at 1:05 (anchor 1:00):
    moments = select_moments(
        _moments(games + games, [0] * len(games) + [1] * len(games), [65.0] * 24),
        model_seed=45,
        n_samples=0,
        seed=0,
    )
    results, records, unranked = analyse_moments(
        model=model,
        train=split,
        val=split,
        train_latents=exported,
        moments=moments,
        method_specs=[LINEAR],
        n_steps=4,
        top_k=3,
        device=CPU,
        min_bank=1,
    )
    records = pd.DataFrame(records)
    assert set(unranked) == {60.0}
    assert len(records) == len(moments)
    done = records[records["analysed"]]
    assert len(done) > 0 and len(results) == len(done)
    player_of = dict(zip(moments["sample_idx"], moments["player"]))
    for result in results:
        assert result.error is None
        assert result.player_idx == player_of[result.sample_idx]
    # Some analysed moments belong to the game's eventual winner:
    assert set(done["player"]) == {0, 1}
    assert set(records.columns) >= set(MOMENT_COLUMNS)

    runs = pd.DataFrame(
        {
            "sample_idx": [r.sample_idx for r in results],
            "method_name": [r.method_name for r in results],
            "error": [r.error for r in results],
            "p_win_start": [r.p_win_start for r in results],
            "p_win_gain": [r.p_win_gain for r in results],
            "dist_to_knn_win_end": [r.dist_to_knn_win_end for r in results],
            "kde_density_end": [r.kde_density_end for r in results],
        }
    )
    breakdown = moment_breakdown(runs, records)
    overall = breakdown[breakdown["group"] == "all"]
    assert overall["n"].sum() == len(results)
    assert set(breakdown["group"]) == {"all", "kind", "anchor_band", "outcome"}
