"""Tests for the per-tick win-probability curves and their report."""

import numpy as np
import pandas as pd
import pytest
import torch
from click.testing import CliRunner

from latent_trainer.evaluation.__main__ import cli
from latent_trainer.evaluation.attribution import outcome_logits
from latent_trainer.evaluation.wpa import (
    LOST_ARMY_CHANNELS,
    UNIT_DIED,
    shapley_steps,
    visible_slices,
    win_curves,
)
from latent_trainer.evaluation.wpa_report import (
    build_wpa_report,
    example_games,
    in_distribution,
)
from latent_trainer.features.data_utils import collate_event_sequences
from latent_trainer.features.event_transform import (
    EVENT_TYPE_NAMES,
    N_STAT_CHANNELS,
    RACE_NAMES,
    STAT_CHANNEL_NAMES,
    PlayerEventStreams,
    ReplayEventSample,
)
from latent_trainer.features.perception_action_cycle import GAME_LOOPS_PER_SECOND
from latent_trainer.features.preprocess_events import _flatten_split
from latent_trainer.features.type import EventSequenceDataset, EventSplit
from latent_trainer.models.lightning.lit_event_guided_vae import LitEventGuidedVAE

VOCAB = ["<PAD>", "<UNK>", "Marine", "SCV", "Zergling"]
DATA_CONFIG = {"slice_ticks": 1, "drop_tail_frac": 0.1, "max_events_per_slice": 8}
CPU = torch.device("cpu")
TICK = 160


def _player(n_ticks: int, race: int, seed: int) -> PlayerEventStreams:
    rng = np.random.default_rng(seed)
    ticks = np.arange(n_ticks, dtype=np.int32)
    loops = np.sort(rng.integers(1, (n_ticks - 1) * TICK, 30)).astype(np.int32)
    return PlayerEventStreams(
        stat_values=rng.gamma(2.0, 50.0, (n_ticks, N_STAT_CHANNELS)).astype(np.float32),
        stat_loops=np.maximum(ticks * TICK, 1).astype(np.int32),
        stat_tick=ticks,
        evt_type=rng.integers(1, len(EVENT_TYPE_NAMES), 30).astype(np.int8),
        evt_unit_local=rng.integers(0, 3, 30).astype(np.int32),
        evt_loops=loops,
        evt_tick=np.minimum(-(-loops // TICK), n_ticks - 1).astype(np.int32),
        race=race,
    )


def _split(n: int = 4) -> EventSplit:
    """Replay ``i`` lasts ``17 + 2 * i`` ticks: two or three game minutes."""
    samples = [
        ReplayEventSample(
            players=(
                _player(17 + 2 * i, i % 3, 2 * i),
                _player(17 + 2 * i, (i + 1) % 3, 2 * i + 1),
            ),
            local_vocab=["Marine", "SCV", "Zergling"],
            label=i % 2,
        )
        for i in range(n)
    ]
    return EventSplit(**_flatten_split(samples, VOCAB))


def _model(split: EventSplit, seed: int) -> LitEventGuidedVAE:
    torch.manual_seed(seed)
    model = LitEventGuidedVAE(
        channel_names=list(STAT_CHANNEL_NAMES),
        unit_vocab=VOCAB,
        event_type_names=list(EVENT_TYPE_NAMES),
        race_names=list(RACE_NAMES),
        d_model=32,
        n_heads=4,
        n_layers=2,
        latent_dim=8,
        supervised_dim=3,
        decoder_width=32,
        decoder_layers=2,
        dropout=0.0,
        data_config=DATA_CONFIG,
    )
    return model.fit_input_transform(split.stat_values).eval()


def _ids(split: EventSplit) -> list[str]:
    return [f"pack/replay_{i}" for i in range(len(split.labels))]


@pytest.fixture(scope="module")
def run():
    """Curves of two models over a small split."""
    split = _split()
    models = {1: _model(split, 1), 2: _model(split, 2)}
    curves = pd.concat(
        [
            win_curves(model, split, _ids(split), CPU, chunk=7, bf16=False).assign(
                seed=seed
            )
            for seed, model in models.items()
        ],
        ignore_index=True,
    )
    return split, models, curves


def _stream(split: EventSplit, replay: int, player: int) -> tuple[int, int, int, int]:
    stream = 2 * replay + player
    return (
        int(split.stat_offsets[stream]),
        int(split.stat_offsets[stream + 1]),
        int(split.evt_offsets[stream]),
        int(split.evt_offsets[stream + 1]),
    )


@pytest.mark.parametrize("step", [0, 5, -1])
def test_each_step_matches_the_game_cropped_there(run, step):
    """The logit after a step equals the model's logit on the game cut there."""
    split, models, curves = run
    game = 2
    rows = curves[(curves["seed"] == 1) & (curves["game"] == game)]
    row = rows.iloc[step]
    dataset = EventSequenceDataset(
        split, drop_tail_frac=0.0, crop=float(row["loop"]) / GAME_LOOPS_PER_SECOND
    )
    position = dataset.replay_indices.tolist().index(game)
    batch = collate_event_sequences([dataset[position]], max_events_per_slice=8)
    expected = outcome_logits(models[1].model, batch)[0].item()
    assert row["logit_both"] == pytest.approx(expected, abs=1e-4)


def test_curves_cover_every_game_to_its_last_tick(run):
    """Each game has one step per tick, ending at its last tick."""
    split, _, curves = run
    one = curves[curves["seed"] == 1]
    for game in range(len(split.labels)):
        rows = one[one["game"] == game]
        start, end, _, _ = _stream(split, game, 0)
        assert len(rows) == end - start
        assert rows["loop"].iloc[-1] == int(split.stat_loops[end - 1])
        assert rows["full_horizon_s"].iloc[0] < rows["horizon_s"].iloc[0]


@pytest.mark.parametrize("scale", ["prob", "logit"])
def test_player_shares_add_up_to_the_change(run, scale):
    """Shapley shares sum exactly to each step's change; step 0 has none."""
    _, _, curves = run
    steps = shapley_steps(curves, scale)
    later = steps["step"] > 0
    total = steps.loc[later, "phi_p0"] + steps.loc[later, "phi_p1"]
    assert np.allclose(total, steps.loc[later, "delta"], atol=1e-9)
    assert steps.loc[~later, "delta"].isna().all()
    assert np.allclose(steps["own_p1"], -steps["phi_p1"], equal_nan=True)


def test_visible_slices_hide_the_future():
    """A prefix shows real slices ending at or before its loop, nothing else."""
    slice_loops = torch.tensor([[160, 320, 480, 0], [160, 320, 480, 640]])
    slice_mask = torch.tensor([[True, True, True, False], [True, True, True, True]])
    visible = visible_slices(slice_loops, slice_mask, torch.tensor([160, 480]))
    assert visible[0].tolist() == [[True, False, False, False]] * 2
    assert visible[1].tolist() == [
        [True, True, True, False],
        [True, True, True, False],
    ]


def test_activity_counts_follow_the_raw_streams(run):
    """Army value lost, deaths and events per step match the cached streams."""
    split, _, curves = run
    game = 1
    rows = curves[(curves["seed"] == 1) & (curves["game"] == game)]
    channels = [STAT_CHANNEL_NAMES.index(name) for name in LOST_ARMY_CHANNELS]
    died = EVENT_TYPE_NAMES.index(UNIT_DIED)
    for player in (0, 1):
        start, end, evt_start, evt_end = _stream(split, game, player)
        cumulative = split.stat_values[start:end][:, channels].sum(1).double().numpy()
        expected = np.clip(np.diff(cumulative, prepend=0.0), 0.0, None)
        assert np.allclose(rows[f"lost_army_p{player}"], expected, rtol=1e-5)
        types = split.evt_type[evt_start:evt_end]
        assert rows[f"deaths_p{player}"].sum() == int((types == died).sum())
        assert rows[f"events_p{player}"].sum() == evt_end - evt_start


def _synthetic_steps() -> pd.DataFrame:
    """Four games, one per example group; player 0 wins each (label 1)."""
    curves = {
        0: [0.6, 0.7, 0.8, 0.9, 0.9, 0.95],  # clear
        1: [0.6, 0.4, 0.6, 0.4, 0.6, 0.7],  # close
        2: [0.5, 0.2, 0.15, 0.4, 0.7, 0.8],  # comeback (loser reached 0.85)
        3: [0.6, 0.45, 0.45, 0.55, 0.65, 0.7],  # long, otherwise unremarkable
    }
    rows = [
        {
            "game": game,
            "step": step,
            "label": 1,
            "value": value,
            "horizon_s": 1600.0 if game == 3 else 600.0,
        }
        for game, values in curves.items()
        for step, value in enumerate(values)
    ]
    return pd.DataFrame(rows)


def test_example_games_follow_the_rules_and_are_repeatable():
    """Each group gets its matching game, the same on every call."""
    steps = _synthetic_steps()
    first = example_games(steps, per_group=1)
    assert first == {"clear": [0], "close": [1], "comeback": [2], "long": [3]}
    assert example_games(steps, per_group=1) == first


def test_report_builds_from_saved_curves(run, tmp_path):
    """Every table and the summary figure are written."""
    _, _, curves = run
    build_wpa_report(curves, served_seed=1, out_dir=tmp_path)
    for name in (
        "noise_floor",
        "concentration",
        "jumps_vs_fights",
        "split_reliability",
        "who_moves",
        "seed_agreement",
    ):
        assert (tmp_path / "tables" / f"{name}.csv").exists(), name
    assert (tmp_path / "figures" / "curve_summary.pdf").exists()
    agreement = pd.read_csv(tmp_path / "tables" / "seed_agreement.csv")
    assert set(agreement["scale"]) == {"prob", "logit"}


def test_cli_refuses_the_test_split(tmp_path):
    """The curves are for validation only."""
    results = tmp_path / "final_results.json"
    results.write_text("{}")
    outcome = CliRunner().invoke(
        cli, ["wpa", "--results", str(results), "--split", "test"]
    )
    assert outcome.exit_code == 2
    assert "test" in outcome.output


def test_in_distribution_drops_changes_from_untrained_prefixes():
    """A change is kept only when its previous step is past the cutoff."""
    steps = pd.DataFrame(
        {"game": [0] * 4 + [1] * 3, "t_s": [100, 200, 300, 400, 250, 310, 320]}
    )
    kept = in_distribution(steps, min_t_s=300.0)
    assert kept["t_s"].tolist() == [400, 320]


def test_report_with_a_cutoff_uses_only_later_changes(run, tmp_path):
    """With a cutoff past the first steps, the tables count fewer steps."""
    _, _, curves = run
    build_wpa_report(curves, served_seed=1, out_dir=tmp_path, min_t_s=60.0)
    floor = pd.read_csv(tmp_path / "tables" / "noise_floor.csv")
    total = floor[(floor["group"] == "all") & (floor["scale"] == "prob")]["n"].item()
    one = curves[curves["seed"] == 1]
    previous = one.groupby("game")["t_s"].shift(1)
    assert total == int((previous >= 60.0).sum())
