"""Tests of the route realism check and the held-out free-dim probe."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from click.testing import CliRunner

from latent_trainer.evaluation.free_probe import (
    confirm_probe,
    game_boot,
    game_interval,
)
from latent_trainer.features.type import EventSplit
from latent_trainer.paths.compare.geometry import read_hypotheses
from latent_trainer.paths.compare.realism import (
    METRIC,
    ReferenceBanks,
    confirm,
    kth_distance,
    observed_state,
    out_of_range_share,
    path_realism,
    stat_line,
    summarise,
)

FROZEN = Path("src/latent_trainer/pipeline/frozen")


def _split(ticks: list[list[int]], races: list[int], values: list[list[float]]):
    """
    Build an event split with stats only.

    Parameters
    ----------
    ticks : list[list[int]]
        Tick indices per stream (stream = 2 * game + player).
    races : list[int]
        Race id per stream.
    values : list[list[float]]
        One raw value per tick, per stream (a single channel).
    """
    lengths = [len(t) for t in ticks]
    offsets = np.concatenate([[0], np.cumsum(lengths)])
    flat_ticks = np.concatenate(ticks).astype(np.int32)
    return EventSplit(
        stat_values=torch.tensor(np.concatenate(values), dtype=torch.float32)[:, None],
        stat_loops=torch.tensor(flat_ticks * 160, dtype=torch.int64),
        stat_tick=torch.tensor(flat_ticks),
        stat_offsets=torch.tensor(offsets, dtype=torch.int64),
        evt_type=torch.zeros(0, dtype=torch.int64),
        evt_unit=torch.zeros(0, dtype=torch.int64),
        evt_loops=torch.zeros(0, dtype=torch.int64),
        evt_tick=torch.zeros(0, dtype=torch.int32),
        evt_offsets=torch.zeros(len(ticks) + 1, dtype=torch.int64),
        labels=torch.zeros(len(ticks) // 2, dtype=torch.int64),
        race=torch.tensor(races, dtype=torch.int64),
    )


def test_straight_decoded_route_gives_ratio_zero():
    """A route already straight in stat space is its own line: R = 0."""
    rng = np.random.default_rng(0)
    bank = rng.normal(size=(200, 3))
    route = np.linspace([-1.0, 0.0, 0.5], [1.0, 1.0, -0.5], 20)
    np.testing.assert_allclose(stat_line(route), route)
    out = path_realism(route, bank, k=10)
    assert out["d_lat"] == pytest.approx(out["d_lin"])
    assert out[METRIC] == pytest.approx(0.0)
    assert out["length_ratio"] == pytest.approx(1.0)
    assert out["max_dev"] == pytest.approx(0.0, abs=1e-12)


def test_route_along_real_states_beats_the_straight_line():
    """Real states on an arc: the arc route is closer to them than its chord."""
    angle = np.linspace(0.0, np.pi, 400)
    bank = np.stack([np.cos(angle), np.sin(angle)], axis=1)
    t = np.linspace(0.0, np.pi, 20)
    route = np.stack([np.cos(t), np.sin(t)], axis=1)
    out = path_realism(route, bank, k=10)
    assert out["d_lat"] < out["d_lin"]
    assert out[METRIC] < 0
    assert out["length_ratio"] > 1.4
    assert out["max_dev"] == pytest.approx(0.5, abs=0.01)


def test_kth_distance_and_small_banks():
    """The k-th nearest distance, and NaN when the bank is too small."""
    bank = np.array([[0.0], [1.0], [3.0], [6.0]])
    points = np.array([[0.0], [2.0]])
    np.testing.assert_allclose(kth_distance(points, bank, k=2), [1.0, 1.0])
    np.testing.assert_allclose(kth_distance(points, bank, k=4), [6.0, 4.0])
    assert np.isnan(kth_distance(points, bank, k=5)).all()


def test_out_of_range_share_counts_varying_channels():
    """Share of (point, channel) cells outside; constant channels are left out."""
    points = np.array(
        [[0.5, 0.5, 9.0], [2.0, 0.5, 9.0], [2.0, -1.0, 9.0], [0.0, 1.0, 9.0]]
    )
    low, high = np.array([0.0, 0.0, 3.0]), np.array([1.0, 1.0, 3.0])
    assert out_of_range_share(points, low, high) == pytest.approx(3 / 8)
    assert np.isnan(out_of_range_share(points, low, low))


def test_reference_banks_keep_tick_and_matchup_from_either_side():
    """Rows of one tick and one matchup, as seen by either player."""
    # Game 0: races 1 v 2; game 1: races 2 v 1; game 2: races 1 v 1.
    ticks = [[0, 1, 2], [0, 1], [1, 2], [0, 1, 2], [1], [1, 3]]
    races = [1, 2, 2, 1, 1, 1]
    values = [[10, 11, 12], [20, 21], [30, 31], [40, 41, 42], [50], [60, 61]]
    banks = ReferenceBanks(_split(ticks, races, values), torch.nn.Identity())
    # Race 1 against race 2 at tick 1: game 0's player 0 and game 1's player 1.
    np.testing.assert_allclose(np.sort(banks.at(1, 1, 2)[:, 0]), [11, 41])
    np.testing.assert_allclose(np.sort(banks.at(1, 2, 1)[:, 0]), [21, 30])
    np.testing.assert_allclose(np.sort(banks.at(1, 1, 1)[:, 0]), [50, 60])
    assert banks.at(3, 1, 2).shape == (0, 1)
    assert banks.at(99, 1, 2).shape == (0, 1)


def test_spread_is_exactly_missing_for_constant_channels():
    """A constant channel has no spread (not roundoff); sparse ticks borrow."""
    # Tick 0: one constant value (0.1 does not cancel exactly in E[x^2] - E[x]^2).
    ticks = [[0, 1], [0, 1], [0, 2], [0]]
    values = [[0.1, 1.0], [0.1, 3.0], [0.1, 5.0], [0.1]]
    banks = ReferenceBanks(
        _split(ticks, [1, 2, 1, 2], values), torch.nn.Identity(), min_rows=2
    )
    assert np.isnan(banks.spread(0)).all()
    np.testing.assert_allclose(banks.spread(1), [1.0])
    # Tick 2 has one row: it takes tick 1's spread, as does any later tick.
    np.testing.assert_allclose(banks.spread(2), [1.0])
    np.testing.assert_allclose(banks.spread(50), [1.0])


def test_observed_state_takes_the_last_tick_at_or_before():
    """The player's own state at the anchor tick, or the latest before it."""
    split = _split([[0, 2, 4], [0, 1]], [1, 2], [[1, 2, 3], [7, 8]])
    assert observed_state(split, 0, 0, 3)[0] == 2
    assert observed_state(split, 0, 0, 4)[0] == 3
    assert observed_state(split, 0, 1, 9)[0] == 8
    split = _split([[2], [0]], [1, 2], [[5], [6]])
    assert np.isnan(observed_state(split, 0, 0, 1)).all()


def _per_path(r_values: np.ndarray, method: str = "neural_flow") -> pd.DataFrame:
    """Per-path frame with planted ratios, one path per game."""
    n = len(r_values)
    return pd.DataFrame(
        {
            "method": method,
            "game": np.arange(n),
            METRIC: r_values,
            "d_lat": 1.0,
            "d_lin": 1.0,
            "d_start": 1.0,
            "d_end": 1.0,
            "d_real": 1.0,
            "out_lat": 0.0,
            "out_lin": 0.0,
            "length_ratio": 1.0,
            "max_dev": 0.0,
            "chord": np.linspace(1.0, 2.0, n),
        }
    )


def test_confirm_supports_only_the_stated_sign():
    """All R below 0 supports '-'; all above 0 does not."""
    rng = np.random.default_rng(0)
    frozen = [{"method": "neural_flow", "metric": METRIC, "sign": -1}]
    below = _per_path(-np.abs(rng.normal(0.3, 0.05, 60)))
    summary, thirds, boots = summarise(below, rng, 200)
    row = confirm(frozen, summary, boots).iloc[0]
    assert row["p"] == pytest.approx(1 / 201) and bool(row["supported"])
    assert len(thirds) == 3
    above = _per_path(np.abs(rng.normal(0.3, 0.05, 60)))
    summary, _, boots = summarise(above, rng, 200)
    row = confirm(frozen, summary, boots).iloc[0]
    assert row["p"] == pytest.approx(1.0) and not bool(row["supported"])


def test_confirm_marks_a_missing_strategy():
    """A frozen strategy without paths gets NaN and no Holm slot."""
    rng = np.random.default_rng(1)
    summary, _, boots = summarise(_per_path(-np.ones(30) * 0.2), rng, 100)
    frozen = [
        {"method": "neural_flow", "metric": METRIC, "sign": -1},
        {"method": "gradient_ascent", "metric": METRIC, "sign": -1},
    ]
    out = confirm(frozen, summary, boots)
    assert np.isnan(out.loc[1, "p"]) and not bool(out.loc[1, "supported"])
    assert out.loc[0, "p_holm"] == pytest.approx(out.loc[0, "p"])


def test_frozen_files_read_only_with_their_metric():
    """The new frozen files name their own metrics, not path geometry's."""
    realism = read_hypotheses(FROZEN / "realism_hypotheses.json", allowed=(METRIC,))
    assert {h["method"] for h in realism} == {
        "linear_centroid",
        "linear_nearest",
        "optimal_transport",
        "gradient_ascent",
        "neural_flow",
    }
    assert all(h["sign"] == -1 for h in realism)
    probe = read_hypotheses(
        FROZEN / "free_probe_hypotheses.json", allowed=("auc_minus_half",)
    )
    assert probe == [
        {"method": "free_pair_linear_mean_end", "metric": "auc_minus_half", "sign": 1}
    ]
    with pytest.raises(ValueError, match="unknown metric"):
        read_hypotheses(FROZEN / "realism_hypotheses.json")


def test_game_boot_matches_the_interval():
    """The interval is the quantiles of the same resamples."""
    rng = np.random.default_rng(3)
    won = np.concatenate([np.ones(50), np.zeros(50)])
    score = won + rng.normal(0, 0.8, 100)
    boot = game_boot(won, score, np.random.default_rng(7), 100)
    low, high = game_interval(won, score, np.random.default_rng(7), 100)
    assert (low, high) == tuple(np.quantile(boot, [0.025, 0.975]))


def test_confirm_probe_tests_auc_above_half():
    """The frozen key names time, latent, view and probe; AUC - 0.5 is tested."""
    served = pd.DataFrame(
        [
            {
                "time": "end",
                "latent": "mean",
                "view": "free_pair",
                "probe": "linear",
                "auc": 0.62,
                "low": 0.58,
                "high": 0.66,
            }
        ]
    )
    rng = np.random.default_rng(0)
    boots = {("end", "mean", "free_pair", "linear"): rng.normal(0.62, 0.02, 500)}
    frozen = [
        {"method": "free_pair_linear_mean_end", "metric": "auc_minus_half", "sign": 1},
        {
            "method": "free_pair_linear_sample_end",
            "metric": "auc_minus_half",
            "sign": 1,
        },
    ]
    out = confirm_probe(frozen, served, boots)
    assert out.loc[0, "auc"] == pytest.approx(0.62)
    assert out.loc[0, "p"] == pytest.approx(1 / 501) and bool(out.loc[0, "supported"])
    assert np.isnan(out.loc[1, "p"]) and not bool(out.loc[1, "supported"])
    chance = {("end", "mean", "free_pair", "linear"): rng.normal(0.45, 0.02, 500)}
    assert confirm_probe(frozen[:1], served, chance).loc[0, "p"] > 0.99


def _results(tmp_path: Path, pipeline: str = "event_guided_vae") -> Path:
    """Write a final_results.json that names a served seed and no runs."""
    folder = tmp_path / "realism_probe_cli_test"
    folder.mkdir()
    path = folder / "final_results.json"
    path.write_text(
        json.dumps({"served": {"seed": 1}, "runs": [], "pipeline": pipeline})
    )
    return path


def test_held_out_runs_need_frozen_hypotheses(tmp_path):
    """Neither command reads test games without the frozen file."""
    from latent_trainer.evaluation.__main__ import cli as evaluation
    from latent_trainer.paths.cli import cli as paths

    results = _results(tmp_path)
    runner = CliRunner()
    for cli, args in (
        (paths, ["path-realism", "--results", str(results), "--split", "test"]),
        (evaluation, ["free-probe", "--results", str(results), "--split", "test"]),
    ):
        out = runner.invoke(cli, args)
        assert out.exit_code != 0 and "--hypotheses is required" in out.output
    out = runner.invoke(
        paths,
        ["path-realism", "--results", str(results), "--split", "test"]
        + [
            "--max_samples",
            "5",
            "--hypotheses",
            str(FROZEN / "realism_hypotheses.json"),
        ],
    )
    assert out.exit_code != 0 and "validation debugging only" in out.output


def test_flat_model_is_not_probed_on_test(tmp_path):
    """The flat model's probe stays on validation."""
    from latent_trainer.evaluation.__main__ import cli as evaluation

    results = _results(tmp_path, pipeline="guided_vae")
    out = CliRunner().invoke(
        evaluation, ["free-probe", "--results", str(results), "--split", "test"]
    )
    assert out.exit_code != 0 and "validation only" in out.output
