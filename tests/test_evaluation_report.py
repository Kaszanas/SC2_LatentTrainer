"""Tests for the game context, the breakdowns and the test report."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from latent_trainer.evaluation.context import (
    duration_bucket,
    game_context,
    matchup,
    player_keys,
)
from latent_trainer.evaluation.report import build_report, order_conditions
from latent_trainer.evaluation.strata import (
    across_seeds,
    overlap_summary,
    per_seed,
    readability,
    served_intervals,
)
from latent_trainer.features.splits import ReplayRef


def test_matchup_is_order_free():
    """The matchup name does not depend on which player had which race."""
    assert matchup("Terr", "Prot") == matchup("Prot", "Terr") == "PvT"
    assert matchup("Zerg", "Zerg") == "ZvZ"


def test_player_keys_normalise_nicknames():
    """Clan tags and case do not change a player's nickname key."""
    assert player_keys(None, "&lt;mouz&gt;HeroMarine") == {"nick:heromarine"}
    assert player_keys("1-S2-1-1", "Foo") == {"toon:1-S2-1-1", "nick:foo"}
    assert player_keys(None, None) == set()


def test_duration_buckets_are_left_closed():
    """A game of exactly 10 minutes falls in the 10-15 bucket."""
    buckets = duration_bucket(pd.Series([599.0, 600.0, 1500.0]))
    assert buckets.astype(str).tolist() == ["<10", "10-15", ">=25"]


def _context_inputs():
    """Two train games and two test games; one test player was seen in train."""
    train = [ReplayRef(0, "t0", "s0"), ReplayRef(1, "t1", "s1")]
    test = [ReplayRef(2, "x0", "s2"), ReplayRef(3, "x1", "s3")]
    refs = {"train": train, "test": test}
    manifest = SimpleNamespace(
        ids=lambda split: [r.replay_id for r in refs[split]],
        refs=lambda split: refs[split],
    )
    bundle = SimpleNamespace(
        split_ids={"test": ["x0", "x1"]},
        race_names=["Terr", "Prot", "Zerg"],
        test=SimpleNamespace(race=torch.tensor([0, 1, 2, 2])),
    )
    metadata = pd.DataFrame(
        {
            "replay_id": ["t0", "t1", "x0", "x1"],
            "split": ["stale"] * 4,
            "elapsed_loops": [13440, 13440, 13440, 22.4 * 1600],
            "p1_toon": ["a", "b", "c", "e"],
            "p1_nickname": ["Alice", "Bob", "&lt;TL&gt;ALICE", "Eve"],
            "p2_toon": ["b", "a", "d", "f"],
            "p2_nickname": ["Bob", "Alice", "Dan", "Fay"],
        }
    )
    return bundle, manifest, metadata


def test_game_context_counts_seen_players_and_series():
    """Seen players match by toon or nickname; the stale split column is ignored."""
    bundle, manifest, metadata = _context_inputs()
    context = game_context("test", bundle, manifest, metadata)
    assert context["matchup"].tolist() == ["PvT", "ZvZ"]
    assert context["seen_players"].tolist() == [1, 0]
    # Alice played both training games; Dan none, so x0's weaker side has 0.
    assert context["train_games_min"].tolist() == [0, 0]
    assert context["experience_bucket"].astype(str).tolist() == ["0", "0"]
    assert not context["series_in_train"].any()
    assert context["duration_bucket"].astype(str).tolist() == ["10-15", ">=25"]
    assert overlap_summary(context)["seen_1"] == 0.5


def test_game_context_refuses_missing_metadata():
    """A replay without metadata is an error, not a silent gap."""
    bundle, manifest, metadata = _context_inputs()
    partial = metadata[metadata["replay_id"] != "x1"]
    with pytest.raises(ValueError, match="misses 1"):
        game_context("test", bundle, manifest, partial)


def _long(n_games: int = 60, seeds=(1, 2), minutes=(2.0, 3.0)) -> pd.DataFrame:
    """Synthetic long table: games ``>= n_games // 2`` stop before the last minute."""
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, n_games)
    rows = []
    timed = [(f"{m:g}min", m) for m in minutes]
    for seed in seeds:
        for condition, crop in [("full", np.nan), *timed]:
            for g in range(n_games):
                if crop == minutes[-1] and g >= n_games // 2:
                    continue
                rows.append(
                    {
                        "seed": seed,
                        "condition": condition,
                        "crop_min": crop,
                        "replay_id": f"r{g}",
                        "series": f"s{g // 3}",
                        "label": labels[g],
                        "logit": rng.normal() + 2 * (labels[g] - 0.5),
                        "matchup": "PvT" if g % 2 else "TvZ",
                        "duration_bucket": "<10",
                        "duration_s": 60.0 * (4 + g % 20),
                        "experience_bucket": ">=200" if g % 2 else "10-49",
                        "seen_players": g % 3,
                    }
                )
    return pd.DataFrame(rows)


def test_across_seeds_reports_mean_and_spread():
    """Each group gets the seeds' mean and standard deviation."""
    seeds = per_seed(_long(), ["condition"])
    table = across_seeds(seeds, ["condition"])
    full = seeds[seeds["condition"] == "full"]["accuracy"]
    row = table[table["condition"] == "full"].iloc[0]
    assert row["accuracy_mean"] == pytest.approx(full.mean())
    assert row["accuracy_std"] == pytest.approx(full.std(ddof=1))
    assert row["n_seeds"] == 2


def test_readability_cohort_keeps_the_same_games_at_every_minute():
    """The cohort scores only games still running at its cutoff."""
    curve = readability(_long(), cohort_min=3.0)
    cohort = curve[curve["pool"] == "cohort"]
    everything = curve[curve["pool"] == "all"]
    assert set(cohort["n"]) == {30.0}
    assert everything[everything["minute"] == 2.0]["n"].iloc[0] == 60.0


def test_served_intervals_bracket_the_point_estimate():
    """The served model's intervals contain its own metric values."""
    table = served_intervals(_long(), seed=1, by=["condition"], n_boot=100)
    assert (table["accuracy_low"] <= table["accuracy"]).all()
    assert (table["accuracy"] <= table["accuracy_high"]).all()


def test_conditions_are_ordered_whole_game_then_by_cutoff():
    """Ten minutes sorts after five, not before it as text would."""
    long = _long(minutes=(5.0, 10.0))
    order = order_conditions(long)["condition"].cat.categories.tolist()
    assert order == ["full", "5min", "10min"]


def test_build_report_writes_tables_and_figures(tmp_path):
    """The whole report builds from synthetic predictions."""
    long = _long(minutes=(5.0, 10.0, 15.0, 20.0))
    profile = pd.DataFrame(
        [
            {"seed": s, "minute": m, "channel": c, "sq_sum": 1.0 + m, "n": 200}
            for s in (1, 2)
            for m in range(3)
            for c in ("a", "b")
        ]
    )
    context = (
        long[["replay_id", "seen_players"]]
        .drop_duplicates()
        .assign(series_in_train=False)
    )
    written = build_report(
        long, profile, context, 1, tmp_path, cohort_min=20.0, n_boot=50
    )
    assert {p.name for p in written} == {
        "overall.tex",
        "duration.tex",
        "matchup.tex",
        "experience.tex",
        "time_to_end.tex",
    }
    overall = pd.read_csv(tmp_path / "tables" / "overall.csv")
    assert overall["condition"].tolist() == ["full", "5min", "10min", "15min"]
    for name in (
        "readability",
        "calibration",
        "reconstruction_channels",
        "reconstruction_time",
    ):
        assert (tmp_path / "figures" / f"{name}.pdf").exists()
    assert (tmp_path / "tables" / "overlap_summary.json").exists()
