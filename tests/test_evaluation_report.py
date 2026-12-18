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
from latent_trainer.evaluation.report import build_report, last_ticks
from latent_trainer.evaluation.strata import (
    across_seeds,
    overlap_summary,
    per_seed,
    readability,
    served_intervals,
    served_readability,
    with_time_to_end,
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


def _long(n_games: int = 120, seeds=(1, 2), n_ticks_long: int = 30) -> pd.DataFrame:
    """Synthetic per-tick table: half the games last 30 ticks of 30 s, half 10."""
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, n_games)
    rows = []
    for seed in seeds:
        for g in range(n_games):
            n_ticks = n_ticks_long if g < n_games // 2 else 10
            for tick in range(n_ticks):
                rows.append(
                    {
                        "seed": seed,
                        "replay_id": f"r{g}",
                        "series": f"s{g // 3}",
                        "label": labels[g],
                        "tick": tick,
                        "t_s": 30.0 * (tick + 1),
                        "horizon_s": 30.0 * n_ticks,
                        "is_last": tick == n_ticks - 1,
                        "n_ticks": n_ticks,
                        "logit": rng.normal() + 2 * (labels[g] - 0.5),
                        "matchup": "PvT" if g % 2 else "TvZ",
                        "duration_bucket": "<10",
                        "duration_s": 30.0 * n_ticks + 60.0,
                        "experience_bucket": ">=200" if g % 2 else "10-49",
                        "seen_players": g % 3,
                    }
                )
    return pd.DataFrame(rows)


def test_across_seeds_reports_mean_and_spread():
    """Each group gets the seeds' mean and standard deviation."""
    final = last_ticks(_long()).assign(scope="end")
    seeds = per_seed(final, ["scope"])
    table = across_seeds(seeds, ["scope"])
    assert table["accuracy_mean"].iloc[0] == pytest.approx(seeds["accuracy"].mean())
    assert table["accuracy_std"].iloc[0] == pytest.approx(seeds["accuracy"].std(ddof=1))
    assert table["n_seeds"].iloc[0] == 2 and table["n"].iloc[0] == 120


def test_readability_scores_every_tick_and_keeps_the_cohort_fixed():
    """All running games per tick; the cohort keeps the long games only."""
    curve = readability(_long(), cohort_min=10.0)  # 20 ticks of 30 s
    cohort = curve[curve["pool"] == "cohort"]
    everything = curve[curve["pool"] == "all"]
    assert set(cohort["n"]) == {60.0}
    assert cohort["tick"].max() == 19
    assert everything[everything["tick"] == 0]["n"].iloc[0] == 120.0
    assert everything[everything["tick"] == 15]["n"].iloc[0] == 60.0
    assert everything["minute"].iloc[0] == pytest.approx(0.5)


def test_time_to_end_uses_every_tick():
    """Every tick gets the minutes its game still ran."""
    long = with_time_to_end(_long())
    assert len(long) == len(_long())
    last = long[long["is_last"]]
    assert (last["to_end_bucket"] == "<2").all()


def test_served_intervals_bracket_the_point_estimate():
    """The served model's intervals contain its own metric values."""
    final = last_ticks(_long()).assign(scope="end")
    table = served_intervals(final, seed=1, by=["scope"], n_boot=100)
    assert (table["accuracy_low"] <= table["accuracy"]).all()
    assert (table["accuracy"] <= table["accuracy_high"]).all()


def test_served_readability_matches_the_all_pool():
    """Same ticks and point values as readability's 'all' pool, with intervals."""
    long = _long(n_games=80)  # long games: 40 (< 50), so their ticks drop out
    table = served_readability(long, seed=2, n_boot=100)
    curve = readability(long, cohort_min=5.0)
    pool = curve[(curve["pool"] == "all") & (curve["seed"] == 2)]
    assert table["tick"].tolist() == pool["tick"].tolist() == list(range(10))
    np.testing.assert_allclose(table["auc"], pool["auc"])
    np.testing.assert_allclose(table["minute"], pool["minute"])
    assert (table["pool"] == "all").all() and (table["n"] == 80).all()
    assert (table["auc_low"] <= table["auc"]).all()
    assert (table["auc"] <= table["auc_high"]).all()


def test_served_intervals_do_not_depend_on_workers():
    """Parallel groups give the serial table, row for row."""
    long = _long(n_games=80)
    seen = []
    serial = served_intervals(long, seed=1, by=["tick"], n_boot=50, boot_seed=42)
    parallel = served_intervals(
        long,
        seed=1,
        by=["tick"],
        n_boot=50,
        boot_seed=42,
        workers=2,
        progress=lambda done, total: seen.append((done, total)),
    )
    pd.testing.assert_frame_equal(serial, parallel)
    assert seen[-1] == (len(serial), len(serial))


def test_single_row_clusters_resample_the_same_rows():
    """One row per cluster: the shortcut draws what concatenation draws."""
    from latent_trainer.evaluation.metrics import cluster_bootstrap_many

    rng = np.random.default_rng(0)
    values = rng.normal(size=300)
    clusters = rng.permutation(300).astype(str)
    out = cluster_bootstrap_many(
        {"mean": lambda idx: float(values[idx].mean())}, clusters, 200, seed=7
    )
    # Reference: the general path, concatenating one-row members.
    _, codes = np.unique(clusters, return_inverse=True)
    order = np.argsort(codes, kind="stable")
    draws = np.random.default_rng(7)
    boot = [
        values[np.concatenate([order[[c]] for c in draws.integers(0, 300, 300)])].mean()
        for _ in range(200)
    ]
    low, high = np.quantile(boot, [0.025, 0.975])
    assert out["mean"][1:] == (low, high)


def test_build_report_writes_tables_and_figures(tmp_path):
    """The whole report builds from synthetic per-tick predictions."""
    long = _long()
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
        long, profile, context, 1, tmp_path, cohort_min=10.0, n_boot=50
    )
    assert {p.name for p in written} == {
        "overall.tex",
        "duration.tex",
        "matchup.tex",
        "experience.tex",
        "time_to_end.tex",
    }
    overall = pd.read_csv(tmp_path / "tables" / "overall.csv")
    assert len(overall) == 1 and int(overall["n"].iloc[0]) == 120
    for name in (
        "readability",
        "calibration",
        "reconstruction_channels",
        "reconstruction_time",
    ):
        assert (tmp_path / "figures" / f"{name}.pdf").exists()
    assert (tmp_path / "tables" / "overlap_summary.json").exists()
