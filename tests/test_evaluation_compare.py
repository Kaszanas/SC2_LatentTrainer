"""Tests for the paired comparison of two models' saved test predictions."""

import json

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

import latent_trainer.evaluation.__main__ as evaluation_cli
from latent_trainer.evaluation.compare import (
    END,
    at_times,
    paired_comparison,
    seed_pairs,
    time_label,
)

TICK_S = 160 / 22.4


def _ticks(n_games=40, seeds=(1, 2), seed=0, quality=2.0) -> pd.DataFrame:
    """Per-tick table: game g has 10 + g ticks; logits lean towards the label."""
    rng = np.random.default_rng(seed)
    labels = np.arange(n_games) % 2
    rows = []
    for s in seeds:
        for g in range(n_games):
            n_ticks = 10 + g
            for tick in range(n_ticks):
                rows.append(
                    {
                        "seed": s,
                        "replay_id": f"r{g}",
                        "series": f"s{g // 2}",
                        "label": labels[g],
                        "tick": tick,
                        "t_s": max(tick * 160, 1) / 22.4,
                        "horizon_s": (n_ticks - 1) * TICK_S,
                        "is_last": tick == n_ticks - 1,
                        "logit": rng.normal() + quality * (labels[g] - 0.5),
                    }
                )
    return pd.DataFrame(rows)


def _crops(ticks: pd.DataFrame, cutoffs_s) -> pd.DataFrame:
    """Per-crop table holding the same logits a per-tick table gives."""
    picked = at_times(ticks, cutoffs_s)
    names = {time_label(c): time_label(c) for c in cutoffs_s} | {END: "full"}
    return picked.assign(condition=picked["time"].map(names)).drop(columns="time")


def test_at_times_reads_the_last_tick_before_the_cutoff_of_games_reaching_it():
    """A cutoff on the tick grid picks that tick; shorter games are left out."""
    ticks = _ticks(n_games=6, seeds=(1,))
    cutoff = 12 * TICK_S  # tick 12; games 0-2 have only 10-12 ticks
    picked = at_times(ticks, [cutoff])
    at_cut = picked[picked["time"] == time_label(cutoff)]
    assert sorted(at_cut["replay_id"]) == ["r3", "r4", "r5"]
    chosen = ticks.merge(at_cut[["replay_id", "logit"]], on=["replay_id", "logit"])
    assert (chosen["tick"] == 12).all()
    end = picked[picked["time"] == END].set_index("replay_id")["logit"]
    last = ticks[ticks["is_last"]].set_index("replay_id")["logit"]
    assert end.sort_index().equals(last.sort_index())


def test_at_times_maps_crop_conditions_and_drops_the_rest():
    """'5min' stays, 'full' becomes 'end', other crops are ignored."""
    table = pd.DataFrame(
        {
            "seed": 1,
            "replay_id": ["a", "a", "a"],
            "series": "s",
            "label": 1,
            "logit": [0.1, 0.2, 0.3],
            "condition": ["5min", "7min", "full"],
        }
    )
    picked = at_times(table, [300.0])
    assert picked.set_index("time")["logit"].to_dict() == {"5min": 0.1, END: 0.3}


def test_identical_models_have_no_difference():
    """A model compared with itself: zero differences and p = 1."""
    ticks = at_times(_ticks(), [10 * TICK_S])
    table = paired_comparison(ticks, ticks, 1, 1, n_boot=50)
    assert np.allclose(table[["acc_diff", "auc_diff"]], 0.0)
    assert np.allclose(table[["delong_p", "mcnemar_p"]], 1.0)
    assert (table["mcnemar_only_a"] == 0).all()


def test_a_better_model_shows_a_positive_difference():
    """Sharper logits give higher accuracy and AUC than noisy ones."""
    good = at_times(_ticks(n_games=200, quality=4.0, seed=1), [10 * TICK_S])
    weak = at_times(_ticks(n_games=200, quality=0.5, seed=2), [10 * TICK_S])
    table = paired_comparison(good, weak, 1, 1, n_boot=50)
    assert (table["auc_diff"] > 0).all() and (table["acc_diff"] > 0).all()
    assert (table["auc_diff_low"] <= table["auc_diff"]).all()
    assert (table["delong_p_holm"] >= table["delong_p"]).all()


def test_per_tick_and_per_crop_tables_pair_up():
    """A crop table of the same logits matches the tick table game for game."""
    cutoffs = [10 * TICK_S, 20 * TICK_S]
    ticks = _ticks()
    a = at_times(ticks, cutoffs)
    b = at_times(_crops(ticks, cutoffs), cutoffs)
    table = paired_comparison(a, b, 1, 1, n_boot=20)
    assert set(table["time"]) == {time_label(c) for c in cutoffs} | {END}
    assert np.allclose(table["auc_diff"], 0.0)


def test_different_game_sets_or_labels_are_refused():
    """A missing game or a flipped label is an error, never a silent subset."""
    a = at_times(_ticks(), [10 * TICK_S])
    with pytest.raises(ValueError, match="game sets differ"):
        paired_comparison(a, a[a["replay_id"] != "r5"], 1, 1, n_boot=10)
    flipped = a.assign(
        label=np.where(a["replay_id"] == "r5", 1 - a["label"], a["label"])
    )
    with pytest.raises(ValueError, match="labels differ"):
        paired_comparison(a, flipped, 1, 1, n_boot=10)


def test_seed_pairs_score_every_pair_at_every_time():
    """Two seeds against two seeds at two times give eight rows."""
    a = at_times(_ticks(seeds=(1, 2)), [10 * TICK_S])
    pairs, summary = seed_pairs(a, a)
    assert len(pairs) == 2 * 2 * 2
    same = pairs[pairs["seed_a"] == pairs["seed_b"]]
    assert np.allclose(same[["acc_diff", "auc_diff"]], 0.0)
    assert set(summary["pairs"]) == {4}


def test_compare_command_writes_its_tables(tmp_path, monkeypatch):
    """The command pairs two saved experiments and writes the tables."""
    monkeypatch.setattr(evaluation_cli, "OUTPUT_DIR", tmp_path)
    cutoffs = [300.0]
    ticks = _ticks(n_games=60)
    ticks["t_s"] = ticks["t_s"] * 6  # stretch games past 5 minutes
    ticks["horizon_s"] = ticks["horizon_s"] * 6
    for name, table in (("new", ticks), ("old", _crops(ticks, cutoffs))):
        test_dir = tmp_path / "eval" / name / "test"
        test_dir.mkdir(parents=True)
        table.to_parquet(test_dir / "predictions.parquet")
        hpo = tmp_path / "hpo" / name
        hpo.mkdir(parents=True)
        (hpo / "final_results.json").write_text(json.dumps({"served": {"seed": 2}}))
    result = CliRunner().invoke(
        evaluation_cli.cli,
        [
            "compare",
            "--results",
            str(tmp_path / "hpo" / "new" / "final_results.json"),
            "--baseline",
            str(tmp_path / "hpo" / "old" / "final_results.json"),
            "--times_min",
            "5",
            "--n_boot",
            "20",
        ],
    )
    assert result.exit_code == 0, result.output
    out = tmp_path / "eval" / "new" / "compare_old"
    paired = pd.read_csv(out / "paired.csv")
    assert list(paired["time"]) == ["5min", END]
    assert np.allclose(paired["auc_diff"], 0.0)
    assert (out / "seed_pairs_summary.csv").exists()
    assert json.loads((out / "run_info.json").read_text())["served_a"] == 2
