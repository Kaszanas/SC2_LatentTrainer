"""Tests for the architecture comparison and the served-model rule."""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score
from test_evaluation_predict import CPU, IDS, _model, _split

from latent_trainer.evaluation.architectures import (
    align,
    expressiveness,
    seed_mean_difference,
    seed_metrics,
    select,
    weighted_auc,
    weighted_ece,
)
from latent_trainer.evaluation.metrics import ece
from latent_trainer.evaluation.predict import predict_ticks


def _ticks(n_games: int = 40, seed: int = 0, signal: float = 1.0) -> pd.DataFrame:
    """Synthetic per-tick predictions; game ``g`` has ``3 + g % 5`` ticks."""
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(n_games):
        label = g % 2
        n = 3 + g % 5
        for tick in range(n):
            logit = signal * (2 * label - 1) * (tick + 1) / n + rng.normal()
            rows.append(
                {
                    "replay_id": f"g{g:03d}",
                    "label": label,
                    "tick": tick,
                    "is_last": tick == n - 1,
                    "n_ticks": n,
                    "logit": logit,
                }
            )
    return pd.DataFrame(rows)


def test_weighted_auc_matches_sklearn_with_ties():
    """Pairs are weighted by both weights; ties count one half."""
    rng = np.random.default_rng(1)
    labels = rng.integers(0, 2, 300)
    scores = np.round(rng.normal(size=300) + labels, 1)
    weights = rng.uniform(0.1, 3.0, 300)
    expected = roc_auc_score(labels, scores, sample_weight=weights)
    assert weighted_auc(labels, scores, weights) == pytest.approx(expected)


def test_weighted_ece_equals_ece_with_equal_weights():
    """Equal weights give the unweighted ECE."""
    table = _ticks()
    labels, logits = table["label"].to_numpy(), table["logit"].to_numpy()
    assert weighted_ece(labels, logits, np.full(len(table), 0.3)) == pytest.approx(
        ece(labels, logits)
    )


def test_every_game_counts_once():
    """A long game does not outweigh a short one in the all-tick AUC."""
    long_wrong = pd.DataFrame(
        {
            "replay_id": ["a"] * 100 + ["b"],
            "label": [1] * 100 + [0],
            "tick": [*range(100), 0],
            "is_last": [False] * 99 + [True, True],
            "n_ticks": [100] * 100 + [1],
            "logit": [-1.0] * 100 + [1.0],
        }
    )
    extra = pd.DataFrame(
        {
            "replay_id": ["c", "d"],
            "label": [1, 0],
            "tick": [0, 0],
            "is_last": [True, True],
            "n_ticks": [1, 1],
            "logit": [2.0, -2.0],
        }
    )
    table = pd.concat([long_wrong, extra], ignore_index=True)
    # Games: a (label 1, -1), b (0, +1), c (1, +2), d (0, -2): 3 of 4 pairs right;
    # counting a's 100 ticks would give (100 + 2) / 202.
    assert seed_metrics(table)["auc_all"] == pytest.approx(0.75)
    unweighted = roc_auc_score(table["label"], table["logit"])
    assert unweighted == pytest.approx(102 / 202)


def test_align_refuses_different_ticks():
    """Rows scored on different tails cannot be compared."""
    table = _ticks()
    shorter = table[~table["is_last"]]
    with pytest.raises(ValueError, match="different ticks"):
        align([table, shorter])
    shuffled = table.sample(frac=1.0, random_state=0)
    first, second = align([table, shuffled])
    assert np.array_equal(first["logit"].to_numpy(), second["logit"].to_numpy())


def test_seed_mean_difference_is_zero_against_itself_and_detects_a_gain():
    """Identical models differ by exactly 0; a stronger model's interval is above 0."""
    base = [_ticks(200, seed=s, signal=1.0) for s in range(3)]
    better = [_ticks(200, seed=10 + s, signal=3.0) for s in range(3)]
    tables = align([*base, *better])
    base, better = tables[:3], tables[3:]
    series = base[0]["replay_id"].to_numpy()
    same = seed_mean_difference(base, base, series, n_boot=50)
    assert same["auc_all"] == (0.0, 0.0, 0.0)
    assert same["ece_all"] == (0.0, 0.0, 0.0)
    gain = seed_mean_difference(better, base, series, n_boot=200)
    assert gain["auc_all"][0] > 0 and gain["auc_all"][1] > 0


def _summary(**rows) -> pd.DataFrame:
    records = [
        {
            "row": "A1",
            "servable": True,
            "auc_diff": 0.0,
            "auc_diff_low": 0.0,
            "ece_diff": 0.0,
        }
    ]
    for row, (servable, gain, low, ece_diff) in rows.items():
        records.append(
            {
                "row": row,
                "servable": servable,
                "auc_diff": gain,
                "auc_diff_low": low,
                "ece_diff": ece_diff,
            }
        )
    return pd.DataFrame(records)


def test_selection_rule():
    """Only a servable row with a clear, calibrated gain replaces the baseline."""
    assert select(_summary())["served"] == "A1"
    small = _summary(A2=(True, 0.004, 0.001, 0.0))
    assert select(small)["served"] == "A1"
    unsure = _summary(A2=(True, 0.010, -0.001, 0.0))
    assert select(unsure)["served"] == "A1"
    worse_ece = _summary(A2=(True, 0.010, 0.004, 0.006))
    assert select(worse_ece)["served"] == "A1"
    joint = _summary(J=(False, 0.030, 0.020, 0.0))
    assert select(joint)["served"] == "A1"
    two = _summary(A2=(True, 0.010, 0.004, 0.0), A4=(True, 0.020, 0.010, 0.004))
    chosen = select(two)
    assert chosen["served"] == "A4"
    assert chosen["checks"]["A2"] == {
        "servable": True,
        "auc_gain": True,
        "auc_interval_above_0": True,
        "ece_not_worse": True,
    }


def test_expressiveness_reads_outputs_or_gives_nan(tmp_path):
    """Missing atlas or moments outputs give NaN, present ones are read."""
    empty = expressiveness(tmp_path)
    assert all(np.isnan(v) for v in empty.values())
    tables = tmp_path / "atlas_val" / "tables"
    tables.mkdir(parents=True)
    pd.DataFrame(
        {"t_s": [300.0, 600.0], "auc_pair": [0.7, 0.8], "auc_free_pair": [0.6, 0.65]}
    ).to_csv(tables / "probe.csv", index=False)
    moments = tmp_path / "moments_val" / "tables"
    moments.mkdir(parents=True)
    pd.DataFrame(
        {
            "main": [False, True],
            "per_game": [5.0, 3.5],
            "share_stable": [0.8, 0.87],
            "loser_coverage": [0.9, 0.94],
        }
    ).to_csv(moments / "summary.csv", index=False)
    read = expressiveness(tmp_path)
    assert read["probe_free_pair_10min"] == 0.65
    assert read["probe_pair_5min"] == 0.7
    assert read["moments_per_game"] == 3.5


def test_tail_override_scores_every_model_on_the_same_ticks():
    """A model trained with another tail is scored on the requested one."""
    split = _split()
    model = _model(split)
    own = predict_ticks(model, split, IDS, CPU)
    model.hparams["data_config"] = {
        **model.hparams["data_config"],
        "drop_tail_frac": 0.3,
    }
    shorter = predict_ticks(model, split, IDS, CPU)
    overridden = predict_ticks(model, split, IDS, CPU, drop_tail_frac=0.0)
    assert len(shorter) < len(own)
    pd.testing.assert_frame_equal(own, overridden)


def test_used_parameters_skip_the_unused_event_pathway():
    """Stats-only builds the event modules but never calls them; they are not counted."""
    from test_event_guided_vae import _batch as event_batch
    from test_event_guided_vae import _module as event_module
    from test_event_guided_vae import _split as event_split

    from latent_trainer.evaluation.architectures import used_parameters

    split = event_split()
    batch = event_batch(split, range(4))
    default = event_module(split)
    stats_only = event_module(split, level1_mode="stats_only")

    def total(module):
        return sum(p.numel() for p in module.model.parameters())

    assert total(default) == total(stats_only)
    assert used_parameters(default.model, batch) == total(default)
    assert used_parameters(stats_only.model, batch) < total(stats_only)
