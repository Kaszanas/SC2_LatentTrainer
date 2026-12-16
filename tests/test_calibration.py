"""Tests for the temperature calibration of the per-tick win probability."""

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

from latent_trainer.evaluation.calibration import (
    LAST_MINUTE,
    calibration_table,
    cross_fit,
    fit_temperature,
    plot_calibration,
    reliability_table,
    series_folds,
)


def _overconfident(n_games: int, scale: float, seed: int) -> pd.DataFrame:
    """Ticks whose true logit is ``logit / scale``; 3 games per series."""
    rng = np.random.default_rng(seed)
    n_ticks = 30
    game = np.repeat(np.arange(n_games), n_ticks)
    tick = np.tile(np.arange(n_ticks), n_games)
    strength = rng.normal(0.0, 1.5, n_games)
    true_logit = strength[game] * (tick + 1) / n_ticks
    label = (rng.random(n_games) < 1.0 / (1.0 + np.exp(-strength))).astype(int)
    return pd.DataFrame(
        {
            "replay_id": [f"g{g}" for g in game],
            "series": [f"s{g // 3}" for g in game],
            "label": label[game],
            "t_s": tick * 50.0,
            "is_last": tick == n_ticks - 1,
            "logit": true_logit * scale,
        }
    )


def test_temperature_recovers_a_known_overconfidence():
    """Logits scaled by 2 from calibrated ones give T close to 2."""
    rng = np.random.default_rng(0)
    true = rng.normal(0.0, 2.0, 200_000)
    labels = (rng.random(len(true)) < 1.0 / (1.0 + np.exp(-true))).astype(int)
    assert fit_temperature(labels, true * 2.0) == pytest.approx(2.0, rel=0.03)
    assert fit_temperature(labels, true) == pytest.approx(1.0, rel=0.03)


def test_folds_keep_each_series_together_and_are_seeded():
    """No series spans two folds; every fold is used; the seed repeats."""
    series = np.repeat(np.arange(50), 4)
    folds = series_folds(series, 5, seed=0)
    frame = pd.DataFrame({"series": series, "fold": folds})
    assert (frame.groupby("series")["fold"].nunique() == 1).all()
    assert set(folds) == set(range(5))
    np.testing.assert_array_equal(folds, series_folds(series, 5, seed=0))


def test_cross_fit_scores_each_fold_with_a_temperature_fitted_without_it():
    """A held-out row's T comes only from the other folds' rows."""
    ticks = _overconfident(150, 2.0, 1)
    labels, logits = ticks["label"].to_numpy(), ticks["logit"].to_numpy()
    series = ticks["series"].to_numpy()
    calibrated, temperatures = cross_fit(labels, logits, series, n_folds=5, seed=0)
    folds = series_folds(series, 5, seed=0)
    for fold, t in enumerate(temperatures):
        held = folds == fold
        assert t == pytest.approx(fit_temperature(labels[~held], logits[~held]))
        np.testing.assert_allclose(calibrated[held], logits[held] / t)


def test_calibration_table_bands_and_improvement():
    """Every band is scored; scaling an overconfident model lowers its ECE."""
    ticks = _overconfident(300, 3.0, 2)
    ticks["logit_cal"], _ = cross_fit(
        ticks["label"].to_numpy(), ticks["logit"].to_numpy(), ticks["series"]
    )
    table = calibration_table(ticks, n_boot=50)
    assert list(table["scope"][:2]) == ["every tick", "last tick"]
    minutes = table[table["scope"] == "minute"]
    assert minutes["minute"].max() == LAST_MINUTE
    assert minutes["n_ticks"].sum() == len(ticks)
    overall = table.iloc[0]
    assert overall["ece_cal"] < overall["ece_raw"]
    assert overall["ece_cal_lo"] <= overall["ece_cal"] <= overall["ece_cal_hi"]
    reliability = reliability_table(ticks)
    assert set(reliability["kind"]) == {"raw", "cal"}
    plot_calibration(table, reliability)
