"""
Calibration of the per-tick win probability: one temperature, checked per minute.

The outcome head is antisymmetric (P(player 0 wins) = 1 - P(player 1 wins)),
so only a temperature is fitted, never a bias: ``p = sigmoid(logit / T)``. T is
fitted on validation ticks by log loss. Reported numbers are cross-fitted: each
fold of series is scored with a T fitted on the other folds, so no game is
scored by a temperature it helped fit. Intervals resample whole series, as the
rest of the evaluation does. The final T is fitted on every validation tick and
saved for the steps that use calibrated probabilities.
"""

from __future__ import annotations

from collections.abc import Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from latent_trainer.analysis.eda.style import (
    BAND_ALPHA,
    INK,
    INK_SECONDARY,
    NEUTRAL_COLOR,
    figure_size,
)
from latent_trainer.evaluation.metrics import (
    ECE_BINS,
    cluster_bootstrap_many,
    ece,
    log_loss,
    sigmoid,
)

# Temperatures searched; far wider than any plausible fit:
T_BOUNDS = (0.05, 20.0)
# Minutes at or past this are pooled into one band:
LAST_MINUTE = 20


def fit_temperature(labels: np.ndarray, logits: np.ndarray) -> float:
    """
    Fit the temperature that minimises the log loss of ``sigmoid(logit / T)``.

    Parameters
    ----------
    labels : np.ndarray
        1 if player 0 won, else 0.
    logits : np.ndarray
        Logit that player 0 wins.

    Returns
    -------
    float
        The temperature.
    """
    labels = np.asarray(labels, dtype=np.float64)
    logits = np.asarray(logits, dtype=np.float64)
    result = minimize_scalar(
        lambda t: log_loss(labels, logits / t), bounds=T_BOUNDS, method="bounded"
    )
    return float(result.x)


def series_folds(series: np.ndarray, n_folds: int, seed: int) -> np.ndarray:
    """
    Assign each row to a fold so that a series never spans two folds.

    Parameters
    ----------
    series : np.ndarray
        Series id per row.
    n_folds : int
        Number of folds.
    seed : int
        Seed of the shuffle.

    Returns
    -------
    np.ndarray
        Fold per row, in ``[0, n_folds)``.
    """
    unique, codes = np.unique(np.asarray(series), return_inverse=True)
    order = np.random.default_rng(seed).permutation(len(unique))
    fold_of_series = np.empty(len(unique), dtype=np.int64)
    fold_of_series[order] = np.arange(len(unique)) % n_folds
    return fold_of_series[codes]


def cross_fit(
    labels: np.ndarray,
    logits: np.ndarray,
    series: np.ndarray,
    n_folds: int = 5,
    seed: int = 0,
) -> tuple[np.ndarray, list[float]]:
    """
    Scale every row's logit by a temperature fitted without its series' fold.

    Parameters
    ----------
    labels : np.ndarray
        1 if player 0 won, else 0.
    logits : np.ndarray
        Logit that player 0 wins.
    series : np.ndarray
        Series id per row.
    n_folds : int
        Folds of series, by default 5.
    seed : int
        Seed of the folds, by default 0.

    Returns
    -------
    tuple[np.ndarray, list[float]]
        Out-of-fold calibrated logits, and the temperature of each fold.
    """
    labels = np.asarray(labels, dtype=np.float64)
    logits = np.asarray(logits, dtype=np.float64)
    folds = series_folds(series, n_folds, seed)
    calibrated = np.empty_like(logits)
    temperatures = []
    for fold in range(n_folds):
        held = folds == fold
        t = fit_temperature(labels[~held], logits[~held])
        calibrated[held] = logits[held] / t
        temperatures.append(t)
    return calibrated, temperatures


def _band_row(
    frame: pd.DataFrame, scope: str, minute: float, n_boot: int, seed: int
) -> dict:
    """
    Score one band of ticks, raw and calibrated, with series-clustered intervals.

    Parameters
    ----------
    frame : pd.DataFrame
        Ticks of the band: ``label``, ``logit``, ``logit_cal``, ``series``,
        ``replay_id``.
    scope : str
        Band name.
    minute : float
        Band start minute (NaN for the pooled bands).
    n_boot : int
        Bootstrap replicates.
    seed : int
        Seed of the resampling.

    Returns
    -------
    dict
        One table row.
    """
    labels = frame["label"].to_numpy(np.float64)
    columns = {"raw": frame["logit"].to_numpy(), "cal": frame["logit_cal"].to_numpy()}

    def scorer(
        metric: Callable[[np.ndarray, np.ndarray], float], logits: np.ndarray
    ) -> Callable[[np.ndarray], float]:
        return lambda rows: metric(labels[rows], logits[rows])

    statistics = {
        f"{name}_{kind}": scorer(metric, logits)
        for kind, logits in columns.items()
        for name, metric in (("ece", ece), ("log_loss", log_loss))
    }
    scores = cluster_bootstrap_many(
        statistics, frame["series"].to_numpy(), n_boot, seed
    )
    row: dict = {
        "scope": scope,
        "minute": minute,
        "n_ticks": len(frame),
        "n_games": frame["replay_id"].nunique(),
    }
    for name, (value, low, high) in scores.items():
        row[name], row[f"{name}_lo"], row[f"{name}_hi"] = value, low, high
    return row


def calibration_table(
    ticks: pd.DataFrame, n_boot: int = 1000, seed: int = 0
) -> pd.DataFrame:
    """
    Score raw and cross-fitted probabilities overall, at the last tick and per minute.

    Parameters
    ----------
    ticks : pd.DataFrame
        ``replay_id, series, label, t_s, is_last, logit, logit_cal``.
    n_boot : int
        Bootstrap replicates, by default 1000.
    seed : int
        Seed of the resampling, by default 0.

    Returns
    -------
    pd.DataFrame
        Rows ``every tick``, ``last tick`` and one per minute (the last band
        pools minutes from ``LAST_MINUTE`` on): counts, then ``ece_raw``,
        ``ece_cal``, ``log_loss_raw``, ``log_loss_cal``, each with ``_lo`` and
        ``_hi`` bounds of a series-clustered 95% interval.
    """
    rows = [
        _band_row(ticks, "every tick", np.nan, n_boot, seed),
        _band_row(ticks[ticks["is_last"]], "last tick", np.nan, n_boot, seed),
    ]
    minute = np.minimum(ticks["t_s"].to_numpy() // 60, LAST_MINUTE)
    for m in np.unique(minute):
        rows.append(_band_row(ticks[minute == m], "minute", float(m), n_boot, seed))
    return pd.DataFrame(rows)


def reliability_table(ticks: pd.DataFrame, n_bins: int = ECE_BINS) -> pd.DataFrame:
    """
    Mean predicted probability and win rate per probability bin, every tick.

    Parameters
    ----------
    ticks : pd.DataFrame
        ``label, logit, logit_cal``.
    n_bins : int
        Equal-width bins, by default 10.

    Returns
    -------
    pd.DataFrame
        ``kind`` (raw or cal), ``bin``, ``n``, ``mean_p``, ``win_rate``.
    """
    labels = ticks["label"].to_numpy(np.float64)
    rows = []
    for kind, column in (("raw", "logit"), ("cal", "logit_cal")):
        probs = sigmoid(ticks[column].to_numpy())
        bins = np.minimum((probs * n_bins).astype(int), n_bins - 1)
        for b in range(n_bins):
            members = bins == b
            if members.any():
                rows.append({
                    "kind": kind,
                    "bin": b,
                    "n": int(members.sum()),
                    "mean_p": float(probs[members].mean()),
                    "win_rate": float(labels[members].mean()),
                })
    return pd.DataFrame(rows)


def plot_calibration(table: pd.DataFrame, reliability: pd.DataFrame) -> plt.Figure:
    """
    Draw ECE per game minute and the every-tick reliability diagram.

    Parameters
    ----------
    table : pd.DataFrame
        Output of :func:`calibration_table`.
    reliability : pd.DataFrame
        Output of :func:`reliability_table`.

    Returns
    -------
    plt.Figure
        Two panels: ECE over game time (raw and cross-fitted, 95% bands), and
        observed win rate against predicted probability.
    """
    fig, (left, right) = plt.subplots(1, 2, figsize=figure_size("double", 0.4))
    minutes = table[table["scope"] == "minute"]
    styles = {
        "raw": (INK_SECONDARY, "--", "Raw"),
        "cal": (NEUTRAL_COLOR, "-", "Temperature-scaled (cross-fitted)"),
    }
    for kind, (color, linestyle, label) in styles.items():
        left.plot(
            minutes["minute"],
            minutes[f"ece_{kind}"],
            color=color,
            linestyle=linestyle,
            label=label,
        )
        left.fill_between(
            minutes["minute"],
            minutes[f"ece_{kind}_lo"],
            minutes[f"ece_{kind}_hi"],
            color=color,
            alpha=BAND_ALPHA,
            linewidth=0,
        )
        rel = reliability[reliability["kind"] == kind]
        right.plot(
            rel["mean_p"],
            rel["win_rate"],
            color=color,
            linestyle=linestyle,
            marker="o",
            markersize=3,
            label=label,
        )
    left.set_xlabel(f"Game minute ({LAST_MINUTE} = {LAST_MINUTE} min or later)")
    left.set_ylabel("ECE, every tick")
    left.set_ylim(bottom=0)
    right.plot([0, 1], [0, 1], color=INK, linestyle=":", linewidth=0.8)
    right.set_xlim(0, 1)
    right.set_ylim(0, 1)
    right.set_xlabel("Predicted P(player wins)")
    right.set_ylabel("Observed win rate")
    left.legend(loc="upper center", bbox_to_anchor=(1.1, -0.22), ncol=2)
    fig.tight_layout()
    return fig
