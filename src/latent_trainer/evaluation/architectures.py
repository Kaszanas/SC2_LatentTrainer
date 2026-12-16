"""
Compare the encoder variants (ablation rows) with the baseline on validation.

Every row is scored on the same ticks: the per-tick predictions of each seed
use the standard 10% tail whatever the row trained with, so a row's numbers
differ from the baseline's only through the model. The comparison is on the
5-seed (or 3-seed) mean, with intervals from resampling series of games, and
the served model is chosen by a rule fixed before any row was trained
(:func:`select`).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from latent_trainer.evaluation.compare import at_times
from latent_trainer.evaluation.metrics import ECE_BINS, auc, sigmoid

EVAL_TAIL_FRAC = 0.1
MIN_AUC_GAIN = 0.005
ECE_TOLERANCE = 0.005
CURVE_MINUTES = tuple(float(m) for m in range(1, 16))
PROBE_TIMES_S = (300.0, 600.0)
TICK_KEYS = ["replay_id", "tick"]


def game_weights(ticks: pd.DataFrame) -> np.ndarray:
    """
    Weight each tick so that every game counts once (``1 / its ticks``).

    Parameters
    ----------
    ticks : pd.DataFrame
        Per-tick predictions with ``n_ticks``.

    Returns
    -------
    np.ndarray
        One weight per row.
    """
    return 1.0 / ticks["n_ticks"].to_numpy(np.float64)


class RankedScores:
    """
    One model's scores, sorted once, so a weighted AUC costs one pass.

    Parameters
    ----------
    labels : np.ndarray
        1 if player 1 won, else 0, per row.
    scores : np.ndarray
        Logit per row.
    """

    def __init__(self, labels: np.ndarray, scores: np.ndarray) -> None:
        self.order = np.argsort(scores, kind="mergesort")
        _, self.group = np.unique(np.asarray(scores)[self.order], return_inverse=True)
        self.n_groups = int(self.group.max()) + 1 if len(self.order) else 0
        self.positive = np.asarray(labels)[self.order] == 1

    def auc(self, weights: np.ndarray) -> float:
        """
        Weighted AUC: ties count one half, weights multiply per pair.

        Parameters
        ----------
        weights : np.ndarray
            Weight per row, in the original row order.

        Returns
        -------
        float
            AUC, NaN if one class has no weight.
        """
        w = np.asarray(weights, dtype=np.float64)[self.order]
        pos = np.bincount(
            self.group, weights=w * self.positive, minlength=self.n_groups
        )
        neg = np.bincount(
            self.group, weights=w * ~self.positive, minlength=self.n_groups
        )
        below = np.cumsum(neg) - neg
        denominator = pos.sum() * neg.sum()
        if denominator <= 0:
            return float("nan")
        return float((pos * (below + 0.5 * neg)).sum() / denominator)


def weighted_auc(labels: np.ndarray, scores: np.ndarray, weights: np.ndarray) -> float:
    """
    AUC with a weight per row.

    Parameters
    ----------
    labels : np.ndarray
        1 if player 1 won, else 0.
    scores : np.ndarray
        Logits.
    weights : np.ndarray
        Weight per row.

    Returns
    -------
    float
        Weighted AUC.
    """
    return RankedScores(labels, scores).auc(weights)


def weighted_ece(
    labels: np.ndarray,
    logits: np.ndarray,
    weights: np.ndarray,
    n_bins: int = ECE_BINS,
) -> float:
    """
    Compute the expected calibration error with a weight per row.

    Parameters
    ----------
    labels : np.ndarray
        1 if player 1 won, else 0.
    logits : np.ndarray
        Logit that player 1 wins.
    weights : np.ndarray
        Weight per row.
    n_bins : int
        Equal-width probability bins, by default 10.

    Returns
    -------
    float
        Weighted mean of ``|observed win rate - mean probability|`` over bins.
    """
    probs = sigmoid(np.asarray(logits, dtype=np.float64))
    w = np.asarray(weights, dtype=np.float64)
    bins = np.minimum((probs * n_bins).astype(int), n_bins - 1)
    total = np.bincount(bins, weights=w, minlength=n_bins)
    wins = np.bincount(
        bins, weights=w * np.asarray(labels, np.float64), minlength=n_bins
    )
    mass = np.bincount(bins, weights=w * probs, minlength=n_bins)
    return float(np.abs(wins - mass).sum() / total.sum())


def align(tables: Sequence[pd.DataFrame]) -> list[pd.DataFrame]:
    """
    Order every table by (game, tick) and check they hold the same rows.

    Parameters
    ----------
    tables : Sequence[pd.DataFrame]
        Per-tick predictions of several models.

    Returns
    -------
    list[pd.DataFrame]
        The tables, sorted the same way.

    Raises
    ------
    ValueError
        If the tables differ in their (game, tick) rows or labels.
    """
    ordered = [
        t.sort_values(TICK_KEYS, kind="mergesort").reset_index(drop=True)
        for t in tables
    ]
    first = ordered[0]
    for table in ordered[1:]:
        same_rows = len(table) == len(first) and all(
            np.array_equal(table[key].to_numpy(), first[key].to_numpy())
            for key in TICK_KEYS
        )
        if not same_rows:
            raise ValueError(
                "the predictions cover different ticks; score every row on "
                f"the same tail ({len(table)} vs {len(first)} rows)"
            )
        if not np.array_equal(table["label"].to_numpy(), first["label"].to_numpy()):
            raise ValueError("labels differ between the predictions")
    return ordered


def seed_metrics(ticks: pd.DataFrame) -> dict[str, float]:
    """
    All-tick metrics of one seed, every game weighted equally.

    Parameters
    ----------
    ticks : pd.DataFrame
        Per-tick predictions of one seed.

    Returns
    -------
    dict[str, float]
        ``auc_all``, ``ece_all``, ``auc_last`` and ``n_games``.
    """
    labels = ticks["label"].to_numpy()
    logits = ticks["logit"].to_numpy(np.float64)
    weights = game_weights(ticks)
    last = ticks[ticks["is_last"]]
    return {
        "auc_all": weighted_auc(labels, logits, weights),
        "ece_all": weighted_ece(labels, logits, weights),
        "auc_last": auc(last["label"].to_numpy(), last["logit"].to_numpy()),
        "n_games": float(ticks["replay_id"].nunique()),
    }


def minute_curve(
    ticks: pd.DataFrame, minutes: Sequence[float] = CURVE_MINUTES
) -> pd.DataFrame:
    """
    AUC at each game minute (each game's last tick at or before it).

    Parameters
    ----------
    ticks : pd.DataFrame
        Per-tick predictions of one seed.
    minutes : Sequence[float]
        Game minutes, by default 1-15; the last tick is always added.

    Returns
    -------
    pd.DataFrame
        ``time``, ``n`` and ``auc``.
    """
    table = at_times(
        ticks.assign(seed=0, series=ticks["replay_id"]), [m * 60.0 for m in minutes]
    )
    rows = [
        {
            "time": time,
            "n": len(part),
            "auc": auc(part["label"].to_numpy(), part["logit"].to_numpy()),
        }
        for time, part in table.groupby("time", sort=False)
    ]
    return pd.DataFrame(rows)


def seed_mean_difference(
    variant: Sequence[pd.DataFrame],
    baseline: Sequence[pd.DataFrame],
    series: np.ndarray,
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, tuple[float, float, float]]:
    """
    Variant seed mean minus baseline seed mean, resampling series of games.

    Each replicate draws series with replacement and recomputes every seed's
    game-weighted AUC and ECE on the drawn games, so the interval covers the
    game sample with both models scored on the same games.

    Parameters
    ----------
    variant, baseline : Sequence[pd.DataFrame]
        Per-tick predictions per seed, all aligned by :func:`align`.
    series : np.ndarray
        Series id per row (the aligned order).
    n_boot : int
        Replicates, by default 2000.
    seed : int
        Seed of the resampling, by default 0.
    alpha : float
        Two-sided miss rate, by default 0.05.

    Returns
    -------
    dict[str, tuple[float, float, float]]
        ``auc_all`` and ``ece_all``: difference on all games and the
        interval's bounds.
    """
    labels = variant[0]["label"].to_numpy()
    base_w = game_weights(variant[0])
    _, codes = np.unique(np.asarray(series), return_inverse=True)
    n_series = int(codes.max()) + 1
    ranked = [
        [RankedScores(labels, t["logit"].to_numpy(np.float64)) for t in tables]
        for tables in (variant, baseline)
    ]
    logits = [
        [t["logit"].to_numpy(np.float64) for t in tables]
        for tables in (variant, baseline)
    ]

    def stats(weights: np.ndarray) -> tuple[float, float]:
        aucs = [np.mean([r.auc(weights) for r in side]) for side in ranked]
        eces = [
            np.mean([weighted_ece(labels, lg, weights) for lg in side])
            for side in logits
        ]
        return float(aucs[0] - aucs[1]), float(eces[0] - eces[1])

    point = stats(base_w)
    rng = np.random.default_rng(seed)
    draws = np.empty((n_boot, 2))
    for b in range(n_boot):
        counts = np.bincount(rng.integers(0, n_series, n_series), minlength=n_series)
        draws[b] = stats(base_w * counts[codes])
    out = {}
    for k, name in enumerate(("auc_all", "ece_all")):
        kept = draws[:, k][~np.isnan(draws[:, k])]
        low, high = np.quantile(kept, [alpha / 2, 1 - alpha / 2])
        out[name] = (point[k], float(low), float(high))
    return out


def expressiveness(eval_dir: Path) -> dict[str, float]:
    """
    Read the free-dim probe and the moment summary of an experiment, if run.

    Parameters
    ----------
    eval_dir : Path
        ``output/eval/<experiment>``.

    Returns
    -------
    dict[str, float]
        At 5 and 10 min the probe AUC of own-minus-opponent supervised
        (``probe_pair_<m>min``) and free dims (``probe_free_pair_<m>min``);
        moments per game, stable share and loser coverage. NaN where the
        output is missing.
    """
    out: dict[str, float] = {}
    probe_path = eval_dir / "atlas_val" / "tables" / "probe.csv"
    probe = pd.read_csv(probe_path) if probe_path.exists() else None
    for t_s in PROBE_TIMES_S:
        label = f"{t_s / 60:g}min"
        row = None if probe is None else probe[np.isclose(probe["t_s"], t_s)]
        found = row is not None and not row.empty
        for key, column in (
            ("probe_pair", "auc_pair"),
            ("probe_free_pair", "auc_free_pair"),
        ):
            out[f"{key}_{label}"] = (
                float(row[column].iloc[0]) if found and row is not None else np.nan
            )
    summary_path = eval_dir / "moments_val" / "tables" / "summary.csv"
    names = {
        "moments_per_game": "per_game",
        "moments_stable": "share_stable",
        "moments_loser_coverage": "loser_coverage",
    }
    main = None
    if summary_path.exists():
        summary = pd.read_csv(summary_path)
        main = summary[summary["main"].astype(bool)]
    for key, column in names.items():
        found = main is not None and not main.empty
        out[key] = float(main[column].iloc[0]) if found and main is not None else np.nan
    return out


def select(
    summary: pd.DataFrame,
    baseline_row: str = "A1",
    min_auc_gain: float = MIN_AUC_GAIN,
    ece_tolerance: float = ECE_TOLERANCE,
) -> dict:
    """
    Apply the served-model rule fixed before the rows were trained.

    The baseline stays served unless a servable row beats it on all-tick
    AUC by at least ``min_auc_gain`` with the interval of the difference
    above 0, and its ECE is at most ``ece_tolerance`` above the baseline's.
    Of several such rows the largest AUC gain wins.

    Parameters
    ----------
    summary : pd.DataFrame
        One row per experiment with ``row``, ``servable``, ``auc_diff``,
        ``auc_diff_low`` and ``ece_diff`` (variant minus baseline).
    baseline_row : str
        Row name of the baseline, by default "A1".
    min_auc_gain : float
        Smallest AUC gain that counts, by default 0.005.
    ece_tolerance : float
        Largest ECE increase allowed, by default 0.005.

    Returns
    -------
    dict
        ``served`` (the chosen row), ``rule`` and per row ``checks``.
    """
    checks = {}
    winners = []
    for record in summary.to_dict("records"):
        if record["row"] == baseline_row:
            continue
        passes = {
            "servable": bool(record["servable"]),
            "auc_gain": bool(record["auc_diff"] >= min_auc_gain),
            "auc_interval_above_0": bool(record["auc_diff_low"] > 0),
            "ece_not_worse": bool(record["ece_diff"] <= ece_tolerance),
        }
        checks[record["row"]] = passes
        if all(passes.values()):
            winners.append((record["auc_diff"], record["row"]))
    served = max(winners)[1] if winners else baseline_row
    return {
        "served": served,
        "rule": {
            "min_auc_gain": min_auc_gain,
            "auc_interval_above_0": True,
            "ece_tolerance": ece_tolerance,
            "tail_frac": EVAL_TAIL_FRAC,
        },
        "checks": checks,
    }


def used_parameters(vae: torch.nn.Module, batch: dict) -> int:
    """
    Count the parameters a model's forward pass actually uses.

    One forward pass on a batch, then a gradient of the sum of every output
    the training losses read (latent mean and log-variance, reconstruction,
    outcome logit). Modules a variant builds but never calls (the event
    pathway of the stats-only row) get no gradient and are not counted.

    Parameters
    ----------
    vae : torch.nn.Module
        ``suEventGuidedVAE`` (the Lightning module's ``model``).
    batch : dict
        A collated batch on the model's device.

    Returns
    -------
    int
        Number of scalar parameters that receive a gradient.
    """
    params = [p for p in vae.parameters() if p.requires_grad]
    was_training = vae.training
    vae.eval()
    with torch.enable_grad():
        out = vae(batch)
        total = sum(
            out[key].float().sum() for key in ("mu", "logvar", "recon", "logit")
        )
        grads = torch.autograd.grad(total, params, allow_unused=True)
    vae.train(was_training)
    return int(sum(p.numel() for p, g in zip(params, grads) if g is not None))
