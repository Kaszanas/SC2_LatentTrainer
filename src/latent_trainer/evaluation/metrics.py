"""
Outcome metrics, series-clustered bootstrap and paired significance tests.

Games of one series (the same two players, usually back to back) are
correlated, so confidence intervals resample whole series, never single games.
DeLong and McNemar assume independent games; they are reported as the
conventional tests next to the clustered bootstrap.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from scipy.stats import binomtest, norm, rankdata
from sklearn.metrics import roc_auc_score

ECE_BINS = 10


def sigmoid(logits: np.ndarray) -> np.ndarray:
    """
    Map logits to probabilities.

    Parameters
    ----------
    logits : np.ndarray
        Logits.

    Returns
    -------
    np.ndarray
        Probabilities, same shape.
    """
    return 1.0 / (1.0 + np.exp(-np.asarray(logits, dtype=np.float64)))


def accuracy(labels: np.ndarray, logits: np.ndarray) -> float:
    """
    Share of games whose winner is predicted; a logit of 0 predicts player 2.

    Parameters
    ----------
    labels : np.ndarray
        1 if player 1 won, else 0.
    logits : np.ndarray
        Logit that player 1 wins.

    Returns
    -------
    float
        Accuracy in ``[0, 1]``.
    """
    return float(np.mean((np.asarray(logits) > 0) == (np.asarray(labels) == 1)))


def auc(labels: np.ndarray, logits: np.ndarray) -> float:
    """
    Area under the ROC curve; NaN when only one class is present.

    Parameters
    ----------
    labels : np.ndarray
        1 if player 1 won, else 0.
    logits : np.ndarray
        Logit (or any monotone score) that player 1 wins.

    Returns
    -------
    float
        AUC in ``[0, 1]``, or NaN.
    """
    labels = np.asarray(labels)
    if labels.min() == labels.max():
        return float("nan")
    return float(roc_auc_score(labels, logits))


def log_loss(labels: np.ndarray, logits: np.ndarray) -> float:
    """
    Mean binary cross-entropy, computed from logits without overflow.

    Parameters
    ----------
    labels : np.ndarray
        1 if player 1 won, else 0.
    logits : np.ndarray
        Logit that player 1 wins.

    Returns
    -------
    float
        Mean log-loss in nats.
    """
    x = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    return float(np.mean(np.maximum(x, 0) - x * y + np.log1p(np.exp(-np.abs(x)))))


def brier(labels: np.ndarray, logits: np.ndarray) -> float:
    """
    Mean squared error of the predicted probability.

    Parameters
    ----------
    labels : np.ndarray
        1 if player 1 won, else 0.
    logits : np.ndarray
        Logit that player 1 wins.

    Returns
    -------
    float
        Brier score in ``[0, 1]``.
    """
    return float(np.mean((sigmoid(logits) - np.asarray(labels)) ** 2))


def ece(labels: np.ndarray, logits: np.ndarray, n_bins: int = ECE_BINS) -> float:
    """
    Compute the expected calibration error over equal-width probability bins.

    Parameters
    ----------
    labels : np.ndarray
        1 if player 1 won, else 0.
    logits : np.ndarray
        Logit that player 1 wins.
    n_bins : int
        Bins over ``[0, 1]``, by default 10.

    Returns
    -------
    float
        Game-weighted mean of ``|observed win rate - mean probability|``.
    """
    probs = sigmoid(logits)
    labels = np.asarray(labels, dtype=np.float64)
    bins = np.minimum((probs * n_bins).astype(int), n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        members = bins == b
        if members.any():
            total += members.sum() * abs(labels[members].mean() - probs[members].mean())
    return float(total / len(probs))


METRICS: dict[str, Callable[[np.ndarray, np.ndarray], float]] = {
    "accuracy": accuracy,
    "auc": auc,
    "log_loss": log_loss,
    "brier": brier,
    "ece": ece,
}


def cluster_bootstrap(
    statistic: Callable[[np.ndarray], float],
    clusters: Sequence | np.ndarray,
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """
    Percentile interval of a statistic, resampling whole clusters.

    Parameters
    ----------
    statistic : Callable[[np.ndarray], float]
        Takes row indices (with repeats) and returns the statistic on them.
    clusters : Sequence
        Cluster label per row (the series id).
    n_boot : int
        Bootstrap replicates, by default 2000.
    seed : int
        Seed of the resampling, by default 0.
    alpha : float
        Two-sided miss rate, by default 0.05 (a 95% interval).

    Returns
    -------
    tuple[float, float, float]
        The statistic on all rows, and the interval's lower and upper bound.
        Replicates returning NaN (e.g. one class only) are left out.
    """
    out = cluster_bootstrap_many({"s": statistic}, clusters, n_boot, seed, alpha)
    return out["s"]


def cluster_bootstrap_many(
    statistics: dict[str, Callable[[np.ndarray], float]],
    clusters: Sequence | np.ndarray,
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, tuple[float, float, float]]:
    """
    Percentile intervals of several statistics on the same cluster resamples.

    Parameters
    ----------
    statistics : dict[str, Callable[[np.ndarray], float]]
        Named statistics; each takes row indices (with repeats).
    clusters : Sequence
        Cluster label per row (the series id).
    n_boot : int
        Bootstrap replicates, by default 2000.
    seed : int
        Seed of the resampling, by default 0.
    alpha : float
        Two-sided miss rate, by default 0.05 (a 95% interval).

    Returns
    -------
    dict[str, tuple[float, float, float]]
        Per statistic: its value on all rows and the interval's bounds.
        Replicates returning NaN (e.g. one class only) are left out; if all
        are NaN, the bounds are NaN.
    """
    _, codes = np.unique(np.asarray(clusters), return_inverse=True)
    order = np.argsort(codes, kind="stable")
    bounds = np.searchsorted(codes[order], np.arange(codes.max() + 2))
    members = [order[bounds[c] : bounds[c + 1]] for c in range(len(bounds) - 1)]
    n_clusters = len(members)

    rng = np.random.default_rng(seed)
    everything = np.arange(len(codes))
    replicates = {name: np.empty(n_boot) for name in statistics}
    # One row per cluster (e.g. amateurs, each game its own series): the
    # resample is the drawn rows themselves, the same rows in the same order.
    single = len(codes) == n_clusters
    for b in range(n_boot):
        drawn = rng.integers(0, n_clusters, n_clusters)
        idx = order[drawn] if single else np.concatenate([members[c] for c in drawn])
        for name, statistic in statistics.items():
            replicates[name][b] = statistic(idx)

    out = {}
    for name, statistic in statistics.items():
        kept = replicates[name][~np.isnan(replicates[name])]
        if kept.size:
            low, high = np.quantile(kept, [alpha / 2, 1 - alpha / 2])
        else:
            # Undefined on every resample (e.g. AUC of a one-class group).
            low = high = np.nan
        out[name] = (float(statistic(everything)), float(low), float(high))
    return out


def summarise(
    labels: np.ndarray,
    logits: np.ndarray,
    clusters: Sequence | np.ndarray,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, dict[str, float]]:
    """
    Every metric of :data:`METRICS` with its series-clustered 95% interval.

    Parameters
    ----------
    labels : np.ndarray
        1 if player 1 won, else 0.
    logits : np.ndarray
        Logit that player 1 wins.
    clusters : Sequence
        Series id per game.
    n_boot : int
        Bootstrap replicates, by default 2000.
    seed : int
        Seed of the resampling, by default 0.

    Returns
    -------
    dict[str, dict[str, float]]
        ``{metric: {"value", "low", "high"}}`` plus ``{"n": {"value": games}}``.
    """
    labels, logits = np.asarray(labels), np.asarray(logits)
    out: dict[str, dict[str, float]] = {"n": {"value": float(len(labels))}}
    statistics: dict[str, Callable[[np.ndarray], float]] = {}
    for name, fn in METRICS.items():

        def statistic(idx: np.ndarray, fn=fn) -> float:
            return fn(labels[idx], logits[idx])

        statistics[name] = statistic
    for name, (value, low, high) in cluster_bootstrap_many(
        statistics, clusters, n_boot, seed
    ).items():
        out[name] = {"value": value, "low": low, "high": high}
    return out


def _delong_components(
    scores: np.ndarray, labels: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    AUCs and their covariance by the fast DeLong algorithm (Sun & Xu, 2014).

    Parameters
    ----------
    scores : np.ndarray
        ``[k, n]`` scores of ``k`` models on the same ``n`` games.
    labels : np.ndarray
        ``[n]`` 0/1 labels.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        AUCs ``[k]`` and their covariance ``[k, k]``.
    """
    labels = np.asarray(labels).astype(bool)
    positives, negatives = scores[:, labels], scores[:, ~labels]
    m, n = positives.shape[1], negatives.shape[1]
    aucs = np.empty(len(scores))
    v10 = np.empty((len(scores), m))
    v01 = np.empty((len(scores), n))
    for k in range(len(scores)):
        rank_pos = rankdata(positives[k])
        rank_neg = rankdata(negatives[k])
        rank_all = rankdata(np.concatenate([positives[k], negatives[k]]))
        aucs[k] = (rank_all[:m].sum() / m - (m + 1) / 2) / n
        # Share of negatives each positive beats, and of positives above each negative.
        v10[k] = (rank_all[:m] - rank_pos) / n
        v01[k] = 1.0 - (rank_all[m:] - rank_neg) / m
    covariance = np.atleast_2d(np.cov(v10)) / m + np.atleast_2d(np.cov(v01)) / n
    return aucs, covariance


def delong_test(
    labels: np.ndarray, logits_a: np.ndarray, logits_b: np.ndarray
) -> dict[str, float]:
    """
    Two-sided DeLong test of equal AUC for two models on the same games.

    Parameters
    ----------
    labels : np.ndarray
        1 if player 1 won, else 0.
    logits_a : np.ndarray
        Scores of model A.
    logits_b : np.ndarray
        Scores of model B.

    Returns
    -------
    dict[str, float]
        ``auc_a``, ``auc_b``, ``diff`` (A - B), ``z`` and ``p``.
    """
    aucs, cov = _delong_components(np.vstack([logits_a, logits_b]), labels)
    variance = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    diff = aucs[0] - aucs[1]
    z = diff / np.sqrt(variance) if variance > 0 else 0.0
    return {
        "auc_a": float(aucs[0]),
        "auc_b": float(aucs[1]),
        "diff": float(diff),
        "z": float(z),
        "p": float(2 * norm.sf(abs(z))),
    }


def mcnemar_test(
    labels: np.ndarray, logits_a: np.ndarray, logits_b: np.ndarray
) -> dict[str, float]:
    """
    Exact two-sided McNemar test of equal accuracy on the same games.

    Parameters
    ----------
    labels : np.ndarray
        1 if player 1 won, else 0.
    logits_a : np.ndarray
        Logits of model A.
    logits_b : np.ndarray
        Logits of model B.

    Returns
    -------
    dict[str, float]
        ``only_a`` (games only A gets right), ``only_b`` and ``p``.
    """
    labels = np.asarray(labels) == 1
    right_a = (np.asarray(logits_a) > 0) == labels
    right_b = (np.asarray(logits_b) > 0) == labels
    only_a = int(np.sum(right_a & ~right_b))
    only_b = int(np.sum(~right_a & right_b))
    p = 1.0 if only_a + only_b == 0 else binomtest(only_a, only_a + only_b).pvalue
    return {"only_a": float(only_a), "only_b": float(only_b), "p": float(p)}


def holm(p_values: Sequence[float]) -> list[float]:
    """
    Holm step-down adjusted p-values, in the input order.

    Parameters
    ----------
    p_values : Sequence[float]
        Raw p-values of the family.

    Returns
    -------
    list[float]
        Adjusted p-values, capped at 1 and monotone in the raw order.
    """
    p = np.asarray(p_values, dtype=np.float64)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[index]))
        adjusted[index] = running
    return adjusted.tolist()
