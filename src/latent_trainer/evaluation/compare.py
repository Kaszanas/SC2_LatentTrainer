"""
Paired comparison of two models on the same test games at the same game times.

Both models' saved test predictions are reduced to one logit per (seed, game,
time): a per-tick table (causal model) is read at the last tick at or before
each cutoff, a per-crop table (one prediction per fixed cutoff) by its
``condition``. Only games lasting until a cutoff count, as in the crop
datasets, so both models must score exactly the same games; anything else is
an error, never a silent subset.

Per time the served models are compared by DeLong (AUC) and McNemar
(accuracy), Holm-corrected over the times, next to series-clustered bootstrap
intervals of both differences. Every seed pair is also scored, to show the
comparison does not hinge on the served seeds.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd

from latent_trainer.evaluation.metrics import (
    accuracy,
    auc,
    cluster_bootstrap_many,
    delong_test,
    holm,
    mcnemar_test,
)

END = "end"
KEYS = ["seed", "replay_id", "series", "label"]
# Tick times are float sums of 160 / 22.4 s; a cutoff on the grid must match.
TOLERANCE_S = 1e-6


def time_label(cutoff_s: float) -> str:
    """
    Name a cutoff the way per-crop tables do.

    Parameters
    ----------
    cutoff_s : float
        Cutoff in game seconds.

    Returns
    -------
    str
        ``"<minutes>min"``, e.g. ``"5min"`` for 300 s.
    """
    return f"{cutoff_s / 60.0:g}min"


def at_times(predictions: pd.DataFrame, times_s: Sequence[float]) -> pd.DataFrame:
    """
    Reduce saved test predictions to one logit per (seed, game, time).

    Parameters
    ----------
    predictions : pd.DataFrame
        Either a per-tick table (``tick``, ``t_s``, ``horizon_s``,
        ``is_last``) or a per-crop table (``condition``: ``"<m>min"`` or
        ``"full"``), with ``seed``, ``replay_id``, ``series``, ``label`` and
        ``logit``.
    times_s : Sequence[float]
        Cutoffs in game seconds; the whole game (``"end"``) is always added.

    Returns
    -------
    pd.DataFrame
        ``seed``, ``replay_id``, ``series``, ``label``, ``time`` and
        ``logit``. Per-tick tables give, per cutoff, each game's last tick at
        or before it, for the games lasting until it (``horizon_s`` reaches
        it); ``"end"`` is the last kept tick.

    Raises
    ------
    ValueError
        If the table has neither layout, or a (seed, game, time) repeats.
    """
    if "tick" in predictions.columns:
        frames = []
        for cutoff in times_s:
            rows = predictions[
                (predictions["t_s"] <= cutoff + TOLERANCE_S)
                & (predictions["horizon_s"] >= cutoff - TOLERANCE_S)
            ]
            last = rows.loc[rows.groupby(["seed", "replay_id"])["tick"].idxmax()]
            frames.append(last[[*KEYS, "logit"]].assign(time=time_label(cutoff)))
        end = predictions[predictions["is_last"]]
        frames.append(end[[*KEYS, "logit"]].assign(time=END))
        out = pd.concat(frames, ignore_index=True)
    elif "condition" in predictions.columns:
        names = {time_label(cutoff): time_label(cutoff) for cutoff in times_s}
        names["full"] = END
        rows = predictions[predictions["condition"].isin(names)]
        out = rows[[*KEYS, "logit"]].assign(time=rows["condition"].map(names))
        out = out.reset_index(drop=True)
    else:
        raise ValueError("predictions need a 'tick' or a 'condition' column")
    if out.duplicated(["seed", "replay_id", "time"]).any():
        raise ValueError("a (seed, game, time) appears more than once")
    return out


def shared_times(a: pd.DataFrame, b: pd.DataFrame) -> list[str]:
    """
    Return the times both tables hold, in the order of ``a``.

    A model scored only on whole games (e.g. the flat model) is compared at
    ``"end"`` alone.

    Parameters
    ----------
    a, b : pd.DataFrame
        Outputs of :func:`at_times`.

    Returns
    -------
    list[str]
        Shared time labels.

    Raises
    ------
    ValueError
        If the tables share no time.
    """
    in_b = set(b["time"])
    times = [time for time in a["time"].unique() if time in in_b]
    if not times:
        raise ValueError("the two tables share no game time")
    return times


def paired(
    a: pd.DataFrame, b: pd.DataFrame, seed_a: int, seed_b: int, time: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Align two models' logits at one time on exactly the same games.

    Parameters
    ----------
    a, b : pd.DataFrame
        Outputs of :func:`at_times`.
    seed_a, seed_b : int
        Seed of each model.
    time : str
        Time label.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        Labels, logits of A, logits of B and series ids, in A's game order.

    Raises
    ------
    ValueError
        If the two game sets differ or a game's label differs.
    """
    x = a[(a["seed"] == seed_a) & (a["time"] == time)].set_index("replay_id")
    y = b[(b["seed"] == seed_b) & (b["time"] == time)].set_index("replay_id")
    if x.empty:
        raise ValueError(f"{time}: no predictions for seed {seed_a}")
    if set(x.index) != set(y.index):
        shared = len(set(x.index) & set(y.index))
        raise ValueError(
            f"{time}: game sets differ ({len(x)} vs {len(y)} games, {shared} shared)"
        )
    y = y.loc[x.index]
    if not np.array_equal(x["label"].to_numpy(), y["label"].to_numpy()):
        raise ValueError(f"{time}: labels differ between the two tables")
    return (
        x["label"].to_numpy(),
        x["logit"].to_numpy(),
        y["logit"].to_numpy(),
        x["series"].to_numpy(),
    )


def paired_comparison(
    a: pd.DataFrame,
    b: pd.DataFrame,
    seed_a: int,
    seed_b: int,
    n_boot: int = 2000,
    boot_seed: int = 0,
) -> pd.DataFrame:
    """
    Compare two models (A minus B) at every time both tables hold.

    Parameters
    ----------
    a, b : pd.DataFrame
        Outputs of :func:`at_times`.
    seed_a, seed_b : int
        Seed of each model (the served ones).
    n_boot : int
        Bootstrap replicates, by default 2000.
    boot_seed : int
        Seed of the resampling, by default 0.

    Returns
    -------
    pd.DataFrame
        Per time: ``n``, accuracy and AUC of both, their differences with
        series-clustered 95% intervals, DeLong ``z``/``p``, McNemar
        ``only_a``/``only_b``/``p`` and Holm-adjusted p-values over the times.
    """
    rows = []
    for time in shared_times(a, b):
        labels, logit_a, logit_b, series = paired(a, b, seed_a, seed_b, time)

        def acc_diff(idx: np.ndarray) -> float:
            return accuracy(labels[idx], logit_a[idx]) - accuracy(
                labels[idx], logit_b[idx]
            )

        def auc_diff(idx: np.ndarray) -> float:
            return auc(labels[idx], logit_a[idx]) - auc(labels[idx], logit_b[idx])

        statistics: dict[str, Callable[[np.ndarray], float]] = {
            "acc_diff": acc_diff,
            "auc_diff": auc_diff,
        }
        boot = cluster_bootstrap_many(statistics, series.tolist(), n_boot, boot_seed)
        delong = delong_test(labels, logit_a, logit_b)
        mcnemar = mcnemar_test(labels, logit_a, logit_b)
        rows.append(
            {
                "time": time,
                "n": len(labels),
                "n_series": len(np.unique(series)),
                "acc_a": accuracy(labels, logit_a),
                "acc_b": accuracy(labels, logit_b),
                "acc_diff": boot["acc_diff"][0],
                "acc_diff_low": boot["acc_diff"][1],
                "acc_diff_high": boot["acc_diff"][2],
                "auc_a": delong["auc_a"],
                "auc_b": delong["auc_b"],
                "auc_diff": boot["auc_diff"][0],
                "auc_diff_low": boot["auc_diff"][1],
                "auc_diff_high": boot["auc_diff"][2],
                "delong_z": delong["z"],
                "delong_p": delong["p"],
                "mcnemar_only_a": mcnemar["only_a"],
                "mcnemar_only_b": mcnemar["only_b"],
                "mcnemar_p": mcnemar["p"],
            }
        )
    table = pd.DataFrame(rows)
    table["delong_p_holm"] = holm(table["delong_p"].tolist())
    table["mcnemar_p_holm"] = holm(table["mcnemar_p"].tolist())
    return table


def seed_pairs(a: pd.DataFrame, b: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Score every (seed of A, seed of B) pair at every shared time.

    Parameters
    ----------
    a, b : pd.DataFrame
        Outputs of :func:`at_times`.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        Per pair and time: accuracy and AUC of both and their differences;
        and per time: pairs, and the share of pairs where A is at least as
        accurate and has at least the AUC of B.
    """
    rows = []
    for time in shared_times(a, b):
        for seed_a in sorted(a["seed"].unique()):
            for seed_b in sorted(b["seed"].unique()):
                labels, logit_a, logit_b, _ = paired(a, b, seed_a, seed_b, time)
                rows.append(
                    {
                        "time": time,
                        "seed_a": seed_a,
                        "seed_b": seed_b,
                        "acc_diff": accuracy(labels, logit_a)
                        - accuracy(labels, logit_b),
                        "auc_diff": auc(labels, logit_a) - auc(labels, logit_b),
                    }
                )
    pairs = pd.DataFrame(rows)
    summary = (
        pairs.groupby("time", sort=False)
        .agg(
            pairs=("acc_diff", "size"),
            acc_a_not_worse=("acc_diff", lambda d: float((d >= 0).mean())),
            auc_a_not_worse=("auc_diff", lambda d: float((d >= 0).mean())),
            acc_diff_mean=("acc_diff", "mean"),
            auc_diff_mean=("auc_diff", "mean"),
        )
        .reset_index()
    )
    return pairs, summary
