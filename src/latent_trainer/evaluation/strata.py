"""
Breakdowns of the test predictions, computed from the long per-game table.

The long table has one row per (seed, condition, game) with ``label`` and
``logit`` from :mod:`predict` and the game context from :mod:`context`.
Point metrics are computed per seed and then summarised across seeds (mean
and standard deviation); intervals come from the series-clustered bootstrap
on one model (the served seed).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from latent_trainer.evaluation.metrics import METRICS, summarise

FULL = "full"
# Minutes from a cutoff to the end of the game.
TO_END_EDGES_MIN: tuple[float, ...] = (0, 2, 5, 10, float("inf"))
TO_END_LABELS: tuple[str, ...] = ("<2", "2-5", "5-10", ">=10")


def point_metrics(frame: pd.DataFrame) -> dict[str, float]:
    """
    Every metric of :data:`METRICS` on a set of games, plus their count.

    Parameters
    ----------
    frame : pd.DataFrame
        Games with ``label`` and ``logit``.

    Returns
    -------
    dict[str, float]
        ``n`` and one entry per metric.
    """
    labels, logits = frame["label"].to_numpy(), frame["logit"].to_numpy()
    out = {"n": float(len(frame))}
    out.update({name: fn(labels, logits) for name, fn in METRICS.items()})
    return out


def per_seed(long: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """
    Point metrics per group and seed.

    Parameters
    ----------
    long : pd.DataFrame
        Long prediction table with ``seed``.
    by : list[str]
        Grouping columns, e.g. ``["condition"]``.

    Returns
    -------
    pd.DataFrame
        One row per group and seed: the group columns, ``seed``, ``n`` and
        the metrics.
    """
    rows = []
    for keys, group in long.groupby([*by, "seed"], observed=True, sort=True):
        labels = dict(zip([*by, "seed"], keys, strict=True))
        rows.append({**labels, **point_metrics(group)})
    table = pd.DataFrame(rows)
    # Keep ordered categories (conditions, buckets) so later sorting follows them.
    for column in by:
        if isinstance(long[column].dtype, pd.CategoricalDtype):
            table[column] = table[column].astype(long[column].dtype)
    return table


def across_seeds(seed_table: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """
    Mean and standard deviation of each metric over the seeds of each group.

    Parameters
    ----------
    seed_table : pd.DataFrame
        Output of :func:`per_seed`.
    by : list[str]
        The same grouping columns.

    Returns
    -------
    pd.DataFrame
        One row per group: ``n`` (games, identical for every seed),
        ``n_seeds``, and ``<metric>_mean`` / ``<metric>_std``.
    """
    grouped = seed_table.groupby(by, observed=True, sort=True)
    out = grouped["n"].first().rename("n").to_frame()
    out["n_seeds"] = grouped["seed"].nunique()
    for name in METRICS:
        out[f"{name}_mean"] = grouped[name].mean()
        out[f"{name}_std"] = grouped[name].std(ddof=1)
    return out.reset_index()


def served_intervals(
    long: pd.DataFrame, seed: int, by: list[str], n_boot: int = 2000
) -> pd.DataFrame:
    """
    Series-clustered 95% intervals of one model's metrics per group.

    Parameters
    ----------
    long : pd.DataFrame
        Long prediction table with ``seed`` and ``series``.
    seed : int
        The model (seed) to describe, normally the served one.
    by : list[str]
        Grouping columns.
    n_boot : int
        Bootstrap replicates, by default 2000.

    Returns
    -------
    pd.DataFrame
        One row per group: ``n`` and ``<metric>``, ``<metric>_low``,
        ``<metric>_high``.
    """
    rows = []
    model = long[long["seed"] == seed]
    for keys, group in model.groupby(by, observed=True, sort=True):
        keys = keys if isinstance(keys, tuple) else (keys,)
        summary = summarise(
            group["label"].to_numpy(),
            group["logit"].to_numpy(),
            group["series"].to_numpy(),
            n_boot=n_boot,
        )
        row: dict = dict(zip(by, keys, strict=True))
        row["n"] = summary.pop("n")["value"]
        for name, values in summary.items():
            row[name] = values["value"]
            row[f"{name}_low"] = values["low"]
            row[f"{name}_high"] = values["high"]
        rows.append(row)
    return pd.DataFrame(rows)


def readability(long: pd.DataFrame, cohort_min: float) -> pd.DataFrame:
    """
    Metrics per cutoff minute, for all running games and for a fixed cohort.

    "All" scores every game still running at minute ``t``, so the pool changes
    with ``t`` (short, often one-sided games drop out). The cohort scores the
    same games, those still running at ``cohort_min``, at every minute, which
    separates the model's gain from information from the change of pool.

    Parameters
    ----------
    long : pd.DataFrame
        Long prediction table with ``crop_min`` (NaN for the whole game).
    cohort_min : float
        Cohort definition: games still running at this cutoff.

    Returns
    -------
    pd.DataFrame
        Per-seed rows: ``pool`` (``"all"`` or ``"cohort"``), ``minute``,
        ``seed``, ``n`` and the metrics.

    Raises
    ------
    ValueError
        If no condition has the cohort's cutoff.
    """
    timed = long[long["crop_min"].notna()].assign(minute=lambda df: df["crop_min"])
    at_cohort = timed[np.isclose(timed["minute"], cohort_min)]
    if at_cohort.empty:
        raise ValueError(f"no condition at {cohort_min} min")
    cohort_ids = set(at_cohort["replay_id"])
    in_cohort = timed[
        timed["replay_id"].isin(cohort_ids) & (timed["minute"] <= cohort_min)
    ]
    return pd.concat(
        [
            per_seed(timed, ["minute"]).assign(pool="all"),
            per_seed(in_cohort, ["minute"]).assign(pool="cohort"),
        ],
        ignore_index=True,
    )


def with_time_to_end(long: pd.DataFrame) -> pd.DataFrame:
    """
    Keep the fixed-cutoff rows and add how long each game ran past its cutoff.

    Parameters
    ----------
    long : pd.DataFrame
        Long prediction table with ``crop_min`` and ``duration_s``.

    Returns
    -------
    pd.DataFrame
        The fixed-cutoff rows with ``to_end_bucket``: minutes from the cutoff
        to the end of the game, bucketed by :data:`TO_END_EDGES_MIN`.
    """
    timed = long[long["crop_min"].notna()].copy()
    to_end = timed["duration_s"] / 60.0 - timed["crop_min"]
    timed["to_end_bucket"] = pd.cut(
        to_end,
        bins=list(TO_END_EDGES_MIN),
        labels=list(TO_END_LABELS),
        right=False,
    )
    return timed


def overlap_summary(context: pd.DataFrame) -> dict[str, float]:
    """
    Player and series overlap of the evaluated games with the training split.

    Parameters
    ----------
    context : pd.DataFrame
        Output of :func:`~latent_trainer.evaluation.context.game_context`.

    Returns
    -------
    dict[str, float]
        ``n``, ``series_in_train`` (0 by construction of the split) and the
        share of games with 0, 1 and 2 players seen in training.
    """
    shares = context["seen_players"].value_counts(normalize=True)
    return {
        "n": float(len(context)),
        "series_in_train": float(context["series_in_train"].sum()),
        **{f"seen_{k}": float(shares.get(k, 0.0)) for k in (0, 1, 2)},
    }
