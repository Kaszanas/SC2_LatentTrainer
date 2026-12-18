"""
Breakdowns of the test predictions, computed from the long per-tick table.

The long table has one row per (seed, game, tick) with ``label``, ``logit``,
``t_s`` and ``is_last`` from :mod:`predict` and the game context from
:mod:`context`. Point metrics are computed per seed and then summarised
across seeds (mean and standard deviation); intervals come from the
series-clustered bootstrap on one model (the served seed), so a game's ticks
are always resampled together.
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from latent_trainer.evaluation.metrics import METRICS, summarise

# Minutes from a tick to the end of the game.
TO_END_EDGES_MIN: tuple[float, ...] = (0, 2, 5, 10, float("inf"))
TO_END_LABELS: tuple[str, ...] = ("<2", "2-5", "5-10", ">=10")
# Ticks with fewer games are left out of the readability curve.
MIN_GAMES_PER_TICK = 50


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


def _interval_row(
    labels: dict,
    y: np.ndarray,
    logits: np.ndarray,
    series: np.ndarray,
    n_boot: int,
    boot_seed: int,
) -> dict:
    """
    One group's metrics with their series-clustered intervals.

    Parameters
    ----------
    labels : dict
        The group's key columns.
    y : np.ndarray
        Labels.
    logits : np.ndarray
        Logits.
    series : np.ndarray
        Series id per row (the resampled cluster).
    n_boot : int
        Bootstrap replicates.
    boot_seed : int
        Seed of the resampling.

    Returns
    -------
    dict
        ``labels``, ``n`` and ``<metric>``, ``<metric>_low``, ``<metric>_high``.
    """
    summary = summarise(y, logits, series, n_boot=n_boot, seed=boot_seed)
    row = dict(labels)
    row["n"] = summary.pop("n")["value"]
    for name, values in summary.items():
        row[name] = values["value"]
        row[f"{name}_low"] = values["low"]
        row[f"{name}_high"] = values["high"]
    return row


def served_intervals(
    long: pd.DataFrame,
    seed: int,
    by: list[str],
    n_boot: int = 2000,
    boot_seed: int = 0,
    workers: int = 1,
    progress: Callable[[int, int], None] | None = None,
) -> pd.DataFrame:
    """
    Series-clustered 95% intervals of one model's metrics per group.

    Every group is resampled with the same seed, so the result does not
    depend on ``workers``.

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
    boot_seed : int
        Seed of the resampling, by default 0 (the report's tables).
    workers : int
        Processes scoring groups at once, by default 1 (in this process).
    progress : Callable[[int, int], None] | None
        Called with (groups done, groups) after each group.

    Returns
    -------
    pd.DataFrame
        One row per group: ``n`` and ``<metric>``, ``<metric>_low``,
        ``<metric>_high``.
    """
    model = long[long["seed"] == seed]
    jobs = []
    for keys, group in model.groupby(by, observed=True, sort=True):
        keys = keys if isinstance(keys, tuple) else (keys,)
        jobs.append(
            (
                dict(zip(by, keys, strict=True)),
                group["label"].to_numpy(),
                group["logit"].to_numpy(),
                group["series"].to_numpy(),
                n_boot,
                boot_seed,
            )
        )
    rows: list[dict] = [{} for _ in jobs]
    if workers <= 1:
        for i, job in enumerate(jobs):
            rows[i] = _interval_row(*job)
            if progress is not None:
                progress(i + 1, len(jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(_interval_row, *job): i for i, job in enumerate(jobs)
            }
            for done, future in enumerate(as_completed(futures), start=1):
                rows[futures[future]] = future.result()
                if progress is not None:
                    progress(done, len(jobs))
    return pd.DataFrame(rows)


def readability(long: pd.DataFrame, cohort_min: float) -> pd.DataFrame:
    """
    Metrics at every tick, for all running games and for a fixed cohort.

    "All" scores every game still running at a tick, so the pool changes
    over time (short, often one-sided games drop out). The cohort scores the
    same games, those still running at ``cohort_min``, at every tick up to
    then, which separates the model's gain from information from the change
    of pool. Ticks with fewer than :data:`MIN_GAMES_PER_TICK` games are left
    out.

    Parameters
    ----------
    long : pd.DataFrame
        Long per-tick prediction table (``tick``, ``t_s``, ``horizon_s``).
    cohort_min : float
        Cohort definition: games still running at this game minute.

    Returns
    -------
    pd.DataFrame
        Per-seed rows: ``pool`` (``"all"`` or ``"cohort"``), ``tick``,
        ``minute`` (game time of the tick), ``seed``, ``n`` and the metrics.

    Raises
    ------
    ValueError
        If no game lasts until ``cohort_min``.
    """
    cohort_s = cohort_min * 60.0
    in_cohort = long[(long["horizon_s"] >= cohort_s) & (long["t_s"] <= cohort_s)]
    if in_cohort.empty:
        raise ValueError(f"no game lasts {cohort_min} min")
    minutes = long.groupby("tick")["t_s"].first() / 60.0
    frames = []
    for pool, rows in (("all", long), ("cohort", in_cohort)):
        table = per_seed(rows, ["tick"])
        table = table[table["n"] >= MIN_GAMES_PER_TICK]
        frames.append(table.assign(pool=pool, minute=table["tick"].map(minutes)))
    return pd.concat(frames, ignore_index=True)


def served_readability(
    long: pd.DataFrame,
    seed: int,
    n_boot: int = 2000,
    boot_seed: int = 42,
    workers: int = 1,
    progress: Callable[[int, int], None] | None = None,
) -> pd.DataFrame:
    """
    Score one model at every tick, with series-clustered intervals.

    The ``all`` pool of :func:`readability` (every game still running, ticks
    with at least :data:`MIN_GAMES_PER_TICK` games) for one seed, so the
    curve carries the served model's 95% intervals like the other tables.

    Parameters
    ----------
    long : pd.DataFrame
        Long per-tick prediction table (``tick``, ``t_s``, ``seed``,
        ``series``, ``label``, ``logit``).
    seed : int
        The served seed.
    n_boot : int
        Bootstrap replicates, by default 2000.
    boot_seed : int
        Seed of the resampling, by default 42.
    workers : int
        Processes scoring ticks at once, by default 1.
    progress : Callable[[int, int], None] | None
        Called with (ticks done, ticks) after each tick.

    Returns
    -------
    pd.DataFrame
        ``pool, tick, minute, n`` and every metric with ``_low``/``_high``.
    """
    model = long[long["seed"] == seed]
    games = model.groupby("tick")["replay_id"].nunique()
    kept = model[model["tick"].isin(games.index[games >= MIN_GAMES_PER_TICK])]
    table = served_intervals(
        kept, seed, ["tick"], n_boot, boot_seed, workers=workers, progress=progress
    )
    minutes = long.groupby("tick")["t_s"].first() / 60.0
    table.insert(0, "pool", "all")
    table.insert(2, "minute", table["tick"].map(minutes))
    return table


def with_time_to_end(long: pd.DataFrame) -> pd.DataFrame:
    """
    Add how long each game still ran after each tick.

    Parameters
    ----------
    long : pd.DataFrame
        Long per-tick prediction table with ``t_s`` and ``duration_s``.

    Returns
    -------
    pd.DataFrame
        The table with ``to_end_bucket``: minutes from the tick to the end of
        the game, bucketed by :data:`TO_END_EDGES_MIN`.
    """
    out = long.copy()
    to_end = (out["duration_s"] - out["t_s"]) / 60.0
    out["to_end_bucket"] = pd.cut(
        to_end,
        bins=list(TO_END_EDGES_MIN),
        labels=list(TO_END_LABELS),
        right=False,
    )
    return out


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
