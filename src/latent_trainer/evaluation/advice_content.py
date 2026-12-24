"""
What the advice says: channels, population share and real-outcome value.

Post-processing of a saved validation advice run (``advice-outcome``):
which channels each source names (D1), how close it is to the champions'
direction A (D2), how much of it time and matchup explain (D3), whether
constant "more X" advice does as well on real outcomes (D4), whether the
part beyond A predicts winning (D5), and whether single steps along a path
name the same channels as the whole path (D6). Spec: ``PAPER_TEST_CHECKS.md``
Part D. Vectors are compared in scaled units, ``w = advice / scale``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from latent_trainer.evaluation.advice_outcome import alignment
from latent_trainer.paths.compare.geometry import participation_ratio

STRATEGIES = (
    "linear_centroid",
    "linear_nearest",
    "optimal_transport",
    "gradient_ascent",
    "neural_flow",
)
# Phase edges in seconds: early < 360 <= mid < 720 <= late.
PHASE_EDGES = (360.0, 720.0)
CELL_S = 120.0
# Constant advice: channels raised, equal weight per channel in scaled units.
TRIVIAL = {
    "more_supply": ("foodUsed",),
    "more_army": ("mineralsUsedCurrentArmy", "vespeneUsedCurrentArmy"),
    "more_workers": ("workersActiveCount",),
}


def scaled(advice: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """
    Advice in scaled units, NaN where the advice or the scale is missing.

    Parameters
    ----------
    advice, scale : np.ndarray
        ``[n, C]`` raw advice and channel scale.

    Returns
    -------
    np.ndarray
        ``[n, C]``.
    """
    with np.errstate(invalid="ignore", divide="ignore"):
        out = advice / scale
    return np.where(np.isfinite(out), out, np.nan)


def unit(w: np.ndarray) -> np.ndarray:
    """
    Rows scaled to unit length over their finite channels.

    Parameters
    ----------
    w : np.ndarray
        ``[n, C]`` scaled advice.

    Returns
    -------
    np.ndarray
        ``[n, C]``; rows without a finite non-zero channel are all NaN.
    """
    norm = np.sqrt(np.nansum(w**2, axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        out = w / norm[:, None]
    out[~(norm > 0)] = np.nan
    return out


def phase_of(anchor_s: np.ndarray) -> np.ndarray:
    """
    Game phase of each anchor.

    Parameters
    ----------
    anchor_s : np.ndarray
        Anchors in seconds.

    Returns
    -------
    np.ndarray
        ``early``, ``mid`` or ``late``.
    """
    names = np.array(["early", "mid", "late"])
    return names[np.searchsorted(PHASE_EDGES, np.asarray(anchor_s), side="right")]


def participation(w: np.ndarray) -> np.ndarray:
    """
    Effective number of channels per row, over its finite channels.

    Parameters
    ----------
    w : np.ndarray
        ``[n, C]`` scaled advice.

    Returns
    -------
    np.ndarray
        ``[n]``: :func:`participation_ratio` of each row (1 for one channel,
        k for k equal channels, NaN for no advice).
    """
    return np.array([participation_ratio(row[np.isfinite(row)]) for row in w])


def channel_table(
    w: np.ndarray, channels: list[str], phases: np.ndarray, source: str
) -> pd.DataFrame:
    """
    D1: how often each channel leads the advice, and its mean direction.

    Parameters
    ----------
    w : np.ndarray
        ``[n, C]`` scaled advice of the source's rows (rows without advice
        are ignored).
    channels : list[str]
        Channel names, the columns of ``w``.
    phases : np.ndarray
        ``[n]`` phase per row.
    source : str
        Source name.

    Returns
    -------
    pd.DataFrame
        ``source, phase, channel, n, top1_share, top3_share, mean_signed_u``
        per phase and for ``all``; NaN channels count as 0 in ``u``.
    """
    has = np.nansum(np.abs(w), axis=1) > 0
    magnitude = np.where(np.isfinite(w), np.abs(w), -np.inf)
    order = np.argsort(-magnitude, axis=1, kind="stable")
    u = np.nan_to_num(unit(w))
    rows = []
    for phase in ("all", "early", "mid", "late"):
        pick = has & (phases == phase) if phase != "all" else has
        n = int(pick.sum())
        if n == 0:
            continue
        top1 = np.bincount(order[pick, 0], minlength=len(channels)) / n
        top3 = np.bincount(order[pick, :3].ravel(), minlength=len(channels)) / n
        mean_u = u[pick].mean(axis=0)
        rows += [
            {
                "source": source,
                "phase": phase,
                "channel": name,
                "n": n,
                "top1_share": float(top1[c]),
                "top3_share": float(top3[c]),
                "mean_signed_u": float(mean_u[c]),
            }
            for c, name in enumerate(channels)
        ]
    return pd.DataFrame(rows)


def row_cosine(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """
    Cosine per row over the channels finite in both.

    Parameters
    ----------
    first, second : np.ndarray
        ``[n, C]`` scaled vectors.

    Returns
    -------
    np.ndarray
        ``[n]``; NaN when either is zero on the shared channels.
    """
    both = np.isfinite(first) & np.isfinite(second)
    a, b = np.where(both, first, 0.0), np.where(both, second, 0.0)
    norm = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(norm > 0, (a * b).sum(axis=1) / norm, np.nan)


def cell_r2(u: np.ndarray, cells: np.ndarray) -> dict[str, float]:
    """
    D3: share of the advice's variance explained by its cell.

    Parameters
    ----------
    u : np.ndarray
        ``[n, C]`` unit advice (NaN channels count as 0; NaN rows dropped).
    cells : np.ndarray
        ``[n]`` cell key per row.

    Returns
    -------
    dict[str, float]
        ``n, n_cells, n_singletons, r2_cell, player_share``; cells with one
        row are left out (they fit trivially).
    """
    keep = np.isfinite(u).any(axis=1)
    u, cells = np.nan_to_num(u[keep]), np.asarray(cells)[keep]
    _, codes, counts = np.unique(cells, return_inverse=True, return_counts=True)
    out = {
        "n": 0.0,
        "n_cells": float((counts >= 2).sum()),
        "n_singletons": float((counts == 1).sum()),
        "r2_cell": float("nan"),
        "player_share": float("nan"),
    }
    used = counts[codes] >= 2
    u, codes = u[used], codes[used]
    out["n"] = float(len(u))
    if len(u) == 0:
        return out
    means = np.zeros((len(counts), u.shape[1]))
    np.add.at(means, codes, u)
    means /= np.maximum(np.bincount(codes, minlength=len(counts)), 1)[:, None]
    within = float(((u - means[codes]) ** 2).sum())
    total = float(((u - u.mean(axis=0)) ** 2).sum())
    if total > 0:
        out["r2_cell"] = 1.0 - within / total
        out["player_share"] = within / total
    return out


def residual(w: np.ndarray, w_a: np.ndarray) -> np.ndarray:
    """
    D5: the advice with the champions' direction removed.

    ``r = w - (w . u_A) u_A`` over the channels finite in both.

    Parameters
    ----------
    w, w_a : np.ndarray
        ``[n, C]`` scaled advice of a source and of A.

    Returns
    -------
    np.ndarray
        ``[n, C]``; NaN off the shared channels or where A is zero.
    """
    both = np.isfinite(w) & np.isfinite(w_a)
    a = np.where(both, w_a, 0.0)
    norm = np.linalg.norm(a, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        u_a = a / norm[:, None]
    x = np.where(both, w, 0.0)
    r = x - (x * u_a).sum(axis=1)[:, None] * u_a
    r[~both] = np.nan
    r[~(norm > 0)] = np.nan
    return r


def recover_partners(
    saved_null: np.ndarray,
    observed: np.ndarray,
    advice: np.ndarray,
    scale: np.ndarray,
    groups: np.ndarray,
    games: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, list[list[int]]]:
    """
    Recover the shuffle partners behind saved null alignments.

    The advice run drew each row's partner among rows of another game in the
    same group that had advice, and saved ``alignment(observed[i],
    advice[partner], scale[i])``. The partner is the candidate reproducing
    that value exactly; ties take the lowest index.

    Parameters
    ----------
    saved_null : np.ndarray
        ``[n]`` saved null alignment (NaN: no partner).
    observed, advice, scale : np.ndarray
        ``[n, C]`` raw change, raw advice of the source and channel scale.
    groups : np.ndarray
        ``[n]`` shuffle group per row.
    games : np.ndarray
        ``[n]`` game per row.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, list[list[int]]]
        Partner per row (-1 if none); status per row (``none`` without a
        saved null, ``unique``, ``tie`` or ``unmatched``); the candidates of
        every tied row (empty lists otherwise).
    """
    n = len(saved_null)
    by_group: dict = {}
    for j in np.flatnonzero(np.isfinite(advice).any(axis=1)):
        by_group.setdefault(groups[j], []).append(j)
    partner = np.full(n, -1)
    status = np.full(n, "none", dtype=object)
    ties: list[list[int]] = [[] for _ in range(n)]
    for i in range(n):
        value = saved_null[i]
        if not np.isfinite(value):
            continue
        hits = [
            j
            for j in by_group.get(groups[i], [])
            if games[j] != games[i]
            and alignment(observed[i], advice[j], scale[i]) == value
        ]
        if not hits:
            status[i] = "unmatched"
            continue
        partner[i] = hits[0]
        status[i] = "unique" if len(hits) == 1 else "tie"
        if len(hits) > 1:
            ties[i] = hits
    return partner, status, ties


def step_rankings(decoded: np.ndarray) -> tuple[np.ndarray, bool]:
    """
    D6: how each step's channel ranking compares with the whole path's.

    Parameters
    ----------
    decoded : np.ndarray
        ``[m, C]`` decoded waypoints of one path in scaled units (channels
        with any NaN are ignored).

    Returns
    -------
    tuple[np.ndarray, bool]
        Spearman rho of each step's ``|w|`` against the full change's
        ``|w|`` (``[m - 1]``, NaN for a constant ranking), and whether the
        top-1 channel is the full change's at every non-zero step.
    """
    points = decoded[:, np.isfinite(decoded).all(axis=0)]
    if points.shape[1] == 0:
        return np.full(len(decoded) - 1, np.nan), False
    full = np.abs(points[-1] - points[0])
    steps = np.abs(np.diff(points, axis=0))
    rho = np.full(len(steps), np.nan)
    for s, step in enumerate(steps):
        if np.ptp(step) > 0 and np.ptp(full) > 0:
            rho[s] = float(spearmanr(step, full).statistic)
    # Zero steps name no channel:
    moving = steps[steps.max(axis=1, initial=0.0) > 0]
    same = len(moving) > 0 and bool((moving.argmax(axis=1) == full.argmax()).all())
    return rho, same


def summarise_steps(
    rhos: list[np.ndarray], same: list[bool], strategy: str
) -> pd.DataFrame:
    """
    D6 table rows of one strategy.

    Parameters
    ----------
    rhos : list[np.ndarray]
        Per path, rho per step (lengths may differ).
    same : list[bool]
        Per path, whether the top-1 channel never changes.
    strategy : str
        Strategy name.

    Returns
    -------
    pd.DataFrame
        ``strategy, step, n, rho_median, rho_q25, rho_q75, share_same_top1``
        for the first, middle and last step and over ``all`` steps.
    """
    rhos = [r for r in rhos if len(r)]
    pick = {
        "first": np.array([r[0] for r in rhos]),
        "middle": np.array([r[len(r) // 2] for r in rhos]),
        "last": np.array([r[-1] for r in rhos]),
        "all": np.concatenate(rhos) if rhos else np.array([]),
    }
    rows = []
    for step, values in pick.items():
        values = values[np.isfinite(values)]
        if len(values) == 0:
            continue
        q25, q50, q75 = np.quantile(values, [0.25, 0.5, 0.75])
        rows.append(
            {
                "strategy": strategy,
                "step": step,
                "n": len(values),
                "rho_median": float(q50),
                "rho_q25": float(q25),
                "rho_q75": float(q75),
                "share_same_top1": float(np.mean(same)),
            }
        )
    return pd.DataFrame(rows)


def gate_alignments(
    states: pd.DataFrame, arrays: dict[str, np.ndarray], sources: list[str]
) -> dict[str, int]:
    """
    Check that the saved alignments come from the saved arrays.

    Parameters
    ----------
    states : pd.DataFrame
        ``states.parquet`` of the advice run.
    arrays : dict[str, np.ndarray]
        ``advice.npz`` of the run.
    sources : list[str]
        Sources to check.

    Returns
    -------
    dict[str, int]
        Finite alignments checked per source.

    Raises
    ------
    ValueError
        If any recomputed alignment differs from the saved one.
    """
    checked = {}
    observed, scale = arrays["observed"], arrays["scale"]
    for source in sources:
        again = np.array(
            [
                alignment(observed[i], arrays[source][i], scale[i])
                for i in range(len(states))
            ]
        )
        saved = states[f"align_{source}"].to_numpy(float)
        if not np.array_equal(again, saved, equal_nan=True):
            raise ValueError(f"align_{source} does not reproduce from advice.npz")
        checked[source] = int(np.isfinite(saved).sum())
    return checked


def trivial_advice(
    channels: list[str],
    scale: np.ndarray,
    raised: tuple[str, ...],
    raw: bool = False,
) -> np.ndarray:
    """
    D4: constant advice raising some channels.

    Parameters
    ----------
    channels : list[str]
        Channel names.
    scale : np.ndarray
        ``[n, C]`` channel scale per row.
    raised : tuple[str, ...]
        Channels the advice raises.
    raw : bool
        If True, +1 in raw units (scaled weights then differ by spread);
        by default equal weight in scaled units.

    Returns
    -------
    np.ndarray
        ``[n, C]`` raw advice, 0 off the raised channels.

    Raises
    ------
    ValueError
        If a channel is unknown.
    """
    missing = [name for name in raised if name not in channels]
    if missing:
        raise ValueError(f"unknown channels {missing}")
    out = np.zeros_like(scale)
    for name in raised:
        c = channels.index(name)
        out[:, c] = 1.0 if raw else scale[:, c]
    return out


def spread_rows(values: np.ndarray, phases: np.ndarray, keys: dict) -> list[dict]:
    """
    Median, quartiles and share above 0.9 of a per-row value, by phase.

    Parameters
    ----------
    values : np.ndarray
        ``[n]`` value per row (NaN rows ignored).
    phases : np.ndarray
        ``[n]`` phase per row.
    keys : dict
        Columns put first in every row (e.g. ``source``).

    Returns
    -------
    list[dict]
        One row per phase with data and for ``all``: ``phase, n, median,
        q25, q75, share_above_0_9``.
    """
    rows = []
    for phase in ("all", "early", "mid", "late"):
        pick = np.isfinite(values) & ((phases == phase) | (phase == "all"))
        if not pick.any():
            continue
        q25, q50, q75 = np.quantile(values[pick], [0.25, 0.5, 0.75])
        rows.append(
            keys
            | {
                "phase": phase,
                "n": int(pick.sum()),
                "median": float(q50),
                "q25": float(q25),
                "q75": float(q75),
                "share_above_0_9": float((values[pick] > 0.9).mean()),
            }
        )
    return rows
