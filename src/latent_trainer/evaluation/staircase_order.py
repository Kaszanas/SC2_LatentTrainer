"""
Test whether the dim a staircase fixes first carries the real-outcome signal.

A staircase path reaches its base strategy's endpoint one supervised dim at a
time, the dim whose full move gives the highest P(win) first. Its endpoint
(and so its advice) is the base's; only the order is new. This module tests
the order against real outcomes, never the model's P(win): every step is
turned into advice on its own (the start with only that dim moved to the
endpoint, decoded at the next tick, minus the decoded start), and each
version's alignment with what the player actually did is scored as in
:mod:`latent_trainer.evaluation.advice_outcome`.

Versions per state: ``first`` (the greedy first step), ``last``, ``random``
(a seeded step other than the first), ``largest`` (the dim with the biggest
latent move) and ``full`` (the whole advice, equal to the base strategy).

Pass rule, fixed before the run: first minus random above 0 with its interval
excluding 0, and first not worse than largest (the interval of first minus
largest reaching above 0).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from latent_trainer.evaluation.advice_outcome import (
    N_BOOT,
    compare_sources,
    evaluate_source,
)
from latent_trainer.paths.compare.geometry import holm, one_sided_p

VERSIONS = ("first", "last", "random", "largest", "full")
# Paired comparisons, first minus second:
PAIRS = (
    ("first", "random"),
    ("first", "largest"),
    ("first", "last"),
    ("first", "full"),
    ("first", "A"),
)
MIN_ROWS = 50


def step_order(path: np.ndarray) -> np.ndarray:
    """
    Dims an axis-by-axis path moves, in the order it moves them.

    Parameters
    ----------
    path : np.ndarray
        ``[n, D]`` points; consecutive points differ in one dim (up to float
        rounding at the corners).

    Returns
    -------
    np.ndarray
        Dim indices by first move.
    """
    moves = np.abs(np.diff(np.asarray(path, dtype=float), axis=0))
    moving = np.argmax(moves, axis=1)[moves.max(axis=1) > 0]
    return np.array(list(dict.fromkeys(moving.tolist())), dtype=int)


def one_dim_points(start: np.ndarray, end: np.ndarray, order: np.ndarray) -> np.ndarray:
    """
    Move one dim of the start to the endpoint, for each dim of the order.

    Parameters
    ----------
    start, end : np.ndarray
        ``[D]`` path start and end.
    order : np.ndarray
        Dims, by rank.

    Returns
    -------
    np.ndarray
        ``[len(order), D]``.
    """
    points = np.repeat(np.asarray(start, dtype=float)[None], len(order), axis=0)
    points[np.arange(len(order)), order] = np.asarray(end, dtype=float)[order]
    return points


def version_ranks(
    order: np.ndarray, start: np.ndarray, end: np.ndarray, rng: np.random.Generator
) -> dict[str, int]:
    """
    Rank of the step each one-dim version uses.

    Parameters
    ----------
    order : np.ndarray
        Dims, by rank.
    start, end : np.ndarray
        ``[D]`` path start and end.
    rng : np.random.Generator
        Source of the random step.

    Returns
    -------
    dict[str, int]
        ``first, last, random, largest``; -1 where undefined (``last`` and
        ``random`` need two moved dims, everything needs one).
    """
    n = len(order)
    if n == 0:
        return {"first": -1, "last": -1, "random": -1, "largest": -1}
    move = np.abs(np.asarray(end, dtype=float)[order] - np.asarray(start)[order])
    return {
        "first": 0,
        "last": n - 1 if n > 1 else -1,
        "random": int(rng.integers(1, n)) if n > 1 else -1,
        "largest": int(np.argmax(move)),
    }


def step_advice(
    decode: Callable[[np.ndarray], np.ndarray],
    start: np.ndarray,
    end: np.ndarray,
    order: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Advice of each one-dim step and of the whole path.

    Parameters
    ----------
    decode : Callable[[np.ndarray], np.ndarray]
        ``[N, D]`` latents to ``[N, C]`` decoded channels.
    start, end : np.ndarray
        ``[D]`` path start and end.
    order : np.ndarray
        Dims, by rank.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``[len(order), C]`` per rank, and ``[C]`` for the whole path; each
        decoded point minus the decoded start.
    """
    points = np.vstack(
        [np.asarray(start, dtype=float)[None], one_dim_points(start, end, order)]
    )
    decoded = decode(np.vstack([points, np.asarray(end, dtype=float)[None]]))
    return decoded[1:-1] - decoded[0], decoded[-1] - decoded[0]


def score_method(
    frame: pd.DataFrame,
    max_rank: int,
    rng: np.random.Generator,
    n_boot: int = N_BOOT,
) -> tuple[list[dict], list[dict], list[dict]]:
    """
    Score one staircase's versions, their pairs and its steps by rank.

    Parameters
    ----------
    frame : pd.DataFrame
        Rows with ``game, won, logit_p``, ``align_<version>`` and
        ``null_<version>`` for each version, ``align_A`` and
        ``align_rank<r>`` for ranks 1 to ``max_rank``.
    max_rank : int
        Most ranks scored.
    rng : np.random.Generator
        Source of the bootstrap.
    n_boot : int
        Bootstrap resamples of games, by default 500.

    Returns
    -------
    tuple[list[dict], list[dict], list[dict]]
        Summary rows (one per version, plus A), comparison rows (one per
        pair) and rank rows; columns with too few rows are skipped.
    """
    summary, compare, by_rank = [], [], []
    for version in (*VERSIONS, "A"):
        column = f"align_{version}"
        if frame[column].notna().sum() < MIN_ROWS:
            continue
        null = None if version == "A" else f"null_{version}"
        summary.append(
            {"version": version} | evaluate_source(frame, column, null, rng, n_boot)
        )
    for first, second in PAIRS:
        both = frame[[f"align_{first}", f"align_{second}"]].notna().all(axis=1)
        if both.sum() < MIN_ROWS:
            continue
        compare.append(
            {"first": first, "second": second}
            | compare_sources(frame, f"align_{first}", f"align_{second}", rng, n_boot)
        )
    for rank in range(1, max_rank + 1):
        column = f"align_rank{rank}"
        if column not in frame or frame[column].notna().sum() < MIN_ROWS:
            continue
        by_rank.append(
            {"rank": rank} | evaluate_source(frame, column, None, rng, n_boot)
        )
    return summary, compare, by_rank


def verdict(compare: pd.DataFrame) -> dict:
    """
    Apply the pass rule fixed before the run.

    Parameters
    ----------
    compare : pd.DataFrame
        Comparison rows of one staircase (``first, second, diff, low, high``).

    Returns
    -------
    dict
        ``beats_random`` (interval of first minus random above 0),
        ``not_worse_than_largest`` (its upper end above 0) and ``passes``.
    """
    rows = compare.set_index("second")
    beats = "random" in rows.index and bool(rows.at["random", "low"] > 0)
    not_worse = "largest" in rows.index and bool(rows.at["largest", "high"] > 0)
    return {
        "beats_random": beats,
        "not_worse_than_largest": not_worse,
        "passes": beats and not_worse,
    }


def read_hypotheses(path: Path) -> list[dict]:
    """
    Read the frozen staircase hypotheses of the held-out test.

    Parameters
    ----------
    path : Path
        JSON ``{"hypotheses": [{"method", "first", "second", "window_s",
        "sign"}, ...]}``: the paired difference ``first`` minus ``second``
        (versions) of a staircase at a window, ``sign`` ``"+"`` or ``"-"``.

    Returns
    -------
    list[dict]
        The entries, ``sign`` as +1 or -1 and ``window_s`` as float.

    Raises
    ------
    ValueError
        If the list is empty or an entry is malformed.
    """
    entries = json.loads(path.read_text()).get("hypotheses", [])
    if not entries:
        raise ValueError(f"{path} lists no hypotheses")
    out = []
    for entry in entries:
        versions = (*VERSIONS, "A")
        if entry.get("first") not in versions or entry.get("second") not in versions:
            raise ValueError(f"{entry}: first and second must be in {versions}")
        if entry.get("sign") not in ("+", "-") or not entry.get("method"):
            raise ValueError(f"{entry} needs a method and a sign '+' or '-'")
        out.append(
            {
                "method": entry["method"],
                "first": entry["first"],
                "second": entry["second"],
                "window_s": float(entry["window_s"]),
                "sign": 1 if entry["sign"] == "+" else -1,
            }
        )
    return out


def confirm(
    frames: pd.DataFrame,
    hypotheses: list[dict],
    rng: np.random.Generator,
    n_boot: int = N_BOOT,
) -> pd.DataFrame:
    """
    Test the frozen hypotheses: one-sided bootstrap p, Holm-adjusted.

    Parameters
    ----------
    frames : pd.DataFrame
        Per-state rows of every staircase and window (``method, window_s``
        and the alignment columns).
    hypotheses : list[dict]
        From :func:`read_hypotheses`.
    rng : np.random.Generator
        Source of the bootstrap.
    n_boot : int
        Bootstrap resamples of games, by default 500.

    Returns
    -------
    pd.DataFrame
        One row per hypothesis: ``n, diff, low, high, p, p_holm, confirmed``
        (Holm-adjusted p below 0.05).

    Raises
    ------
    ValueError
        If a hypothesis names a staircase or window that was not run.
    """
    rows = []
    for h in hypotheses:
        part = frames[
            (frames["method"] == h["method"]) & (frames["window_s"] == h["window_s"])
        ]
        if part.empty:
            raise ValueError(f"no rows for {h['method']} at {h['window_s']:g} s")
        result = compare_sources(
            part,
            f"align_{h['first']}",
            f"align_{h['second']}",
            rng,
            n_boot,
            keep_boot=True,
        )
        boot = result.pop("boot")
        sign = "+" if h["sign"] > 0 else "-"
        rows.append(h | {"sign": sign} | result | {"p": one_sided_p(boot, h["sign"])})
    table = pd.DataFrame(rows)
    table["p_holm"] = holm(table["p"].tolist())
    table["confirmed"] = table["p_holm"] < 0.05
    return table
