"""
Measure how much of a game's end records the result rather than the play.

The event model drops the last ``drop_tail_frac`` (10%) of every game, a
default that was never measured. This module measures it on the raw training
cache, with no model:

* **collapse tail, per game:** the loser's supply (or another channel) is
  compared with its peak over the last ``window_s`` seconds; the tail is the
  run of ticks at the very end that all sit below ``threshold`` of that peak
  (0 when the final tick does not). The winner's tail, measured the same way,
  is the baseline for false alarms. Summaries per game-length tercile say
  whether the tail is about the same in seconds (an absolute cut) or grows
  with the game (a fractional one), and what the 10% rule removes;
* **readability:** at each time before the end (seconds, or share of the
  game), a cross-validated logistic regression predicts the winner from the
  two players' stat differences; out-of-fold AUC per bucket and length group.
  It rises smoothly towards the end (no knee), so it describes the end of the
  game but does not set the cut.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from latent_trainer.features.event_transform import TICK_INTERVAL_LOOPS
from latent_trainer.features.perception_action_cycle import GAME_LOOPS_PER_SECOND
from latent_trainer.features.type import EventSplit

SECONDS = np.arange(0.0, 301.0, 15.0)
SHARES = np.round(np.arange(0.0, 0.501, 0.025), 3)
N_FOLDS = 5
WINDOW_S = 300.0
THRESHOLDS = (0.7, 0.8, 0.9)


@dataclass
class Games:
    """
    The pair-level view of a split used here.

    Parameters
    ----------
    end_loop : np.ndarray
        Last tick both players have, per game.
    first_loop : np.ndarray
        First tick both players have, per game.
    won0 : np.ndarray
        Whether player 0 won (label 1).
    """

    end_loop: np.ndarray
    first_loop: np.ndarray
    won0: np.ndarray

    @property
    def minutes(self) -> np.ndarray:
        """Return each game's length in minutes (to its last cached tick)."""
        return self.end_loop / GAME_LOOPS_PER_SECOND / 60.0


def pair_games(split: EventSplit) -> Games:
    """
    Read each game's common first and last tick and its outcome.

    Parameters
    ----------
    split : EventSplit
        Raw cache split.

    Returns
    -------
    Games
        One entry per replay.
    """
    offsets = split.stat_offsets.numpy()
    loops = split.stat_loops.numpy()
    first = loops[offsets[:-1]]
    last = loops[offsets[1:] - 1]
    return Games(
        end_loop=np.minimum(last[0::2], last[1::2]).astype(np.int64),
        first_loop=np.maximum(first[0::2], first[1::2]).astype(np.int64),
        won0=split.labels.numpy() == 1,
    )


def values_at(split: EventSplit, stream: int, loop: int) -> np.ndarray:
    """
    One stream's stat row at the last tick at or before a loop.

    Parameters
    ----------
    split : EventSplit
        Raw cache split.
    stream : int
        Stream index (``2 * game + player``).
    loop : int
        Game loop.

    Returns
    -------
    np.ndarray
        ``[C]`` raw values (the first row if the loop is before it).
    """
    lo, hi = int(split.stat_offsets[stream]), int(split.stat_offsets[stream + 1])
    loops = split.stat_loops[lo:hi].numpy()
    at = max(int(np.searchsorted(loops, loop, side="right")) - 1, 0)
    return split.stat_values[lo + at].numpy().astype(np.float64)


def symlog(x: np.ndarray) -> np.ndarray:
    """
    Signed log, so heavy-tailed differences stay usable.

    Parameters
    ----------
    x : np.ndarray
        Values.

    Returns
    -------
    np.ndarray
        ``sign(x) * log1p(|x|)``.
    """
    return np.sign(x) * np.log1p(np.abs(x))


def bucket_rows(
    split: EventSplit, games: Games, back_loops: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Stat rows of both players some loops before each game's end.

    Parameters
    ----------
    split : EventSplit
        Raw cache split.
    games : Games
        Pair view of the split.
    back_loops : np.ndarray
        Per game, loops before the end to read at.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        Indices of the games that exist then (the time is not before their
        first tick), and the ``[n, C]`` rows of player 0 and player 1.
    """
    at = games.end_loop - back_loops
    keep = np.flatnonzero(at >= games.first_loop)
    p0 = np.stack([values_at(split, 2 * int(g), int(at[g])) for g in keep])
    p1 = np.stack([values_at(split, 2 * int(g) + 1, int(at[g])) for g in keep])
    return keep, p0, p1


def out_of_fold(features: np.ndarray, won0: np.ndarray, seed: int) -> np.ndarray:
    """
    Out-of-fold P(player 0 wins) from stat differences.

    Parameters
    ----------
    features : np.ndarray
        ``[n, C]`` features.
    won0 : np.ndarray
        Outcome per row.
    seed : int
        Seed of the folds.

    Returns
    -------
    np.ndarray
        ``[n]`` probabilities.
    """
    out = np.zeros(len(won0))
    folds = StratifiedKFold(N_FOLDS, shuffle=True, random_state=seed)
    for train, test in folds.split(features, won0):
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        model.fit(features[train], won0[train])
        out[test] = model.predict_proba(features[test])[:, 1]
    return out


def back_loops(games: Games, unit: str, before: float) -> np.ndarray:
    """
    Loops before each game's end for one bucket.

    Parameters
    ----------
    games : Games
        Pair view of the split.
    unit : str
        ``"seconds"`` or ``"share"`` (of the game's length).
    before : float
        The bucket.

    Returns
    -------
    np.ndarray
        Loops per game.
    """
    if unit == "seconds":
        return np.full(len(games.won0), round(before * GAME_LOOPS_PER_SECOND))
    return np.round(before * games.end_loop).astype(np.int64)


def readability(
    split: EventSplit,
    games: Games,
    unit: str,
    groups: np.ndarray,
    seed: int = 0,
) -> pd.DataFrame:
    """
    Out-of-fold predictions of the winner at each time before the end.

    Parameters
    ----------
    split : EventSplit
        Raw cache split.
    games : Games
        Pair view of the split.
    unit : str
        ``"seconds"`` (buckets :data:`SECONDS`) or ``"share"`` (buckets
        :data:`SHARES` of each game's length).
    groups : np.ndarray
        Length group label per game.
    seed : int
        Seed of the folds, by default 0.

    Returns
    -------
    pd.DataFrame
        One row per (bucket, game): ``unit, before, game, group, won0, p``.
    """
    buckets = SECONDS if unit == "seconds" else SHARES
    frames = []
    for before in buckets:
        keep, p0, p1 = bucket_rows(split, games, back_loops(games, unit, before))
        p = out_of_fold(symlog(p0 - p1), games.won0[keep], seed)
        frames.append(
            pd.DataFrame(
                {
                    "unit": unit,
                    "before": before,
                    "game": keep,
                    "group": groups[keep],
                    "won0": games.won0[keep],
                    "p": p,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def auc_curve(rows: pd.DataFrame) -> pd.DataFrame:
    """
    AUC per bucket and group.

    Parameters
    ----------
    rows : pd.DataFrame
        Output of :func:`readability` (one unit).

    Returns
    -------
    pd.DataFrame
        ``group, before, n, auc``.
    """
    out = []
    for (group, before), part in rows.groupby(["group", "before"]):
        if part["won0"].nunique() == 2:
            out.append(
                {
                    "group": group,
                    "before": before,
                    "n": len(part),
                    "auc": roc_auc_score(part["won0"], part["p"]),
                }
            )
    return pd.DataFrame(out)


def collapse_tail(
    split: EventSplit,
    games: Games,
    side: np.ndarray,
    channel: int,
    threshold: float,
    window_s: float = WINDOW_S,
) -> np.ndarray:
    """
    Return the length of each game's final collapse of one player.

    Parameters
    ----------
    split : EventSplit
        Raw cache split.
    games : Games
        Pair view of the split.
    side : np.ndarray
        Player measured in each game (0 or 1).
    channel : int
        Raw channel (e.g. ``foodUsed``).
    threshold : float
        Share of the peak below which a tick counts as collapsed.
    window_s : float
        Stretch before the end whose peak is the reference, by default 300 s.

    Returns
    -------
    np.ndarray
        Seconds per game: collapsed ticks at the very end times the tick
        length (0 when the last tick is not collapsed; NaN without ticks or
        with a zero peak).
    """
    window = round(window_s * GAME_LOOPS_PER_SECOND)
    tick_s = TICK_INTERVAL_LOOPS / GAME_LOOPS_PER_SECOND
    offsets = split.stat_offsets.numpy()
    loops_all = split.stat_loops.numpy()
    values_all = split.stat_values[:, channel].numpy()
    out = np.full(len(games.won0), np.nan)
    for game in range(len(games.won0)):
        stream = 2 * game + int(side[game])
        lo, hi = offsets[stream], offsets[stream + 1]
        loops, values = loops_all[lo:hi], values_all[lo:hi]
        end = games.end_loop[game]
        inside = (loops <= end) & (loops >= end - window)
        values = values[inside]
        if len(values) == 0 or values.max() <= 0:
            continue
        below = values < threshold * values.max()
        if not below[-1]:
            out[game] = 0.0
            continue
        last_up = np.flatnonzero(~below)[-1]
        out[game] = (len(values) - 1 - last_up) * tick_s
    return out


def tail_summary(
    tails: np.ndarray, groups: np.ndarray, ten_percent_s: np.ndarray
) -> pd.DataFrame:
    """
    Summarise collapse tails per group, against the 10% rule.

    Parameters
    ----------
    tails : np.ndarray
        Seconds per game (:func:`collapse_tail`).
    groups : np.ndarray
        Length group per game.
    ten_percent_s : np.ndarray
        Seconds the 10% rule removes per game.

    Returns
    -------
    pd.DataFrame
        Per group: ``n``, ``share_collapsed`` (tail > 0), tail quantiles over
        collapsed games (``p50, p75, p90``), ``ten_percent_p50`` (seconds the
        rule removes), ``covered_by_10pct`` (share of collapsed games whose
        whole tail the rule removes) and ``intact_removed_p50`` (median
        seconds of play before the collapse that the rule also removes).
    """
    rows = []
    for group in pd.unique(groups):
        sel = (groups == group) & np.isfinite(tails)
        tail, cut = tails[sel], ten_percent_s[sel]
        hit = tail > 0
        rows.append(
            {
                "group": group,
                "n": int(sel.sum()),
                "share_collapsed": float(hit.mean()),
                "p50": float(np.median(tail[hit])) if hit.any() else np.nan,
                "p75": float(np.quantile(tail[hit], 0.75)) if hit.any() else np.nan,
                "p90": float(np.quantile(tail[hit], 0.9)) if hit.any() else np.nan,
                "ten_percent_p50": float(np.median(cut)),
                "covered_by_10pct": float((tail[hit] <= cut[hit]).mean())
                if hit.any()
                else np.nan,
                "intact_removed_p50": float(np.median(np.maximum(cut - tail, 0))),
            }
        )
    return pd.DataFrame(rows)


def collapse_signals(
    split: EventSplit, games: Games, channel_index: dict[str, int]
) -> pd.DataFrame:
    """
    Median supply, workers and army lost per tick, winners vs losers.

    Parameters
    ----------
    split : EventSplit
        Raw cache split.
    games : Games
        Pair view of the split.
    channel_index : dict[str, int]
        Raw channel name to index.

    Returns
    -------
    pd.DataFrame
        ``before, side, supply, workers, army_lost_per_tick`` (medians over
        games); army lost per tick is minerals plus gas lost in army since
        the tick before.
    """
    supply = channel_index["foodUsed"]
    workers = channel_index["workersActiveCount"]
    lost = [channel_index["mineralsLostArmy"], channel_index["vespeneLostArmy"]]
    out = []
    for before in SECONDS:
        back = back_loops(games, "seconds", before)
        keep_now, now0, now1 = bucket_rows(split, games, back)
        keep_was, was0, was1 = bucket_rows(split, games, back + TICK_INTERVAL_LOOPS)
        keep, at_now, at_was = np.intersect1d(keep_now, keep_was, return_indices=True)
        now0, now1 = now0[at_now], now1[at_now]
        was0, was1 = was0[at_was], was1[at_was]
        won0 = games.won0[keep][:, None]
        sides = {
            "winner": (np.where(won0, now0, now1), np.where(won0, was0, was1)),
            "loser": (np.where(won0, now1, now0), np.where(won0, was1, was0)),
        }
        for side, (now, was) in sides.items():
            out.append(
                {
                    "before": before,
                    "side": side,
                    "supply": float(np.median(now[:, supply])),
                    "workers": float(np.median(now[:, workers])),
                    "army_lost_per_tick": float(
                        np.median(now[:, lost].sum(1) - was[:, lost].sum(1))
                    ),
                }
            )
    return pd.DataFrame(out)


# Collapse rule used to cut training games (supply below 80% of its peak):
COLLAPSE_THRESHOLD = 0.8


def collapse_tail_slices(
    split: EventSplit, channel_names: list[str], slice_ticks: int = 1
) -> np.ndarray:
    """
    Return, per game, the slices of the loser's final supply collapse.

    The same measure as ``tail-check`` (``foodUsed`` below 80% of its peak
    over the last 5 min, :func:`collapse_tail`), in slices, for cutting
    training games at the collapse instead of a fixed share.

    Parameters
    ----------
    split : EventSplit
        Raw cache split (labels say who lost).
    channel_names : list[str]
        Raw stat channel names (to find ``foodUsed``).
    slice_ticks : int
        Ticks per slice, by default 1.

    Returns
    -------
    np.ndarray
        ``[n_games]`` int; 0 where the loser did not collapse or there is no
        measure.
    """
    games = pair_games(split)
    loser = np.where(games.won0, 1, 0)
    seconds = collapse_tail(
        split, games, loser, channel_names.index("foodUsed"), COLLAPSE_THRESHOLD
    )
    tick_s = TICK_INTERVAL_LOOPS / GAME_LOOPS_PER_SECOND
    ticks = np.rint(np.nan_to_num(seconds, nan=0.0) / tick_s).astype(np.int64)
    return -(-ticks // slice_ticks)


def tail_mask(
    ticks: pd.DataFrame, keep_slices: dict[str, int], slice_ticks: int
) -> np.ndarray:
    """
    Mark the ticks the standard tail cut removes.

    Parameters
    ----------
    ticks : pd.DataFrame
        Full-game per-tick predictions with ``replay_id`` and ``tick``.
    keep_slices : dict[str, int]
        Per replay, the slices the cut keeps
        (``EventSequenceDataset.keep_slices``).
    slice_ticks : int
        Ticks per slice.

    Returns
    -------
    np.ndarray
        True where the tick's slice is at or after the kept slices.
    """
    keep = ticks["replay_id"].map(keep_slices).to_numpy(np.int64)
    return ticks["tick"].to_numpy(np.int64) // slice_ticks >= keep


def share_bins(ticks: pd.DataFrame, n_bins: int = 10) -> np.ndarray:
    """
    Bin each tick by the share of its game already played.

    Parameters
    ----------
    ticks : pd.DataFrame
        Full-game per-tick predictions with ``tick`` (0-based) and
        ``n_ticks`` (the game's ticks).
    n_bins : int
        Equal bins of game share, by default 10.

    Returns
    -------
    np.ndarray
        Bin per tick in ``0 .. n_bins - 1``: bin ``b`` holds ticks with
        ``tick / n_ticks`` in ``[b / n_bins, (b + 1) / n_bins)``.
    """
    tick = ticks["tick"].to_numpy(np.int64)
    n = ticks["n_ticks"].to_numpy(np.int64)
    return np.minimum(tick * n_bins // n, n_bins - 1)


def count_within(ticks: pd.DataFrame) -> pd.DataFrame:
    """
    Reset ``n_ticks`` to each game's ticks in a subset.

    Game-weighted metrics weight a tick by ``1 / n_ticks``; within a subset
    every game then counts once.

    Parameters
    ----------
    ticks : pd.DataFrame
        A subset of per-tick predictions.

    Returns
    -------
    pd.DataFrame
        A copy with ``n_ticks`` counted within the subset.
    """
    out = ticks.copy()
    out["n_ticks"] = out.groupby("replay_id")["tick"].transform("size")
    return out


def head_gap(full: pd.DataFrame, cut: pd.DataFrame) -> float:
    """
    Largest logit difference between full-game and cut-game predictions.

    The model is causal, so the ticks the cut keeps must get the same
    logits whether or not the end of the game is passed in.

    Parameters
    ----------
    full : pd.DataFrame
        Predictions on whole games (``replay_id``, ``tick``, ``logit``).
    cut : pd.DataFrame
        Predictions on the cut games, the same columns.

    Returns
    -------
    float
        ``max |logit_full - logit_cut|`` over the cut's ticks.

    Raises
    ------
    ValueError
        If a tick of the cut is missing from the full predictions.
    """
    keys = ["replay_id", "tick"]
    both = cut[keys + ["logit"]].merge(
        full[keys + ["logit"]], on=keys, how="left", suffixes=("_cut", "_full")
    )
    if both["logit_full"].isna().any():
        raise ValueError("full-game predictions miss ticks of the cut games")
    gap = np.abs(both["logit_full"].to_numpy() - both["logit_cut"].to_numpy())
    return float(gap.max()) if len(gap) else 0.0
