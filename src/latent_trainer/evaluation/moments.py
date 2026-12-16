"""
Moments: the windows where a game turned, who lost ground, and why.

Built on the saved win-probability curves (:mod:`latent_trainer.evaluation.wpa`)
and the validation temperature (:mod:`latent_trainer.evaluation.calibration`);
no model is run.

Per game (and seed), player 0's calibrated win probability is smoothed with a
centred moving average (5 ticks, about 36 s; it looks two ticks ahead, which
is fine for reviewing a finished replay). The smoothed curve is cut at its
turning points by a reversal threshold ("zigzag"): a peak or trough counts
only once the curve has moved back from it by more than ``tolerance``, so
wobble no larger than quiet-tick noise does not split a real slide. A
**moment** is a segment between turning points whose change is at least
``delta``; it is credited to the player who lost ground. Its **window** is
the shortest stretch of the segment that carries 60% of its change, so a
plateau or slow creep before a sharp swing is not counted; the parts of the
segment before and after the window are examined again and become moments of
their own when they still change by ``delta``. Each moment gets:

* an **anchor**: the tick just before the window's change starts, the state
  before the drop (what the counterfactual strategies start from);
* a **kind**: ``jump`` if the window lasts at most ``jump_s``, else ``drift``;
* a **fight** flag: army was lost inside the window (WPA report definition);
* a **cause**: the exact Shapley split of the window's raw change into the
  player's own side (their stream advancing) and the opponent's side;
* **seed agreement**: how many seeds find an overlapping moment for the same
  player (stable when at least ``min_seeds``).

Only the kept part of the game is searched (up to ``full_horizon_s``, where
the dropped tail starts); the model never saw the tail.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from latent_trainer.analysis.eda import style
from latent_trainer.evaluation.wpa import shapley_steps
from latent_trainer.evaluation.wpa_report import (
    ROLE_COLORS,
    _mmss_axis,
    activity_flags,
)

LOGIT_COLUMNS: tuple[str, ...] = ("logit_both", "logit_p0_only", "logit_p1_only")
# A turn counts as early when it starts before this share of the game:
EARLY_SHARE = 0.8
# A moment's window is the shortest stretch carrying this share of its segment's change:
CORE_SHARE = 0.6


@dataclass(frozen=True)
class MomentRule:
    """
    Parameters of the moment definition (fixed on validation).

    Parameters
    ----------
    delta : float
        Smallest change of the smoothed win probability that is a moment.
    tolerance : float
        Reversal that confirms a turning point (quiet-tick noise).
    window : int
        Ticks of the centred moving average.
    jump_s : float
        Longest window, in game seconds, still called a jump (the smoothing
        stretches a one-tick change over about 36 s).
    min_seeds : int
        Seeds (of all) that must find an overlapping moment for it to be stable.
    """

    delta: float = 0.10
    tolerance: float = 0.05
    window: int = 5
    jump_s: float = 45.0
    min_seeds: int = 3


def calibrate_curves(curves: pd.DataFrame, temperature: float) -> pd.DataFrame:
    """
    Divide every saved logit by the temperature.

    Parameters
    ----------
    curves : pd.DataFrame
        Saved curves (``logit_both``, ``logit_p0_only``, ``logit_p1_only``).
    temperature : float
        Temperature from the calibration step.

    Returns
    -------
    pd.DataFrame
        A copy with calibrated logits.
    """
    out = curves.copy()
    for column in LOGIT_COLUMNS:
        out[column] = out[column] / temperature
    return out


def kept_steps(curves: pd.DataFrame, temperature: float) -> pd.DataFrame:
    """
    Calibrated probability-scale steps of the kept part of each game.

    Parameters
    ----------
    curves : pd.DataFrame
        Saved curves.
    temperature : float
        Temperature from the calibration step.

    Returns
    -------
    pd.DataFrame
        Output of :func:`~latent_trainer.evaluation.wpa.shapley_steps` up to
        ``full_horizon_s`` (where the dropped tail starts).
    """
    steps = shapley_steps(calibrate_curves(curves, temperature), "prob")
    return steps[steps["t_s"] <= steps["full_horizon_s"]].reset_index(drop=True)


def smooth(values: np.ndarray, window: int) -> np.ndarray:
    """
    Centred moving average; the ends average over the ticks that exist.

    Parameters
    ----------
    values : np.ndarray
        One curve.
    window : int
        Odd number of ticks.

    Returns
    -------
    np.ndarray
        Smoothed curve, same length.
    """
    half = window // 2
    padded = np.pad(np.asarray(values, dtype=np.float64), half, constant_values=np.nan)
    stacked = np.lib.stride_tricks.sliding_window_view(padded, window)
    return np.nanmean(stacked, axis=1)


def turning_points(values: np.ndarray, tolerance: float) -> list[int]:
    """
    Return the confirmed peaks and troughs, plus both ends (zigzag).

    A running extreme becomes a turning point once the curve has moved back
    from it by more than ``tolerance``.

    Parameters
    ----------
    values : np.ndarray
        Smoothed curve.
    tolerance : float
        Reversal that confirms a turning point.

    Returns
    -------
    list[int]
        Sorted indices, starting at 0 and ending at the last index.
    """
    n = len(values)
    if n < 2:
        return list(range(n))
    points = [0]
    direction, extreme = 0, 0  # direction: +1 rising, -1 falling, 0 unknown
    for i in range(1, n):
        if direction == 0:
            if values[i] - values[0] > tolerance:
                direction, extreme = 1, i
            elif values[0] - values[i] > tolerance:
                direction, extreme = -1, i
        elif direction == 1:
            if values[i] >= values[extreme]:
                extreme = i
            elif values[extreme] - values[i] > tolerance:
                points.append(extreme)
                direction, extreme = -1, i
        else:
            if values[i] <= values[extreme]:
                extreme = i
            elif values[i] - values[extreme] > tolerance:
                points.append(extreme)
                direction, extreme = 1, i
    if direction != 0 and extreme != points[-1]:
        points.append(extreme)
    if points[-1] != n - 1:
        points.append(n - 1)
    return points


def _core_window(smoothed: np.ndarray, first: int, last: int) -> tuple[int, int]:
    """
    Trim a segment to the shortest stretch that carries most of its change.

    A slow creep followed by a sharp swing keeps only the swing; a steady
    drift keeps most of its length.

    Parameters
    ----------
    smoothed : np.ndarray
        Smoothed curve.
    first, last : int
        Turning points bounding the segment.

    Returns
    -------
    tuple[int, int]
        ``(start, end)``, the shortest pair (earliest if tied) whose change
        is at least ``CORE_SHARE`` of the segment's: ``start`` is the anchor,
        the state before the drop.
    """
    part = smoothed[first : last + 1]
    progress = (part - part[0]) / (part[-1] - part[0])
    gain = progress[None, :] - progress[:, None]  # [start, end]
    length = np.arange(len(part))[None, :] - np.arange(len(part))[:, None]
    length = np.where((gain >= CORE_SHARE) & (length > 0), length, len(part) + 1)
    start, end = np.unravel_index(int(np.argmin(length)), length.shape)
    return first + int(start), first + int(end)


def game_moments(steps: pd.DataFrame, rule: MomentRule) -> list[dict]:
    """
    Find the moments of one curve.

    Parameters
    ----------
    steps : pd.DataFrame
        Probability-scale step table of one game and seed, sorted by step,
        with ``fight`` (bool) added; only the kept part of the game.
    rule : MomentRule
        Moment definition.

    Returns
    -------
    list[dict]
        One dict per moment (see :func:`find_moments` for the fields).
    """
    value = steps["value"].to_numpy()
    if len(value) < 2:
        return []
    smoothed = smooth(value, rule.window)
    t_s = steps["t_s"].to_numpy()
    ticks = steps["step"].to_numpy()
    phi = {
        0: steps["phi_p0"].fillna(0).to_numpy(),
        1: steps["phi_p1"].fillna(0).to_numpy(),
    }
    fight = steps["fight"].to_numpy(bool)
    out = []
    points = turning_points(smoothed, rule.tolerance)
    # (first, last, earliest allowed end, latest allowed start) per segment:
    pending = [(a, b, len(smoothed), -1) for a, b in zip(points[:-1], points[1:])]
    while pending:
        first, last, latest_end, earliest_start = pending.pop(0)
        change = smoothed[last] - smoothed[first]
        if last - first < 1 or abs(change) < rule.delta:
            continue
        start, end = _core_window(smoothed, first, last)
        # A leftover's window must be a separate swing, at least one smoothing
        # width from its parent's window, not the smeared edge of the same one:
        if end > latest_end or start < earliest_start:
            continue
        # What is left before and after the window can hold its own moment:
        pending.append((first, start, start - rule.window, -1))
        pending.append((end, last, len(smoothed), end + rule.window))
        player = 0 if change < 0 else 1
        sign = 1.0 if player == 0 else -1.0
        # Raw changes of the steps inside the window, in the player's frame:
        inside = slice(start + 1, end + 1)
        own = sign * float(phi[player][inside].sum())
        opponent = sign * float(phi[1 - player][inside].sum())
        total = own + opponent
        duration = float(t_s[end] - t_s[start])
        out.append(
            {
                "player": player,
                "anchor_step": int(ticks[start]),
                "end_step": int(ticks[end]),
                "start_s": float(t_s[start]),
                "end_s": float(t_s[end]),
                "duration_s": duration,
                "p_start": float(sign * (smoothed[first] - 0.5) + 0.5),
                "p_end": float(sign * (smoothed[last] - 0.5) + 0.5),
                "change": float(-abs(change)),
                "raw_change": total,
                "own_change": own,
                "opponent_change": opponent,
                "own_fraction": own / total if total != 0 else np.nan,
                "kind": "jump" if duration <= rule.jump_s else "drift",
                "fight": bool(fight[inside].any()),
            }
        )
    return out


def find_moments(
    curves: pd.DataFrame, temperature: float, rule: MomentRule
) -> pd.DataFrame:
    """
    Find every moment of every curve, with cause, fight and seed agreement.

    Parameters
    ----------
    curves : pd.DataFrame
        Saved curves with a ``seed`` column.
    temperature : float
        Temperature from the calibration step.
    rule : MomentRule
        Moment definition.

    Returns
    -------
    pd.DataFrame
        One row per (seed, game, moment): ``seed, game, replay_id, label,
        horizon_s, full_horizon_s, player, won`` (did that player win the
        game), ``anchor_step, end_step, start_s, end_s, duration_s, p_start,
        p_end`` (the player's smoothed win chance), ``change`` (smoothed,
        negative), ``raw_change, own_change, opponent_change, own_fraction,
        cause`` (``own`` when the player's side carries at least half),
        ``kind, fight, early`` (starts before 80% of the game),
        ``n_seeds`` (seeds with an overlapping moment for the same player)
        and ``stable``.
    """
    steps = kept_steps(curves, temperature)
    rows = []
    for seed, per_seed in steps.groupby("seed", sort=True):
        per_seed = per_seed.reset_index(drop=True)
        _, fight, _ = activity_flags(per_seed, "army_value")
        per_seed = per_seed.assign(fight=fight.to_numpy())
        for game, one in per_seed.groupby("game", sort=True):
            first = one.iloc[0]
            for moment in game_moments(one, rule):
                rows.append(
                    {
                        "seed": int(seed),
                        "game": int(game),
                        "replay_id": first["replay_id"],
                        "label": int(first["label"]),
                        "horizon_s": float(first["horizon_s"]),
                        "full_horizon_s": float(first["full_horizon_s"]),
                    }
                    | moment
                )
    moments = pd.DataFrame(rows)
    if moments.empty:
        return moments
    moments = moments.sort_values(["seed", "game", "start_s"], ignore_index=True)
    # Label 1 means player 0 won:
    moments["won"] = moments["label"] == 1 - moments["player"]
    moments["cause"] = np.where(moments["own_fraction"] >= 0.5, "own", "opponent")
    moments["early"] = moments["start_s"] < EARLY_SHARE * moments["horizon_s"]
    moments["n_seeds"] = seed_agreement(moments)
    moments["stable"] = moments["n_seeds"] >= rule.min_seeds
    return moments


def seed_agreement(moments: pd.DataFrame) -> np.ndarray:
    """
    Count the seeds with a moment overlapping each moment (same game, player).

    Parameters
    ----------
    moments : pd.DataFrame
        ``seed, game, player, start_s, end_s`` with a default index.

    Returns
    -------
    np.ndarray
        Per row, the number of seeds (its own included) with an overlapping
        window.
    """
    counts = np.zeros(len(moments), dtype=np.int64)
    for _, group in moments.groupby(["game", "player"], sort=False):
        start = group["start_s"].to_numpy()
        end = group["end_s"].to_numpy()
        seeds = group["seed"].to_numpy()
        overlap = (start[:, None] <= end[None, :]) & (start[None, :] <= end[:, None])
        for row, position in enumerate(group.index):
            counts[position] = len(np.unique(seeds[overlap[row]]))
    return counts


def summary(moments: pd.DataFrame, n_games: int, seed: int) -> dict:
    """
    Headline numbers of one seed's moments.

    Parameters
    ----------
    moments : pd.DataFrame
        Output of :func:`find_moments`.
    n_games : int
        Games searched.
    seed : int
        Seed to summarise.

    Returns
    -------
    dict
        Moments per game, the shares of jumps, fight moments, own-caused and
        stable moments, the median start minute, and the coverage of losers
        and winners (share of games where that player has an early moment).
    """
    own = moments[moments["seed"] == seed]
    early = own[own["early"]]
    return {
        "moments": len(own),
        "per_game": len(own) / n_games,
        "share_jump": float((own["kind"] == "jump").mean()),
        "share_fight": float(own["fight"].mean()),
        "share_own_cause": float((own["cause"] == "own").mean()),
        "share_stable": float(own["stable"].mean()),
        "median_start_min": float(own["start_s"].median() / 60.0),
        "loser_coverage": early[~early["won"]]["game"].nunique() / n_games,
        "winner_coverage": early[early["won"]]["game"].nunique() / n_games,
    }


def fight_null(
    steps: pd.DataFrame, moments: pd.DataFrame, draws: int = 50, seed: int = 0
) -> float:
    """
    Share of random windows that contain a fight, matched to the moments.

    Each moment is replaced by ``draws`` windows of the same length at random
    places in the same game; a moment's ``fight`` share is meaningful only
    against this.

    Parameters
    ----------
    steps : pd.DataFrame
        Output of :func:`kept_steps` for the moments' seed.
    moments : pd.DataFrame
        That seed's moments.
    draws : int
        Random windows per moment, by default 50.
    seed : int
        Seed of the draw, by default 0.

    Returns
    -------
    float
        Mean share of matched random windows with a fight.
    """
    steps = steps.reset_index(drop=True)
    _, fight, _ = activity_flags(steps, "army_value")
    per_game = {
        game: fight[group.index].to_numpy(bool)
        for game, group in steps.groupby("game", sort=False)
    }
    rng = np.random.default_rng(seed)
    shares = []
    for moment in moments.itertuples():
        flags = per_game[moment.game]
        length = int(moment.end_step - moment.anchor_step)
        if len(flags) - length < 1:
            continue
        starts = rng.integers(0, len(flags) - length, draws)
        shares.append(np.mean([flags[a + 1 : a + length + 1].any() for a in starts]))
    return float(np.mean(shares)) if shares else np.nan


def plot_moments(
    steps: pd.DataFrame,
    moments: pd.DataFrame,
    games: dict[str, list[int]],
    seed: int,
    window: int,
) -> plt.Figure:
    """
    Draw example games' win curves with their moments shaded.

    Parameters
    ----------
    steps : pd.DataFrame
        Output of :func:`kept_steps` for ``seed``.
    moments : pd.DataFrame
        Output of :func:`find_moments`.
    games : dict[str, list[int]]
        Group name to games (one row per game).
    seed : int
        Seed drawn.
    window : int
        Ticks of the smoothing, as in the moment rule.

    Returns
    -------
    plt.Figure
        One row per game: the eventual winner's calibrated win chance (raw
        and smoothed); windows where the winner lost ground in the winner's
        colour, where the loser did in the loser's; stable moments solid,
        unstable hatched; the kind and cause written on each.
    """
    chosen = [(name, game) for name, items in games.items() for game in items]
    width, _ = style.figure_size("double")
    fig, axes = plt.subplots(
        len(chosen), 1, figsize=(width, 1.5 * len(chosen) + 0.5), squeeze=False
    )
    for ax, (name, game) in zip(axes[:, 0], chosen):
        rows = steps[steps["game"] == game]
        winner = int(rows["winner"].iloc[0])
        sign = 1.0 if winner == 0 else -1.0
        raw = (sign * (rows["value"] - 0.5) + 0.5).to_numpy()
        ax.plot(rows["t_s"], raw, color=style.GRID_COLOR, lw=0.8)
        ax.plot(rows["t_s"], smooth(raw, window), color=style.INK, lw=1.2)
        shown = moments[(moments["seed"] == seed) & (moments["game"] == game)]
        for moment in shown.itertuples():
            role = "winner" if moment.won else "loser"
            ax.axvspan(
                moment.start_s,
                moment.end_s,
                facecolor=ROLE_COLORS[role],
                edgecolor=ROLE_COLORS[role],
                alpha=0.3 if moment.stable else 0.12,
                hatch=None if moment.stable else "///",
                lw=0,
            )
            # Label only windows wide enough to hold it (6% of the axis):
            span = rows["t_s"].max() - rows["t_s"].min()
            if moment.end_s - moment.start_s >= 0.06 * span:
                ax.text(
                    moment.start_s,
                    0.97,
                    f"{moment.kind}, {moment.cause}",
                    fontsize="x-small",
                    va="top",
                    color=style.INK_SECONDARY,
                )
        ax.axhline(0.5, color=style.INK_SECONDARY, lw=0.5, linestyle=":")
        ax.set_ylim(0, 1)
        ax.set_xlim(rows["t_s"].min(), rows["t_s"].max())
        ax.set_ylabel(f"{name}\nP(winner wins)")
        _mmss_axis(ax)
    axes[-1, 0].set_xlabel("Game time (m:ss); hatched: found by fewer seeds")
    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=ROLE_COLORS[role], alpha=0.3)
        for role in ("winner", "loser")
    ]
    fig.legend(
        handles,
        ["Eventual winner lost ground", "Eventual loser lost ground"],
        loc="lower center",
        ncol=2,
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return fig


def rule_dict(rule: MomentRule) -> dict:
    """
    Return the rule's parameters for ``run_info.json``.

    Parameters
    ----------
    rule : MomentRule
        Moment definition.

    Returns
    -------
    dict
        Field name to value.
    """
    return asdict(rule)
