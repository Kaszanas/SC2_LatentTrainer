"""
Shape and focus of latent improvement paths, and whether they matter for real wins.

Every strategy run saves its paths (``report.pkl``: points in latent space and
P(win) at each). This module measures, per path:

* **smoothness**, on the supervised dims (no strategy moves the free ones):
  path length over the straight distance, the mean turning angle after
  resampling by arc length (the shape) and per saved step (with the spread of
  step sizes: jitter of small steps), and where along the path (arc-length
  share) half the P(win) gain is reached;
* **focus in the latent:** the participation ratio of the supervised move
  (1 = one dim, n = spread evenly over n) and the share of the move in the top
  3 dims, raw and whitened by the training states' spread;
* **focus in stats:** the decoded change of the controllable advice channels,
  each in units of the training players' spread at the anchor tick (as the
  feedback ranking does, so the opening is not over-weighted). At the next tick
  (the only forward query the decoder was trained on): participation ratio,
  top-3 share, and channels over one spread. Over the decoded history up to
  the anchor: the share of the change inside the moment's window and the
  change-weighted mean time before the anchor;
* **feedback focus:** distinct channels and times among the run's top-k raw
  feedback features;
* **personalisation:** cosine of the move with the centroid strategy's move for
  the same moment, with the mean direction of the other players in the same
  matchup and time bucket, and (outcome run only) the decoded advice's cosine
  with the population direction A of the real-outcome test.

The outcome link relates a metric to the real-outcome test
(:mod:`latent_trainer.evaluation.advice_outcome`): the alignment coefficient
within thirds of the metric, and one interaction model
``won ~ logit_p + align + m + align * m`` with ``m`` standardised. On
validation both are exploratory; hypotheses frozen (committed) before the
held-out run are tested once there, one-sided, Holm-adjusted.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from latent_trainer.evaluation.advice_outcome import fit_logistic, resample_games
from latent_trainer.features.event_transform import TICK_INTERVAL_LOOPS
from latent_trainer.features.perception_action_cycle import GAME_LOOPS_PER_SECOND
from latent_trainer.paths.adapter import anchor_loop

N_POINTS = 20
TOP = 3
GROUP_WINDOW_S = 120.0
FALLBACK_WINDOW_S = 120.0
MIN_TICK_ROWS = 50
MIN_OUTCOME_ROWS = 150
CENTROID = "linear_centroid"
# Metrics related to real outcomes (the frozen hypotheses must name one):
OUTCOME_METRICS = (
    "tortuosity",
    "turn_deg",
    "half_gain_pos",
    "latent_pr",
    "latent_top3",
    "latent_pr_white",
    "stat_pr",
    "stat_top3",
    "stat_over1",
    "window_share",
    "change_lag_s",
    "feedback_channels",
    "cos_centroid",
    "cos_group",
    "cos_A",
)

# Decoder: (latents [N, D], seconds [T], race id) -> model-space values [N, T, C].
Decoder = Callable[[np.ndarray, np.ndarray, int], np.ndarray]


def arc_fraction(path: np.ndarray) -> np.ndarray:
    """
    Cumulative arc length of a path as a share of its total.

    Parameters
    ----------
    path : np.ndarray
        ``[n, d]`` points.

    Returns
    -------
    np.ndarray
        ``[n]`` from 0 to 1; evenly spaced when the path does not move.
    """
    steps = np.linalg.norm(np.diff(path, axis=0), axis=1)
    total = steps.sum()
    if total <= 0:
        return np.linspace(0.0, 1.0, len(path))
    return np.concatenate([[0.0], np.cumsum(steps)]) / total


def resample_by_arc(path: np.ndarray, n: int = N_POINTS) -> np.ndarray:
    """
    Resample a path to points evenly spaced along its length.

    A turning angle then does not depend on how a strategy spaced its steps.

    Parameters
    ----------
    path : np.ndarray
        ``[m, d]`` points.
    n : int
        Points returned, by default 20.

    Returns
    -------
    np.ndarray
        ``[n, d]``.
    """
    fraction = arc_fraction(path)
    # Repeated points add no length and break the interpolation:
    keep = np.concatenate([[True], np.diff(fraction) > 0])
    target = np.linspace(0.0, 1.0, n)
    return np.stack(
        [
            np.interp(target, fraction[keep], path[keep, d])
            for d in range(path.shape[1])
        ],
        axis=1,
    )


def tortuosity(path: np.ndarray) -> float:
    """
    Path length over the straight distance from start to end.

    Parameters
    ----------
    path : np.ndarray
        ``[n, d]`` points.

    Returns
    -------
    float
        1 for a straight path; NaN when start and end coincide.
    """
    straight = float(np.linalg.norm(path[-1] - path[0]))
    if straight <= 0:
        return float("nan")
    return float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum() / straight)


def mean_turn_deg(path: np.ndarray) -> float:
    """
    Mean angle between consecutive steps, in degrees.

    Parameters
    ----------
    path : np.ndarray
        ``[n, d]`` points (resample by arc length first).

    Returns
    -------
    float
        0 for a straight path; NaN with fewer than two moving steps.
    """
    steps = np.diff(path, axis=0)
    norms = np.linalg.norm(steps, axis=1)
    moving = norms > 0
    if moving.sum() < 2:
        return float("nan")
    units = steps[moving] / norms[moving, None]
    cosines = np.clip((units[1:] * units[:-1]).sum(axis=1), -1.0, 1.0)
    return float(np.degrees(np.arccos(cosines)).mean())


def half_gain_position(p_curve: np.ndarray, path: np.ndarray) -> float:
    """
    Arc-length share at which P(win) first reaches half of its total gain.

    Parameters
    ----------
    p_curve : np.ndarray
        ``[n]`` P(win) at each path point.
    path : np.ndarray
        ``[n, d]`` the points.

    Returns
    -------
    float
        In ``[0, 1]``: low when the gain comes early; NaN without a gain.
    """
    gain = p_curve[-1] - p_curve[0]
    if not gain > 0:
        return float("nan")
    fraction = arc_fraction(path)
    target = p_curve[0] + gain / 2
    i = int(np.argmax(p_curve >= target))
    if i == 0:
        return 0.0
    rise = p_curve[i] - p_curve[i - 1]
    share = (target - p_curve[i - 1]) / rise if rise > 0 else 1.0
    return float(fraction[i - 1] + share * (fraction[i] - fraction[i - 1]))


def participation_ratio(v: np.ndarray) -> float:
    """
    Effective number of components a vector is spread over.

    Parameters
    ----------
    v : np.ndarray
        ``[d]`` vector.

    Returns
    -------
    float
        ``(sum v^2)^2 / sum v^4``: 1 for one component, ``d`` for an even
        spread; NaN for a zero vector.
    """
    energy = np.asarray(v, dtype=float) ** 2
    total = energy.sum()
    if total <= 0:
        return float("nan")
    return float(total**2 / (energy**2).sum())


def top_share(v: np.ndarray, k: int = TOP) -> float:
    """
    Share of a vector's absolute size in its ``k`` largest components.

    Parameters
    ----------
    v : np.ndarray
        ``[d]`` vector.
    k : int
        Components counted, by default 3.

    Returns
    -------
    float
        In ``(0, 1]``; NaN for a zero vector.
    """
    size = np.abs(np.asarray(v, dtype=float))
    total = size.sum()
    if total <= 0:
        return float("nan")
    return float(np.sort(size)[::-1][:k].sum() / total)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """
    Cosine between two vectors.

    Parameters
    ----------
    a, b : np.ndarray
        ``[d]`` vectors.

    Returns
    -------
    float
        In ``[-1, 1]``; NaN when either is zero or not finite.
    """
    use = np.isfinite(a) & np.isfinite(b)
    norm = np.linalg.norm(a[use]) * np.linalg.norm(b[use])
    if not use.any() or norm <= 0:
        return float("nan")
    return float(a[use] @ b[use] / norm)


def group_cosine(directions: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """
    Cosine of each direction with the mean direction of the rest of its group.

    High values mean everyone in the group is told the same; low ones that
    the direction is the player's own.

    Parameters
    ----------
    directions : np.ndarray
        ``[n, d]`` moves.
    groups : np.ndarray
        ``[n]`` group key (matchup and time bucket).

    Returns
    -------
    np.ndarray
        ``[n]``; NaN for zero moves and groups with one member.
    """
    norms = np.linalg.norm(directions, axis=1)
    units = np.divide(
        directions,
        norms[:, None],
        out=np.full_like(directions, np.nan, dtype=float),
        where=norms[:, None] > 0,
    )
    out = np.full(len(directions), np.nan)
    for key in pd.unique(groups):
        members = np.flatnonzero((groups == key) & (norms > 0))
        if len(members) < 2:
            continue
        total = units[members].sum(axis=0)
        for i in members:
            out[i] = cosine(units[i], total - units[i])
    return out


def scaled_tick_spread(
    stat_values: torch.Tensor,
    stat_tick: torch.Tensor,
    transform: Callable[[torch.Tensor], torch.Tensor],
    min_rows: int = MIN_TICK_ROWS,
    chunk: int = 1_000_000,
) -> np.ndarray:
    """
    Spread of each model-space channel over the training players at each tick.

    Parameters
    ----------
    stat_values : torch.Tensor
        ``[rows, C_raw]`` raw training stats.
    stat_tick : torch.Tensor
        ``[rows]`` tick index of each row.
    transform : Callable[[torch.Tensor], torch.Tensor]
        The model's ``ChannelTransform`` (raw to model space).
    min_rows : int
        Fewest rows for a tick's own spread; later ticks reuse the last tick
        that had enough, by default 50.
    chunk : int
        Rows transformed at once.

    Returns
    -------
    np.ndarray
        ``[n_ticks, C]`` standard deviations; NaN where a channel never varies.
    """
    ticks = stat_tick.numpy().astype(np.int64)
    n_ticks = int(ticks.max()) + 1
    counts = np.bincount(ticks, minlength=n_ticks).astype(float)
    sums: np.ndarray | None = None
    squares: np.ndarray | None = None
    with torch.no_grad():
        for start in range(0, len(ticks), chunk):
            scaled = transform(stat_values[start : start + chunk]).double().numpy()
            at = ticks[start : start + chunk]
            if sums is None or squares is None:
                sums = np.zeros((n_ticks, scaled.shape[1]))
                squares = np.zeros_like(sums)
            np.add.at(sums, at, scaled)
            np.add.at(squares, at, scaled**2)
    if sums is None or squares is None:
        raise ValueError("no training rows")
    good = counts >= min_rows
    n = np.maximum(counts, 1)[:, None]
    std = np.sqrt(np.maximum(squares / n - (sums / n) ** 2, 0.0))
    # Ticks with too few games take the nearest earlier tick that had enough:
    last = int(np.argmax(good))
    for t in range(n_ticks):
        if good[t]:
            last = t
        else:
            std[t] = std[last]
    return np.where(std > 0, std, np.nan)


def model_decoder(vae, device: torch.device) -> Decoder:
    """
    Wrap the model's decoder for :func:`path_metrics`.

    Parameters
    ----------
    vae : suEventGuidedVAE
        Model in eval mode.
    device : torch.device
        Its device.

    Returns
    -------
    Decoder
        Model-space values ``[N, T, C]`` of latents at game seconds.
    """

    @torch.no_grad()
    def decode(z: np.ndarray, seconds: np.ndarray, race: int) -> np.ndarray:
        zt = torch.as_tensor(np.asarray(z), dtype=torch.float32, device=device)
        times = torch.as_tensor(seconds, dtype=torch.float32, device=device)
        times = times[None].expand(len(zt), -1)
        races = torch.full((len(zt),), int(race), device=device)
        return vae.decode(zt, times, races).float().cpu().numpy()

    return decode


@dataclass
class PathSetting:
    """
    Where and for whom one path was charted.

    Parameters
    ----------
    anchor_s : float
        Anchor in game seconds.
    window_start_s : float
        Start of the moment's window (fixed anchors: 2 min before).
    race : int
        Race id of the analysed player (conditions the decoder).
    """

    anchor_s: float
    window_start_s: float
    race: int


def feedback_focus(features: tuple[str, ...] | list[str]) -> tuple[int, int]:
    """
    Distinct channels and times among a path's top-k feedback features.

    Parameters
    ----------
    features : tuple[str, ...] | list[str]
        Names ``t<mm:ss>_<channel>`` or ``next<mm:ss>_<channel>``.

    Returns
    -------
    tuple[int, int]
        Distinct channels, distinct times.
    """
    split = [name.split("_", 1) for name in features if "_" in name]
    return len({channel for _, channel in split}), len({time for time, _ in split})


def path_metrics(
    path_z: np.ndarray,
    p_curve: np.ndarray,
    setting: PathSetting,
    supervised_dim: int,
    latent_scale: np.ndarray,
    decoder: Decoder,
    spread: np.ndarray,
    channels: np.ndarray,
) -> tuple[dict[str, float], np.ndarray]:
    """
    Smoothness and focus of one path.

    Parameters
    ----------
    path_z : np.ndarray
        ``[n, D]`` full latents along the path.
    p_curve : np.ndarray
        ``[n]`` P(win) along it.
    setting : PathSetting
        Anchor, window and race.
    supervised_dim : int
        Supervised dims (the first ones of ``z``).
    latent_scale : np.ndarray
        ``[supervised_dim]`` training spread of each supervised dim.
    decoder : Decoder
        Model-space decoder.
    spread : np.ndarray
        ``[n_ticks, C]`` per-tick channel spread (:func:`scaled_tick_spread`).
    channels : np.ndarray
        Model-space channel indices measured (controllable advice channels).

    Returns
    -------
    tuple[dict[str, float], np.ndarray]
        The metrics, and the supervised move ``end - start``.
    """
    sup = np.asarray(path_z, dtype=float)[:, :supervised_dim]
    move = sup[-1] - sup[0]
    resampled = resample_by_arc(sup)
    steps = np.linalg.norm(np.diff(sup, axis=0), axis=1)
    out = {
        "tortuosity": tortuosity(sup),
        "turn_deg": mean_turn_deg(resampled),
        # Per saved step: jitter of small steps shows here, not in the shape.
        "turn_deg_raw": mean_turn_deg(sup),
        "step_cv": float(steps.std() / steps.mean()) if steps.mean() > 0 else np.nan,
        "half_gain_pos": half_gain_position(np.asarray(p_curve, dtype=float), sup),
        "latent_pr": participation_ratio(move),
        "latent_top3": top_share(move),
        "latent_pr_white": participation_ratio(move / latent_scale),
        "latent_top3_white": top_share(move / latent_scale),
    }
    # Every tick up to the anchor's, then the next (forecast) tick:
    last = anchor_loop(setting.anchor_s) // TICK_INTERVAL_LOOPS
    ticks = np.arange(1, last + 2)
    seconds = ticks * TICK_INTERVAL_LOOPS / GAME_LOOPS_PER_SECOND
    decoded = decoder(np.stack([path_z[0], path_z[-1]]), seconds, setting.race)
    # Every time is measured against the spread at the analysed moment: the
    # spread at its own time is tiny in the opening, where everyone is alike.
    anchor_spread = spread[min(last, len(spread) - 1)][channels]
    change = (decoded[1] - decoded[0])[:, channels] / anchor_spread
    change = np.nan_to_num(change, nan=0.0)
    forecast = change[-1]
    out |= {
        "stat_pr": participation_ratio(forecast),
        "stat_top3": top_share(forecast),
        "stat_over1": float((np.abs(forecast) > 1).sum()),
    }
    history, times = change[:-1], seconds[:-1]
    size = np.linalg.norm(history, axis=1)
    total = size.sum()
    if total > 0:
        inside = times >= setting.window_start_s
        out["window_share"] = float(size[inside].sum() / total)
        out["change_lag_s"] = float((size * (times[-1] - times)).sum() / total)
    else:
        out["window_share"] = out["change_lag_s"] = float("nan")
    return out, move


def add_personalisation(
    frame: pd.DataFrame, moves: np.ndarray, window_s: float = GROUP_WINDOW_S
) -> pd.DataFrame:
    """
    Add how personal each path's direction is.

    Parameters
    ----------
    frame : pd.DataFrame
        One run's paths: ``sample_idx, method, anchor_s, race, opponent_race``.
    moves : np.ndarray
        ``[len(frame), supervised_dim]`` supervised moves, rows as in ``frame``.
    window_s : float
        Width of the time buckets of the group direction, by default 120 s.

    Returns
    -------
    pd.DataFrame
        With ``cos_centroid`` (vs the centroid strategy's move for the same
        moment) and ``cos_group`` (vs the rest of the matchup and time bucket).
    """
    frame = frame.reset_index(drop=True).copy()
    centroid = {
        int(s): moves[i]
        for i, (s, m) in enumerate(zip(frame["sample_idx"], frame["method"]))
        if m == CENTROID
    }
    frame["cos_centroid"] = [
        cosine(moves[i], centroid[int(s)]) if int(s) in centroid else np.nan
        for i, s in enumerate(frame["sample_idx"])
    ]
    groups = (
        frame["race"].astype(str)
        + "|"
        + frame["opponent_race"].astype(str)
        + "|"
        + (frame["anchor_s"] // window_s).astype(int).astype(str)
    ).to_numpy()
    frame["cos_group"] = np.nan
    for method in frame["method"].unique():
        rows = np.flatnonzero(frame["method"].to_numpy() == method)
        frame.loc[rows, "cos_group"] = group_cosine(moves[rows], groups[rows])
    return frame


def _interval(values: np.ndarray) -> tuple[float, float]:
    """
    Return the 95% percentile interval, ignoring NaN.

    Parameters
    ----------
    values : np.ndarray
        Bootstrap values.

    Returns
    -------
    tuple[float, float]
        Low and high.
    """
    if not np.isfinite(values).any():
        return float("nan"), float("nan")
    low, high = np.nanquantile(values, [0.025, 0.975])
    return float(low), float(high)


@dataclass
class OutcomeLink:
    """
    One metric's relation to the real-outcome alignment coefficient.

    Parameters
    ----------
    thirds : pd.DataFrame
        Per third of the metric: ``third, n, metric_low, metric_high, coef,
        coef_low, coef_high``.
    interaction : dict
        ``n, n_games, coef, coef_low, coef_high`` of ``align * m``.
    boot : np.ndarray
        Bootstrap values of the interaction coefficient.
    """

    thirds: pd.DataFrame
    interaction: dict
    boot: np.ndarray


def outcome_link(
    frame: pd.DataFrame,
    metric: str,
    rng: np.random.Generator,
    n_boot: int,
    min_rows: int = MIN_OUTCOME_ROWS,
) -> OutcomeLink | None:
    """
    Relate a path metric to how well its advice predicts real wins.

    Parameters
    ----------
    frame : pd.DataFrame
        Rows with ``game, won, logit_p, align`` and the metric.
    metric : str
        Metric column.
    rng : np.random.Generator
        Source of the bootstrap.
    n_boot : int
        Resamples of games.
    min_rows : int
        Fewest usable rows, by default 150.

    Returns
    -------
    OutcomeLink | None
        None when too few rows or the metric does not vary.
    """
    data = frame.dropna(subset=["align", "logit_p", metric]).reset_index(drop=True)
    values = data[metric].to_numpy(float)
    if len(data) < min_rows or values.std() < 1e-9:
        return None
    third = pd.qcut(data[metric].rank(method="first"), 3, labels=False).to_numpy()
    m = (values - values.mean()) / values.std()
    y = data["won"].to_numpy(float)
    align = data["align"].to_numpy(float)
    logit_p = data["logit_p"].to_numpy(float)
    by_third = np.column_stack([logit_p, align])
    with_interaction = np.column_stack([logit_p, align, m, align * m])

    def fit(rows: np.ndarray) -> list[float]:
        coefs = []
        for k in range(3):
            part = rows[third[rows] == k]
            coefs.append(float(fit_logistic(by_third[part], y[part])[2]))
        coefs.append(float(fit_logistic(with_interaction[rows], y[rows])[4]))
        return coefs

    estimate = fit(np.arange(len(data)))
    games = data["game"].to_numpy()
    boots = np.array([fit(resample_games(games, rng)) for _ in range(n_boot)])
    thirds = []
    for k in range(3):
        low, high = _interval(boots[:, k])
        inside = values[third == k]
        thirds.append(
            {
                "third": ("low", "mid", "high")[k],
                "n": int((third == k).sum()),
                "metric_low": float(inside.min()),
                "metric_high": float(inside.max()),
                "coef": estimate[k],
                "coef_low": low,
                "coef_high": high,
            }
        )
    low, high = _interval(boots[:, 3])
    interaction = {
        "n": len(data),
        "n_games": len(np.unique(games)),
        "coef": estimate[3],
        "coef_low": low,
        "coef_high": high,
    }
    return OutcomeLink(pd.DataFrame(thirds), interaction, boots[:, 3])


def one_sided_p(boot: np.ndarray, sign: int) -> float:
    """
    Bootstrap p-value that a coefficient has the stated sign.

    Parameters
    ----------
    boot : np.ndarray
        Bootstrap values of the coefficient.
    sign : int
        +1 (hypothesis: positive) or -1 (negative).

    Returns
    -------
    float
        ``(1 + #{sign * b <= 0}) / (1 + n)``.
    """
    values = boot[np.isfinite(boot)]
    return float((1 + (sign * values <= 0).sum()) / (1 + len(values)))


def holm(p_values: list[float]) -> list[float]:
    """
    Holm-adjust p-values.

    Parameters
    ----------
    p_values : list[float]
        Raw p-values.

    Returns
    -------
    list[float]
        Adjusted, in the input order.
    """
    n = len(p_values)
    order = np.argsort(p_values, kind="stable")
    adjusted = np.empty(n)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (n - rank) * p_values[i]))
        adjusted[i] = running
    return adjusted.tolist()


def read_hypotheses(
    path: Path, allowed: tuple[str, ...] = OUTCOME_METRICS
) -> list[dict]:
    """
    Read the frozen hypotheses of the held-out test.

    Parameters
    ----------
    path : Path
        JSON ``{"hypotheses": [{"method", "metric", "sign"}, ...]}``; ``sign``
        is ``"+"`` or ``"-"`` (the expected sign of the tested quantity).
    allowed : tuple[str, ...]
        Metrics the reading command can test; by default the path-geometry
        outcome metrics.

    Returns
    -------
    list[dict]
        ``method, metric, sign`` (``sign`` as +1 or -1).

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
        if entry.get("metric") not in allowed:
            raise ValueError(f"unknown metric in {entry}; choose from {allowed}")
        if entry.get("sign") not in ("+", "-") or not entry.get("method"):
            raise ValueError(f"{entry} needs a method and a sign '+' or '-'")
        out.append(
            {
                "method": entry["method"],
                "metric": entry["metric"],
                "sign": 1 if entry["sign"] == "+" else -1,
            }
        )
    return out


def frozen_record(path: Path) -> dict:
    """
    Check that a file is committed unchanged and return its commit.

    The commit time is the record that the hypotheses were fixed before the
    held-out outputs (written once) existed.

    Parameters
    ----------
    path : Path
        The hypotheses file.

    Returns
    -------
    dict
        ``commit`` and ``committed`` (ISO time).

    Raises
    ------
    ValueError
        If the file is untracked or differs from the last commit.
    """
    folder, name = path.resolve().parent, path.name

    def git(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["git", *args], cwd=folder, capture_output=True, text=True, check=False
        )

    if git("ls-files", "--error-unmatch", name).returncode != 0:
        raise ValueError(f"{path} is not committed; commit it before the held-out run")
    if git("status", "--porcelain", "--", name).stdout.strip():
        raise ValueError(f"{path} differs from its last commit")
    log = git("log", "-1", "--format=%H|%cI", "--", name).stdout.strip()
    commit, committed = log.split("|")
    return {"commit": commit, "committed": committed}
