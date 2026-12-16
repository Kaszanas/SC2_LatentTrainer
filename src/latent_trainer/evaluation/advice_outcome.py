"""
Test whether advice predicts real wins (V1, the 5c criterion "B beats A").

Every other check of the feedback scores it with the model's own P(win). Here
the grader is the real game result. At an anchor time ``t`` each advice
source gives a direction over the advice stat channels; the player's *actual*
change over ``(t, t + window]`` is read from the raw cache, and the two are
compared by cosine alignment after scaling each channel by the training
players' spread of that change (same time, same matchup). Then::

    win ~ calibrated own logit at t + alignment

tells whether players who happened to move the way the advice points won more
often than equally placed players who did not. Sources:

* **A, population:** training winners' median change minus losers', same
  time and matchup (the same for everyone in that cell);
* **B, matched:** the same over the ``k`` training sides closest to the
  player's situation (own and opponent supervised dims);
* **strategies:** the decoded difference between a path's end and start at
  the next tick (the only forward query the decoder was trained on).

The shuffled null gives each player the advice of another game's player at
the same time and matchup; own advice must beat it. Confidence intervals
resample games (both players of a game share its outcome).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from latent_trainer.features.event_transform import TICK_INTERVAL_LOOPS
from latent_trainer.features.perception_action_cycle import GAME_LOOPS_PER_SECOND
from latent_trainer.features.type import EventSplit
from latent_trainer.paths.adapter import anchor_loop
from latent_trainer.paths.latents import TickLatents
from latent_trainer.paths.neighbours import StateCache, pair_state, window_stats

# Channels that record how fights went (kills and losses), not a choice:
FIGHT_RESULT_WORDS = ("Killed", "Lost")
WINDOW_S = 120.0
K = 100
MIN_GROUP = 10
N_BOOT = 500
N_FOLDS = 5


def is_controllable(name: str) -> bool:
    """
    Tell whether a stat channel is something a player chooses.

    Parameters
    ----------
    name : str
        Stat channel name.

    Returns
    -------
    bool
        False for kill and loss totals, which follow from how fights went.
    """
    return not any(word in name for word in FIGHT_RESULT_WORDS)


def _loop(seconds: float) -> int:
    """
    Return the game loop of a game second.

    Parameters
    ----------
    seconds : float
        Game seconds.

    Returns
    -------
    int
        Game loop.
    """
    return round(seconds * GAME_LOOPS_PER_SECOND)


@dataclass
class Population:
    """
    Training player sides at one anchor whose games run through the window.

    Parameters
    ----------
    race, opponent : np.ndarray
        Race names of the side and its opponent.
    won : np.ndarray
        Whether the side won (bool).
    state : np.ndarray
        ``[n, 2 * supervised_dim]`` situation at the anchor (own, opponent).
    change : np.ndarray
        ``[n, C]`` raw change of the analysed channels over the window.
    """

    race: np.ndarray
    opponent: np.ndarray
    won: np.ndarray
    state: np.ndarray
    change: np.ndarray

    def cell(self, race: str, opponent: str) -> np.ndarray:
        """
        Return the mask of one matchup.

        Parameters
        ----------
        race, opponent : str
            Race of the side and of its opponent.

        Returns
        -------
        np.ndarray
            Bool mask.
        """
        return (self.race == race) & (self.opponent == opponent)


def running_rows(
    cache: StateCache, anchor_s: float, window_s: float
) -> tuple[np.ndarray, np.ndarray]:
    """
    Rows at the anchor of the games that still run at the window's end.

    Parameters
    ----------
    cache : StateCache
        States of an export.
    anchor_s, window_s : float
        Anchor and window length in seconds.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Rows at the anchor and their replay indices.
    """
    start, end = cache.at(anchor_s), cache.at(anchor_s + window_s)
    keep = np.isin(start.games, end.games)
    return start.rows[keep], start.games[keep]


def future_change(
    split: EventSplit,
    games: np.ndarray,
    players: np.ndarray,
    anchor_s: float,
    window_s: float,
    channels: np.ndarray,
) -> np.ndarray:
    """
    Each side's raw change of the analysed channels over ``(t, t + window]``.

    Parameters
    ----------
    split : EventSplit
        Raw cache split.
    games, players : np.ndarray
        Replay index and player of each side.
    anchor_s, window_s : float
        Anchor and window length in seconds.
    channels : np.ndarray
        Raw channel indices analysed.

    Returns
    -------
    np.ndarray
        ``[n, len(channels)]``: the value at the window's end minus the value
        at the anchor's tick (the last state the model saw).
    """
    start, end = anchor_loop(anchor_s), _loop(anchor_s + window_s)
    if len(games) == 0:
        return np.empty((0, len(channels)))
    return np.stack(
        [
            window_stats(split, int(g), int(p), start, end)[channels]
            for g, p in zip(games, players)
        ]
    )


def build_population(
    latents: TickLatents,
    cache: StateCache,
    split: EventSplit,
    anchor_s: float,
    window_s: float,
    channels: np.ndarray,
) -> Population:
    """
    Collect every training side at an anchor with its outcome and change.

    Parameters
    ----------
    latents : TickLatents
        Training export.
    cache : StateCache
        Its state cache.
    split : EventSplit
        Training raw split.
    anchor_s, window_s : float
        Anchor and window length in seconds.
    channels : np.ndarray
        Raw channel indices analysed.

    Returns
    -------
    Population
        Both sides of every game running through the window.
    """
    rows, games = running_rows(cache, anchor_s, window_s)
    meta = latents.meta
    label = meta["label"].to_numpy()[rows]
    races = [meta[f"race_{p}"].to_numpy()[rows] for p in (0, 1)]
    parts = []
    for side in (0, 1):
        players = np.full(len(rows), side)
        parts.append(
            (
                races[side],
                races[1 - side],
                label == 1 - side,
                pair_state(latents, rows, players),
                future_change(split, games, players, anchor_s, window_s, channels),
            )
        )
    race, opponent, won, state, change = (
        np.concatenate(column) for column in zip(*parts)
    )
    return Population(
        race=race, opponent=opponent, won=won.astype(bool), state=state, change=change
    )


def winner_gap(change: np.ndarray, won: np.ndarray, min_group: int) -> np.ndarray:
    """
    Winners' median change minus losers', per channel.

    Parameters
    ----------
    change : np.ndarray
        ``[n, C]`` changes.
    won : np.ndarray
        Outcome per row.
    min_group : int
        Fewest winners and losers to answer.

    Returns
    -------
    np.ndarray
        ``[C]``; all NaN when a group is too small.
    """
    if won.sum() < min_group or (~won).sum() < min_group:
        return np.full(change.shape[1], np.nan)
    return np.nanmedian(change[won], axis=0) - np.nanmedian(change[~won], axis=0)


def matched_rows(
    population: Population, cell: np.ndarray, query: np.ndarray, k: int
) -> np.ndarray:
    """
    Return the ``k`` training sides of a matchup closest to a situation.

    Parameters
    ----------
    population : Population
        Training sides at the anchor.
    cell : np.ndarray
        Mask of the matchup.
    query : np.ndarray
        ``[2 * supervised_dim]`` situation.
    k : int
        Neighbours.

    Returns
    -------
    np.ndarray
        Row indices into the population, nearest first.
    """
    candidates = np.flatnonzero(cell)
    distance = np.linalg.norm(population.state[candidates] - query, axis=1)
    return candidates[np.argsort(distance, kind="stable")[:k]]


def channel_scale(change: np.ndarray) -> np.ndarray:
    """
    Spread of each channel's change; NaN where nobody differs.

    Parameters
    ----------
    change : np.ndarray
        ``[n, C]`` changes of the matchup's training sides.

    Returns
    -------
    np.ndarray
        ``[C]`` standard deviations, NaN when zero or undefined.
    """
    if len(change) < 2:
        return np.full(change.shape[1], np.nan)
    scale = np.nanstd(change, axis=0)
    return np.where(scale > 0, scale, np.nan)


def alignment(observed: np.ndarray, advice: np.ndarray, scale: np.ndarray) -> float:
    """
    Cosine between what a player did and what the advice says, in scaled units.

    Parameters
    ----------
    observed, advice, scale : np.ndarray
        ``[C]`` raw change, raw advice direction and channel scale.

    Returns
    -------
    float
        In ``[-1, 1]``; NaN when either vector is zero or nothing is usable.
    """
    use = np.isfinite(observed) & np.isfinite(advice) & np.isfinite(scale)
    if not use.any():
        return float("nan")
    a, b = observed[use] / scale[use], advice[use] / scale[use]
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / norm) if norm > 0 else float("nan")


@torch.no_grad()
def decode_next(vae, z: np.ndarray, anchor_s: float, race: int) -> np.ndarray:
    """
    Decode latents at the tick after the anchor, in raw units.

    Parameters
    ----------
    vae : suEventGuidedVAE
        Model in eval mode.
    z : np.ndarray
        ``[N, D]`` full latents.
    anchor_s : float
        Anchor in seconds.
    race : int
        Race id of the player.

    Returns
    -------
    np.ndarray
        ``[N, C_kept]`` raw values at ``anchor tick + 1``.
    """
    device = next(vae.parameters()).device
    zt = torch.as_tensor(np.asarray(z), dtype=torch.float32, device=device)
    seconds = (anchor_loop(anchor_s) + TICK_INTERVAL_LOOPS) / GAME_LOOPS_PER_SECOND
    times = torch.full((len(zt), 1), seconds, device=device)
    races = torch.full((len(zt),), int(race), device=device)
    scaled = vae.decode(zt, times, races)
    return vae.transform.inverse(scaled)[:, 0].double().cpu().numpy()


def shuffled_partner(
    groups: np.ndarray, games: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """
    Pick, for each row, a row of another game in the same group.

    Parameters
    ----------
    groups : np.ndarray
        Group key per row (time and matchup).
    games : np.ndarray
        Game per row.
    rng : np.random.Generator
        Source of the draw.

    Returns
    -------
    np.ndarray
        Partner row index; -1 when the group has no other game.
    """
    partner = np.full(len(groups), -1)
    for key in pd.unique(groups):
        members = np.flatnonzero(groups == key)
        for i in members:
            others = members[games[members] != games[i]]
            if len(others):
                partner[i] = rng.choice(others)
    return partner


def fit_logistic(x: np.ndarray, y: np.ndarray, ridge: float = 1e-6) -> np.ndarray:
    """
    Fit a logistic regression with an intercept by Newton steps.

    Parameters
    ----------
    x : np.ndarray
        ``[n, p]`` predictors.
    y : np.ndarray
        ``[n]`` 0/1 outcomes.
    ridge : float
        Tiny ridge for stability, by default 1e-6.

    Returns
    -------
    np.ndarray
        ``[p + 1]`` coefficients, intercept first.
    """
    design = np.column_stack([np.ones(len(x)), x])
    beta = np.zeros(design.shape[1])
    for _ in range(50):
        p = 1.0 / (1.0 + np.exp(-np.clip(design @ beta, -30, 30)))
        w = p * (1 - p)
        hessian = design.T @ (design * w[:, None]) + ridge * np.eye(len(beta))
        step = np.linalg.solve(hessian, design.T @ (y - p) - ridge * beta)
        beta += step
        if np.abs(step).max() < 1e-8:
            break
    return beta


def _cross_fit(
    frame: pd.DataFrame, columns: list[str], folds: np.ndarray
) -> np.ndarray:
    """
    Out-of-fold predicted logits of ``won`` on some columns.

    Parameters
    ----------
    frame : pd.DataFrame
        Rows with ``won`` and the columns.
    columns : list[str]
        Predictors.
    folds : np.ndarray
        Fold per row (by game).

    Returns
    -------
    np.ndarray
        Logit per row.
    """
    out = np.zeros(len(frame))
    x, y = frame[columns].to_numpy(float), frame["won"].to_numpy(float)
    for fold in np.unique(folds):
        test = folds == fold
        beta = fit_logistic(x[~test], y[~test])
        out[test] = beta[0] + x[test] @ beta[1:]
    return out


def resample_games(games: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """
    Row indices of a bootstrap sample of games.

    Parameters
    ----------
    games : np.ndarray
        Game per row.
    rng : np.random.Generator
        Source of the draw.

    Returns
    -------
    np.ndarray
        Rows of the resampled games; a game drawn twice brings all its rows
        twice.
    """
    unique, inverse = np.unique(games, return_inverse=True)
    order = np.argsort(inverse, kind="stable")
    bounds = np.searchsorted(inverse[order], np.arange(len(unique) + 1))
    drawn = rng.integers(0, len(unique), len(unique))
    return np.concatenate([order[bounds[i] : bounds[i + 1]] for i in drawn])


def _interval(values: list[float]) -> tuple[float, float]:
    """
    Return the 95% percentile interval.

    Parameters
    ----------
    values : list[float]
        Bootstrap values.

    Returns
    -------
    tuple[float, float]
        Low and high.
    """
    low, high = np.nanquantile(values, [0.025, 0.975])
    return float(low), float(high)


def evaluate_source(
    frame: pd.DataFrame,
    own: str,
    shuffled: str | None,
    rng: np.random.Generator,
    n_boot: int = N_BOOT,
) -> dict:
    """
    Score one advice source against real outcomes.

    Parameters
    ----------
    frame : pd.DataFrame
        Rows with ``game, won, logit_p`` and the alignment columns.
    own : str
        Column of the player's own advice alignment.
    shuffled : str | None
        Column of the shuffled-null alignment, if any.
    rng : np.random.Generator
        Source of the bootstrap and folds.
    n_boot : int
        Bootstrap resamples of games, by default 500.

    Returns
    -------
    dict
        ``n, n_games, mean_alignment, coef`` (per unit alignment, adjusted for
        ``logit_p``) with its interval, ``auc_base, auc_with, delta_auc`` (out
        of fold) with its interval, and with a null: ``coef_shuffled`` and
        ``coef_minus_shuffled`` with its interval.
    """
    columns = [own] + ([shuffled] if shuffled else [])
    data = frame.dropna(subset=columns).reset_index(drop=True)
    games = data["game"].to_numpy()
    y = data["won"].to_numpy(float)
    unique = np.unique(games)
    fold_of = dict(zip(unique, rng.permutation(len(unique)) % N_FOLDS))
    folds = np.array([fold_of[g] for g in games])
    base = _cross_fit(data, ["logit_p"], folds)
    with_own = _cross_fit(data, ["logit_p", own], folds)

    def coefs(rows: np.ndarray) -> tuple[float, float]:
        part = data.iloc[rows]
        target = part["won"].to_numpy(float)
        c_own = fit_logistic(part[["logit_p", own]].to_numpy(float), target)[2]
        if not shuffled:
            return float(c_own), float("nan")
        c_null = fit_logistic(part[["logit_p", shuffled]].to_numpy(float), target)[2]
        return float(c_own), float(c_null)

    coef, coef_null = coefs(np.arange(len(data)))
    boots, deltas = [], []
    for _ in range(n_boot):
        rows = resample_games(games, rng)
        boots.append(coefs(rows))
        if len(np.unique(y[rows])) == 2:
            deltas.append(
                roc_auc_score(y[rows], with_own[rows])
                - roc_auc_score(y[rows], base[rows])
            )
    own_boot = [b[0] for b in boots]
    out = {
        "n": len(data),
        "n_games": len(unique),
        "mean_alignment": float(data[own].mean()),
        "coef": coef,
        "coef_low": _interval(own_boot)[0],
        "coef_high": _interval(own_boot)[1],
        "auc_base": float(roc_auc_score(y, base)),
        "auc_with": float(roc_auc_score(y, with_own)),
    }
    out["delta_auc"] = out["auc_with"] - out["auc_base"]
    out["delta_auc_low"], out["delta_auc_high"] = _interval(deltas)
    if shuffled:
        diff = [b[0] - b[1] for b in boots]
        out["coef_shuffled"] = coef_null
        out["coef_minus_shuffled"] = coef - coef_null
        low, high = _interval(diff)
        out["coef_minus_shuffled_low"], out["coef_minus_shuffled_high"] = low, high
    return out


def compare_sources(
    frame: pd.DataFrame,
    first: str,
    second: str,
    rng: np.random.Generator,
    n_boot: int = N_BOOT,
    keep_boot: bool = False,
) -> dict:
    """
    Paired comparison of two sources' alignment coefficients.

    Parameters
    ----------
    frame : pd.DataFrame
        Rows with ``game, won, logit_p`` and both columns.
    first, second : str
        Alignment columns; the difference is first minus second.
    rng : np.random.Generator
        Source of the bootstrap.
    n_boot : int
        Bootstrap resamples of games, by default 500.
    keep_boot : bool
        Also return the bootstrap differences (``boot``), by default False.

    Returns
    -------
    dict
        ``n, diff`` and its 95% interval; with ``keep_boot``, ``boot``.
    """
    data = frame.dropna(subset=[first, second]).reset_index(drop=True)
    games = data["game"].to_numpy()

    def diff(rows: np.ndarray) -> float:
        part = data.iloc[rows]
        target = part["won"].to_numpy(float)
        a = fit_logistic(part[["logit_p", first]].to_numpy(float), target)[2]
        b = fit_logistic(part[["logit_p", second]].to_numpy(float), target)[2]
        return float(a - b)

    boots = [diff(resample_games(games, rng)) for _ in range(n_boot)]
    low, high = _interval(boots)
    out = {
        "n": len(data),
        "diff": diff(np.arange(len(data))),
        "low": low,
        "high": high,
    }
    if keep_boot:
        out["boot"] = np.array(boots)
    return out


def tercile_table(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    """
    Win rate by alignment tercile within terciles of the starting chance.

    Parameters
    ----------
    frame : pd.DataFrame
        Rows with ``won, logit_p`` and the column.
    column : str
        Alignment column.

    Returns
    -------
    pd.DataFrame
        ``p_tercile, alignment_tercile, n, win_rate``.
    """
    data = frame.dropna(subset=[column]).copy()
    labels = ["low", "mid", "high"]
    data["p_tercile"] = pd.qcut(data["logit_p"].rank(method="first"), 3, labels=labels)
    data["alignment_tercile"] = data.groupby("p_tercile", observed=True)[
        column
    ].transform(lambda s: pd.qcut(s.rank(method="first"), 3, labels=labels))
    return (
        data.groupby(["p_tercile", "alignment_tercile"], observed=True)["won"]
        .agg(n="size", win_rate="mean")
        .reset_index()
    )


def advise_states(
    states: pd.DataFrame,
    val: TickLatents,
    val_split: EventSplit,
    population_at: Callable[[float], Population],
    channels: np.ndarray,
    window_s: float,
    k: int = K,
    min_group: int = MIN_GROUP,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """
    Observed change and A/B advice for validation player-states.

    Parameters
    ----------
    states : pd.DataFrame
        One row per player-state: ``anchor_s, row, game, player``.
    val : TickLatents
        Validation export.
    val_split : EventSplit
        Validation raw split.
    population_at : Callable[[float], Population]
        Training population at an anchor (memoised by the caller).
    channels : np.ndarray
        Raw channel indices analysed.
    window_s : float
        Window length in seconds.
    k : int
        Matched neighbours, by default 100.
    min_group : int
        Fewest winners and losers among the compared sides, by default 10.

    Returns
    -------
    tuple[pd.DataFrame, dict[str, np.ndarray]]
        The states with ``race, opponent``; and arrays ``observed, scale, A,
        B`` of shape ``[n, len(channels)]`` (NaN rows where the matchup has
        no training sides).
    """
    meta = val.meta
    n = len(states)
    arrays = {
        name: np.full((n, len(channels)), np.nan)
        for name in ("observed", "scale", "A", "B")
    }
    races, opponents = [], []
    for i, state in enumerate(states.itertuples()):
        row, player = int(state.row), int(state.player)
        race = meta.at[row, f"race_{player}"]
        opponent = meta.at[row, f"race_{1 - player}"]
        races.append(race)
        opponents.append(opponent)
        population = population_at(float(state.anchor_s))
        cell = population.cell(race, opponent)
        if not cell.any():
            continue
        arrays["observed"][i] = future_change(
            val_split,
            np.array([state.game]),
            np.array([player]),
            float(state.anchor_s),
            window_s,
            channels,
        )[0]
        arrays["scale"][i] = channel_scale(population.change[cell])
        arrays["A"][i] = winner_gap(
            population.change[cell], population.won[cell], min_group
        )
        query = pair_state(val, np.array([row]), np.array([player]))[0]
        near = matched_rows(population, cell, query, k)
        arrays["B"][i] = winner_gap(
            population.change[near], population.won[near], min_group
        )
    return states.assign(race=races, opponent=opponents), arrays


def plot_coefficients(summary: pd.DataFrame):
    """
    Alignment coefficient per source, own advice vs the shuffled null.

    Parameters
    ----------
    summary : pd.DataFrame
        Rows of :func:`evaluate_source` with ``anchor_set`` and ``source``.

    Returns
    -------
    matplotlib.figure.Figure
        One panel per anchor set; dots with 95% intervals, hollow dots for
        the shuffled null.
    """
    import matplotlib.pyplot as plt

    from latent_trainer.analysis.eda import style

    sets = list(dict.fromkeys(summary["anchor_set"]))
    fig, axes = plt.subplots(
        1,
        len(sets),
        figsize=style.figure_size("double", 0.35),
        sharex=True,
        squeeze=False,
    )
    for ax, name in zip(axes[0], sets):
        part = summary[summary["anchor_set"] == name].reset_index(drop=True)
        y = np.arange(len(part))[::-1]
        ax.errorbar(
            part["coef"],
            y,
            xerr=[part["coef"] - part["coef_low"], part["coef_high"] - part["coef"]],
            fmt="o",
            color=style.NEUTRAL_COLOR,
            ms=4,
            lw=1,
            label="own advice",
        )
        if "coef_shuffled" in part:
            ax.plot(
                part["coef_shuffled"],
                y,
                "o",
                mfc="none",
                color=style.INK_SECONDARY,
                ms=4,
                label="shuffled advice",
            )
        ax.axvline(0, color=style.INK_SECONDARY, lw=0.5, linestyle=":")
        ax.set_yticks(y, part["source"])
        ax.set_title(name, fontsize="medium")
        ax.set_xlabel("log-odds of winning per unit alignment")
    axes[0][0].legend(loc="lower center", bbox_to_anchor=(0.5, -0.55), ncol=2)
    fig.tight_layout()
    return fig
