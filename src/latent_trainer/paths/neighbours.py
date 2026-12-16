"""
Compare a moment with matched players who held on or dropped.

For a moment (a window where a validation player lost ground), the situation
at the window's start is matched against training games: the ``k`` player
sides of the same matchup whose two latents (own and opponent supervised
dims) are closest at the same game time, among games that run to the
window's end. Each neighbour's own calibrated win chance over the same span
says whether they **held on** (did not lose ground) or **dropped** (lost at
least ``delta``). What the two groups did in the window is read from the raw
cache, never from the model: the change of every stat channel and the count
of units started, finished and lost. The player's own values are placed
against both groups.

The model only chooses who is comparable; the comparison itself is
model-free, so it is a check on the model's attribution of the drop (Part A).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from latent_trainer.features.perception_action_cycle import GAME_LOOPS_PER_SECOND
from latent_trainer.features.type import EventSplit
from latent_trainer.paths.latents import TickLatents, at_cutoff

DEFAULT_K = 100
MIN_GROUP = 10
DELTA = 0.10
N_BOOT = 200
# Event kinds compared, by event type name:
EVENT_KINDS: dict[str, tuple[str, ...]] = {
    "started": ("UnitInit", "Upgrade"),
    "finished": ("UnitBorn",),
    "lost": ("UnitDied",),
}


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
class States:
    """
    Every game's state at one game time (the crop rule of ``at_cutoff``).

    Parameters
    ----------
    rows : np.ndarray
        Row of each game's state in the latents.
    games : np.ndarray
        Replay index of each game.
    """

    rows: np.ndarray
    games: np.ndarray


class StateCache:
    """
    Memoise ``at_cutoff`` per game time (many moments share a tick).

    Parameters
    ----------
    latents : TickLatents
        Exported latents of one split.
    """

    def __init__(self, latents: TickLatents) -> None:
        self.latents = latents
        self._cache: dict[int, States] = {}

    def at(self, seconds: float) -> States:
        """
        Return every game's state at a game time.

        Parameters
        ----------
        seconds : float
            Game seconds.

        Returns
        -------
        States
            Rows and replay indices of the games running then.
        """
        key = _loop(seconds)
        if key not in self._cache:
            rows = at_cutoff(self.latents.meta, seconds)
            games = self.latents.meta["game"].to_numpy()[rows]
            self._cache[key] = States(rows=rows, games=games)
        return self._cache[key]


def own_p_win(
    latents: TickLatents, rows: np.ndarray, player: np.ndarray, temperature: float
) -> np.ndarray:
    """
    Each player's own calibrated win chance at given rows.

    Parameters
    ----------
    latents : TickLatents
        Exported latents.
    rows : np.ndarray
        Rows.
    player : np.ndarray
        Player index per row.
    temperature : float
        Calibration temperature.

    Returns
    -------
    np.ndarray
        ``sigmoid(sign * logit / temperature)``; the exported logit is
        "player 0 wins".
    """
    logit = latents.meta["logit"].to_numpy()[rows]
    sign = np.where(np.asarray(player) == 0, 1.0, -1.0)
    return 1.0 / (1.0 + np.exp(-sign * logit / temperature))


def pair_state(
    latents: TickLatents, rows: np.ndarray, player: np.ndarray
) -> np.ndarray:
    """
    Concatenate own and opponent supervised dims: the situation being matched.

    Parameters
    ----------
    latents : TickLatents
        Exported latents.
    rows : np.ndarray
        Rows.
    player : np.ndarray
        The side whose view it is, per row.

    Returns
    -------
    np.ndarray
        ``[len(rows), 2 * supervised_dim]``.
    """
    sup = latents.supervised_dim
    own = latents.mu[rows, player, :sup]
    other = latents.mu[rows, 1 - player, :sup]
    return np.concatenate([own, other], axis=1)


def _races(latents: TickLatents, rows: np.ndarray) -> np.ndarray:
    """
    Race names of both players at given rows.

    Parameters
    ----------
    latents : TickLatents
        Exported latents.
    rows : np.ndarray
        Rows.

    Returns
    -------
    np.ndarray
        ``[len(rows), 2]`` of race names.
    """
    meta = latents.meta
    return np.stack([meta[f"race_{p}"].to_numpy()[rows] for p in (0, 1)], axis=1)


def find_neighbours(
    train: TickLatents,
    cache: StateCache,
    query: np.ndarray,
    race: str,
    opponent_race: str,
    start_s: float,
    end_s: float,
    k: int,
) -> pd.DataFrame:
    """
    Find the ``k`` training player sides closest to a situation.

    Parameters
    ----------
    train : TickLatents
        Exported training latents.
    cache : StateCache
        States of the training latents.
    query : np.ndarray
        The analysed situation, ``[2 * supervised_dim]`` (own, opponent).
    race, opponent_race : str
        Race names of the analysed player and their opponent.
    start_s, end_s : float
        The moment's window.
    k : int
        Neighbours.

    Returns
    -------
    pd.DataFrame
        ``game, player, distance, start_row, end_row``: the matched sides
        (same races, game running to ``end_s``), nearest first.
    """
    start, end = cache.at(start_s), cache.at(end_s)
    keep = np.isin(start.games, end.games)
    rows, games = start.rows[keep], start.games[keep]
    races = _races(train, rows)
    end_row = dict(zip(end.games.tolist(), end.rows.tolist()))
    parts = []
    for side in (0, 1):
        match = (races[:, side] == race) & (races[:, 1 - side] == opponent_race)
        if not match.any():
            continue
        side_rows = rows[match]
        state = pair_state(train, side_rows, np.full(len(side_rows), side))
        parts.append(
            pd.DataFrame(
                {
                    "game": games[match],
                    "player": side,
                    "distance": np.linalg.norm(state - query, axis=1),
                    "start_row": side_rows,
                    "end_row": [end_row[g] for g in games[match].tolist()],
                }
            )
        )
    columns = ["game", "player", "distance", "start_row", "end_row"]
    if not parts:
        return pd.DataFrame(columns=columns)
    found = pd.concat(parts, ignore_index=True)
    return found.nsmallest(k, "distance").reset_index(drop=True)


def window_stats(
    split: EventSplit, game: int, player: int, start_loop: int, end_loop: int
) -> np.ndarray:
    """
    Change of every raw stat channel of one player over a window.

    Parameters
    ----------
    split : EventSplit
        Split holding the game.
    game : int
        Replay index in the split.
    player : int
        Player index.
    start_loop, end_loop : int
        Window; each value is the player's last tick at or before the loop.

    Returns
    -------
    np.ndarray
        ``[C]`` raw change (end minus start); NaN when the player has no tick
        at or before the start.
    """
    stream = 2 * game + player
    first = int(split.stat_offsets[stream])
    last = int(split.stat_offsets[stream + 1])
    loops = split.stat_loops[first:last].numpy()
    values = split.stat_values[first:last].numpy().astype(np.float64)
    at = np.searchsorted(loops, [start_loop, end_loop], side="right") - 1
    if at[0] < 0:
        return np.full(values.shape[1], np.nan)
    return values[at[1]] - values[at[0]]


def window_events(
    split: EventSplit,
    game: int,
    player: int,
    start_loop: int,
    end_loop: int,
    kind_types: dict[str, np.ndarray],
) -> dict[tuple[str, int], int]:
    """
    Count one player's events in a window, by kind and unit.

    Parameters
    ----------
    split : EventSplit
        Split holding the game.
    game : int
        Replay index in the split.
    player : int
        Player index.
    start_loop, end_loop : int
        Window ``(start, end]`` in loops.
    kind_types : dict[str, np.ndarray]
        Event type ids of each kind (see ``EVENT_KINDS``).

    Returns
    -------
    dict[tuple[str, int], int]
        ``(kind, unit id)`` to count.
    """
    stream = 2 * game + player
    first = int(split.evt_offsets[stream])
    last = int(split.evt_offsets[stream + 1])
    loops = split.evt_loops[first:last].numpy()
    inside = (loops > start_loop) & (loops <= end_loop)
    types = split.evt_type[first:last].numpy()[inside]
    units = split.evt_unit[first:last].numpy()[inside]
    counts: dict[tuple[str, int], int] = {}
    for kind, ids in kind_types.items():
        chosen = units[np.isin(types, ids)]
        for unit, n in zip(*np.unique(chosen, return_counts=True)):
            counts[(kind, int(unit))] = int(n)
    return counts


def _median_gap(
    held: np.ndarray, dropped: np.ndarray, rng: np.random.Generator
) -> tuple[float, float, float]:
    """
    Difference of medians (held minus dropped) with a bootstrap interval.

    Parameters
    ----------
    held, dropped : np.ndarray
        Values of the two groups.
    rng : np.random.Generator
        Source of the resamples.

    Returns
    -------
    tuple[float, float, float]
        The difference and its 95% interval.
    """
    gap = float(np.median(held) - np.median(dropped))
    boots = [
        np.median(rng.choice(held, len(held)))
        - np.median(rng.choice(dropped, len(dropped)))
        for _ in range(N_BOOT)
    ]
    low, high = np.quantile(boots, [0.025, 0.975])
    return gap, float(low), float(high)


def compare_groups(
    names: list[str],
    held: np.ndarray,
    dropped: np.ndarray,
    player: np.ndarray,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """
    Place the player's values against those who held on and those who dropped.

    Parameters
    ----------
    names : list[str]
        Item names (columns).
    held, dropped : np.ndarray
        ``[n, items]`` values of each group.
    player : np.ndarray
        ``[items]`` the player's values.
    rng : np.random.Generator
        Source of the bootstrap.

    Returns
    -------
    pd.DataFrame
        Per item: ``item, held_median, dropped_median, player, gap`` (held
        minus dropped) with ``gap_low/high``, ``scale`` (interquartile range
        of all neighbours), ``effect`` (gap / scale), ``like_dropped`` (the
        player sits on the dropped side of the two medians' midpoint) and
        ``separated`` (the interval excludes 0).
    """
    rows = []
    both = np.concatenate([held, dropped])
    for i, name in enumerate(names):
        h, d = held[:, i], dropped[:, i]
        h, d = h[np.isfinite(h)], d[np.isfinite(d)]
        if len(h) < 2 or len(d) < 2 or not np.isfinite(player[i]):
            continue
        q1, q3 = np.nanquantile(both[:, i], [0.25, 0.75])
        scale = float(q3 - q1) or float(np.nanstd(both[:, i])) or 1.0
        gap, low, high = _median_gap(h, d, rng)
        middle = (np.median(h) + np.median(d)) / 2
        rows.append(
            {
                "item": name,
                "held_median": float(np.median(h)),
                "dropped_median": float(np.median(d)),
                "player": float(player[i]),
                "gap": gap,
                "gap_low": low,
                "gap_high": high,
                "scale": scale,
                "effect": gap / scale,
                "like_dropped": bool(
                    gap != 0 and np.sign(player[i] - middle) == -np.sign(gap)
                ),
                "separated": bool(low > 0 or high < 0),
            }
        )
    return pd.DataFrame(rows)


def explain_with_neighbours(
    moment,
    train: TickLatents,
    val: TickLatents,
    train_split: EventSplit,
    val_split: EventSplit,
    train_cache: StateCache,
    val_cache: StateCache,
    channels: list[str],
    unit_names: list[str],
    kind_types: dict[str, np.ndarray],
    temperature: float,
    rng: np.random.Generator,
    k: int = DEFAULT_K,
    delta: float = DELTA,
    min_group: int = MIN_GROUP,
) -> tuple[dict, pd.DataFrame]:
    """
    Compare one moment's player with matched training players.

    Parameters
    ----------
    moment : Any
        Row with ``sample_idx, game, player, start_s, end_s``.
    train, val : TickLatents
        Exported latents.
    train_split, val_split : EventSplit
        Raw cache splits.
    train_cache, val_cache : StateCache
        State caches of the two exports.
    channels : list[str]
        Raw stat channel names.
    unit_names : list[str]
        Unit vocabulary.
    kind_types : dict[str, np.ndarray]
        Event type ids of each kind.
    temperature : float
        Calibration temperature.
    rng : np.random.Generator
        Source of the bootstrap.
    k : int
        Neighbours, by default 100.
    delta : float
        Win-chance fall that counts as dropping, by default 0.10.
    min_group : int
        Fewest held-on and dropped neighbours to answer, by default 10.

    Returns
    -------
    tuple[dict, pd.DataFrame]
        A summary (counts, ``abstain``) and the item rows (``kind`` is
        ``stat`` or an event kind), empty when abstaining.
    """
    game, player = int(moment.game), int(moment.player)
    start_loop, end_loop = _loop(moment.start_s), _loop(moment.end_s)
    states = val_cache.at(moment.start_s)
    row = int(states.rows[np.flatnonzero(states.games == game)[0]])
    query = pair_state(val, np.array([row]), np.array([player]))[0]
    races = _races(val, np.array([row]))[0]
    found = find_neighbours(
        train,
        train_cache,
        query,
        races[player],
        races[1 - player],
        moment.start_s,
        moment.end_s,
        k,
    )
    summary: dict = {"sample_idx": int(moment.sample_idx), "n_neighbours": len(found)}
    if found.empty:
        summary |= {"n_held": 0, "n_dropped": 0, "abstain": True}
        return summary, pd.DataFrame()
    sides = found["player"].to_numpy()
    change = own_p_win(
        train, found["end_row"].to_numpy(), sides, temperature
    ) - own_p_win(train, found["start_row"].to_numpy(), sides, temperature)
    held = found[change >= 0]
    dropped = found[change <= -delta]
    summary |= {
        "n_held": len(held),
        "n_dropped": len(dropped),
        "mean_distance": float(found["distance"].mean()),
        "abstain": len(held) < min_group or len(dropped) < min_group,
    }
    if summary["abstain"]:
        return summary, pd.DataFrame()

    def stats(group: pd.DataFrame) -> np.ndarray:
        return np.stack(
            [
                window_stats(train_split, g, p, start_loop, end_loop)
                for g, p in zip(group["game"], group["player"])
            ]
        )

    own_stats = window_stats(val_split, game, player, start_loop, end_loop)
    frames = [
        compare_groups(channels, stats(held), stats(dropped), own_stats, rng).assign(
            kind="stat"
        )
    ]

    def events(group: pd.DataFrame) -> list[dict]:
        return [
            window_events(train_split, g, p, start_loop, end_loop, kind_types)
            for g, p in zip(group["game"], group["player"])
        ]

    held_events, dropped_events = events(held), events(dropped)
    own_events = window_events(
        val_split, game, player, start_loop, end_loop, kind_types
    )
    keys = sorted(set().union(*held_events, *dropped_events, own_events))
    for kind in EVENT_KINDS:
        kind_keys = [key for key in keys if key[0] == kind]
        if not kind_keys:
            continue

        def table(counts: list[dict], kind_keys=kind_keys) -> np.ndarray:
            return np.array(
                [[c.get(key, 0) for key in kind_keys] for c in counts], dtype=float
            )

        frames.append(
            compare_groups(
                [unit_names[unit] for _, unit in kind_keys],
                table(held_events),
                table(dropped_events),
                table([own_events])[0],
                rng,
            ).assign(kind=kind)
        )
    items = pd.concat(frames, ignore_index=True)
    items.insert(0, "sample_idx", int(moment.sample_idx))
    return summary, items


def top_differences(items: pd.DataFrame, advice, n: int = 3) -> pd.DataFrame:
    """
    Return the items where the player looks most like those who dropped.

    Parameters
    ----------
    items : pd.DataFrame
        Item rows of one moment.
    advice : Callable[[str], bool]
        Whether a stat channel may be advice (non-advice stats are skipped).
    n : int
        Items kept, by default 3.

    Returns
    -------
    pd.DataFrame
        Separated items on the dropped side, largest ``|effect|`` first.
    """
    if items.empty:
        return items
    keep = items["like_dropped"] & items["separated"]
    keep &= (items["kind"] != "stat") | items["item"].map(advice)
    chosen = items[keep]
    order = chosen["effect"].abs().sort_values(ascending=False).index
    return chosen.loc[order].head(n)
