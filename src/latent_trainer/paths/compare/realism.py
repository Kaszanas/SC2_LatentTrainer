"""
Realism of decoded latent routes against straight lines in stat space.

The strategies chart nearly straight paths in latent space; whatever bends
the route in stat space comes from the decoder. Per path, the latent route is
decoded at the anchor tick (resampled to ``n`` points by arc length) and
compared with the straight stat-space line between the same decoded endpoints,
so decoder error cannot confound the comparison: only the route differs.

A point is realistic when real players were near it: its distance to the
``k``-th nearest training state at the same tick and matchup, every channel
divided by the training spread at that tick. Per path, ``d_lat`` and ``d_lin``
are the medians over the interior points and ``R = log(d_lat / d_lin)``
(below 0: the latent route is more realistic). The settings are frozen in
``pipeline/frozen/realism_hypotheses.json``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from latent_trainer.evaluation.advice_outcome import resample_games
from latent_trainer.features.type import EventSplit
from latent_trainer.paths.compare.geometry import (
    MIN_TICK_ROWS,
    holm,
    one_sided_p,
    resample_by_arc,
)

METRIC = "realism_log_ratio"
K_NEAREST = 10
N_ROUTE = 20
STRATEGIES = (
    "linear_centroid",
    "linear_nearest",
    "optimal_transport",
    "gradient_ascent",
    "neural_flow",
)


class ReferenceBanks:
    """
    Training players' observed states per tick and matchup, in model space.

    Also gives the per-tick training spread that scales the distances.

    Parameters
    ----------
    split : EventSplit
        Training split.
    transform : torch.nn.Module
        The model's channel transform (raw to model space), on the CPU.
    min_rows : int
        Fewest rows for a tick's own spread; others take the nearest earlier
        tick with enough (as :func:`scaled_tick_spread`).
    """

    def __init__(
        self,
        split: EventSplit,
        transform: torch.nn.Module,
        min_rows: int = MIN_TICK_ROWS,
    ) -> None:
        self.split = split
        self.transform = transform
        ticks = split.stat_tick.numpy().astype(np.int64)
        self.order = np.argsort(ticks, kind="stable")
        self.bounds = np.searchsorted(ticks[self.order], np.arange(ticks.max() + 2))
        counts = np.diff(self.bounds)
        # Tick whose spread each tick uses (its own, or the last with enough rows):
        good = counts >= min_rows
        self.spread_tick = np.maximum.accumulate(
            np.where(good, np.arange(len(counts)), int(np.argmax(good)))
        )
        offsets = split.stat_offsets.numpy()
        self.stream = np.searchsorted(offsets, np.arange(len(ticks)), side="right") - 1
        self.race = split.race.numpy().astype(np.int64)
        self._values: dict[int, np.ndarray] = {}
        self._banks: dict[tuple[int, int, int], np.ndarray] = {}
        self._spread: dict[int, np.ndarray] = {}

    def _rows(self, tick: int) -> np.ndarray:
        """
        Return the training rows of one tick.

        Parameters
        ----------
        tick : int
            Tick index.

        Returns
        -------
        np.ndarray
            Row indices (empty past the last tick).
        """
        if tick + 1 >= len(self.bounds):
            return np.zeros(0, dtype=np.int64)
        return self.order[self.bounds[tick] : self.bounds[tick + 1]]

    def _tick_values(self, tick: int) -> np.ndarray:
        """
        Return the model-space states of one tick's rows (computed once).

        Parameters
        ----------
        tick : int
            Tick index.

        Returns
        -------
        np.ndarray
            ``[n, C]`` in the order of :meth:`_rows`.
        """
        if tick not in self._values:
            with torch.no_grad():
                values = self.transform(self.split.stat_values[self._rows(tick)])
            self._values[tick] = values.double().numpy()
        return self._values[tick]

    def at(self, tick: int, race: int, opponent: int) -> np.ndarray:
        """
        Return the states of one matchup's players at one tick.

        Parameters
        ----------
        tick : int
            Tick index.
        race, opponent : int
            Race ids of the player and of the opponent.

        Returns
        -------
        np.ndarray
            ``[n, C]`` model-space states (either side of the game).
        """
        key = (int(tick), int(race), int(opponent))
        if key not in self._banks:
            stream = self.stream[self._rows(key[0])]
            keep = (self.race[stream] == race) & (self.race[stream ^ 1] == opponent)
            self._banks[key] = self._tick_values(key[0])[keep]
        return self._banks[key]

    def spread(self, tick: int) -> np.ndarray:
        """
        Return the training spread of every channel at a tick.

        The standard deviation over all training rows of the tick (every
        matchup), computed in two passes so that a constant channel gets
        exactly 0; channels without spread are NaN.

        Parameters
        ----------
        tick : int
            Tick index; past the last tick, the last one is used.

        Returns
        -------
        np.ndarray
            ``[C]``.
        """
        use = int(self.spread_tick[min(int(tick), len(self.spread_tick) - 1)])
        if use not in self._spread:
            std = self._tick_values(use).std(axis=0)
            self._spread[use] = np.where(std > 0, std, np.nan)
        return self._spread[use]


def observed_state(split: EventSplit, game: int, player: int, tick: int) -> np.ndarray:
    """
    One player's raw stats at their last tick at or before a tick index.

    Parameters
    ----------
    split : EventSplit
        Split holding the game.
    game : int
        Replay index in the split.
    player : int
        Player index.
    tick : int
        Tick index (``stat_tick``).

    Returns
    -------
    np.ndarray
        ``[C_raw]``; NaN when the player has no tick by then.
    """
    stream = 2 * game + player
    first, last = (int(v) for v in split.stat_offsets[stream : stream + 2])
    ticks = split.stat_tick[first:last].numpy()
    at = int(np.searchsorted(ticks, tick, side="right")) - 1
    if at < 0:
        return np.full(split.stat_values.shape[1], np.nan)
    return split.stat_values[first + at].numpy().astype(np.float64)


def route_points(path_z: np.ndarray, n: int = N_ROUTE) -> np.ndarray:
    """
    Resample a latent path to points evenly spaced along its length.

    Parameters
    ----------
    path_z : np.ndarray
        ``[m, D]`` full latents.
    n : int
        Points returned.

    Returns
    -------
    np.ndarray
        ``[n, D]``.
    """
    return resample_by_arc(np.asarray(path_z, dtype=np.float64), n)


def stat_line(route: np.ndarray) -> np.ndarray:
    """
    Return the straight line between a route's endpoints, at the same spacing.

    Parameters
    ----------
    route : np.ndarray
        ``[n, C]`` decoded route.

    Returns
    -------
    np.ndarray
        ``[n, C]`` with the same first and last point.
    """
    a = np.linspace(0.0, 1.0, len(route))[:, None]
    return (1.0 - a) * route[0] + a * route[-1]


def kth_distance(
    points: np.ndarray, bank: np.ndarray, k: int = K_NEAREST
) -> np.ndarray:
    """
    Distance of each point to its ``k``-th nearest bank state.

    Parameters
    ----------
    points : np.ndarray
        ``[m, C]`` scaled states.
    bank : np.ndarray
        ``[b, C]`` scaled reference states.
    k : int
        Neighbour rank.

    Returns
    -------
    np.ndarray
        ``[m]``; NaN when the bank has fewer than ``k`` states.
    """
    if len(bank) < k:
        return np.full(len(points), np.nan)
    gaps = np.sqrt(((points[:, None, :] - bank[None, :, :]) ** 2).sum(axis=2))
    return np.partition(gaps, k - 1, axis=1)[:, k - 1]


def out_of_range_share(points: np.ndarray, low: np.ndarray, high: np.ndarray) -> float:
    """
    Mean share of varying channels outside the reference range.

    Channels constant in the reference (e.g. no army yet at an early tick)
    are left out: any decoded value is off by a hair there.

    Parameters
    ----------
    points : np.ndarray
        ``[m, C]`` states.
    low, high : np.ndarray
        ``[C]`` reference minimum and maximum.

    Returns
    -------
    float
        In ``[0, 1]``; NaN when no channel varies.
    """
    varying = high > low
    if not varying.any():
        return float("nan")
    outside = (points[:, varying] < low[varying]) | (points[:, varying] > high[varying])
    return float(outside.mean())


def curvature(route: np.ndarray) -> tuple[float, float]:
    """
    How far a stat-space route bends away from its chord.

    Parameters
    ----------
    route : np.ndarray
        ``[n, C]`` scaled route.

    Returns
    -------
    tuple[float, float]
        Path length over chord length, and the largest distance from the chord
        line over chord length; NaN when the endpoints coincide.
    """
    chord = route[-1] - route[0]
    size = float(np.linalg.norm(chord))
    if size == 0:
        return float("nan"), float("nan")
    length = float(np.linalg.norm(np.diff(route, axis=0), axis=1).sum())
    unit = chord / size
    offset = route - route[0]
    off_line = offset - np.outer(offset @ unit, unit)
    return length / size, float(np.linalg.norm(off_line, axis=1).max()) / size


def path_realism(
    route: np.ndarray, bank: np.ndarray, k: int = K_NEAREST
) -> dict[str, float]:
    """
    Realism of one decoded route against its straight stat-space line.

    Parameters
    ----------
    route : np.ndarray
        ``[n, C]`` decoded latent route, scaled by the tick's spread.
    bank : np.ndarray
        ``[b, C]`` scaled training states of the tick and matchup.
    k : int
        Neighbour rank of the distance.

    Returns
    -------
    dict[str, float]
        ``d_lat, d_lin, realism_log_ratio`` (interior medians), the endpoints'
        distances, the out-of-range shares of both routes' interior points,
        the curvature of the decoded route and its chord length.
    """
    line = stat_line(route)
    inner = slice(1, len(route) - 1)
    d_route = kth_distance(route, bank, k)
    d_lat = float(np.median(d_route[inner]))
    d_lin = float(np.median(kth_distance(line[inner], bank, k)))
    ratio = float(np.log(d_lat / d_lin)) if d_lat > 0 and d_lin > 0 else np.nan
    length_ratio, max_dev = curvature(route)
    out = {
        "d_lat": d_lat,
        "d_lin": d_lin,
        METRIC: ratio,
        "d_start": float(d_route[0]),
        "d_end": float(d_route[-1]),
        "out_lat": np.nan,
        "out_lin": np.nan,
        "length_ratio": length_ratio,
        "max_dev": max_dev,
        "chord": float(np.linalg.norm(route[-1] - route[0])),
    }
    if len(bank):
        low, high = bank.min(axis=0), bank.max(axis=0)
        out["out_lat"] = out_of_range_share(route[inner], low, high)
        out["out_lin"] = out_of_range_share(line[inner], low, high)
    return out


def boot_medians(
    values: np.ndarray, games: np.ndarray, rng: np.random.Generator, n_boot: int
) -> np.ndarray:
    """
    Medians of bootstrap samples of games.

    Parameters
    ----------
    values : np.ndarray
        One value per path.
    games : np.ndarray
        Game of each path (all its paths are drawn together).
    rng : np.random.Generator
        Source of the draws.
    n_boot : int
        Resamples.

    Returns
    -------
    np.ndarray
        ``[n_boot]`` medians.
    """
    return np.array(
        [np.median(values[resample_games(games, rng)]) for _ in range(n_boot)]
    )


def summarise(
    per_path: pd.DataFrame, rng: np.random.Generator, n_boot: int
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, np.ndarray]]:
    """
    Per strategy: medians with game-bootstrap intervals, and R by chord thirds.

    Parameters
    ----------
    per_path : pd.DataFrame
        One row per path (``method, game`` and the realism columns).
    rng : np.random.Generator
        Source of the bootstrap.
    n_boot : int
        Resamples of games.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame, dict[str, np.ndarray]]
        The summary, R by thirds of chord length, and the bootstrap medians of
        R per strategy (read by :func:`confirm`).
    """
    rows, thirds, boots = [], [], {}
    for method, part in per_path.groupby("method", sort=False):
        part = part[np.isfinite(part[METRIC])]
        values, games = part[METRIC].to_numpy(), part["game"].to_numpy()
        boot = boot_medians(values, games, rng, n_boot)
        boots[str(method)] = boot
        low, high = np.quantile(boot, [0.025, 0.975])
        rows.append(
            {
                "method": method,
                "n_paths": len(part),
                "n_games": int(part["game"].nunique()),
                "median_R": float(np.median(values)),
                "R_low": float(low),
                "R_high": float(high),
                "share_R_below_0": float((values < 0).mean()),
                "d_lat": float(part["d_lat"].median()),
                "d_lin": float(part["d_lin"].median()),
                "d_start": float(part["d_start"].median()),
                "d_end": float(part["d_end"].median()),
                "d_real": float(part["d_real"].median()),
                "out_lat": float(part["out_lat"].mean()),
                "out_lin": float(part["out_lin"].mean()),
                "length_ratio": float(part["length_ratio"].median()),
                "max_dev": float(part["max_dev"].median()),
            }
        )
        third = pd.qcut(part["chord"], 3, labels=["short", "middle", "long"])
        for label, group in part.groupby(third, observed=True):
            thirds.append(
                {
                    "method": method,
                    "chord_third": str(label),
                    "n_paths": len(group),
                    "chord_median": float(group["chord"].median()),
                    "median_R": float(group[METRIC].median()),
                    "share_R_below_0": float((group[METRIC] < 0).mean()),
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(thirds), boots


def confirm(
    frozen: list[dict], summary: pd.DataFrame, boots: dict[str, np.ndarray]
) -> pd.DataFrame:
    """
    Test the frozen hypotheses: one-sided bootstrap p, Holm-adjusted.

    Parameters
    ----------
    frozen : list[dict]
        ``method, metric, sign`` from ``read_hypotheses``.
    summary : pd.DataFrame
        From :func:`summarise`.
    boots : dict[str, np.ndarray]
        Bootstrap medians of R per strategy.

    Returns
    -------
    pd.DataFrame
        One row per hypothesis; a strategy without paths gets NaN and is not
        adjusted.
    """
    estimate = summary.set_index("method")
    p_values = [
        one_sided_p(boots[h["method"]], h["sign"]) if h["method"] in boots else np.nan
        for h in frozen
    ]
    adjusted = iter(holm([p for p in p_values if np.isfinite(p)]))
    rows = []
    for h, p in zip(frozen, p_values):
        found = h["method"] in estimate.index
        p_holm = next(adjusted) if np.isfinite(p) else float("nan")
        rows.append(
            {
                "method": h["method"],
                "metric": h["metric"],
                "sign": "+" if h["sign"] > 0 else "-",
                "median_R": estimate.at[h["method"], "median_R"] if found else np.nan,
                "R_low": estimate.at[h["method"], "R_low"] if found else np.nan,
                "R_high": estimate.at[h["method"], "R_high"] if found else np.nan,
                "p": p,
                "p_holm": p_holm,
                "supported": bool(p_holm < 0.05),
            }
        )
    return pd.DataFrame(rows)
