"""
Swap the free dims at a path end and see whether the advice changes.

The strategies move only the supervised dims, so a path end keeps the
player's own free dims. Here the end's free dims are replaced by the mean free
dims of its nearest training winners, and as the control of its nearest
training losers (same anchor time and matchup, nearest by supervised dims).
Each version is decoded at the next tick, like the advice test, and the advice
of the versions is compared: descriptively (cosine, size, top channel) and
against real outcomes.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from latent_trainer.evaluation.advice_outcome import resample_games
from latent_trainer.paths.latents import TickLatents
from latent_trainer.paths.neighbours import StateCache

VARIANTS = ("original", "winners", "losers")
PAIRS = (("original", "winners"), ("original", "losers"), ("winners", "losers"))
MEASURES = ("cosine", "size_ratio", "top1_same")


@dataclass
class SideBank:
    """
    Training players of one matchup at one game time, split by outcome.

    Parameters
    ----------
    supervised : dict[bool, np.ndarray]
        ``[n, S]`` supervised dims of the winners (True) and losers (False).
    free : dict[bool, np.ndarray]
        ``[n, L - S]`` free dims, rows as in ``supervised``.
    """

    supervised: dict[bool, np.ndarray]
    free: dict[bool, np.ndarray]


def side_bank(
    train: TickLatents, cache: StateCache, anchor_s: float, race: str, opponent: str
) -> SideBank:
    """
    Collect the training players of a matchup at a game time.

    Parameters
    ----------
    train : TickLatents
        Training latents.
    cache : StateCache
        Its state cache.
    anchor_s : float
        Game time in seconds (the ``at_cutoff`` rule).
    race, opponent : str
        Race names of the player and the opponent.

    Returns
    -------
    SideBank
        Winners and losers of the matchup, either side of the game.
    """
    rows = cache.at(anchor_s).rows
    meta = train.meta
    label = meta["label"].to_numpy()[rows]
    sup = train.supervised_dim
    parts: dict[bool, list[np.ndarray]] = {True: [], False: []}
    for side in (0, 1):
        match = (meta[f"race_{side}"].to_numpy()[rows] == race) & (
            meta[f"race_{1 - side}"].to_numpy()[rows] == opponent
        )
        # Label 1 means index 0 won:
        won = label == 1 - side
        for outcome in (True, False):
            parts[outcome].append(train.mu[rows[match & (won == outcome)], side])
    full = {o: np.concatenate(p).astype(np.float64) for o, p in parts.items()}
    return SideBank(
        supervised={o: z[:, :sup] for o, z in full.items()},
        free={o: z[:, sup:] for o, z in full.items()},
    )


def nearest_free(
    supervised: np.ndarray, free: np.ndarray, query: np.ndarray, k: int
) -> np.ndarray:
    """
    Mean free dims of the ``k`` bank rows nearest to a query.

    Parameters
    ----------
    supervised : np.ndarray
        ``[n, S]`` supervised dims of the bank.
    free : np.ndarray
        ``[n, F]`` free dims of the bank.
    query : np.ndarray
        ``[S]`` supervised dims to match.
    k : int
        Neighbours; fewer when the bank is smaller.

    Returns
    -------
    np.ndarray
        ``[F]`` mean free dims; NaN when the bank is empty.
    """
    if len(supervised) == 0:
        return np.full(free.shape[1], np.nan)
    distance = np.linalg.norm(supervised - query, axis=1)
    near = np.argsort(distance, kind="stable")[:k]
    return free[near].mean(axis=0)


def swap_free(z: np.ndarray, free: np.ndarray, supervised_dim: int) -> np.ndarray:
    """
    Copy a latent with its free dims replaced.

    Parameters
    ----------
    z : np.ndarray
        ``[L]`` latent.
    free : np.ndarray
        ``[L - S]`` new free dims.
    supervised_dim : int
        ``S``.

    Returns
    -------
    np.ndarray
        ``[L]``; the supervised dims are unchanged.
    """
    out = np.array(z, dtype=np.float64)
    out[supervised_dim:] = free
    return out


def compare_advice(first: np.ndarray, second: np.ndarray, scale: np.ndarray) -> dict:
    """
    Compare two advice vectors in scaled units.

    Parameters
    ----------
    first, second : np.ndarray
        ``[C]`` raw advice.
    scale : np.ndarray
        ``[C]`` channel scale (NaN channels are skipped).

    Returns
    -------
    dict
        ``cosine``, ``size_ratio`` (second over first) and ``top1_same``
        (largest absolute channel agrees); NaN when nothing is usable.
    """
    use = np.isfinite(first) & np.isfinite(second) & np.isfinite(scale)
    a, b = first[use] / scale[use], second[use] / scale[use]
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if not use.any() or na == 0 or nb == 0:
        return {m: float("nan") for m in MEASURES}
    return {
        "cosine": float(a @ b / (na * nb)),
        "size_ratio": float(nb / na),
        "top1_same": float(np.argmax(np.abs(a)) == np.argmax(np.abs(b))),
    }


def advice_parts(
    original: np.ndarray, winners: np.ndarray, losers: np.ndarray, scale: np.ndarray
) -> dict:
    """
    Split the swap's effect into an outcome part and a neighbour part.

    Parameters
    ----------
    original, winners, losers : np.ndarray
        ``[C]`` raw advice of the three versions.
    scale : np.ndarray
        ``[C]`` channel scale.

    Returns
    -------
    dict
        ``outcome_part``: winners minus losers; ``neighbour_part``: their
        midpoint minus the original; both as a share of the original's size.
    """
    use = np.isfinite(original) & np.isfinite(winners) & np.isfinite(losers)
    use &= np.isfinite(scale)
    o, w, lo = (v[use] / scale[use] for v in (original, winners, losers))
    size = np.linalg.norm(o)
    if not use.any() or size == 0:
        return {"outcome_part": float("nan"), "neighbour_part": float("nan")}
    return {
        "outcome_part": float(np.linalg.norm(w - lo) / size),
        "neighbour_part": float(np.linalg.norm((w + lo) / 2 - o) / size),
    }


def describe(
    frame: pd.DataFrame, columns: list[str], rng: np.random.Generator, n_boot: int
) -> pd.DataFrame:
    """
    Medians (shares for ``top1_same``) with game-bootstrap intervals.

    Parameters
    ----------
    frame : pd.DataFrame
        One row per state with ``game`` and the columns.
    columns : list[str]
        Measures; ``top1_same`` columns are averaged, the rest take medians.
    rng : np.random.Generator
        Source of the bootstrap.
    n_boot : int
        Resamples of games.

    Returns
    -------
    pd.DataFrame
        ``measure, statistic, value, low, high, n``.
    """
    games = frame["game"].to_numpy()
    values = frame[columns].to_numpy(float)
    share = np.array(["top1_same" in c for c in columns])

    def stat(x: np.ndarray) -> np.ndarray:
        return np.where(share, np.nanmean(x, axis=0), np.nanmedian(x, axis=0))

    boots = np.array([stat(values[resample_games(games, rng)]) for _ in range(n_boot)])
    low, high = np.nanquantile(boots, [0.025, 0.975], axis=0)
    return pd.DataFrame(
        {
            "measure": columns,
            "statistic": np.where(share, "share", "median"),
            "value": stat(values),
            "low": low,
            "high": high,
            "n": np.isfinite(values).sum(axis=0),
        }
    )
