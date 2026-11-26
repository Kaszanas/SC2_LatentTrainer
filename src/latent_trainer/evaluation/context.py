"""
Per-game context for the breakdowns: series, matchup, game length, overlap.

Player identities come from the EDA replay metadata, read by ``replay_id``.
Identities do not depend on the split, so a metadata file built under another
manifest is usable as long as it covers every replay; its own ``split``
column is ignored. A player counts as seen in training if their account
(toon) or their normalised nickname appears in any training replay, the same
two keys that group games into series.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd

from latent_trainer.features.perception_action_cycle import GAME_LOOPS_PER_SECOND
from latent_trainer.features.splits import SplitManifest, normalise_nickname
from latent_trainer.features.type import EventDataBundle

# Game-length buckets in minutes, by total length of the game.
DURATION_EDGES_MIN: tuple[float, ...] = (0, 10, 15, 20, 25, float("inf"))
DURATION_LABELS: tuple[str, ...] = ("<10", "10-15", "15-20", "20-25", ">=25")
# Training games of the less experienced player of a game.
EXPERIENCE_EDGES: tuple[float, ...] = (0, 1, 10, 50, 200, float("inf"))
EXPERIENCE_LABELS: tuple[str, ...] = ("0", "1-9", "10-49", "50-199", ">=200")


def matchup(race_a: str, race_b: str) -> str:
    """
    Name a matchup by the races' initials, in alphabetical order.

    Parameters
    ----------
    race_a : str
        One race name (e.g. ``"Terr"``).
    race_b : str
        The other race name.

    Returns
    -------
    str
        E.g. ``"PvT"``, ``"TvZ"`` or ``"ZvZ"``, whichever player had which race.
    """
    first, second = sorted((race_a[0].upper(), race_b[0].upper()))
    return f"{first}v{second}"


def player_keys(toon: object, nickname: object) -> set[str]:
    """
    Return the identity keys of one player.

    Parameters
    ----------
    toon : object
        Account id, or None.
    nickname : object
        Raw lobby nickname, or None.

    Returns
    -------
    set[str]
        ``"toon:<id>"`` and ``"nick:<normalised>"`` for whichever is known.
    """
    keys = set()
    if isinstance(toon, str) and toon:
        keys.add(f"toon:{toon}")
    name = normalise_nickname(nickname) if isinstance(nickname, str) else None
    if name:
        keys.add(f"nick:{name}")
    return keys


def duration_bucket(duration_s: pd.Series) -> pd.Series:
    """
    Bucket total game lengths with :data:`DURATION_EDGES_MIN`.

    Parameters
    ----------
    duration_s : pd.Series
        Total game length in seconds.

    Returns
    -------
    pd.Series
        Ordered categorical labels from :data:`DURATION_LABELS`.
    """
    return pd.cut(
        duration_s / 60.0,
        bins=list(DURATION_EDGES_MIN),
        labels=list(DURATION_LABELS),
        right=False,
    )


def game_context(
    split: str,
    bundle: EventDataBundle,
    manifest: SplitManifest,
    metadata: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build the context of every game of one split.

    Parameters
    ----------
    split : str
        Split to describe, e.g. ``"test"``.
    bundle : EventDataBundle
        Loaded events cache (race ids and replay order).
    manifest : SplitManifest
        Split manifest (series ids and the training replays).
    metadata : pd.DataFrame
        EDA replay metadata with ``replay_id``, ``elapsed_loops`` and
        ``p<1|2>_toon`` / ``p<1|2>_nickname``.

    Returns
    -------
    pd.DataFrame
        One row per game: ``replay_id``, ``series``, ``matchup``,
        ``duration_s``, ``duration_bucket``, ``seen_players`` (0, 1 or 2),
        ``train_games_min`` (training games of the less experienced player),
        ``experience_bucket`` and ``series_in_train``.

    Raises
    ------
    ValueError
        If the metadata misses a replay of ``split`` or of the training split.
    """
    ids = bundle.split_ids[split]
    meta = metadata.drop(columns=["split"], errors="ignore").set_index("replay_id")
    train_ids = manifest.ids("train")
    missing = (set(ids) | set(train_ids)) - set(meta.index)
    if missing:
        example = sorted(missing)[:3]
        raise ValueError(f"metadata misses {len(missing)} replays, e.g. {example}")

    # Training games per identity key (a replay counts once per key).
    train_games: Counter[str] = Counter()
    for row in meta.loc[train_ids].itertuples():
        keys: set[str] = set()
        for p in (1, 2):
            toon, nickname = getattr(row, f"p{p}_toon"), getattr(row, f"p{p}_nickname")
            keys |= player_keys(toon, nickname)
        train_games.update(keys)

    def experience(toon: object, nickname: object) -> int:
        return max((train_games[k] for k in player_keys(toon, nickname)), default=0)

    train_series = {ref.series or ref.replay_id for ref in manifest.refs("train")}
    series = {
        ref.replay_id: ref.series or ref.replay_id for ref in manifest.refs(split)
    }

    races = getattr(bundle, split).race.numpy()
    names = bundle.race_names
    rows = []
    for r, replay_id in enumerate(ids):
        info = meta.loc[replay_id]
        games = [experience(info[f"p{p}_toon"], info[f"p{p}_nickname"]) for p in (1, 2)]
        rows.append(
            {
                "replay_id": replay_id,
                "series": series[replay_id],
                "matchup": matchup(names[races[2 * r]], names[races[2 * r + 1]]),
                "duration_s": float(info["elapsed_loops"]) / GAME_LOOPS_PER_SECOND,
                "seen_players": sum(g > 0 for g in games),
                "train_games_min": min(games),
                "series_in_train": series[replay_id] in train_series,
            }
        )
    context = pd.DataFrame(rows)
    context["duration_bucket"] = duration_bucket(context["duration_s"])
    context["experience_bucket"] = pd.cut(
        context["train_games_min"],
        bins=list(EXPERIENCE_EDGES),
        labels=list(EXPERIENCE_LABELS),
        right=False,
    )
    context["seen_players"] = context["seen_players"].astype(np.int8)
    return context
