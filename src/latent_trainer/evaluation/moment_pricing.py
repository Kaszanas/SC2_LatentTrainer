"""
Price the alternatives at a moment by the share of the drop they keep.

For a moment answered by the matched players (``moment-neighbours``), a stat
channel of the player is rewritten inside the window: from its value at the
window's start it moves by a chosen change, spread evenly over the window's
ticks (raw stats, so the model's own scaling applies). The causal pass then
reads the player's logit at the window's end. Real stats do not move in a
straight line, so every edit is compared with the player's *own* change
ramped the same way; the **recovered share** is::

    (drop with edit - drop with own ramp) / -(drop with own ramp)

1 when the edit removes the drop, 0 when it does no better than what the
player did. Variants: the held-on players' change on C's top difference, on
C's top 3, and on A's top cause (the model's attribution), plus a sanity
variant with the *dropped* players' change, which should recover about
nothing. Stats are edited without matching events, as in Part A.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch

from latent_trainer.evaluation.moment_causes import Edit, _loop, player0_logits


def ramp_channels(
    item: dict,
    player: int,
    changes: dict[int, float],
    start_loop: int,
    end_loop: int,
) -> dict:
    """
    Rewrite raw stat channels of one player inside a window as linear ramps.

    Parameters
    ----------
    item : dict
        Dataset item (raw ``stat_values``).
    player : int
        Stream to edit.
    changes : dict[int, float]
        Raw channel index to its total change over the window.
    start_loop, end_loop : int
        Window ``(start, end]`` in loops.

    Returns
    -------
    dict
        A copy of the item; rows outside the window are untouched, and rows
        inside read ``start value + change * elapsed share of the window``.
    """
    stream = item["players"][player]
    before = int((stream["stat_loops"] <= start_loop).sum()) - 1
    if before < 0 or not changes:
        return item
    loops = stream["stat_loops"].double()
    values = stream["stat_values"].clone()
    window = (stream["stat_loops"] > start_loop) & (stream["stat_loops"] <= end_loop)
    share = ((loops[window] - start_loop) / max(end_loop - start_loop, 1)).to(
        values.dtype
    )
    for channel, change in changes.items():
        values[window, channel] = values[before, channel] + float(change) * share
    players = list(item["players"])
    players[player] = {**stream, "stat_values": values}
    return {**item, "players": players}


def recovered_share(
    sign: float, start: float, own: float, edited: np.ndarray
) -> np.ndarray:
    """
    Share of the (own-ramp) drop an edit recovers.

    Parameters
    ----------
    sign : float
        +1 for player 0, -1 for player 1.
    start : float
        Player-0 logit at the window's start.
    own : float
        Player-0 logit at the end with the player's own change ramped.
    edited : np.ndarray
        Player-0 logits at the end with each edit.

    Returns
    -------
    np.ndarray
        ``(drop_edit - drop_own) / -drop_own``; NaN when there is no drop.
    """
    drop_own = sign * (own - start)
    drop_edit = sign * (np.asarray(edited, dtype=float) - start)
    if drop_own >= 0:
        return np.full(len(drop_edit), np.nan)
    return (drop_edit - drop_own) / -drop_own


def price_moment(
    vae,
    item: dict,
    moment,
    stat_items,
    a_channel: str | None,
    channel_index: dict[str, int],
    collate: Callable,
    device: torch.device,
    top_c: list[str],
) -> dict:
    """
    Price the variants of one moment.

    Parameters
    ----------
    vae : suEventGuidedVAE
        Model in eval mode.
    item : dict
        The game's item, cut at the window's end.
    moment : Any
        Row with ``sample_idx, player, start_s, end_s``.
    stat_items : pd.DataFrame
        Part C's stat rows of this moment (``item, held_median,
        dropped_median, player``).
    a_channel : str | None
        Part A's top own channel.
    channel_index : dict[str, int]
        Raw channel name to index.
    collate : Callable
        The model's collate function.
    device : torch.device
        Device of the model.
    top_c : list[str]
        Part C's top stat differences, most important first.

    Returns
    -------
    dict
        ``sample_idx, drop`` (player frame, actual game), ``drop_own_ramp``
        and the recovered share of each variant that applies
        (``c_top1, c_top3, c_top1_dropped, a_top``).
    """
    player = int(moment.player)
    sign = 1.0 if player == 0 else -1.0
    start, end = _loop(moment.start_s), _loop(moment.end_s)
    rows = stat_items.drop_duplicates("item").set_index("item")
    usable = set(rows.index) & set(channel_index)
    names = [name for name in top_c if name in usable]
    a_usable = a_channel in usable

    def changes(items: list[str], column: str) -> dict[int, float]:
        return {channel_index[n]: float(rows.at[n, column]) for n in items}

    variants: dict[str, dict[int, float]] = {}
    if names:
        variants["c_top1"] = changes(names[:1], "held_median")
        variants["c_top3"] = changes(names[:3], "held_median")
        variants["c_top1_dropped"] = changes(names[:1], "dropped_median")
    if a_usable:
        variants["a_top"] = changes([a_channel], "held_median")
    # The reference ramps every edited channel with the player's own change:
    edited = list(dict.fromkeys([*names[:3], *([a_channel] if a_usable else [])]))
    own = changes(edited, "player")
    edits = [
        Edit(item, start),
        Edit(item, end),
        Edit(ramp_channels(item, player, own, start, end), end),
    ]
    edits += [
        Edit(ramp_channels(item, player, {**own, **change}, start, end), end)
        for change in variants.values()
    ]
    logits = player0_logits(vae, edits, collate, device)
    out = {
        "sample_idx": int(moment.sample_idx),
        "drop": sign * (logits[1] - logits[0]),
        "drop_own_ramp": sign * (logits[2] - logits[0]),
    }
    shares = recovered_share(sign, logits[0], logits[2], logits[3:])
    out |= dict(zip(variants, shares.tolist()))
    return out
