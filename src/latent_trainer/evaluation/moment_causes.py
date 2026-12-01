"""
Why a moment's drop happened: occlusion of time, stats and units, and attention.

A moment (:mod:`latent_trainer.evaluation.moments`) is a window in which one
player's win chance fell. Its **drop** is that player's logit at the window's
end minus at its start. The model is causal, so the logit at a tick is the
logit of the game cut there, which is reproduced by hiding every later slice
(the crop); every edit below is applied to one whole-game item through slice
masks, a stat hook or removed events, and the drop is measured again.

The **share** an edit explains is ``(drop - edited drop) / drop``: 1 when the
edit removes the whole drop, 0 when it changes nothing (it can fall outside
``[0, 1]``). Edits:

* **time**: hide the window, or a 30 s block before it, for one player or
  both (a block before the window changes both crops, so its share measures
  how much that earlier period still shapes the drop);
* **channel**: hold one stat channel of one player at its value at the
  window's start for the window's ticks ("if this had not changed");
* **unit**: remove one unit type's events of one player inside the window,
  deaths only ("if those units had not died") or all of them.

**Attention**: rollout from the window-end tick, per 30 s block, checked like
occlusion by deletion: hide the top-ranked blocks *before* the window by
occlusion, by attention and at random, and see how much of the drop is left
(the window itself is left out; it explains the drop by construction).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn

from latent_trainer.analysis.eda import style
from latent_trainer.evaluation.attribution import (
    AttentionRecorder,
    attention_rollout,
    outcome_logits,
    remove_unit_events,
)
from latent_trainer.features.event_transform import EVENT_TYPE_IDS
from latent_trainer.features.perception_action_cycle import GAME_LOOPS_PER_SECOND
from latent_trainer.models.event_guided_vae import (
    N_PREFIX_TOKENS,
    last_ticks,
    suEventGuidedVAE,
)

BLOCK_S = 30.0
TOP_UNITS = 8
DELETION_FRACTIONS: tuple[float, ...] = (0.0, 0.1, 0.2, 0.3, 0.5)
RANKINGS: tuple[str, ...] = ("occlusion", "attention", "random")
DEATH = EVENT_TYPE_IDS["UnitDied"]
ROLES: tuple[str, ...] = ("own", "opponent")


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


def crop_item(item: dict, cutoff_loop: int) -> dict:
    """
    Cut a whole-game item at a loop, as ``EventSequenceDataset(crop=...)`` does.

    Stat ticks after the cutoff go; events go when they are after the cutoff
    or after the last kept stat slice. Nothing after a moment's end is ever
    read, so cutting there keeps batches of long games small.

    Parameters
    ----------
    item : dict
        Whole-game dataset item.
    cutoff_loop : int
        Last loop kept.

    Returns
    -------
    dict
        The cut item (tensors are new views, the input is not changed).
    """
    players = []
    for stream in item["players"]:
        stat_keep = stream["stat_loops"] <= cutoff_loop
        kept_slices = stream["stat_slice"][stat_keep]
        last = int(kept_slices.max()) if kept_slices.numel() else -1
        evt_keep = (stream["evt_slice"] <= last) & (stream["evt_loops"] <= cutoff_loop)
        cut = {
            key: stream[key][stat_keep]
            for key in ("stat_values", "stat_loops", "stat_slice")
        }
        cut |= {
            key: stream[key][evt_keep]
            for key in ("evt_type", "evt_unit", "evt_loops", "evt_slice")
        }
        players.append(cut)
    return {
        **item,
        "players": players,
        "crop_loop": torch.tensor(cutoff_loop, dtype=torch.long),
    }


@dataclass
class Edit:
    """
    One edited reading of a game.

    Parameters
    ----------
    item : dict
        ``EventSequenceDataset`` item (possibly with events removed).
    crop_loop : int
        Last loop visible (the crop).
    hide : list[tuple[int, int, int]]
        ``(player, low, high)``: slices with ``low < loop <= high`` hidden.
    hold : tuple[int, int, int, int] | None
        ``(player, channel, low, high)``: the channel's stat rows with
        ``low < loop <= high`` take the value of the last row at or before
        ``low``.
    """

    item: dict
    crop_loop: int
    hide: list[tuple[int, int, int]] = field(default_factory=list)
    hold: tuple[int, int, int, int] | None = None


@contextmanager
def held_channels(
    vae: suEventGuidedVAE,
    holds: list[tuple[int, int, int, int] | None],
    loops: torch.Tensor,
) -> Iterator[None]:
    """
    Hold stat channels at their window-start value while active.

    Parameters
    ----------
    vae : suEventGuidedVAE
        Model whose input transform is hooked.
    holds : list[tuple[int, int, int, int] | None]
        Per batch row, ``(player, channel, low, high)`` or None.
    loops : torch.Tensor
        The batch's ``stat_loops`` ``[B, 2, Ls]`` (0 at padding; real rows
        start at loop 1).

    Yields
    ------
    None
        While the hook is registered.
    """

    def hook(module: nn.Module, inputs: Any, output: torch.Tensor) -> torch.Tensor:
        out = output.clone()
        for row, hold in enumerate(holds):
            if hold is None:
                continue
            player, channel, low, high = hold
            row_loops = loops[row, player]
            real = row_loops > 0
            before = int(((row_loops <= low) & real).sum()) - 1
            if before < 0:
                continue
            window = real & (row_loops > low) & (row_loops <= high)
            out[row, player, window, channel] = output[row, player, before, channel]
        return out

    handle = vae.transform.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


def _masked_batch(edits: list[Edit], collate: Callable, device: torch.device) -> dict:
    """
    Collate edits and apply their crops and hidden slices.

    Parameters
    ----------
    edits : list[Edit]
        Edits to read.
    collate : Callable
        The model's collate function.
    device : torch.device
        Device of the model.

    Returns
    -------
    dict
        Batch on ``device`` with ``slice_mask`` cleared past each crop and at
        each hidden range.
    """
    cpu = collate([edit.item for edit in edits])
    batch = {key: value.to(device) for key, value in cpu.items()}
    loops = batch["slice_loops"]
    crops = torch.tensor([edit.crop_loop for edit in edits], device=device)
    visible = batch["slice_mask"] & (loops <= crops[:, None, None])
    for row, edit in enumerate(edits):
        for player, low, high in edit.hide:
            span = (loops[row, player] > low) & (loops[row, player] <= high)
            visible[row, player] &= ~span
    batch["slice_mask"] = visible
    return batch


@torch.no_grad()
def player0_logits(
    vae: suEventGuidedVAE,
    edits: list[Edit],
    collate: Callable,
    device: torch.device,
    batch_size: int = 32,
) -> np.ndarray:
    """
    Read each edit's "player 0 wins" logit at its crop.

    Parameters
    ----------
    vae : suEventGuidedVAE
        Model in eval mode.
    edits : list[Edit]
        Edits to read.
    collate : Callable
        The model's collate function.
    device : torch.device
        Device of the model.
    batch_size : int
        Edits per pass, by default 32.

    Returns
    -------
    np.ndarray
        ``[len(edits)]``; NaN where an edit leaves a player no visible slice.
    """
    out = np.empty(len(edits))
    for start in range(0, len(edits), batch_size):
        chunk = edits[start : start + batch_size]
        batch = _masked_batch(chunk, collate, device)
        with held_channels(vae, [edit.hold for edit in chunk], batch["stat_loops"]):
            logits = outcome_logits(vae, batch).cpu().numpy().astype(np.float64)
        empty = ~batch["slice_mask"].any(dim=-1).all(dim=-1).cpu().numpy()
        logits[empty] = np.nan
        out[start : start + len(chunk)] = logits
    return out


def block_bounds(start_s: float) -> list[tuple[float, float]]:
    """
    Return the 30 s blocks before a window, latest first.

    Parameters
    ----------
    start_s : float
        Window start in game seconds.

    Returns
    -------
    list[tuple[float, float]]
        ``(low_s, high_s]`` per block; the earliest may be shorter and starts
        at 0.
    """
    bounds = []
    high = start_s
    while high > 0:
        low = max(0.0, high - BLOCK_S)
        bounds.append((low, high))
        high = low
    return bounds


def _window_units(item: dict, player: int, low: int, high: int) -> list[int]:
    """
    Return a player's unit types with the most events inside a window.

    Parameters
    ----------
    item : dict
        Dataset item.
    player : int
        Stream.
    low, high : int
        Window ``(low, high]`` in loops.

    Returns
    -------
    list[int]
        Up to ``TOP_UNITS`` unit ids (not ``<PAD>``/``<UNK>``), most events
        first.
    """
    stream = item["players"][player]
    inside = (stream["evt_loops"] > low) & (stream["evt_loops"] <= high)
    units, counts = torch.unique(stream["evt_unit"][inside], return_counts=True)
    order = torch.argsort(counts, descending=True)
    chosen = [int(units[i]) for i in order if int(units[i]) > 1]
    return chosen[:TOP_UNITS]


@torch.no_grad()
def block_attention(
    vae: suEventGuidedVAE,
    item: dict,
    crop_loop: int,
    bounds: list[tuple[int, int]],
    collate: Callable,
    device: torch.device,
) -> np.ndarray:
    """
    Rollout weight of the window-end reading on each block, per player.

    Parameters
    ----------
    vae : suEventGuidedVAE
        Model in eval mode.
    item : dict
        Dataset item.
    crop_loop : int
        The window's end (the reading).
    bounds : list[tuple[int, int]]
        ``(low, high]`` loop ranges: the window, then earlier blocks.
    collate : Callable
        The model's collate function.
    device : torch.device
        Device of the model.

    Returns
    -------
    np.ndarray
        ``[2, len(bounds)]``: each player's rollout weight from their reading
        tick on their own stream, summed per range.
    """
    batch = _masked_batch([Edit(item, crop_loop)], collate, device)
    with AttentionRecorder(vae) as recorder, torch.enable_grad():
        outcome_logits(vae, batch)
    rollout = attention_rollout(recorder.layer_weights)  # [2, P+S, P+S]
    rows = N_PREFIX_TOKENS + last_ticks(batch).reshape(-1)
    weights = rollout[torch.arange(2, device=device), rows, N_PREFIX_TOKENS:]
    weights = weights * batch["slice_mask"][0]
    loops = batch["slice_loops"][0]
    out = np.zeros((2, len(bounds)))
    for player in (0, 1):
        for index, (low, high) in enumerate(bounds):
            span = (loops[player] > low) & (loops[player] <= high)
            out[player, index] = float(weights[player][span].sum())
    return out


def explain_moment(
    vae: suEventGuidedVAE,
    item: dict,
    moment: Any,
    collate: Callable,
    device: torch.device,
    channels: list[str],
    unit_names: list[str],
    rng: np.random.Generator,
) -> dict[str, list[dict]]:
    """
    Attribute one moment's drop to time blocks, channels and units.

    Parameters
    ----------
    vae : suEventGuidedVAE
        Model in eval mode.
    item : dict
        The game's whole-game dataset item.
    moment : Any
        Row with ``sample_idx, player, start_s, end_s``.
    collate : Callable
        The model's collate function.
    device : torch.device
        Device of the model.
    channels : list[str]
        Channel names (the transform's outputs).
    unit_names : list[str]
        The model's unit vocabulary.
    rng : np.random.Generator
        Source of the random deletion order.

    Returns
    -------
    dict[str, list[dict]]
        ``causes`` (one row per edit: ``kind, role, name, share`` and
        ``low_s, high_s`` or ``n_events``), ``attention`` (per role and range)
        and ``deletion`` (per ranking and fraction, the share of the drop
        left); ``drop`` is the unedited drop (player frame, logit).
    """
    player = int(moment.player)
    sign = 1.0 if player == 0 else -1.0
    start, end = _loop(moment.start_s), _loop(moment.end_s)
    roles = {"own": [player], "opponent": [1 - player], "both": [0, 1]}
    # Nothing after the window's end is read:
    item = crop_item(item, end)

    # Time ranges: the window, then 30 s blocks before it.
    ranges = [("window", float(moment.start_s), float(moment.end_s))]
    ranges += [
        (f"-{(index + 1) * BLOCK_S / 60:g} min", low, high)
        for index, (low, high) in enumerate(block_bounds(float(moment.start_s)))
    ]

    edits: list[Edit] = [Edit(item, end), Edit(item, start)]
    keys: list[tuple] = [("base",), ("base",)]
    for name, low_s, high_s in ranges:
        for role, players in roles.items():
            if name != "window" and role == "both":
                continue
            hide = [(p, _loop(low_s), _loop(high_s)) for p in players]
            edits += [Edit(item, end, hide), Edit(item, start, hide)]
            keys += [("time", role, name, low_s, high_s)] * 2
    for role in ROLES:
        p = player if role == "own" else 1 - player
        for channel, channel_name in enumerate(channels):
            edits.append(Edit(item, end, hold=(p, channel, start, end)))
            keys.append(("channel", role, channel_name))
        for unit in _window_units(item, p, start, end):
            for kind, types in (("unit deaths", [DEATH]), ("unit all", None)):
                event_types = None if types is None else torch.tensor(types)
                edited, removed = remove_unit_events(
                    item, unit, p, event_types, loop_range=(start, end)
                )
                if removed:
                    edits.append(Edit(edited, end))
                    keys.append((kind, role, unit_names[unit], removed))
    logits = player0_logits(vae, edits, collate, device)

    base_end, base_start = logits[0], logits[1]
    drop = sign * (base_end - base_start)
    causes = []
    index = 2
    while index < len(edits):
        key = keys[index]
        if key[0] == "time":
            edited = sign * (logits[index] - logits[index + 1])
            step = 2
        else:
            # Edits inside the window leave the start crop unchanged:
            edited = sign * (logits[index] - base_start)
            step = 1
        row = {
            "sample_idx": int(moment.sample_idx),
            "kind": key[0],
            "role": key[1],
            "name": key[2],
            "share": (drop - edited) / drop if drop != 0 else np.nan,
        }
        if key[0] == "time":
            row |= {"low_s": key[3], "high_s": key[4]}
        if key[0].startswith("unit"):
            row["n_events"] = key[3]
        causes.append(row)
        index += step

    # Attention, per player and range, from the window-end reading:
    bounds = [(_loop(low), _loop(high)) for _, low, high in ranges]
    weights = block_attention(vae, item, end, bounds, collate, device)
    attention = [
        {
            "sample_idx": int(moment.sample_idx),
            "role": role,
            "name": name,
            "weight": float(weights[player if role == "own" else 1 - player, i]),
        }
        for role in ROLES
        for i, (name, _, _) in enumerate(ranges)
    ]

    deletion = _deletion(
        vae, item, moment, causes, attention, ranges, drop, collate, device, rng
    )
    return {
        "causes": causes,
        "attention": attention,
        "deletion": deletion,
        "drop": [{"sample_idx": int(moment.sample_idx), "drop": drop}],
    }


def _deletion(
    vae: suEventGuidedVAE,
    item: dict,
    moment: Any,
    causes: list[dict],
    attention: list[dict],
    ranges: list[tuple[str, float, float]],
    drop: float,
    collate: Callable,
    device: torch.device,
    rng: np.random.Generator,
) -> list[dict]:
    """
    Hide the top-ranked earlier (player, block) units by each ranking.

    Only blocks *before* the window are ranked: the window explains the whole
    drop by construction, and attention always ranks it first (the reading
    tick sits in it and rollout keeps half of each token on itself), so
    including it would decide the check. What is compared is how well each
    ranking finds the earlier periods that shape the drop.

    Parameters
    ----------
    vae : suEventGuidedVAE
        Model in eval mode.
    item : dict
        Dataset item.
    moment : Any
        The moment.
    causes : list[dict]
        Cause rows (time shares rank by occlusion).
    attention : list[dict]
        Attention weights per (role, range).
    ranges : list[tuple[str, float, float]]
        Window and earlier blocks.
    drop : float
        The unedited drop.
    collate : Callable
        The model's collate function.
    device : torch.device
        Device of the model.
    rng : np.random.Generator
        Source of the random order.

    Returns
    -------
    list[dict]
        ``sample_idx, ranking, fraction, left`` (share of the drop left).
    """
    player = int(moment.player)
    sign = 1.0 if player == 0 else -1.0
    start, end = _loop(moment.start_s), _loop(moment.end_s)
    span = {name: (_loop(low), _loop(high)) for name, low, high in ranges}
    units = [(role, name) for role in ROLES for name, _, _ in ranges[1:]]
    if not units:
        return []
    share = {
        (c["role"], c["name"]): c["share"]
        for c in causes
        if c["kind"] == "time" and c["role"] in ROLES
    }
    weight = {(a["role"], a["name"]): a["weight"] for a in attention}
    orders = {
        "occlusion": sorted(units, key=lambda u: -np.nan_to_num(share.get(u, 0.0))),
        "attention": sorted(units, key=lambda u: -weight.get(u, 0.0)),
        "random": [units[i] for i in rng.permutation(len(units))],
    }
    edits, keys = [], []
    for ranking, order in orders.items():
        for fraction in DELETION_FRACTIONS:
            chosen = order[: math.ceil(fraction * len(order))]
            hide = [
                (player if role == "own" else 1 - player, *span[name])
                for role, name in chosen
            ]
            edits += [Edit(item, end, hide), Edit(item, start, hide)]
            keys.append((ranking, fraction))
    logits = player0_logits(vae, edits, collate, device)
    return [
        {
            "sample_idx": int(moment.sample_idx),
            "ranking": ranking,
            "fraction": fraction,
            "left": (
                sign * (logits[2 * i] - logits[2 * i + 1]) / drop
                if drop != 0
                else np.nan
            ),
        }
        for i, (ranking, fraction) in enumerate(keys)
    ]


def summarise_moments(
    causes: pd.DataFrame, moments: pd.DataFrame, advice: Callable[[str], bool]
) -> pd.DataFrame:
    """
    One line per moment: where the drop sits in time and its top causes.

    Parameters
    ----------
    causes : pd.DataFrame
        All cause rows.
    moments : pd.DataFrame
        The analysed moments (``sample_idx, kind, fight, won, start_s, change``).
    advice : Callable[[str], bool]
        Whether a channel is advice (non-advice channels are not named).

    Returns
    -------
    pd.DataFrame
        Per moment: ``window_share`` (both players; 1 by construction), its
        Shapley split ``own_window_shapley`` / ``opponent_window_shapley``
        (adding up to it), the raw one-player shares, ``before_share_max``
        (largest earlier block, either player), ``top_own_channel`` /
        ``top_opponent_channel`` with their shares, and ``top_own_unit``
        (deaths) with its share.
    """
    rows = []
    for sample, group in causes.groupby("sample_idx"):
        time = group[group["kind"] == "time"]
        window = time[time["name"] == "window"].set_index("role")["share"]
        before = time[time["name"] != "window"]["share"]
        both = window.get("both", np.nan)
        own, opponent = window.get("own", np.nan), window.get("opponent", np.nan)
        row: dict = {
            "sample_idx": sample,
            "window_share": both,
            # Exact two-player Shapley split of the window's share (one-player
            # occlusions interact, so their raw shares need not add up):
            "own_window_shapley": 0.5 * (own + both - opponent),
            "opponent_window_shapley": 0.5 * (opponent + both - own),
            "own_window_share": own,
            "opponent_window_share": opponent,
            "before_share_max": before.max() if len(before) else np.nan,
        }
        for role in ROLES:
            channel = group[
                (group["kind"] == "channel")
                & (group["role"] == role)
                & group["name"].map(advice)
                & group["share"].notna()
            ]
            if len(channel):
                top = channel.loc[channel["share"].idxmax()]
                row[f"top_{role}_channel"] = top["name"]
                row[f"top_{role}_channel_share"] = top["share"]
        deaths = group[
            (group["kind"] == "unit deaths")
            & (group["role"] == "own")
            & group["share"].notna()
        ]
        if len(deaths):
            top = deaths.loc[deaths["share"].idxmax()]
            row["top_own_unit"] = top["name"]
            row["top_own_unit_share"] = top["share"]
        rows.append(row)
    columns = ["sample_idx", "kind", "fight", "won", "start_s", "change"]
    return pd.DataFrame(rows).merge(moments[columns], on="sample_idx")


def plot_deletion(deletion: pd.DataFrame) -> plt.Figure:
    """
    Draw the share of the drop left after hiding the top-ranked blocks.

    Parameters
    ----------
    deletion : pd.DataFrame
        Deletion rows of every moment.

    Returns
    -------
    plt.Figure
        Median share left (interquartile band) per ranking.
    """
    colors = {
        "occlusion": style.NEUTRAL_COLOR,
        "attention": "#eb6834",
        "random": style.INK_SECONDARY,
    }
    fig, ax = plt.subplots(figsize=style.figure_size("single"))
    for ranking in RANKINGS:
        part = deletion[deletion["ranking"] == ranking].groupby("fraction")["left"]
        median, low, high = part.median(), part.quantile(0.25), part.quantile(0.75)
        ax.plot(median.index, median, color=colors[ranking], label=ranking.title())
        ax.fill_between(
            median.index, low, high, color=colors[ranking], alpha=style.BAND_ALPHA, lw=0
        )
    ax.axhline(0, color=style.INK_SECONDARY, lw=0.5, linestyle=":")
    ax.set_xlabel("Share of earlier (player, 30 s block) units hidden")
    ax.set_ylabel("Share of the drop left")
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig


def plot_top_causes(summary: pd.DataFrame, top: int = 10) -> plt.Figure:
    """
    Draw how often each channel is a moment's top own cause, fight or not.

    Parameters
    ----------
    summary : pd.DataFrame
        Output of :func:`summarise_moments`.
    top : int
        Channels shown, by default 10.

    Returns
    -------
    plt.Figure
        Horizontal bars per channel, split into fight and non-fight moments.
    """
    counts = summary.groupby(["top_own_channel", "fight"]).size().unstack(fill_value=0)
    counts = counts.loc[counts.sum(axis=1).sort_values().index[-top:]]
    fig, ax = plt.subplots(figsize=style.figure_size("single", 0.9))
    left = np.zeros(len(counts))
    for fight, color in ((False, style.NEUTRAL_COLOR), (True, "#eb6834")):
        values = counts.get(fight, pd.Series(0, index=counts.index)).to_numpy()
        ax.barh(
            counts.index,
            values,
            left=left,
            color=color,
            label="Fight" if fight else "No fight",
        )
        left += values
    ax.set_xlabel("Moments where it is the top own cause")
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig
