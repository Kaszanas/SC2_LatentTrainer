"""
Attribution primitives for the event model: what its outcome logit relies on.

Nothing here changes the model or its weights; everything works through the
collated batch or forward hooks:

* **Minute occlusion** marks slices as missing at level 2 by clearing them in
  ``slice_mask`` (level 1 still builds their tokens, which the level-2
  transformer then ignores). Stat channels are cumulative counters, so this
  removes what was *observed* in that minute, not its history.
* **Channel occlusion** sets one scaled stat channel to 0, its training mean,
  through a hook on the model's input transform.
* **Unit occlusion** removes one unit type's events from a player's stream
  before collation.
* **Integrated gradients** on the scaled stat inputs, from the training mean.
* **Attention** is captured by re-running each attention module with
  ``need_weights=True`` inside a hook. Run under ``torch.enable_grad()``:
  without gradients PyTorch takes a fused fast path that skips the attention
  modules, and the hooks would never fire.

Targets are logits *for a chosen player*: multiply the "player 0 wins" logit
by :func:`player_sign` (player 0 is the cache's player 1). The model is
causal, so the outcome is read from each player's latent at their last
visible slice (:func:`~latent_trainer.models.event_guided_vae.final_state`):
hiding later slices is exactly cutting the game there.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch
from torch import nn

from latent_trainer.features.perception_action_cycle import GAME_LOOPS_PER_SECOND
from latent_trainer.models.event_guided_vae import (
    N_PREFIX_TOKENS,
    final_state,
    last_ticks,
    suEventGuidedVAE,
)


def player_sign(player: torch.Tensor) -> torch.Tensor:
    """
    Return +1 for player 0 and -1 for player 1.

    Parameters
    ----------
    player : torch.Tensor
        Player index (0 or 1) per game.

    Returns
    -------
    torch.Tensor
        The sign that turns the "player 0 wins" logit into that player's logit.
    """
    return 1 - 2 * player


def winner_index(label: torch.Tensor) -> torch.Tensor:
    """
    Return the index of the winning player of each game.

    Parameters
    ----------
    label : torch.Tensor
        ``[B]``; 1 if player 0 (the cache's player 1) won.

    Returns
    -------
    torch.Tensor
        ``[B]`` long, 0 or 1.
    """
    return 1 - label.long()


@torch.no_grad()
def outcome_logits(vae: suEventGuidedVAE, batch: dict) -> torch.Tensor:
    """
    Logit that player 0 wins after each player's last visible slice (``mu``).

    Parameters
    ----------
    vae : suEventGuidedVAE
        Model in eval mode.
    batch : dict
        Collated batch on the model's device.

    Returns
    -------
    torch.Tensor
        ``[B]`` float32 logits.
    """
    mu, _ = vae.encode(batch)
    return vae.cls(final_state(mu, batch))[:, 0].float()


def slice_minutes(batch: dict) -> torch.Tensor:
    """
    Game minute of every slice (the minute its last tick falls in).

    Parameters
    ----------
    batch : dict
        Collated batch.

    Returns
    -------
    torch.Tensor
        ``[B, 2, S]`` long; meaningless where ``slice_mask`` is False.
    """
    seconds = batch["slice_loops"].float() / GAME_LOOPS_PER_SECOND
    return (seconds // 60).long()


def drop_slices(batch: dict, drop: torch.Tensor) -> dict:
    """
    Return a shallow copy of a batch in which some slices are missing.

    Parameters
    ----------
    batch : dict
        Collated batch.
    drop : torch.Tensor
        ``[B, 2, S]`` bool, True for slices to hide from the level-2 encoder.

    Returns
    -------
    dict
        The batch with ``slice_mask`` cleared at ``drop``; all other tensors
        are shared.
    """
    out = dict(batch)
    out["slice_mask"] = batch["slice_mask"] & ~drop
    return out


@contextmanager
def channel_occluded(
    vae: suEventGuidedVAE, channel: int, player: int | None = None
) -> Iterator[None]:
    """
    Set one scaled stat channel to 0 (its training mean) while active.

    Parameters
    ----------
    vae : suEventGuidedVAE
        Model whose input transform is hooked.
    channel : int
        Index into ``vae.transform.output_names``.
    player : int | None
        Only this player's stream; None occludes both, by default None.

    Yields
    ------
    None
        While the hook is registered.
    """

    def hook(module: nn.Module, inputs: Any, output: torch.Tensor) -> torch.Tensor:
        out = output.clone()
        if player is None:
            out[..., channel] = 0.0
        else:
            out[:, player, :, channel] = 0.0
        return out

    handle = vae.transform.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


def remove_unit_events(
    sample: dict,
    unit_id: int,
    player: int,
    event_types: torch.Tensor | None = None,
    loop_range: tuple[int, int] | None = None,
) -> tuple[dict, int]:
    """
    Remove one unit type's events from one player's stream of a sample.

    Parameters
    ----------
    sample : dict
        Item of ``EventSequenceDataset``.
    unit_id : int
        Unit/upgrade id in the model's vocabulary.
    player : int
        Stream to edit (0 or 1).
    event_types : torch.Tensor | None
        Only events of these type ids (e.g. deaths); None removes every
        event of the unit, by default None.
    loop_range : tuple[int, int] | None
        Only events with ``low < loop <= high``; None removes them at any
        time, by default None.

    Returns
    -------
    tuple[dict, int]
        A copy of the sample with the events removed (other tensors shared),
        and the number of events removed.
    """
    stream = sample["players"][player]
    chosen = stream["evt_unit"] == unit_id
    if event_types is not None:
        chosen &= torch.isin(stream["evt_type"].long(), event_types)
    if loop_range is not None:
        low, high = loop_range
        chosen &= (stream["evt_loops"] > low) & (stream["evt_loops"] <= high)
    keep = ~chosen
    edited = dict(stream)
    for key in ("evt_type", "evt_unit", "evt_loops", "evt_slice"):
        edited[key] = stream[key][keep]
    players = list(sample["players"])
    players[player] = edited
    return {**sample, "players": players}, int((~keep).sum())


@torch.no_grad()
def minute_baseline(
    vae: suEventGuidedVAE, stat_values: torch.Tensor, stat_loops: torch.Tensor
) -> torch.Tensor:
    """
    Return the average training player's scaled stats per game minute.

    Used as the integrated-gradients baseline, so a stat is credited for how
    it differs from a typical player *at that time*, not from the whole-game
    mean (which early-game values are always far from).

    Parameters
    ----------
    vae : suEventGuidedVAE
        Model whose input transform scales the stats.
    stat_values : torch.Tensor
        Raw training stat rows ``[N, C_raw]`` (``bundle.train.stat_values``).
    stat_loops : torch.Tensor
        Game loop of each row ``[N]``.

    Returns
    -------
    torch.Tensor
        ``[M, C]`` scaled means per minute, on the model's device; minutes
        later than any training row use the last minute's mean.
    """
    device = next(vae.parameters()).device
    minutes = (stat_loops.float() / GAME_LOOPS_PER_SECOND // 60).long()
    n_minutes = int(minutes.max()) + 1
    sums = torch.zeros(n_minutes, vae.transform.n_out, device=device)
    counts = torch.zeros(n_minutes, device=device)
    for start in range(0, len(stat_values), 1 << 20):
        chunk = vae.transform(stat_values[start : start + (1 << 20)].to(device)).float()
        index = minutes[start : start + (1 << 20)].to(device)
        sums.index_add_(0, index, chunk)
        counts.index_add_(0, index, torch.ones_like(index, dtype=counts.dtype))
    means = sums / counts.clamp(min=1).unsqueeze(-1)
    # Carry the last observed minute forward over minutes without rows.
    for minute in range(1, n_minutes):
        if counts[minute] == 0:
            means[minute] = means[minute - 1]
    return means


def integrated_gradients(
    vae: suEventGuidedVAE,
    batch: dict,
    sign: torch.Tensor,
    steps: int = 32,
    baseline_by_minute: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Integrated gradients of a player's logit on the scaled stat inputs.

    The baseline is every stat at the training mean of its game minute
    (``baseline_by_minute``), or at the whole-game training mean (scaled value
    0) when that is None; events are unchanged. The path integral uses the
    midpoint rule. By completeness, a game's attributions sum to its logit
    minus the baseline's logit, up to the discretisation error.

    Parameters
    ----------
    vae : suEventGuidedVAE
        Model in eval mode (run in float32, without autocast).
    batch : dict
        Collated batch on the model's device.
    sign : torch.Tensor
        ``[B]`` +1/-1, which player's logit to explain per game.
    steps : int
        Integration steps, by default 32.
    baseline_by_minute : torch.Tensor | None
        ``[M, C]`` from :func:`minute_baseline`; None uses 0, by default None.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        Attributions ``[B, 2, Ls, C]`` per stat row (zero on padded rows) and
        ``target - baseline`` per game ``[B]`` for the completeness check.
    """
    with torch.no_grad():
        scaled = vae.transform(batch["stat_values"]).float()
        if baseline_by_minute is None:
            reference = torch.zeros_like(scaled)
        else:
            minutes = (batch["stat_loops"].float() / GAME_LOOPS_PER_SECOND // 60).long()
            last = len(baseline_by_minute) - 1
            reference = baseline_by_minute[minutes.clamp(0, last)]
    sign = sign.float()
    total = torch.zeros_like(scaled)
    current: list[torch.Tensor] = []

    def hook(module: nn.Module, inputs: Any, output: torch.Tensor) -> torch.Tensor:
        return current[0]

    def signed_logit() -> torch.Tensor:
        mu = vae.encode(batch)[0]
        return vae.cls(final_state(mu, batch))[:, 0].float() * sign

    handle = vae.transform.register_forward_hook(hook)
    try:
        with torch.enable_grad():
            for alpha in (torch.arange(steps, dtype=torch.float32) + 0.5) / steps:
                path = reference + alpha * (scaled - reference)
                point = path.detach().requires_grad_(True)
                current[:] = [point]
                (grad,) = torch.autograd.grad(signed_logit().sum(), point)
                total += grad
        with torch.no_grad():
            current[:] = [reference]
            baseline = signed_logit()
            current[:] = [scaled]
            target = signed_logit()
    finally:
        handle.remove()
    attribution = (scaled - reference) * total / steps
    attribution = attribution * batch["stat_mask"].unsqueeze(-1)
    return attribution, target - baseline


class AttentionRecorder:
    """
    Capture both attention levels of the event model during forward passes.

    Use as a context manager around a forward pass run under
    ``torch.enable_grad()`` (see the module docstring). After the pass,
    :attr:`slice_weights` holds the level-1 weights ``[Nv, 1, 1 + K]`` (key 0
    is the learned "no event" key) and :attr:`layer_weights` one
    ``[B*2, T, T]`` tensor per level-2 layer, both averaged over heads. Call
    :meth:`clear` between batches.

    Parameters
    ----------
    vae : suEventGuidedVAE
        Model to record.
    """

    def __init__(self, vae: suEventGuidedVAE) -> None:
        self.vae = vae
        self.slice_weights: list[torch.Tensor] = []
        self.layer_weights: list[torch.Tensor] = []
        self._handles: list[Any] = []
        self._recording = False

    def _capture(self, store: list[torch.Tensor]) -> Any:
        """
        Build a forward hook that re-runs a module with ``need_weights=True``.

        Parameters
        ----------
        store : list[torch.Tensor]
            Where the captured weights are appended.

        Returns
        -------
        Any
            The hook (registered with ``with_kwargs=True``).
        """

        def hook(
            module: nn.MultiheadAttention, args: tuple, kwargs: dict, output: Any
        ) -> None:
            if self._recording:
                return
            self._recording = True
            try:
                with torch.no_grad():
                    _, weights = module(
                        *args[:3],
                        key_padding_mask=kwargs.get("key_padding_mask"),
                        attn_mask=kwargs.get("attn_mask"),
                        need_weights=True,
                        average_attn_weights=True,
                    )
                store.append(weights.float())
            finally:
                self._recording = False

        return hook

    def __enter__(self) -> AttentionRecorder:
        self.clear()
        self._handles.append(
            self.vae.slice_attn.register_forward_hook(
                self._capture(self.slice_weights), with_kwargs=True
            )
        )
        for layer in self.vae.encoder.layers:
            self._handles.append(
                layer.self_attn.register_forward_hook(
                    self._capture(self.layer_weights), with_kwargs=True
                )
            )
        return self

    def __exit__(self, *exc: object) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def clear(self) -> None:
        """Forget the weights of the previous pass."""
        self.slice_weights.clear()
        self.layer_weights.clear()


def attention_rollout(layer_weights: list[torch.Tensor]) -> torch.Tensor:
    """
    Attention rollout (Abnar & Zuidema, 2020) through the level-2 layers.

    Each layer's head-averaged weights are mixed with the identity (the
    residual stream), ``0.5 * W + 0.5 * I``, renormalised per row, and the
    layers are multiplied from the first to the last.

    Parameters
    ----------
    layer_weights : list[torch.Tensor]
        One ``[N, T, T]`` tensor per layer, in layer order.

    Returns
    -------
    torch.Tensor
        ``[N, T, T]``; row ``i`` is how much token ``i`` draws on each
        input token.

    Raises
    ------
    ValueError
        If no weights are given.
    """
    rollout: torch.Tensor | None = None
    for weights in layer_weights:
        eye = torch.eye(weights.shape[-1], device=weights.device).expand_as(weights)
        mixed = 0.5 * weights + 0.5 * eye
        mixed = mixed / mixed.sum(dim=-1, keepdim=True)
        rollout = mixed if rollout is None else mixed @ rollout
    if rollout is None:
        raise ValueError("no layer weights recorded")
    return rollout


def slice_rollout(layer_weights: list[torch.Tensor], batch: dict) -> torch.Tensor:
    """
    Return the last visible slice's rollout weight on each slice, per stream.

    The outcome is read at each stream's last visible slice, so its row of
    the rollout says how much that reading draws on each earlier slice.

    Parameters
    ----------
    layer_weights : list[torch.Tensor]
        Recorded level-2 weights of one batch.
    batch : dict
        The collated batch they were recorded on.

    Returns
    -------
    torch.Tensor
        ``[B, 2, S]``; sums to 1 over each stream's real slices, 0 elsewhere.
    """
    batch_size, n_players, n_slices = batch["slice_mask"].shape
    rollout = attention_rollout(layer_weights)  # [B*2, P+S, P+S]
    rows = N_PREFIX_TOKENS + last_ticks(batch).reshape(-1)
    streams = torch.arange(rollout.shape[0], device=rollout.device)
    last_row = rollout[streams, rows, N_PREFIX_TOKENS:]
    weights = last_row.reshape(batch_size, n_players, n_slices)
    weights = weights * batch["slice_mask"]
    return weights / weights.sum(dim=-1, keepdim=True).clamp(min=1e-12)


def event_attention(
    slice_weights: torch.Tensor, batch: dict
) -> dict[str, torch.Tensor]:
    """
    Map level-1 weights back to the events they were paid to.

    The lift of an event is its weight times the number of keys of its slice
    (its events plus the "no event" key): 1 is an even share, 2 twice that.

    Parameters
    ----------
    slice_weights : torch.Tensor
        Level-1 weights ``[Nv, 1, 1 + K]`` of one batch, in
        ``slice_valid_index`` order.
    batch : dict
        The collated batch they were recorded on.

    Returns
    -------
    dict[str, torch.Tensor]
        Flat per-event tensors over every attended event: ``game`` and
        ``player`` index, ``unit`` and ``type`` id, ``weight``, ``lift`` and
        the slice's ``minute``.
    """
    batch_size, n_players, n_slices, k = batch["evt_group"].shape
    valid = batch["slice_valid_index"]
    group = batch["evt_group"].reshape(-1, k).index_select(0, valid)  # [Nv, K]
    mask = batch["evt_group_mask"].reshape(-1, k).index_select(0, valid)
    weights = slice_weights.reshape(len(valid), -1)[:, 1:]  # drop "no event"
    n_keys = mask.sum(dim=-1, keepdim=True) + 1

    stream = valid // n_slices  # game * 2 + player
    rows = stream.unsqueeze(-1).expand_as(group)
    units = batch["evt_unit"].reshape(batch_size * n_players, -1)[rows, group]
    types = batch["evt_type"].reshape(batch_size * n_players, -1)[rows, group]
    minutes = slice_minutes(batch).reshape(-1).index_select(0, valid)
    return {
        "game": (rows // n_players)[mask],
        "player": (rows % n_players)[mask],
        "unit": units[mask],
        "type": types[mask],
        "weight": weights[mask],
        "lift": (weights * n_keys)[mask],
        "minute": minutes.unsqueeze(-1).expand_as(group)[mask],
    }
