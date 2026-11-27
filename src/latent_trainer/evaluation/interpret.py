"""
What the event model's outcome prediction relies on, per game and per split.

Every method explains the logit of a *target player*. For the paper's
aggregates the target is the actual winner (importance = what pushed the model
towards the right answer); for feedback (:func:`explain_game`) it is the
coached player. Rows carry ``is_target`` (the explained player's own stream),
so both read the same way.

Signs: a contribution is ``target logit with the input`` minus ``target logit
without it``. Positive means the input raised the target player's predicted
chance of winning.

Methods (see :mod:`attribution`): minute occlusion per player, stat-channel
occlusion per player, unit occlusion per player (the most frequent training
units), integrated gradients on the stat inputs, attention (level-1 event
lift and level-2 rollout), and deletion curves that test each ranking of
minutes against a random one.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import cast

import numpy as np
import pandas as pd
import torch

from latent_trainer.evaluation.attribution import (
    AttentionRecorder,
    channel_occluded,
    drop_slices,
    event_attention,
    integrated_gradients,
    outcome_logits,
    player_sign,
    remove_unit_events,
    slice_minutes,
    slice_rollout,
    winner_index,
)
from latent_trainer.evaluation.predict import autocast_context
from latent_trainer.features.data_utils import collate_event_sequences
from latent_trainer.features.perception_action_cycle import GAME_LOOPS_PER_SECOND
from latent_trainer.features.type import EventSequenceDataset, EventSplit
from latent_trainer.models.event_guided_vae import suEventGuidedVAE
from latent_trainer.models.lightning.lit_event_guided_vae import LitEventGuidedVAE

SPECIAL_UNITS = 2  # <PAD> and <UNK> lead the vocabulary
DELETION_FRACTIONS: tuple[float, ...] = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)
ROW_TABLES: tuple[str, ...] = (
    "games",
    "minute_occlusion",
    "channel_occlusion",
    "unit_occlusion",
    "gradients_minute",
    "gradients_channel",
    "gradients_check",
    "attention_minute",
    "deletion",
)

Autocast = Callable[[], torch.autocast]


@dataclass
class InterpretSettings:
    """
    Knobs of an interpretation run.

    Parameters
    ----------
    units : list[int]
        Unit ids to occlude (normally :func:`top_units` of the training split).
    ig_steps : int
        Integrated-gradients steps, by default 32.
    batch_size : int
        Games per batch, by default 32.
    bf16 : bool
        Run occlusion passes under bf16 autocast on CUDA, by default True.
        Gradients and attention always run in float32.
    deletion_seed : int | None
        Seed whose model gets deletion curves (the served one); None skips
        them, by default None.
    deletion_fractions : Sequence[float]
        Shares of each game's minutes to delete, by default
        :data:`DELETION_FRACTIONS`.
    random_seed : int
        Seed of the random deletion order, by default 0.
    baseline_by_minute : dict[int, torch.Tensor] | None
        Per seed, the integrated-gradients baseline per game minute from
        :func:`~latent_trainer.evaluation.attribution.minute_baseline`; None
        uses the whole-game mean, by default None.
    """

    units: list[int]
    ig_steps: int = 32
    batch_size: int = 32
    bf16: bool = True
    deletion_seed: int | None = None
    deletion_fractions: Sequence[float] = field(default=DELETION_FRACTIONS)
    random_seed: int = 0
    baseline_by_minute: dict[int, torch.Tensor] | None = None


def unit_event_kinds(event_type_names: Sequence[str]) -> dict[str, torch.Tensor]:
    """
    Group event types into what a player built and what they lost.

    ``built`` is every gameplay event but deaths (births, construction starts,
    morphs, upgrades); ``lost`` is deaths. Occluding them separately keeps
    "made many Roaches" apart from "lost many Roaches".

    Parameters
    ----------
    event_type_names : Sequence[str]
        The model's event-type vocabulary (``<PAD>`` first).

    Returns
    -------
    dict[str, torch.Tensor]
        Type ids per kind.
    """
    names = list(event_type_names)
    died = names.index("UnitDied")
    built = [i for i in range(1, len(names)) if i != died]
    return {"built": torch.tensor(built), "lost": torch.tensor([died])}


def top_units(train: EventSplit, k: int) -> list[int]:
    """
    Return the ``k`` most frequent training unit ids (no special ids).

    Chosen on training data so the evaluated split does not pick its own units.

    Parameters
    ----------
    train : EventSplit
        Training split.
    k : int
        Units to return.

    Returns
    -------
    list[int]
        Unit ids, most frequent first.
    """
    counts = torch.bincount(train.evt_unit.long())
    counts[:SPECIAL_UNITS] = 0
    order = torch.argsort(counts, descending=True)
    return [int(u) for u in order[:k] if counts[u] > 0]


def format_mmss(seconds: float) -> str:
    """
    Format game seconds as ``m:ss``.

    Parameters
    ----------
    seconds : float
        Game seconds.

    Returns
    -------
    str
        E.g. ``"6:05"``.
    """
    whole = int(round(seconds))
    return f"{whole // 60}:{whole % 60:02d}"


def _vae(model: LitEventGuidedVAE) -> suEventGuidedVAE:
    """
    Return the inner VAE of a Lightning module.

    Parameters
    ----------
    model : LitEventGuidedVAE
        The module.

    Returns
    -------
    suEventGuidedVAE
        Its ``model`` attribute.
    """
    return cast(suEventGuidedVAE, model.model)


def _to(batch: dict, device: torch.device) -> dict:
    """
    Move a collated batch to a device.

    Parameters
    ----------
    batch : dict
        Collated batch.
    device : torch.device
        Target device.

    Returns
    -------
    dict
        The moved batch.
    """
    return {key: value.to(device) for key, value in batch.items()}


def _collate_for(model: LitEventGuidedVAE) -> Callable[[list[dict]], dict]:
    """
    Collation with the model's event cap.

    Parameters
    ----------
    model : LitEventGuidedVAE
        Model whose ``data_config`` sets the cap.

    Returns
    -------
    Callable[[list[dict]], dict]
        The collate function.
    """
    cap = model.hparams["data_config"]["max_events_per_slice"]
    return functools.partial(collate_event_sequences, max_events_per_slice=cap)


def _minute_index(loops: torch.Tensor) -> torch.Tensor:
    """
    Game minute of each loop.

    Parameters
    ----------
    loops : torch.Tensor
        Game loops.

    Returns
    -------
    torch.Tensor
        Minutes, long.
    """
    return (loops.float() / GAME_LOOPS_PER_SECOND // 60).long()


def _per_minute(
    values: torch.Tensor, minutes: torch.Tensor, valid: torch.Tensor, n_minutes: int
) -> torch.Tensor:
    """
    Sum per-position values into game minutes, per stream.

    Parameters
    ----------
    values : torch.Tensor
        ``[B, 2, L]`` values.
    minutes : torch.Tensor
        ``[B, 2, L]`` minute of each position.
    valid : torch.Tensor
        ``[B, 2, L]`` bool, positions to include.
    n_minutes : int
        Minutes to allocate.

    Returns
    -------
    torch.Tensor
        ``[B, 2, n_minutes]`` sums.
    """
    batch_size, n_players, _ = values.shape
    out = values.new_zeros(batch_size * n_players, n_minutes)
    flat_minutes = minutes.clamp(0, n_minutes - 1).reshape(batch_size * n_players, -1)
    flat_values = (values * valid).reshape(batch_size * n_players, -1)
    out.scatter_add_(1, flat_minutes, flat_values)
    return out.reshape(batch_size, n_players, n_minutes)


def _pad_minutes(scores: torch.Tensor, n_minutes: int) -> torch.Tensor:
    """
    Pad or cut ``[B, M]`` minute scores to ``n_minutes`` columns.

    Stat rows and slices can end in different minutes, so methods can disagree
    by a minute at the end of a game.

    Parameters
    ----------
    scores : torch.Tensor
        ``[B, M]`` scores.
    n_minutes : int
        Columns wanted.

    Returns
    -------
    torch.Tensor
        ``[B, n_minutes]``, zero-padded.
    """
    if scores.shape[1] >= n_minutes:
        return scores[:, :n_minutes]
    pad = scores.new_zeros(scores.shape[0], n_minutes - scores.shape[1])
    return torch.cat([scores, pad], dim=1)


class _Rows:
    """Column-wise accumulator of numpy arrays, turned into a DataFrame once."""

    def __init__(self) -> None:
        self.columns: dict[str, list[np.ndarray]] = {}

    def add(self, **columns: object) -> None:
        """
        Append one block of rows; scalars are broadcast to the block length.

        Parameters
        ----------
        **columns : object
            One array or tensor per column (all the same length) or a scalar.
        """
        arrays = {
            key: value.detach().cpu().numpy()
            if isinstance(value, torch.Tensor)
            else value
            for key, value in columns.items()
        }
        length = max(len(v) for v in arrays.values() if isinstance(v, np.ndarray))
        for key, value in arrays.items():
            block = value if isinstance(value, np.ndarray) else np.full(length, value)
            self.columns.setdefault(key, []).append(block)

    def frame(self) -> pd.DataFrame:
        """
        Concatenate the blocks.

        Returns
        -------
        pd.DataFrame
            All rows; empty if nothing was added.
        """
        return pd.DataFrame(
            {key: np.concatenate(blocks) for key, blocks in self.columns.items()}
        )


def _target_logits(
    vaes: dict[int, suEventGuidedVAE],
    batch: dict,
    sign: torch.Tensor,
    autocast: Autocast,
) -> dict[int, torch.Tensor]:
    """
    Every model's logit for the target player of each game.

    Parameters
    ----------
    vaes : dict[int, suEventGuidedVAE]
        Models by seed.
    batch : dict
        Collated batch on the device.
    sign : torch.Tensor
        ``[B]`` +1/-1 per game (target player 0 or 1).
    autocast : Autocast
        Builds the autocast context.

    Returns
    -------
    dict[int, torch.Tensor]
        ``[B]`` per seed.
    """
    with autocast():
        return {seed: outcome_logits(vae, batch) * sign for seed, vae in vaes.items()}


def minute_occlusion(
    vaes: dict[int, suEventGuidedVAE],
    batch: dict,
    target: torch.Tensor,
    base: dict[int, torch.Tensor],
    autocast: Autocast,
    rows: _Rows,
    games: np.ndarray,
) -> dict[int, torch.Tensor]:
    """
    Contribution of each player's play in each game minute.

    Parameters
    ----------
    vaes : dict[int, suEventGuidedVAE]
        Models by seed.
    batch : dict
        Collated batch on the device.
    target : torch.Tensor
        ``[B]`` target player per game.
    base : dict[int, torch.Tensor]
        Unoccluded target logits per seed.
    autocast : Autocast
        Builds the autocast context.
    rows : _Rows
        Receives ``seed, game, minute, player, is_target, contribution``.
    games : np.ndarray
        Game index (within the split) of each batch row.

    Returns
    -------
    dict[int, torch.Tensor]
        Per seed, ``[B, M]`` contributions summed over both players (for the
        deletion ranking).
    """
    sign = player_sign(target)
    minutes = slice_minutes(batch)
    mask = batch["slice_mask"]
    n_minutes = int(minutes[mask].max()) + 1
    summed = {
        seed: torch.zeros(len(target), n_minutes, device=mask.device) for seed in vaes
    }
    for minute in range(n_minutes):
        for player in (0, 1):
            drop = torch.zeros_like(mask)
            drop[:, player] = (minutes[:, player] == minute) & mask[:, player]
            present = drop[:, player].any(dim=-1)
            if not bool(present.any()):
                continue
            occluded = _target_logits(vaes, drop_slices(batch, drop), sign, autocast)
            keep = present.cpu().numpy()
            for seed in vaes:
                contribution = base[seed] - occluded[seed]
                summed[seed][:, minute] += contribution * present
                rows.add(
                    seed=seed,
                    game=games[keep],
                    minute=minute,
                    player=player,
                    is_target=(target == player)[present],
                    contribution=contribution[present].float(),
                )
    return summed


def channel_occlusion(
    vaes: dict[int, suEventGuidedVAE],
    batch: dict,
    target: torch.Tensor,
    base: dict[int, torch.Tensor],
    autocast: Autocast,
    rows: _Rows,
    games: np.ndarray,
) -> None:
    """
    Contribution of each stat channel of each player (set to its mean).

    Parameters
    ----------
    vaes : dict[int, suEventGuidedVAE]
        Models by seed.
    batch : dict
        Collated batch on the device.
    target : torch.Tensor
        ``[B]`` target player per game.
    base : dict[int, torch.Tensor]
        Unoccluded target logits per seed.
    autocast : Autocast
        Builds the autocast context.
    rows : _Rows
        Receives ``seed, game, channel, player, is_target, contribution``.
    games : np.ndarray
        Game index of each batch row.
    """
    sign = player_sign(target)
    n_channels = next(iter(vaes.values())).transform.n_out
    for channel in range(n_channels):
        for player in (0, 1):
            for seed, vae in vaes.items():
                with channel_occluded(vae, channel, player), autocast():
                    occluded = outcome_logits(vae, batch) * sign
                rows.add(
                    seed=seed,
                    game=games,
                    channel=channel,
                    player=player,
                    is_target=target == player,
                    contribution=(base[seed] - occluded).float(),
                )


def unit_occlusion(
    vaes: dict[int, suEventGuidedVAE],
    samples: list[dict],
    collate: Callable[[list[dict]], dict],
    device: torch.device,
    target: torch.Tensor,
    base: dict[int, torch.Tensor],
    units: Sequence[int],
    kinds: dict[str, torch.Tensor],
    autocast: Autocast,
    rows: _Rows,
    games: np.ndarray,
) -> None:
    """
    Contribution of each unit type's built and lost events, per player.

    Only games where the player has such events are re-run.

    Parameters
    ----------
    vaes : dict[int, suEventGuidedVAE]
        Models by seed.
    samples : list[dict]
        The batch's dataset items (before collation).
    collate : Callable[[list[dict]], dict]
        Collation with the model's event cap.
    device : torch.device
        Device of the models.
    target : torch.Tensor
        ``[B]`` target player per game.
    base : dict[int, torch.Tensor]
        Unoccluded target logits per seed.
    units : Sequence[int]
        Unit ids to occlude.
    kinds : dict[str, torch.Tensor]
        Event type ids per kind, from :func:`unit_event_kinds`.
    autocast : Autocast
        Builds the autocast context.
    rows : _Rows
        Receives ``seed, game, unit, kind, player, is_target, n_events,
        contribution``.
    games : np.ndarray
        Game index of each batch row.
    """
    for unit in units:
        for kind, event_types in kinds.items():
            for player in (0, 1):
                edited, positions, removed = [], [], []
                for position, sample in enumerate(samples):
                    changed, n_removed = remove_unit_events(
                        sample, unit, player, event_types
                    )
                    if n_removed:
                        edited.append(changed)
                        positions.append(position)
                        removed.append(n_removed)
                if not edited:
                    continue
                index = torch.tensor(positions, device=target.device)
                sub_target = target.index_select(0, index)
                sub_batch = _to(collate(edited), device)
                occluded = _target_logits(
                    vaes, sub_batch, player_sign(sub_target), autocast
                )
                for seed in vaes:
                    before = base[seed].index_select(0, index)
                    rows.add(
                        seed=seed,
                        game=games[positions],
                        unit=unit,
                        kind=kind,
                        player=player,
                        is_target=sub_target == player,
                        n_events=np.asarray(removed),
                        contribution=(before - occluded[seed]).float(),
                    )


@dataclass
class _GradientSums:
    """
    Running channel x minute sums of integrated gradients, target first.

    Parameters
    ----------
    signed : dict[int, torch.Tensor]
        Per seed, ``[2, M, C]`` signed sums (target player, then the other).
    absolute : dict[int, torch.Tensor]
        Per seed, the same for absolute attributions.
    """

    signed: dict[int, torch.Tensor] = field(default_factory=dict)
    absolute: dict[int, torch.Tensor] = field(default_factory=dict)

    def add(self, seed: int, signed: torch.Tensor, absolute: torch.Tensor) -> None:
        """
        Add one batch's ``[2 (target, other), M, C]`` sums.

        Parameters
        ----------
        seed : int
            Model seed.
        signed : torch.Tensor
            Signed attributions summed over games.
        absolute : torch.Tensor
            Absolute attributions summed over games.
        """
        for store, value in ((self.signed, signed), (self.absolute, absolute)):
            current = store.get(seed)
            if current is None or current.shape[1] < value.shape[1]:
                grown = value.new_zeros(2, value.shape[1], value.shape[2])
                if current is not None:
                    grown[:, : current.shape[1]] = current
                current = grown
            current[:, : value.shape[1]] += value
            store[seed] = current

    def frame(self, channel_names: list[str]) -> pd.DataFrame:
        """
        Long table of the sums.

        Parameters
        ----------
        channel_names : list[str]
            Names of the scaled channels.

        Returns
        -------
        pd.DataFrame
            ``seed, is_target, minute, channel, attribution, abs_attribution``.
        """
        frames = []
        for seed, signed in self.signed.items():
            roles, minutes, channels = signed.shape
            grid_role, grid_minute, grid_channel = np.meshgrid(
                np.arange(roles), np.arange(minutes), np.arange(channels), indexing="ij"
            )
            frames.append(
                pd.DataFrame(
                    {
                        "seed": seed,
                        "is_target": grid_role.ravel() == 0,
                        "minute": grid_minute.ravel(),
                        "channel": np.asarray(channel_names)[grid_channel.ravel()],
                        "attribution": signed.cpu().numpy().ravel(),
                        "abs_attribution": self.absolute[seed].cpu().numpy().ravel(),
                    }
                )
            )
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def gradient_attribution(
    vae: suEventGuidedVAE,
    batch: dict,
    target: torch.Tensor,
    steps: int,
    seed: int,
    rows: dict[str, _Rows],
    sums: _GradientSums,
    games: np.ndarray,
    baseline: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Integrated gradients of the target player's logit, summarised.

    Parameters
    ----------
    vae : suEventGuidedVAE
        One model.
    batch : dict
        Collated batch on the device.
    target : torch.Tensor
        ``[B]`` target player per game.
    steps : int
        Integration steps.
    seed : int
        Model seed (for the rows).
    rows : dict[str, _Rows]
        ``gradients_minute`` receives ``seed, game, player, is_target, minute,
        attribution, abs_attribution`` (summed over channels);
        ``gradients_channel`` the same per ``channel`` (summed over time);
        ``gradients_check`` receives ``seed, game, total, gap``.
    sums : _GradientSums
        Running channel x minute sums across games.
    games : np.ndarray
        Game index of each batch row.
    baseline : torch.Tensor | None
        ``[M, C]`` baseline per game minute; None uses the whole-game mean,
        by default None.

    Returns
    -------
    torch.Tensor
        ``[B, M]`` absolute attribution per minute, both players (for the
        deletion ranking).
    """
    attribution, gap = integrated_gradients(
        vae, batch, player_sign(target), steps, baseline
    )
    valid = batch["stat_mask"]
    minutes = _minute_index(batch["stat_loops"])
    n_minutes = int(minutes[valid].max()) + 1
    batch_size, _, _, n_channels = attribution.shape
    rows["gradients_check"].add(
        seed=seed, game=games, total=attribution.sum(dim=(1, 2, 3)), gap=gap
    )

    signed_time = _per_minute(attribution.sum(-1), minutes, valid, n_minutes)
    abs_time = _per_minute(attribution.abs().sum(-1), minutes, valid, n_minutes)
    for player in (0, 1):
        is_target = target == player
        rows["gradients_minute"].add(
            seed=seed,
            game=np.repeat(games, n_minutes),
            player=player,
            is_target=is_target.repeat_interleave(n_minutes),
            minute=np.tile(np.arange(n_minutes), batch_size),
            attribution=signed_time[:, player].reshape(-1),
            abs_attribution=abs_time[:, player].reshape(-1),
        )
        rows["gradients_channel"].add(
            seed=seed,
            game=np.repeat(games, n_channels),
            player=player,
            is_target=is_target.repeat_interleave(n_channels),
            channel=np.tile(np.arange(n_channels), batch_size),
            attribution=attribution[:, player].sum(1).reshape(-1),
            abs_attribution=attribution[:, player].abs().sum(1).reshape(-1),
        )

    # Channel x minute per stream, then target player first, summed over games.
    per_channel = attribution.new_zeros(batch_size, 2, n_minutes, n_channels)
    per_channel_abs = torch.zeros_like(per_channel)
    index = minutes.clamp(0, n_minutes - 1).unsqueeze(-1).expand(-1, -1, -1, n_channels)
    weights = valid.unsqueeze(-1)
    per_channel.scatter_add_(2, index, attribution * weights)
    per_channel_abs.scatter_add_(2, index, attribution.abs() * weights)
    order = torch.stack([target, 1 - target], dim=1)
    gather = order[:, :, None, None].expand_as(per_channel)
    sums.add(
        seed,
        per_channel.gather(1, gather).sum(0),
        per_channel_abs.gather(1, gather).sum(0),
    )
    return abs_time.sum(1)


@dataclass
class _EventSums:
    """
    Running per-(unit, type, role) sums of level-1 attention.

    Parameters
    ----------
    lift : dict[int, np.ndarray]
        Per seed, summed lift per flat key.
    weight : dict[int, np.ndarray]
        Per seed, summed weight per flat key.
    count : dict[int, np.ndarray]
        Per seed, events per flat key.
    """

    lift: dict[int, np.ndarray] = field(default_factory=dict)
    weight: dict[int, np.ndarray] = field(default_factory=dict)
    count: dict[int, np.ndarray] = field(default_factory=dict)

    def add(
        self,
        seed: int,
        key: np.ndarray,
        lift: np.ndarray,
        weight: np.ndarray,
        size: int,
    ) -> None:
        """
        Add one batch's events.

        Parameters
        ----------
        seed : int
            Model seed.
        key : np.ndarray
            Flat ``(unit, type, is_target)`` key per event.
        lift : np.ndarray
            Lift per event.
        weight : np.ndarray
            Weight per event.
        size : int
            Number of possible keys.
        """
        for store, values in (
            (self.lift, lift),
            (self.weight, weight),
            (self.count, None),
        ):
            current = store.setdefault(seed, np.zeros(size))
            current += np.bincount(key, weights=values, minlength=size)

    def frame(self, n_types: int) -> pd.DataFrame:
        """
        Long table of the sums (only keys that occurred).

        Parameters
        ----------
        n_types : int
            Size of the event-type vocabulary.

        Returns
        -------
        pd.DataFrame
            ``seed, unit, type, is_target, n_events, lift_sum, weight_sum``.
        """
        frames = []
        for seed, count in self.count.items():
            key = np.nonzero(count)[0]
            frames.append(
                pd.DataFrame(
                    {
                        "seed": seed,
                        "unit": key // (n_types * 2),
                        "type": (key // 2) % n_types,
                        "is_target": key % 2 == 1,
                        "n_events": count[key],
                        "lift_sum": self.lift[seed][key],
                        "weight_sum": self.weight[seed][key],
                    }
                )
            )
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def attention_attribution(
    vae: suEventGuidedVAE,
    batch: dict,
    target: torch.Tensor,
    seed: int,
    rows: _Rows,
    events: _EventSums,
    vocab_sizes: tuple[int, int],
    games: np.ndarray,
) -> torch.Tensor:
    """
    Record both attention levels for one batch.

    Parameters
    ----------
    vae : suEventGuidedVAE
        One model.
    batch : dict
        Collated batch on the device.
    target : torch.Tensor
        ``[B]`` target player per game.
    seed : int
        Model seed.
    rows : _Rows
        Receives ``seed, game, player, is_target, minute, rollout`` (the
        summary token's rollout weight summed per minute).
    events : _EventSums
        Running level-1 sums.
    vocab_sizes : tuple[int, int]
        Unit and event-type vocabulary sizes.
    games : np.ndarray
        Game index of each batch row.

    Returns
    -------
    torch.Tensor
        ``[B, M]`` rollout weight per minute, both players (for the deletion
        ranking).
    """
    with AttentionRecorder(vae) as recorder, torch.enable_grad():
        outcome_logits(vae, batch)
    rollout = slice_rollout(recorder.layer_weights, batch)
    minutes = slice_minutes(batch)
    mask = batch["slice_mask"]
    n_minutes = int(minutes[mask].max()) + 1
    per_minute = _per_minute(rollout, minutes, mask, n_minutes)
    batch_size = len(target)
    for player in (0, 1):
        rows.add(
            seed=seed,
            game=np.repeat(games, n_minutes),
            player=player,
            is_target=(target == player).repeat_interleave(n_minutes),
            minute=np.tile(np.arange(n_minutes), batch_size),
            rollout=per_minute[:, player].reshape(-1),
        )

    n_units, n_types = vocab_sizes
    attended = event_attention(recorder.slice_weights[0], batch)
    is_target = (target[attended["game"]] == attended["player"]).long()
    key = (attended["unit"] * n_types + attended["type"]) * 2 + is_target
    events.add(
        seed,
        key.cpu().numpy(),
        attended["lift"].cpu().numpy(),
        attended["weight"].cpu().numpy(),
        n_units * n_types * 2,
    )
    return per_minute.sum(1)


def deletion_curves(
    vae: suEventGuidedVAE,
    batch: dict,
    target: torch.Tensor,
    scores: dict[str, torch.Tensor],
    fractions: Sequence[float],
    autocast: Autocast,
    rows: _Rows,
    games: np.ndarray,
) -> None:
    """
    Delete each game's top-ranked minutes (both players) and re-score it.

    Parameters
    ----------
    vae : suEventGuidedVAE
        The served model.
    batch : dict
        Collated batch on the device.
    target : torch.Tensor
        ``[B]`` target player per game.
    scores : dict[str, torch.Tensor]
        ``[B, M]`` minute scores per ranking method (higher = more important).
    fractions : Sequence[float]
        Shares of each game's minutes to delete.
    autocast : Autocast
        Builds the autocast context.
    rows : _Rows
        Receives ``method, fraction, game, target_logit, correct``.
    games : np.ndarray
        Game index of each batch row.
    """
    sign = player_sign(target)
    minutes = slice_minutes(batch)
    mask = batch["slice_mask"]
    batch_size = len(target)
    for method, score in scores.items():
        n_minutes = score.shape[1]
        present = _per_minute(mask.float(), minutes, mask, n_minutes).sum(1) > 0
        ranked = score.masked_fill(~present, float("-inf"))
        order = ranked.argsort(dim=1, descending=True)
        positions = torch.arange(n_minutes, device=order.device).expand_as(order)
        rank = torch.empty_like(order).scatter_(1, order, positions)
        n_present = present.sum(1)
        flat_minutes = minutes.clamp(0, n_minutes - 1).reshape(batch_size, -1)
        for fraction in fractions:
            n_delete = torch.round(n_present.float() * fraction).long()
            deleted = (rank < n_delete.unsqueeze(1)) & present
            drop = deleted.gather(1, flat_minutes).reshape_as(mask) & mask
            with autocast():
                logit = outcome_logits(vae, drop_slices(batch, drop)) * sign
            rows.add(
                method=method,
                fraction=fraction,
                game=games,
                target_logit=logit.float(),
                correct=logit > 0,
            )


def _dataset(
    model: LitEventGuidedVAE, split: EventSplit, crop_s: float | None
) -> EventSequenceDataset:
    """
    Serve a split with the model's own data settings.

    Parameters
    ----------
    model : LitEventGuidedVAE
        Model whose ``data_config`` sets slicing and the tail drop.
    split : EventSplit
        Split to serve.
    crop_s : float | None
        Fixed cutoff in game seconds; None is the whole game minus the tail.

    Returns
    -------
    EventSequenceDataset
        The dataset.
    """
    data_config = model.hparams["data_config"]
    return EventSequenceDataset(
        split,
        slice_ticks=data_config["slice_ticks"],
        drop_tail_frac=data_config["drop_tail_frac"],
        crop=crop_s,
    )


def interpret_split(
    models: dict[int, LitEventGuidedVAE],
    split: EventSplit,
    crop_s: float | None,
    device: torch.device,
    settings: InterpretSettings,
) -> dict[str, pd.DataFrame]:
    """
    Run every method over one split for every model, explaining the winner.

    Parameters
    ----------
    models : dict[int, LitEventGuidedVAE]
        Trained models by seed, in eval mode; they share data settings.
    split : EventSplit
        Split to explain.
    crop_s : float | None
        Fixed cutoff in game seconds; None is the whole game minus the tail.
    device : torch.device
        Device of the models.
    settings : InterpretSettings
        Units, steps, batch size, precision and the deletion model.

    Returns
    -------
    dict[str, pd.DataFrame]
        The tables of :data:`ROW_TABLES` plus ``gradients_channel_minute``
        and ``attention_events``. ``game`` columns index the split's replays;
        ``deletion`` is empty without a deletion seed.
    """
    first = next(iter(models.values()))
    dataset = _dataset(first, split, crop_s)
    collate = _collate_for(first)
    vaes = {seed: _vae(model) for seed, model in models.items()}
    channel_names = list(_vae(first).transform.output_names)
    vocab_sizes = (
        len(first.hparams["unit_vocab"]),
        len(first.hparams["event_type_names"]),
    )
    kinds = unit_event_kinds(first.hparams["event_type_names"])
    baselines = settings.baseline_by_minute or {}

    def autocast() -> torch.autocast:
        return autocast_context(device, settings.bf16)

    rows = {name: _Rows() for name in ROW_TABLES}
    gradient_sums, event_sums = _GradientSums(), _EventSums()

    for start in range(0, len(dataset), settings.batch_size):
        positions = list(range(start, min(start + settings.batch_size, len(dataset))))
        samples = [dataset[i] for i in positions]
        batch = _to(collate(samples), device)
        games = dataset.replay_indices[positions].numpy()
        target = winner_index(batch["label"])
        rows["games"].add(
            game=games,
            label=batch["label"],
            horizon_s=dataset.horizon_loops[games].numpy() / GAME_LOOPS_PER_SECOND,
        )

        base = _target_logits(vaes, batch, player_sign(target), autocast)
        minute_scores = minute_occlusion(
            vaes, batch, target, base, autocast, rows["minute_occlusion"], games
        )
        channel_occlusion(
            vaes, batch, target, base, autocast, rows["channel_occlusion"], games
        )
        unit_occlusion(
            vaes,
            samples,
            collate,
            device,
            target,
            base,
            settings.units,
            kinds,
            autocast,
            rows["unit_occlusion"],
            games,
        )
        gradient_scores, attention_scores = {}, {}
        for seed, vae in vaes.items():
            gradient_scores[seed] = gradient_attribution(
                vae,
                batch,
                target,
                settings.ig_steps,
                seed,
                rows,
                gradient_sums,
                games,
                baselines.get(seed),
            )
            attention_scores[seed] = attention_attribution(
                vae,
                batch,
                target,
                seed,
                rows["attention_minute"],
                event_sums,
                vocab_sizes,
                games,
            )

        if settings.deletion_seed is not None:
            seed = settings.deletion_seed
            n_minutes = minute_scores[seed].shape[1]
            generator = torch.Generator().manual_seed(settings.random_seed + start)
            scores = {
                "occlusion": minute_scores[seed],
                "gradients": _pad_minutes(gradient_scores[seed], n_minutes),
                "attention": _pad_minutes(attention_scores[seed], n_minutes),
                "random": torch.rand(len(target), n_minutes, generator=generator).to(
                    device
                ),
            }
            deletion_curves(
                vaes[seed],
                batch,
                target,
                scores,
                settings.deletion_fractions,
                autocast,
                rows["deletion"],
                games,
            )

    out = {name: accumulated.frame() for name, accumulated in rows.items()}
    out["gradients_channel_minute"] = gradient_sums.frame(channel_names)
    out["attention_events"] = event_sums.frame(vocab_sizes[1])
    for name in ("channel_occlusion", "gradients_channel"):
        out[name]["channel"] = np.asarray(channel_names)[out[name]["channel"]]
    return out


def explain_game(
    model: LitEventGuidedVAE,
    sample: dict,
    player: int,
    units: Sequence[int],
    device: torch.device,
    top_k: int = 5,
    ig_steps: int = 32,
    bf16: bool = True,
    baseline_by_minute: torch.Tensor | None = None,
) -> dict:
    """
    Explain one game for one (coached) player: what moved their win chance.

    Contributions are in logit units of *that player's* predicted chance of
    winning; positive means the input raised it.

    Parameters
    ----------
    model : LitEventGuidedVAE
        Trained model in eval mode.
    sample : dict
        One item of ``EventSequenceDataset`` (already cut to the condition).
    player : int
        The coached player (0 or 1, in the replay's player order).
    units : Sequence[int]
        Unit ids eligible for the unit table.
    device : torch.device
        Device of the model.
    top_k : int
        Items per table, by default 5.
    ig_steps : int
        Integrated-gradients steps for the stats' peak times, by default 32.
    bf16 : bool
        Run occlusion passes under bf16 autocast on CUDA, by default True.
    baseline_by_minute : torch.Tensor | None
        ``[M, C]`` integrated-gradients baseline per game minute; None uses
        the whole-game mean, by default None.

    Returns
    -------
    dict
        ``player``, ``p_win``; ``own_moments`` and ``opponent_moments``
        (``start``, ``end`` as ``m:ss``, ``contribution``) ranked by
        absolute contribution; ``stats`` (``channel``, ``contribution``,
        ``peak_start``, ``peak_end``); ``units`` (``unit``, ``kind`` = built
        or lost, ``n_events``, ``contribution``).
    """
    vae = _vae(model)
    vaes = {0: vae}
    batch = _to(_collate_for(model)([sample]), device)
    target = torch.tensor([player], device=device)
    games = np.zeros(1, dtype=np.int64)

    def autocast() -> torch.autocast:
        return autocast_context(device, bf16)

    base = _target_logits(vaes, batch, player_sign(target), autocast)
    tables = {name: _Rows() for name in ("minutes", "channels", "units")}
    minute_occlusion(vaes, batch, target, base, autocast, tables["minutes"], games)
    channel_occlusion(vaes, batch, target, base, autocast, tables["channels"], games)
    unit_occlusion(
        vaes,
        [sample],
        _collate_for(model),
        device,
        target,
        base,
        units,
        unit_event_kinds(model.hparams["event_type_names"]),
        autocast,
        tables["units"],
        games,
    )

    def ranked(frame: pd.DataFrame) -> pd.DataFrame:
        order = frame["contribution"].abs().sort_values(ascending=False).index
        return frame.loc[order].head(top_k)

    def moments(own: bool) -> list[dict]:
        frame = tables["minutes"].frame()
        rows = ranked(frame[frame["is_target"] == own])
        return [
            {
                "start": format_mmss(60 * row.minute),
                "end": format_mmss(60 * (row.minute + 1)),
                "contribution": float(row.contribution),
            }
            for row in rows.itertuples()
        ]

    # Peak minute of each own stat channel, from integrated gradients.
    attribution, _ = integrated_gradients(
        vae, batch, player_sign(target), ig_steps, baseline_by_minute
    )
    stat_minutes = _minute_index(batch["stat_loops"])[0, player]
    own_attr = attribution[0, player].abs()  # [Ls, C]
    valid = batch["stat_mask"][0, player]
    n_minutes = int(stat_minutes[valid].max()) + 1
    per_minute = own_attr.new_zeros(n_minutes, own_attr.shape[1])
    per_minute.index_add_(0, stat_minutes[valid], own_attr[valid])
    peak = per_minute.argmax(dim=0).cpu().numpy()

    channel_names = list(vae.transform.output_names)
    channels = tables["channels"].frame()
    stats = [
        {
            "channel": channel_names[int(row.channel)],
            "contribution": float(row.contribution),
            "peak_start": format_mmss(60 * peak[int(row.channel)]),
            "peak_end": format_mmss(60 * (peak[int(row.channel)] + 1)),
        }
        for row in ranked(channels[channels["is_target"]]).itertuples()
    ]

    unit_names = model.hparams["unit_vocab"]
    unit_frame = tables["units"].frame()
    unit_rows = []
    if not unit_frame.empty:
        for row in ranked(unit_frame[unit_frame["is_target"]]).itertuples():
            unit_rows.append(
                {
                    "unit": unit_names[int(row.unit)],
                    "kind": row.kind,
                    "n_events": int(row.n_events),
                    "contribution": float(row.contribution),
                }
            )
    return {
        "player": player,
        "p_win": float(torch.sigmoid(base[0][0])),
        "own_moments": moments(own=True),
        "opponent_moments": moments(own=False),
        "stats": stats,
        "units": unit_rows,
    }
