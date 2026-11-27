"""
Win-probability curves of the event model, tick by tick (feedback probe, part 1).

Following Win Probability Added (Xenopoulos et al., 2020), the model's
probability that player 0 wins is recomputed after every slice of the game,
from the game so far. Prefixes are not re-cropped: each game is collated once
and the slices after the prefix are hidden from the encoder, which gives the
same logits as cropping (see ``test_dropping_the_tail_equals_cropping_the_game``).

The encoder reads each player's stream on its own and only the classifier
combines the two latents, so the change over one step can be split between the
players without extra passes. With ``v(A)`` the logit when the players in
``A`` have advanced to the new step and the others have not, the exact
two-player Shapley shares are::

    phi_0 = ((v({0}) - v({})) + (v({0, 1}) - v({1}))) / 2
    phi_1 = ((v({1}) - v({})) + (v({0, 1}) - v({0}))) / 2

which add up to the step's change. The interaction ``v({0,1}) - v({0}) -
v({1}) + v({})`` measures how much the split depends on the order; the
classifier never saw one player a step ahead of the other, so a large
interaction means the split is unreliable. The saved table keeps the four
logits per step, so the shares can be recomputed on either scale.
"""

from __future__ import annotations

import functools
from typing import cast

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

from latent_trainer.evaluation.attribution import drop_slices
from latent_trainer.evaluation.metrics import sigmoid
from latent_trainer.evaluation.predict import autocast_context
from latent_trainer.features.data_utils import collate_event_sequences
from latent_trainer.features.perception_action_cycle import GAME_LOOPS_PER_SECOND
from latent_trainer.features.type import EventSequenceDataset, EventSplit
from latent_trainer.models.event_guided_vae import suEventGuidedVAE
from latent_trainer.models.lightning.lit_event_guided_vae import LitEventGuidedVAE

LOST_ARMY_CHANNELS: tuple[str, ...] = ("mineralsLostArmy", "vespeneLostArmy")
UNIT_DIED = "UnitDied"
SCALES: tuple[str, ...] = ("prob", "logit")


def prefix_loops(slice_loops: torch.Tensor, slice_mask: torch.Tensor) -> torch.Tensor:
    """
    Return the end loops of a game's steps: every distinct slice end, sorted.

    Parameters
    ----------
    slice_loops : torch.Tensor
        ``[2, S]`` loop of each slice's last tick.
    slice_mask : torch.Tensor
        ``[2, S]`` real slices.

    Returns
    -------
    torch.Tensor
        ``[n]`` sorted loops; step ``j`` shows every slice ending at or before
        ``loops[j]``.
    """
    return torch.unique(slice_loops[slice_mask])


def visible_slices(
    slice_loops: torch.Tensor, slice_mask: torch.Tensor, loops: torch.Tensor
) -> torch.Tensor:
    """
    Return which slices each prefix shows.

    Parameters
    ----------
    slice_loops : torch.Tensor
        ``[2, S]`` loop of each slice's last tick.
    slice_mask : torch.Tensor
        ``[2, S]`` real slices.
    loops : torch.Tensor
        ``[n]`` prefix end loops.

    Returns
    -------
    torch.Tensor
        ``[n, 2, S]`` bool; True for real slices ending at or before the
        prefix's loop.
    """
    return slice_mask.unsqueeze(0) & (slice_loops.unsqueeze(0) <= loops.view(-1, 1, 1))


def prefix_batch(batch: dict, game: int, visible: torch.Tensor) -> dict:
    """
    Copy one game of a collated batch once per prefix, hiding later slices.

    Level 1 runs only on the visible slices (``slice_valid_index`` is rebuilt
    from the reduced mask); hidden slices are padding at level 2, so the
    result is the same as building their tokens and ignoring them.

    Parameters
    ----------
    batch : dict
        Collated batch.
    game : int
        Position of the game in the batch.
    visible : torch.Tensor
        ``[n, 2, S]`` slices each copy may show.

    Returns
    -------
    dict
        A batch of ``n`` copies of the game.
    """
    index = torch.full(
        (visible.shape[0],), game, dtype=torch.long, device=visible.device
    )
    copies = {
        key: value.index_select(0, index)
        for key, value in batch.items()
        if key != "slice_valid_index"
    }
    copies = drop_slices(copies, copies["slice_mask"] & ~visible)
    copies["slice_valid_index"] = copies["slice_mask"].reshape(-1).nonzero()[:, 0]
    return copies


@torch.no_grad()
def game_logits(
    vae: suEventGuidedVAE,
    batch: dict,
    game: int,
    chunk: int,
    autocast: torch.autocast,
    slice_budget: int = 8192,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """
    Logits of one game after every step, with each player advanced alone.

    Parameters
    ----------
    vae : suEventGuidedVAE
        Model in eval mode.
    batch : dict
        Collated batch on the model's device.
    game : int
        Position of the game in the batch.
    chunk : int
        Most prefixes encoded per forward pass.
    autocast : torch.autocast
        Precision context of the forward passes.
    slice_budget : int
        Most padded slices (copies x players x batch slices) per forward
        pass. Every copy carries the batch's full slice and event buffers,
        so long games get fewer copies per pass, by default 8192.

    Returns
    -------
    tuple[torch.Tensor, dict[str, torch.Tensor]]
        The step end loops ``[n]`` and the "player 0 wins" logits ``[n]``:
        ``both`` (both players at step ``j``), ``p0_only`` (player 0 at ``j``,
        player 1 at ``j - 1``) and ``p1_only``; the last two are NaN at
        step 0.
    """
    loops = prefix_loops(batch["slice_loops"][game], batch["slice_mask"][game])
    visible = visible_slices(
        batch["slice_loops"][game], batch["slice_mask"][game], loops
    )
    per_pass = max(1, min(chunk, slice_budget // visible[0].numel()))
    parts = []
    for start in range(0, len(loops), per_pass):
        copies = prefix_batch(batch, game, visible[start : start + per_pass])
        with autocast:
            mu, _ = vae.encode(copies)
        parts.append(mu.float())
    mu = torch.cat(parts)  # [n, 2, d]

    n = len(loops)
    pairs = [mu]
    if n > 1:
        pairs.append(torch.stack([mu[1:, 0], mu[:-1, 1]], dim=1))
        pairs.append(torch.stack([mu[:-1, 0], mu[1:, 1]], dim=1))
    logits = vae.cls(torch.cat(pairs))[:, 0].float()
    missing = logits.new_full((1,), float("nan"))
    return loops, {
        "both": logits[:n],
        "p0_only": torch.cat([missing, logits[n : 2 * n - 1]]),
        "p1_only": torch.cat([missing, logits[2 * n - 1 :]]),
    }


def step_activity(
    batch: dict,
    game: int,
    loops: np.ndarray,
    lost_channels: list[int],
    died_type: int,
) -> dict[str, np.ndarray]:
    """
    Count what happened in each step of one game, per player.

    Parameters
    ----------
    batch : dict
        Collated batch, on the CPU.
    game : int
        Position of the game in the batch.
    loops : np.ndarray
        ``[n]`` step end loops.
    lost_channels : list[int]
        Raw stat channels of the cumulative army value lost.
    died_type : int
        Event type id of unit deaths.

    Returns
    -------
    dict[str, np.ndarray]
        ``lost_army_p{p}`` (army value lost during the step), ``deaths_p{p}``
        (UnitDied events) and ``events_p{p}`` (all events, before the cap),
        each ``[n]``.
    """
    n = len(loops)
    out: dict[str, np.ndarray] = {}
    for player in (0, 1):
        mask = batch["slice_mask"][game, player].numpy()
        positions = np.flatnonzero(mask)
        slice_loops = batch["slice_loops"][game, player].numpy()[positions]
        steps = np.searchsorted(loops, slice_loops)

        rows = batch["slice_stat_index"][game, player].numpy()[positions]
        values = batch["stat_values"][game, player].numpy()[rows][:, lost_channels]
        cumulative = np.full(n, np.nan)
        cumulative[steps] = values.sum(axis=1)
        cumulative = pd.Series(cumulative).ffill().fillna(0.0).to_numpy()
        out[f"lost_army_p{player}"] = np.clip(
            np.diff(cumulative, prepend=0.0), 0.0, None
        )

        events = np.zeros(n)
        np.add.at(events, steps, batch["evt_count"][game, player].numpy()[positions])
        out[f"events_p{player}"] = events

        died = batch["evt_mask"][game, player] & (
            batch["evt_type"][game, player] == died_type
        )
        per_slice = np.bincount(
            batch["evt_slice"][game, player][died].numpy(), minlength=len(mask)
        )
        deaths = np.zeros(n)
        np.add.at(deaths, steps, per_slice[positions])
        out[f"deaths_p{player}"] = deaths
    return out


@torch.no_grad()
def win_curves(
    model: LitEventGuidedVAE,
    split: EventSplit,
    replay_ids: list[str],
    device: torch.device,
    games: list[int] | None = None,
    batch_games: int = 8,
    chunk: int = 64,
    bf16: bool = True,
    slice_budget: int = 8192,
) -> pd.DataFrame:
    """
    Per-step win-probability curves of every game of a split.

    The whole game is used (no tail drop), so the curves reach the last
    tick; ``full_horizon_s`` marks where the checkpoint's "full" condition
    stops, and later steps are the dropped tail.

    Parameters
    ----------
    model : LitEventGuidedVAE
        Trained model in eval mode.
    split : EventSplit
        Split to run.
    replay_ids : list[str]
        Replay id per replay of the split, in split order.
    device : torch.device
        Device of the model.
    games : list[int] | None
        Replay indices to run; None runs every game, by default None.
    batch_games : int
        Games collated together, by default 8.
    chunk : int
        Most prefixes per forward pass, by default 64.
    bf16 : bool
        Run under bf16 autocast on CUDA, by default True.
    slice_budget : int
        Most padded slices per forward pass (see :func:`game_logits`), by
        default 8192.

    Returns
    -------
    pd.DataFrame
        One row per (game, step): ``replay_id, game, label, step, loop, t_s,
        horizon_s, full_horizon_s``, the logits ``logit_both,
        logit_p0_only, logit_p1_only`` and the activity columns of
        :func:`step_activity`.
    """
    vae = cast(suEventGuidedVAE, model.model)
    data_config = model.hparams["data_config"]
    channel_names = list(model.hparams["channel_names"])
    lost_channels = [channel_names.index(name) for name in LOST_ARMY_CHANNELS]
    died_type = list(model.hparams["event_type_names"]).index(UNIT_DIED)
    autocast = autocast_context(device, bf16)

    dataset = EventSequenceDataset(
        split, slice_ticks=data_config["slice_ticks"], drop_tail_frac=0.0
    )
    full = EventSequenceDataset(
        split,
        slice_ticks=data_config["slice_ticks"],
        drop_tail_frac=data_config["drop_tail_frac"],
    )
    chosen = list(range(len(dataset))) if games is None else list(games)
    loader = DataLoader(
        Subset(dataset, chosen),
        batch_size=batch_games,
        shuffle=False,
        collate_fn=functools.partial(
            collate_event_sequences,
            max_events_per_slice=data_config["max_events_per_slice"],
        ),
    )

    frames = []
    position = 0
    for cpu_batch in loader:
        batch = {key: value.to(device) for key, value in cpu_batch.items()}
        for game in range(cpu_batch["label"].shape[0]):
            replay = int(dataset.replay_indices[chosen[position]])
            position += 1
            loops, logits = game_logits(vae, batch, game, chunk, autocast, slice_budget)
            loops_np = loops.cpu().numpy()
            frame = pd.DataFrame(
                {
                    "step": np.arange(len(loops_np)),
                    "loop": loops_np,
                    "t_s": loops_np / GAME_LOOPS_PER_SECOND,
                    **{
                        f"logit_{name}": values.cpu().numpy()
                        for name, values in logits.items()
                    },
                    **step_activity(
                        cpu_batch, game, loops_np, lost_channels, died_type
                    ),
                }
            )
            frame.insert(0, "replay_id", replay_ids[replay])
            frame.insert(1, "game", replay)
            frame.insert(2, "label", int(split.labels[replay]))
            frame["horizon_s"] = float(loops_np[-1]) / GAME_LOOPS_PER_SECOND
            frame["full_horizon_s"] = (
                float(full.horizon_loops[replay]) / GAME_LOOPS_PER_SECOND
            )
            frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def shapley_steps(curves: pd.DataFrame, scale: str = "prob") -> pd.DataFrame:
    """
    Split each step's change in "player 0 wins" between the two players.

    Parameters
    ----------
    curves : pd.DataFrame
        Output of :func:`win_curves`, optionally with a ``seed`` column.
    scale : str
        ``"prob"`` (probabilities, as WPA) or ``"logit"``, by default "prob".

    Returns
    -------
    pd.DataFrame
        ``curves`` sorted by game and step with ``value`` (player 0's win
        chance on that scale), ``delta``, ``phi_p0``, ``phi_p1`` (shares of
        ``delta``), ``interaction``, ``own_p0``/``own_p1`` (each player's
        share of the change in *their own* win chance: ``phi_p0`` and
        ``-phi_p1``) and ``winner`` (index of the winning player); the
        change columns are NaN at step 0.

    Raises
    ------
    ValueError
        If ``scale`` is unknown.
    """
    if scale not in SCALES:
        raise ValueError(f"scale must be one of {SCALES}, got {scale!r}")
    keys = ["seed", "game"] if "seed" in curves.columns else ["game"]
    out = curves.sort_values([*keys, "step"]).reset_index(drop=True)

    def on_scale(column: str) -> np.ndarray:
        values = out[column].to_numpy(np.float64)
        return sigmoid(values) if scale == "prob" else values

    both, p0_only, p1_only = (
        on_scale(f"logit_{name}") for name in ("both", "p0_only", "p1_only")
    )
    out["value"] = both
    before = out.groupby(keys, sort=False)["value"].shift(1).to_numpy()
    out["delta"] = both - before
    out["phi_p0"] = 0.5 * ((p0_only - before) + (both - p1_only))
    out["phi_p1"] = 0.5 * ((p1_only - before) + (both - p0_only))
    out["interaction"] = both - p0_only - p1_only + before
    out["own_p0"] = out["phi_p0"]
    out["own_p1"] = -out["phi_p1"]
    out["winner"] = 1 - out["label"]
    return out
