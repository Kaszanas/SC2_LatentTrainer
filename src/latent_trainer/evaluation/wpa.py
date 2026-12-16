"""
Win-probability curves of the event model, tick by tick (feedback probe).

Following Win Probability Added (Xenopoulos et al., 2020), the model's
probability that player 0 wins after every slice of the game, from the game
so far. The model is causal, so one pass over the whole game gives every
step: the latent of tick ``t`` depends only on slices ``<= t``.

The encoder reads each player's stream on its own and only the classifier
combines the two latents, so the change over one step can be split between the
players from the same pass. With ``v(A)`` the logit when the players in ``A``
have advanced to the new step and the others have not, the exact two-player
Shapley shares are::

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

from latent_trainer.evaluation.metrics import sigmoid
from latent_trainer.evaluation.predict import autocast_context
from latent_trainer.features.data_utils import collate_event_sequences
from latent_trainer.features.perception_action_cycle import GAME_LOOPS_PER_SECOND
from latent_trainer.features.type import EventSequenceDataset, EventSplit
from latent_trainer.models.event_guided_vae import pair_mask, suEventGuidedVAE
from latent_trainer.models.lightning.lit_event_guided_vae import LitEventGuidedVAE

LOST_ARMY_CHANNELS: tuple[str, ...] = ("mineralsLostArmy", "vespeneLostArmy")
UNIT_DIED = "UnitDied"
SCALES: tuple[str, ...] = ("prob", "logit")


@torch.no_grad()
def batch_logits(
    vae: suEventGuidedVAE, batch: dict, autocast: torch.autocast
) -> dict[str, torch.Tensor]:
    """
    Logits of every game after every tick, with each player advanced alone.

    Parameters
    ----------
    vae : suEventGuidedVAE
        Model in eval mode.
    batch : dict
        Collated batch on the model's device.
    autocast : torch.autocast
        Precision context of the forward pass.

    Returns
    -------
    dict[str, torch.Tensor]
        "Player 0 wins" logits ``[B, S]``: ``both`` (both players at tick
        ``t``), ``p0_only`` (player 0 at ``t``, player 1 at ``t - 1``) and
        ``p1_only``; the last two are NaN at tick 0.
    """
    with autocast:
        mu, _ = vae.encode(batch)
    mu = mu.float()  # [B, 2, S, L]
    both = vae.tick_logits(mu)
    earlier = torch.cat([mu[:, :, :1], mu[:, :, :-1]], dim=2)  # tick t - 1
    p0_only = vae.tick_logits(torch.stack([mu[:, 0], earlier[:, 1]], dim=1))
    p1_only = vae.tick_logits(torch.stack([earlier[:, 0], mu[:, 1]], dim=1))
    p0_only[:, 0] = float("nan")
    p1_only[:, 0] = float("nan")
    return {"both": both, "p0_only": p0_only, "p1_only": p1_only}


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
        # Only the ticks both players have are steps.
        on_grid = np.isin(slice_loops, loops)
        positions, slice_loops = positions[on_grid], slice_loops[on_grid]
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
    batch_games: int = 16,
    bf16: bool = True,
) -> pd.DataFrame:
    """
    Per-step win-probability curves of every game of a split.

    The whole game is used (no tail drop), so the curves reach the last
    tick; ``full_horizon_s`` marks where the checkpoint's "full" condition
    stops, and later steps are the dropped tail. Steps are the ticks both
    players have.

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
        Games per forward pass, by default 16.
    bf16 : bool
        Run under bf16 autocast on CUDA, by default True.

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
        logits = {
            name: values.cpu().numpy()
            for name, values in batch_logits(vae, batch, autocast).items()
        }
        shared = pair_mask(cpu_batch).numpy()
        for game in range(cpu_batch["label"].shape[0]):
            replay = int(dataset.replay_indices[chosen[position]])
            position += 1
            ticks = np.flatnonzero(shared[game])
            loops = cpu_batch["slice_loops"][game, 0].numpy()[ticks]
            frame = pd.DataFrame(
                {
                    "step": np.arange(len(ticks)),
                    "loop": loops,
                    "t_s": loops / GAME_LOOPS_PER_SECOND,
                    **{
                        f"logit_{name}": values[game, ticks]
                        for name, values in logits.items()
                    },
                    **step_activity(cpu_batch, game, loops, lost_channels, died_type),
                }
            )
            frame.insert(0, "replay_id", replay_ids[replay])
            frame.insert(1, "game", replay)
            frame.insert(2, "label", int(split.labels[replay]))
            frame["horizon_s"] = float(loops[-1]) / GAME_LOOPS_PER_SECOND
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
