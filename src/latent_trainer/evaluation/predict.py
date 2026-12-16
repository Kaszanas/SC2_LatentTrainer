"""
Per-tick predictions of a trained event model on one split.

The model is causal, so one pass over each whole game (minus the dropped
tail) gives its win probability after every tick, from the game so far: the
table written here has one row per game and tick both players have. Every
metric, table and figure is computed from it, so no later step needs the
model again; any single game time (e.g. to compare with a model trained for
that horizon) is a row filter, not a new run.

Predictions use the posterior mean ``mu``, so they are deterministic.
Validation during training scored sampled ``z``; set ``n_samples`` to also
record seeded draws that reproduce that protocol. Reconstruction is each
tick's latent decoded at its own tick.
"""

from __future__ import annotations

import functools
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from latent_trainer.features.data_utils import collate_event_sequences
from latent_trainer.features.perception_action_cycle import GAME_LOOPS_PER_SECOND
from latent_trainer.features.type import EventSequenceDataset, EventSplit
from latent_trainer.models.event_guided_vae import pair_mask, suEventGuidedVAE
from latent_trainer.models.lightning.lit_event_guided_vae import LitEventGuidedVAE

EVAL_BATCH_SIZE = 32


def load_event_model(checkpoint: Path | str, device: torch.device) -> LitEventGuidedVAE:
    """
    Load a trained event model in eval mode.

    Parameters
    ----------
    checkpoint : Path | str
        Lightning checkpoint.
    device : torch.device
        Device to load onto.

    Returns
    -------
    LitEventGuidedVAE
        The model, in eval mode.
    """
    model = LitEventGuidedVAE.load_from_checkpoint(checkpoint, map_location=device)
    return model.eval()


@torch.no_grad()
def predict_ticks(
    model: LitEventGuidedVAE,
    split: EventSplit,
    replay_ids: list[str],
    device: torch.device,
    n_samples: int = 0,
    seed: int = 0,
    batch_size: int = EVAL_BATCH_SIZE,
    bf16: bool = True,
    drop_tail_frac: float | None = None,
) -> pd.DataFrame:
    """
    Run the model once over every game of a split and keep every tick.

    Data settings (slice length, tail drop, event cap) come from the
    checkpoint, so the model sees exactly what it was validated on.

    Parameters
    ----------
    model : LitEventGuidedVAE
        Trained model in eval mode.
    split : EventSplit
        Split to evaluate.
    replay_ids : list[str]
        Replay id per replay of the split, in split order.
    device : torch.device
        Device of the model.
    n_samples : int
        Seeded posterior draws to record next to the ``mu`` prediction, by
        default 0.
    seed : int
        Seed of the draws, by default 0.
    batch_size : int
        Games per batch, by default 32.
    bf16 : bool
        Run under bf16 autocast on CUDA, as training did, by default True.
    drop_tail_frac : float | None
        Tail share to drop instead of the checkpoint's, so models trained
        with different tails are scored on the same ticks; None keeps the
        checkpoint's.

    Returns
    -------
    pd.DataFrame
        One row per (game, tick both players have): ``replay_id``, ``label``,
        ``tick``, ``t_s`` (game seconds at the end of the tick),
        ``horizon_s`` (end of the kept game), ``is_last`` (the game's last
        tick), ``n_ticks`` (the game's ticks), ``logit`` and ``p_win`` (from
        ``mu``), and per draw ``k`` ``logit_s{k}``.
    """
    dataset, loader = _loader(model, split, None, batch_size, drop_tail_frac)
    vae = cast(suEventGuidedVAE, model.model)
    generator = torch.Generator(device=device).manual_seed(seed)
    autocast = autocast_context(device, bf16)

    parts: dict[str, list[np.ndarray]] = {}

    def add(name: str, values: np.ndarray) -> None:
        parts.setdefault(name, []).append(values)

    position = 0
    for cpu_batch in loader:
        batch = {key: value.to(device) for key, value in cpu_batch.items()}
        with autocast:
            mu, logvar = vae.encode(batch)
        logits = {"logit": vae.tick_logits(mu.float())}
        for k in range(n_samples):
            noise = torch.randn(
                mu.shape, generator=generator, device=device, dtype=mu.dtype
            )
            z = (mu + noise * torch.exp(0.5 * logvar)).float()
            logits[f"logit_s{k}"] = vae.tick_logits(z)
        logits_np = {name: value.cpu().numpy() for name, value in logits.items()}

        shared = pair_mask(cpu_batch).numpy()
        loops = cpu_batch["slice_loops"][:, 0].numpy()
        labels = cpu_batch["label"].numpy()
        for game in range(shared.shape[0]):
            replay = int(dataset.replay_indices[position])
            position += 1
            ticks = np.flatnonzero(shared[game])
            n_ticks = len(ticks)
            add("replay_id", np.full(n_ticks, replay_ids[replay], dtype=object))
            add("label", np.full(n_ticks, int(labels[game])))
            add("tick", ticks)
            add("t_s", loops[game, ticks] / GAME_LOOPS_PER_SECOND)
            horizon = float(dataset.horizon_loops[replay]) / GAME_LOOPS_PER_SECOND
            add("horizon_s", np.full(n_ticks, horizon))
            add("is_last", np.arange(n_ticks) == n_ticks - 1)
            add("n_ticks", np.full(n_ticks, n_ticks))
            for name, values in logits_np.items():
                add(name, values[game, ticks])

    frame = pd.DataFrame(
        {name: np.concatenate(values) for name, values in parts.items()}
    )
    frame["p_win"] = 1.0 / (1.0 + np.exp(-frame["logit"].to_numpy(np.float64)))
    return frame


def final_ticks(ticks: pd.DataFrame) -> pd.DataFrame:
    """
    Keep each game's last tick: the prediction from the whole kept game.

    Parameters
    ----------
    ticks : pd.DataFrame
        Output of :func:`predict_ticks` (optionally with more columns).

    Returns
    -------
    pd.DataFrame
        One row per game (and seed, if present).
    """
    return ticks[ticks["is_last"]].reset_index(drop=True)


@torch.no_grad()
def reconstruction_profile(
    model: LitEventGuidedVAE,
    split: EventSplit,
    device: torch.device,
    batch_size: int = EVAL_BATCH_SIZE,
    bf16: bool = True,
    drop_tail_frac: float | None = None,
) -> pd.DataFrame:
    """
    Squared reconstruction error per channel and game minute (whole game, ``mu``).

    Errors are in the model's scaled channel space (z-units after each
    channel's transform), so channels are comparable.

    Parameters
    ----------
    model : LitEventGuidedVAE
        Trained model in eval mode.
    split : EventSplit
        Split to evaluate.
    device : torch.device
        Device of the model.
    batch_size : int
        Games per batch, by default 64.
    bf16 : bool
        Run under bf16 autocast on CUDA, by default True.
    drop_tail_frac : float | None
        Tail share to drop instead of the checkpoint's; None keeps it.

    Returns
    -------
    pd.DataFrame
        One row per (``minute``, ``channel``) with ``sq_sum`` and ``n`` (the
        observed player-slices of that minute); the mean error is
        ``sq_sum / n``.
    """
    _, loader = _loader(model, split, None, batch_size, drop_tail_frac)
    vae = cast(suEventGuidedVAE, model.model)
    channels = vae.transform.output_names
    sq_sum: torch.Tensor | None = None
    counts: torch.Tensor | None = None
    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        with autocast_context(device, bf16):
            mu, _, target = vae._encode(batch)
            recon = own_tick_recon(vae, mu, batch)
        seconds = batch["slice_loops"].float() / GAME_LOOPS_PER_SECOND
        valid = batch["slice_mask"]
        squared = (recon.float() - target.float())[valid] ** 2  # [n_valid, C]
        minute = (seconds[valid] // 60).long()
        n_minutes = int(minute.max()) + 1
        if sq_sum is None or counts is None or n_minutes > len(counts):
            grown = max(n_minutes, 0 if counts is None else len(counts))
            new_sum = squared.new_zeros(grown, squared.shape[1])
            new_counts = squared.new_zeros(grown)
            if sq_sum is not None and counts is not None:
                new_sum[: len(counts)] = sq_sum
                new_counts[: len(counts)] = counts
            sq_sum, counts = new_sum, new_counts
        sq_sum.index_add_(0, minute, squared)
        counts.index_add_(0, minute, torch.ones_like(minute, dtype=counts.dtype))
    assert sq_sum is not None and counts is not None
    sums, ns = sq_sum.cpu().numpy(), counts.cpu().numpy()
    return pd.DataFrame(
        [
            {"minute": m, "channel": name, "sq_sum": float(sums[m, c]), "n": int(ns[m])}
            for m in range(len(ns))
            if ns[m] > 0
            for c, name in enumerate(channels)
        ]
    )


def own_tick_recon(vae: suEventGuidedVAE, z: torch.Tensor, batch: dict) -> torch.Tensor:
    """
    Decode each tick's latent at its own tick.

    Parameters
    ----------
    vae : suEventGuidedVAE
        The model.
    z : torch.Tensor
        Per-tick latents ``[B, 2, S, L]``.
    batch : dict
        The batch ``z`` was encoded from.

    Returns
    -------
    torch.Tensor
        Scaled channels ``[B, 2, S, C]``.
    """
    n_slices = z.shape[2]
    ticks = torch.arange(n_slices, device=z.device).view(1, 1, -1, 1)
    query = ticks.expand(z.shape[0], z.shape[1], -1, 1)
    return vae.decode_ticks(z, batch, query)[..., 0, :]


def _loader(
    model: LitEventGuidedVAE,
    split: EventSplit,
    crop_s: float | None,
    batch_size: int,
    drop_tail_frac: float | None = None,
) -> tuple[EventSequenceDataset, DataLoader]:
    """
    Build the dataset and loader with the checkpoint's data settings.

    Parameters
    ----------
    model : LitEventGuidedVAE
        Model whose ``data_config`` hyperparameters set slicing, tail and cap.
    split : EventSplit
        Split to serve.
    crop_s : float | None
        Fixed cutoff in game seconds; None is the whole game minus the tail.
    batch_size : int
        Games per batch.
    drop_tail_frac : float | None
        Tail share overriding the checkpoint's, by default None.

    Returns
    -------
    tuple[EventSequenceDataset, DataLoader]
        The dataset (for its replay indices and horizons) and an ordered loader.
    """
    data_config = model.hparams["data_config"]
    dataset = EventSequenceDataset(
        split,
        slice_ticks=data_config["slice_ticks"],
        drop_tail_frac=(
            data_config["drop_tail_frac"] if drop_tail_frac is None else drop_tail_frac
        ),
        crop=crop_s,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=functools.partial(
            collate_event_sequences,
            max_events_per_slice=data_config["max_events_per_slice"],
        ),
    )
    return dataset, loader


def autocast_context(device: torch.device, bf16: bool) -> torch.autocast:
    """
    Return a bf16 autocast context on CUDA, a disabled one elsewhere.

    Parameters
    ----------
    device : torch.device
        Device of the model.
    bf16 : bool
        Enable bf16 on CUDA.

    Returns
    -------
    torch.autocast
        The context manager.
    """
    return torch.autocast(
        device_type=device.type,
        dtype=torch.bfloat16,
        enabled=bf16 and device.type == "cuda",
    )
