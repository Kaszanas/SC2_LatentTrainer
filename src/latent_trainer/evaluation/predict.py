"""
Per-game predictions of a trained event model on one split and condition.

A condition is the whole game (minus the dropped tail) or a fixed cutoff in
game seconds. Every metric, table and figure is computed from the per-game
tables written here, so no later step needs the model again.

The outcome is read from the posterior mean ``mu``, so predictions are
deterministic. Validation during training read it from a sampled ``z``; set
``n_samples`` to also record seeded draws that reproduce that protocol.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from latent_trainer.features.data_utils import collate_event_sequences
from latent_trainer.features.perception_action_cycle import GAME_LOOPS_PER_SECOND
from latent_trainer.features.type import EventSequenceDataset, EventSplit
from latent_trainer.models.event_guided_vae import suEventGuidedVAE
from latent_trainer.models.lightning.lit_event_guided_vae import LitEventGuidedVAE

# Batch size of the validation loaders during training (``max(batch_size, 64)``).
EVAL_BATCH_SIZE = 64


@dataclass(frozen=True)
class Condition:
    """
    One evaluation setting.

    Parameters
    ----------
    name : str
        ``"full"`` or e.g. ``"5min"``, matching the training-time tags.
    crop_s : float | None
        Fixed cutoff in game seconds; None is the whole game minus the tail.
    """

    name: str
    crop_s: float | None


def conditions(cutoffs_min: list[float], full: bool = True) -> list[Condition]:
    """
    Build the whole-game condition and one per cutoff.

    Parameters
    ----------
    cutoffs_min : list[float]
        Cutoffs in game minutes.
    full : bool
        Include the whole-game condition first, by default True.

    Returns
    -------
    list[Condition]
        The conditions, named like the training-time validation tags.
    """
    fixed = [Condition(f"{minutes:g}min", minutes * 60.0) for minutes in cutoffs_min]
    return ([Condition("full", None)] if full else []) + fixed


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
def predict_event(
    model: LitEventGuidedVAE,
    split: EventSplit,
    replay_ids: list[str],
    condition: Condition,
    device: torch.device,
    n_samples: int = 0,
    seed: int = 0,
    batch_size: int = EVAL_BATCH_SIZE,
    bf16: bool = True,
) -> pd.DataFrame:
    """
    Run the model over one split under one condition.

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
    condition : Condition
        Whole game or fixed cutoff.
    device : torch.device
        Device of the model.
    n_samples : int
        Seeded posterior draws to record next to the ``mu`` prediction, by
        default 0.
    seed : int
        Seed of the draws, by default 0.
    batch_size : int
        Games per batch, by default 64 (as validation during training).
    bf16 : bool
        Run under bf16 autocast on CUDA, as training did, by default True.

    Returns
    -------
    pd.DataFrame
        One row per evaluated game: ``replay_id``, ``label``, ``horizon_s``
        (end of the kept game), ``batch``, ``logit`` and ``p_win`` (from
        ``mu``), ``recon_sq`` (summed squared error of the scaled channels,
        decoded from ``mu``) over ``recon_cells`` (observed player-slices
        times reconstructed channels),
        ``kl`` (mean over both players' latent dims), and per draw ``k``
        ``logit_s{k}`` and ``recon_sq_s{k}``.
    """
    data_config = model.hparams["data_config"]
    dataset = EventSequenceDataset(
        split,
        slice_ticks=data_config["slice_ticks"],
        drop_tail_frac=data_config["drop_tail_frac"],
        crop=condition.crop_s,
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
    vae = cast(suEventGuidedVAE, model.model)
    generator = torch.Generator(device=device).manual_seed(seed)
    autocast = torch.autocast(
        device_type=device.type,
        dtype=torch.bfloat16,
        enabled=bf16 and device.type == "cuda",
    )

    columns: dict[str, list] = {}

    def add(name: str, values: torch.Tensor) -> None:
        columns.setdefault(name, []).append(values.float().cpu().numpy())

    for batch_index, batch in enumerate(loader):
        batch = {key: value.to(device) for key, value in batch.items()}
        n_games = batch["label"].shape[0]
        with autocast:
            mu, logvar, target = vae._encode(batch)
            mask = batch["slice_mask"].unsqueeze(-1).float()
            seconds = batch["slice_loops"].float() / GAME_LOOPS_PER_SECOND

            def recon_sq(z: torch.Tensor) -> tuple[torch.Tensor, int]:
                b, p, latent = z.shape
                recon = vae.decode(
                    z.reshape(b * p, latent),
                    seconds.reshape(b * p, -1),
                    batch["race"].reshape(b * p),
                ).reshape(b, p, seconds.shape[-1], -1)
                # The decoder's channels can be fewer than the cache's (the
                # target leaves some out), so the count comes from its output.
                squared = (recon.float() - target.float()) ** 2 * mask
                return squared.sum(dim=(1, 2, 3)), recon.shape[-1]

            add("logit", vae.cls(mu)[:, 0])
            squared, n_recon_channels = recon_sq(mu)
            add("recon_sq", squared)
            for k in range(n_samples):
                noise = torch.randn(
                    mu.shape, generator=generator, device=device, dtype=mu.dtype
                )
                z = mu + noise * torch.exp(0.5 * logvar)
                add(f"logit_s{k}", vae.cls(z)[:, 0])
                add(f"recon_sq_s{k}", recon_sq(z)[0])
        mu32, logvar32 = mu.float(), logvar.float()
        add("kl", -0.5 * (1 + logvar32 - mu32.pow(2) - logvar32.exp()).mean(dim=(1, 2)))
        add("recon_cells", batch["slice_mask"].sum(dim=(1, 2)) * n_recon_channels)
        add("label", batch["label"])
        columns.setdefault("batch", []).append(np.full(n_games, batch_index))

    frame = pd.DataFrame(
        {name: np.concatenate(parts) for name, parts in columns.items()}
    )
    replays = dataset.replay_indices.numpy()
    frame.insert(0, "replay_id", [replay_ids[r] for r in replays])
    frame.insert(
        2, "horizon_s", dataset.horizon_loops[replays].numpy() / GAME_LOOPS_PER_SECOND
    )
    frame["label"] = frame["label"].astype(int)
    frame["p_win"] = 1.0 / (1.0 + np.exp(-frame["logit"].to_numpy(np.float64)))
    return frame
