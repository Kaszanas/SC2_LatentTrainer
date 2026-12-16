"""
Test predictions of the flat guided VAE, in the comparison's per-crop layout.

The flat model reads one feature vector per game (the first 90% of it in the
granular cache's 5%-of-game bins), so it makes one prediction per game: the
``"full"`` condition, matching the event model's last kept tick. Logits come
from the encoder mean (no sampling), like the event model's ``logit`` column.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from latent_trainer.models.lightning.lit_guided_vae import LitGuidedVAE

# Keeps logit(p) finite where the sigmoid saturates in float32.
PROBABILITY_EPS = 1e-7


@torch.no_grad()
def flat_logits(
    model: LitGuidedVAE, features: torch.Tensor, batch_size: int = 1024
) -> np.ndarray:
    """
    Logit that player 1 wins, from the encoder mean.

    Parameters
    ----------
    model : LitGuidedVAE
        Trained model, on its device.
    features : torch.Tensor
        Normalised features ``[N, 2, F]`` with the model's input width.
    batch_size : int
        Games per forward pass, by default 1024.

    Returns
    -------
    np.ndarray
        ``[N]`` logits.

    Raises
    ------
    ValueError
        If the feature width differs from the model's input width.
    """
    width = int(model.hparams["input_dim"])
    if features.shape[-1] != width:
        raise ValueError(f"features have {features.shape[-1]} columns, model {width}")
    model.eval()
    device = next(model.parameters()).device
    out = []
    for start in range(0, len(features), batch_size):
        mu, _ = model.model.encode(features[start : start + batch_size].to(device))
        p = model.model.cls(mu).squeeze(-1).double()
        p = p.clamp(PROBABILITY_EPS, 1 - PROBABILITY_EPS)
        out.append((torch.log(p) - torch.log1p(-p)).cpu().numpy())
    return np.concatenate(out)


def flat_test_table(
    runs: list[dict],
    features: torch.Tensor,
    labels: torch.Tensor,
    replay_ids: list[str],
    series: list[str],
    device: torch.device,
) -> pd.DataFrame:
    """
    Predict the test games with every seed's checkpoint.

    Parameters
    ----------
    runs : list[dict]
        Final runs (``seed``, ``checkpoint``).
    features : torch.Tensor
        Normalised test features ``[N, 2, F]``.
    labels : torch.Tensor
        ``[N]`` labels (1 = player 1 won).
    replay_ids : list[str]
        Replay id of each row.
    series : list[str]
        Series id of each row.
    device : torch.device
        Device to predict on.

    Returns
    -------
    pd.DataFrame
        One row per (seed, game): ``replay_id``, ``series``, ``label``,
        ``logit``, ``p_win``, ``seed`` and ``condition`` = ``"full"``.

    Raises
    ------
    ValueError
        If ids, series, labels and features do not have one entry per game.
    """
    n = len(features)
    if not (len(labels) == len(replay_ids) == len(series) == n):
        raise ValueError("features, labels, replay ids and series must align")
    frames = []
    for run in runs:
        model = LitGuidedVAE.load_from_checkpoint(
            run["checkpoint"], map_location=device
        )
        logits = flat_logits(model, features)
        frames.append(
            pd.DataFrame(
                {
                    "replay_id": replay_ids,
                    "series": series,
                    "label": labels.long().numpy(),
                    "logit": logits,
                    "p_win": 1.0 / (1.0 + np.exp(-logits)),
                    "seed": run["seed"],
                    "condition": "full",
                }
            )
        )
    return pd.concat(frames, ignore_index=True)
