"""
Check the evaluation pipeline against the validation metrics logged in MLflow.

Training validated with a sampled ``z``, averaged per batch of 64. This module
rebuilds those numbers from the per-game tables of :mod:`predict` (with
seeded draws) and reads the logged ones at the checkpoint's epoch. Agreement
within the spread of the draws shows that the pipeline feeds the model
exactly what validation did, before the test split is touched.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from mlflow import MlflowClient

from latent_trainer.evaluation.metrics import accuracy, log_loss

LOGGED = {"acc": "val_acc", "cls_loss": "val_cls_loss", "vae_loss": "val_vae_loss"}


def replicate_validation(
    frame: pd.DataFrame, kl_beta: float, draw: int | None
) -> dict[str, float]:
    """
    Rebuild one condition's validation metrics from a per-game table.

    Parameters
    ----------
    frame : pd.DataFrame
        Output of :func:`~latent_trainer.evaluation.predict.predict_event`.
    kl_beta : float
        Full KL weight (validation runs outside the warm-up).
    draw : int | None
        Use sampled draw ``k``; None uses ``mu``.

    Returns
    -------
    dict[str, float]
        ``acc`` (percent), ``cls_loss`` and ``vae_loss``, weighted as in
        ``LitEventGuidedVAE.on_validation_epoch_end``.
    """
    suffix = "" if draw is None else f"_s{draw}"
    logits = frame[f"logit{suffix}"].to_numpy()
    labels = frame["label"].to_numpy()

    # Per batch: masked mean squared error plus beta times the mean KL,
    # then a game-weighted mean over batches.
    per_batch = frame.groupby("batch").agg(
        n=("label", "size"),
        squared=(f"recon_sq{suffix}", "sum"),
        cells=("recon_cells", "sum"),
        kl=("kl", "mean"),
    )
    recon = per_batch["squared"] / per_batch["cells"].clip(lower=1.0)
    vae = recon + kl_beta * per_batch["kl"]
    return {
        "acc": accuracy(labels, logits) * 100,
        "cls_loss": log_loss(labels, logits),
        "vae_loss": float((vae * per_batch["n"]).sum() / per_batch["n"].sum()),
    }


def replicate_with_draws(
    frame: pd.DataFrame, kl_beta: float, n_draws: int
) -> dict[str, dict[str, float]]:
    """
    Mean and spread of the replicated metrics over the sampled draws, plus ``mu``.

    Parameters
    ----------
    frame : pd.DataFrame
        Per-game table with ``n_draws`` draws.
    kl_beta : float
        Full KL weight.
    n_draws : int
        Draws recorded in the table.

    Returns
    -------
    dict[str, dict[str, float]]
        ``{metric: {"sampled_mean", "sampled_std", "mu"}}``.
    """
    draws = [replicate_validation(frame, kl_beta, k) for k in range(n_draws)]
    from_mu = replicate_validation(frame, kl_beta, None)
    return {
        metric: {
            "sampled_mean": float(np.mean([d[metric] for d in draws])),
            "sampled_std": float(np.std([d[metric] for d in draws], ddof=1)),
            "mu": from_mu[metric],
        }
        for metric in LOGGED
    }


def logged_validation(
    client: MlflowClient, run_id: str, epoch: int, tags: list[str]
) -> dict[str, dict[str, float]]:
    """
    Read the validation metrics a run logged at one epoch.

    MLflow drops the ``@`` of the logged names (``val_acc@full`` is stored as
    ``val_accfull``). The epoch's step is the step at which the ``epoch``
    metric had that value and a validation metric was logged.

    Parameters
    ----------
    client : MlflowClient
        Client of the tracking store.
    run_id : str
        Training run.
    epoch : int
        Checkpoint epoch.
    tags : list[str]
        Condition names, e.g. ``["full", "5min"]``.

    Returns
    -------
    dict[str, dict[str, float]]
        ``{tag: {"acc", "cls_loss", "vae_loss"}}``.

    Raises
    ------
    LookupError
        If the run has no validation entry at that epoch.
    """
    epoch_steps = {
        m.step
        for m in client.get_metric_history(run_id, "epoch")
        if int(m.value) == epoch
    }
    out: dict[str, dict[str, float]] = {}
    for tag in tags:
        out[tag] = {}
        for name, key in LOGGED.items():
            history = client.get_metric_history(run_id, f"{key}{tag}")
            values = [m.value for m in history if m.step in epoch_steps]
            if not values:
                raise LookupError(f"{run_id}: no {key}{tag} at epoch {epoch}")
            out[tag][name] = values[-1]
    return out


def compare(
    logged: dict[str, dict[str, float]],
    replicated: dict[str, dict[str, dict[str, float]]],
) -> pd.DataFrame:
    """
    Side-by-side table of logged and replicated metrics.

    Parameters
    ----------
    logged : dict[str, dict[str, float]]
        Output of :func:`logged_validation`.
    replicated : dict[str, dict[str, dict[str, float]]]
        ``{tag: output of replicate_with_draws}``.

    Returns
    -------
    pd.DataFrame
        One row per condition and metric: ``logged``, ``sampled_mean``,
        ``sampled_std``, ``z`` (gap in draw standard deviations) and ``mu``.
    """
    rows = []
    for tag, metrics in replicated.items():
        for metric, values in metrics.items():
            gap = logged[tag][metric] - values["sampled_mean"]
            spread = values["sampled_std"]
            rows.append(
                {
                    "condition": tag,
                    "metric": metric,
                    "logged": logged[tag][metric],
                    **values,
                    "z": gap / spread if spread > 0 else float("nan"),
                }
            )
    return pd.DataFrame(rows)
