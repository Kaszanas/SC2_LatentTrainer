"""
Check the evaluation pipeline against the validation metrics logged in MLflow.

Training validated with a sampled ``z`` at every tick, each game weighted
equally. This module rebuilds that accuracy and classification loss from the
per-tick table of :mod:`predict` (with seeded draws) and reads the logged
ones at the checkpoint's epoch. Agreement within the spread of the draws
shows that the pipeline reads the model exactly as validation did, before the
test split is touched. The VAE loss depends on random reconstruction queries
and is not part of the check.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from mlflow import MlflowClient

LOGGED = {"acc": "val_acc", "cls_loss": "val_cls_loss"}


def replicate_validation(ticks: pd.DataFrame, draw: int | None) -> dict[str, float]:
    """
    Rebuild the validation accuracy and classification loss from a tick table.

    Parameters
    ----------
    ticks : pd.DataFrame
        Output of :func:`~latent_trainer.evaluation.predict.predict_ticks`.
    draw : int | None
        Use sampled draw ``k``; None uses ``mu``.

    Returns
    -------
    dict[str, float]
        ``acc`` (percent) and ``cls_loss``: means over all ticks, each game
        weighted equally, as in ``LitEventGuidedVAE.validation_step``.
    """
    suffix = "" if draw is None else f"_s{draw}"
    logits = ticks[f"logit{suffix}"].to_numpy(np.float64)
    labels = ticks["label"].to_numpy(np.float64)
    weight = 1.0 / ticks["n_ticks"].to_numpy(np.float64)
    weight = weight / weight.sum()
    # Binary cross-entropy with logits, written stably.
    bce = np.maximum(logits, 0) - logits * labels + np.log1p(np.exp(-np.abs(logits)))
    correct = ((logits > 0) == (labels == 1)).astype(np.float64)
    return {
        "acc": float((weight * correct).sum() * 100),
        "cls_loss": float((weight * bce).sum()),
    }


def replicate_with_draws(
    ticks: pd.DataFrame, n_draws: int
) -> dict[str, dict[str, float]]:
    """
    Mean and spread of the replicated metrics over the sampled draws, plus ``mu``.

    Parameters
    ----------
    ticks : pd.DataFrame
        Tick table with ``n_draws`` draws.
    n_draws : int
        Draws recorded in the table.

    Returns
    -------
    dict[str, dict[str, float]]
        ``{metric: {"sampled_mean", "sampled_std", "mu"}}``.
    """
    draws = [replicate_validation(ticks, k) for k in range(n_draws)]
    from_mu = replicate_validation(ticks, None)
    return {
        metric: {
            "sampled_mean": float(np.mean([d[metric] for d in draws])),
            "sampled_std": float(np.std([d[metric] for d in draws], ddof=1)),
            "mu": from_mu[metric],
        }
        for metric in LOGGED
    }


def logged_validation(
    client: MlflowClient, run_id: str, epoch: int
) -> dict[str, float]:
    """
    Read the validation metrics a run logged at one epoch.

    The epoch's step is the step at which the ``epoch`` metric had that value
    and a validation metric was logged.

    Parameters
    ----------
    client : MlflowClient
        Client of the tracking store.
    run_id : str
        Training run.
    epoch : int
        Checkpoint epoch.

    Returns
    -------
    dict[str, float]
        ``{"acc", "cls_loss"}``.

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
    out: dict[str, float] = {}
    for name, key in LOGGED.items():
        history = client.get_metric_history(run_id, key)
        values = [m.value for m in history if m.step in epoch_steps]
        if not values:
            raise LookupError(f"{run_id}: no {key} at epoch {epoch}")
        out[name] = values[-1]
    return out


def compare(
    logged: dict[str, float], replicated: dict[str, dict[str, float]]
) -> pd.DataFrame:
    """
    Side-by-side table of logged and replicated metrics.

    Parameters
    ----------
    logged : dict[str, float]
        Output of :func:`logged_validation`.
    replicated : dict[str, dict[str, float]]
        Output of :func:`replicate_with_draws`.

    Returns
    -------
    pd.DataFrame
        One row per metric: ``logged``, ``sampled_mean``, ``sampled_std``,
        ``z`` (gap in draw standard deviations) and ``mu``.
    """
    rows = []
    for metric, values in replicated.items():
        gap = logged[metric] - values["sampled_mean"]
        spread = values["sampled_std"]
        rows.append(
            {
                "metric": metric,
                "logged": logged[metric],
                **values,
                "z": gap / spread if spread > 0 else float("nan"),
            }
        )
    return pd.DataFrame(rows)
