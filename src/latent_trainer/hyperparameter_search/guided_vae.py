"""
Guided-VAE pipeline HPO and best-trial retraining.

Provides two entry-points for the supervised Guided-VAE pipeline:

* :func:`run_guided_vae_hyperparameter_search` — Ray Tune + Optuna parallel sweep.
* :func:`run_guided_vae_best` — loads the best Optuna trial and retrains.
* :func:`run_guided_vae_final` — retrains a known config with several seeds
  and picks the served one (median validation objective).
"""

from __future__ import annotations

import json
import logging
import os
import uuid
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import lightning as pl
import mlflow
import optuna
import ray
import torch
from mlflow import MlflowClient
from ray import tune
from ray.tune.search.optuna import OptunaSearch

from latent_trainer.configs.experiment_config import ExperimentConfig
from latent_trainer.configs.search_space import get_guided_vae_search_space
from latent_trainer.features.data_utils import load_and_normalize
from latent_trainer.features.type import NormalizedDataWithLabels
from latent_trainer.models.train_guided import train_guided_pipeline
from latent_trainer.settings import DATA_DIR, OUTPUT_DIR, SEED
from latent_trainer.tracking.mlflow_utils import (
    file_sha256,
    load_guided_vae_params_from_mlflow,
    start_parent_run,
)

logger = logging.getLogger(__name__)


def run_guided_vae_hyperparameter_search(config: ExperimentConfig) -> optuna.Study:
    """
    Run a parallel Ray Tune + Optuna sweep for the guided VAE.

    Tensors are placed in the Ray object store so each trial builds its own
    dataloaders with its sampled batch size. Trials are nested under a parent
    MLflow run; the objective is the weighted sum of validation metrics in
    ``config.hpo_objective_weights``.

    Parameters
    ----------
    config : ExperimentConfig
        Sweep configuration.

    Returns
    -------
    optuna.Study
        The completed study.
    """
    data = load_and_normalize(DATA_DIR / config.dataset_filename)
    input_dim = data.train_X.shape[-1]

    # Pre-place tensors in Ray object store — batch_size varies per trial
    # so DataLoaders must be created inside each worker.
    train_X_ref = ray.put(data.train_X)
    train_y_ref = ray.put(data.train_y)
    val_X_ref = ray.put(data.val_X)
    val_y_ref = ray.put(data.val_y)

    with start_parent_run(
        experiment_name=config.experiment_name,
        run_name="guided_vae_hpo",
        tracking_uri=config.mlflow_tracking_uri,
        params={"n_trials": config.n_trials, "search_algorithm": "OptunaSearch (TPE)"},
    ) as parent_run:
        parent_run_id = parent_run.info.run_id

        def trainable(ray_config: dict) -> dict:
            """Ray trainable: run one Guided-VAE screening trial."""
            train_X = ray.get(train_X_ref)
            train_y = ray.get(train_y_ref)
            val_X = ray.get(val_X_ref)
            val_y = ray.get(val_y_ref)

            pl.seed_everything(SEED)
            # Extract the Optuna trial number (added by get_guided_vae_search_space)
            # and strip it so the model never receives it as a hyperparameter.
            trial_num = ray_config.pop("_trial_number", None)
            trial_tag = (
                str(trial_num) if trial_num is not None else uuid.uuid4().hex[:6]
            )

            metrics = train_guided_pipeline(
                train_X=train_X,
                train_y=train_y,
                val_X=val_X,
                val_y=val_y,
                input_dim=input_dim,
                config=config,
                params=ray_config,
                parent_run_id=parent_run_id,
                trial_tag=trial_tag,
                sweep_mode=True,
            )
            objective = sum(
                w * metrics[m] for m, w in config.hpo_objective_weights.items()
            )
            return {**metrics, "objective": objective}

        optuna_storage = optuna.storages.RDBStorage(url=config.optuna_db)
        optuna_search = OptunaSearch(
            space=get_guided_vae_search_space,
            metric="objective",
            mode="min",
            storage=optuna_storage,
            study_name=config.experiment_name,
        )

        if not ray.is_initialized():
            ray.init(
                ignore_reinit_error=True,
                log_to_driver=False,
                _temp_dir=os.path.join(os.getcwd(), "ray_tmp"),
            )

        tuner = tune.Tuner(
            tune.with_resources(
                trainable=trainable,
                resources={
                    "cpu": config.cpus_per_trial,
                    "gpu": config.gpus_per_trial,
                },
            ),
            tune_config=tune.TuneConfig(
                search_alg=optuna_search,
                num_samples=config.n_trials,
                metric="objective",
                mode="min",
                trial_dirname_creator=lambda trial: f"trial_{trial.trial_id}",
            ),
            run_config=tune.RunConfig(
                name=config.experiment_name,
                storage_path=str(OUTPUT_DIR / "ray_results"),
            ),
        )

        results = tuner.fit()
        best = results.get_best_result(metric="objective", mode="min")
        logger.info(
            "Best guided-VAE trial  objective=%.4f  val_vae_loss=%.4f  val_cls_loss=%.4f  config=%s",
            best.metrics["objective"],
            best.metrics["val_vae_loss"],
            best.metrics["val_cls_loss"],
            best.config,
        )

        mlflow.log_metric("best_objective", best.metrics["objective"])
        mlflow.log_metric("best_val_vae_loss", best.metrics["val_vae_loss"])
        mlflow.log_metric("best_val_cls_loss", best.metrics["val_cls_loss"])
        mlflow.log_metric("best_val_acc", best.metrics["val_acc"])
        mlflow.log_params({f"best_{k}": v for k, v in best.config.items()})

    return optuna_search._ot_study


def run_guided_vae_best(config: ExperimentConfig) -> None:
    """
    Load parameters from MLflow and run a full guided VAE training.

    Parameters come from ``config.mlflow_source_run`` if set, otherwise from
    the most recent ``best_trial_summary`` run (tag ``source=optuna_best_trial``).

    Parameters
    ----------
    config : ExperimentConfig
        Run configuration, including the MLflow source and epochs.
    """
    pl.seed_everything(SEED)

    source_experiment = config.mlflow_source_experiment or config.experiment_name
    params = load_guided_vae_params_from_mlflow(
        experiment_name=source_experiment,
        run_name=config.mlflow_source_run,
        tracking_uri=config.mlflow_tracking_uri,
    )
    logger.info(
        "Loaded params from MLflow  experiment=%s  run=%s  params=%s",
        source_experiment,
        config.mlflow_source_run or "<best_trial_summary>",
        params,
    )

    if config.run_name:
        trial_tag = config.run_name
    else:
        trial_tag = f"retrain_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    data = truncate_columns(
        load_and_normalize(DATA_DIR / config.dataset_filename), config.max_input_dim
    )
    train_X, val_X, norm_mean, norm_std = data.train_X, data.val_X, data.mean, data.std

    train_guided_pipeline(
        train_X=train_X,
        train_y=data.train_y,
        val_X=val_X,
        val_y=data.val_y,
        input_dim=train_X.shape[-1],
        config=config,
        params=params,
        norm_mean=norm_mean,
        norm_std=norm_std,
        trial_tag=trial_tag,
        sweep_mode=False,
    )
    logger.info("Guided-VAE best-params run complete.")


def truncate_columns(
    data: NormalizedDataWithLabels, max_input_dim: int | None
) -> NormalizedDataWithLabels:
    """
    Keep only the first ``max_input_dim`` feature columns of every split.

    Per-feature z-score normalisation is slice-invariant, so truncating after
    normalising equals having cached only these columns (e.g. the first 18 of
    the granular cache's 20 cumulative 5%-of-game bins: 703 of 781 columns).

    Parameters
    ----------
    data : NormalizedDataWithLabels
        Normalised splits and statistics.
    max_input_dim : int | None
        Columns to keep; None keeps all.

    Returns
    -------
    NormalizedDataWithLabels
        The truncated data (labels unchanged).
    """
    if max_input_dim is None:
        return data
    logger.info(
        "Truncated features to first %d columns (max_input_dim).", max_input_dim
    )
    return replace(
        data,
        train_X=data.train_X[..., :max_input_dim],
        val_X=data.val_X[..., :max_input_dim],
        test_X=data.test_X[..., :max_input_dim],
        mean=data.mean[..., :max_input_dim],
        std=data.std[..., :max_input_dim],
    )


def manifest_hash(cache_path: Path) -> str:
    """
    Return the split-manifest hash a dense cache was built against.

    Parameters
    ----------
    cache_path : Path
        Dense ``.pt`` cache.

    Returns
    -------
    str
        The cache's ``splits_sha256``.

    Raises
    ------
    ValueError
        If the cache predates the split manifest (no hash or no replay ids),
        so its splits cannot be matched to other caches.
    """
    cached = torch.load(str(cache_path), weights_only=True)
    sha = cached.get("splits_sha256", "")
    if not sha or not cached.get("test_ids"):
        raise ValueError(
            f"{cache_path} has no split manifest; rebuild it with "
            "python -m latent_trainer.features"
        )
    return sha


def run_guided_vae_final(config: ExperimentConfig) -> dict:
    """
    Retrain a known guided-VAE config with several seeds; pick the served one.

    The configuration is read from an MLflow run
    (``config.mlflow_source_experiment`` / ``config.mlflow_source_run``), so
    the published model is retrained exactly, on the manifest-placed cache.
    Seeds ``SEED .. SEED + final_seeds - 1``; each keeps its best
    ``val_vae_loss`` checkpoint (the pipeline's monitor), and the seed with
    the median best ``val_vae_loss`` is the served model. Writes
    ``output/hpo/<experiment>/final_results.json`` in the event pipeline's
    format. The test split is not read.

    Parameters
    ----------
    config : ExperimentConfig
        Run configuration (source run, ``final_seeds``, ``max_input_dim``).

    Returns
    -------
    dict
        The ``final_results.json`` content.

    Raises
    ------
    ValueError
        If no source run is given or the cache has no split manifest.
    """
    if not (config.mlflow_source_experiment and config.mlflow_source_run):
        raise ValueError("--final needs --source_experiment and --source_run")
    experiment = config.experiment_name
    if not experiment:
        raise ValueError("--final needs --experiment_name")
    cache_path = DATA_DIR / config.dataset_filename
    splits_sha256 = manifest_hash(cache_path)
    params = load_guided_vae_params_from_mlflow(
        experiment_name=config.mlflow_source_experiment,
        run_name=config.mlflow_source_run,
        tracking_uri=config.mlflow_tracking_uri,
    )
    data = truncate_columns(load_and_normalize(cache_path), config.max_input_dim)
    seeds = [SEED + i for i in range(config.final_seeds)]
    logger.info("Final: %s from %s, seeds %s", params, config.mlflow_source_run, seeds)

    results = []
    with start_parent_run(
        experiment_name=experiment,
        run_name="flat_final",
        tracking_uri=config.mlflow_tracking_uri,
        params={
            "stage": "final",
            "seeds": str(seeds),
            "source_run": config.mlflow_source_run,
            "max_input_dim": config.max_input_dim,
        },
    ) as parent_run:
        for seed in seeds:
            pl.seed_everything(seed)
            results.append(
                train_guided_pipeline(
                    train_X=data.train_X,
                    train_y=data.train_y,
                    val_X=data.val_X,
                    val_y=data.val_y,
                    input_dim=data.train_X.shape[-1],
                    config=config,
                    params=params,
                    norm_mean=data.mean,
                    norm_std=data.std,
                    parent_run_id=parent_run.info.run_id,
                    trial_tag=f"final_s{seed}",
                    sweep_mode=False,
                )
            )
        ordered = sorted(
            zip(seeds, results, strict=True),
            key=lambda item: item[1]["best_val_vae_loss"],
        )
        served_seed, served = ordered[(len(ordered) - 1) // 2]
        MlflowClient(tracking_uri=config.mlflow_tracking_uri).set_tag(
            served["run_id"], "served", "true"
        )
        report = {
            "pipeline": "guided_vae",
            "params": params,
            "source": {
                "experiment": config.mlflow_source_experiment,
                "run": config.mlflow_source_run,
            },
            "max_input_dim": config.max_input_dim,
            "dataset_filename": config.dataset_filename,
            "cache_sha256": file_sha256(cache_path),
            "splits_sha256": splits_sha256,
            "objective": "val_vae_loss",
            "runs": [
                {
                    "seed": seed,
                    "best_val_objective": result["best_val_vae_loss"],
                    "run_id": result["run_id"],
                    "checkpoint": result["checkpoint"],
                }
                for seed, result in zip(seeds, results, strict=True)
            ],
            "served": {
                "seed": served_seed,
                "run_id": served["run_id"],
                "checkpoint": served["checkpoint"],
                "rule": "median best val_vae_loss of the seeds",
            },
        }
        out = OUTPUT_DIR / "hpo" / experiment
        out.mkdir(parents=True, exist_ok=True)
        (out / "final_results.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        mlflow.log_artifact(str(out / "final_results.json"))
    logger.info(
        "Flat final done: served seed %d (%s)", served_seed, served["checkpoint"]
    )
    return report
