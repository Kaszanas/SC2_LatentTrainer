"""
Evaluate trained event models.

Usage:
    uv run --extra cuda python -m latent_trainer.evaluation crosscheck --results output/hpo/event_v1/final_results.json
    uv run --extra cuda python -m latent_trainer.evaluation test --results output/hpo/event_v1/final_results.json
    uv run --extra cuda python -m latent_trainer.evaluation report --results output/hpo/event_v1/final_results.json
    uv run --extra cuda python -m latent_trainer.evaluation compare-architectures --baseline event_v1
    uv run --extra cuda python -m latent_trainer.evaluation test-flat --results output/hpo/flat_v1/final_results.json
    uv run --extra cuda python -m latent_trainer.evaluation interpret --results output/hpo/event_v1/final_results.json --split test
    uv run --extra cuda python -m latent_trainer.evaluation interpret-report --results output/hpo/event_v1/final_results.json --split test
    uv run --extra cuda python -m latent_trainer.evaluation wpa --results output/hpo/event_v1/final_results.json
    uv run --extra cuda python -m latent_trainer.evaluation wpa-report --results output/hpo/event_v1/final_results.json
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import cast

import click
import pandas as pd
import torch
from mlflow import MlflowClient

from latent_trainer.evaluation.architectures import (
    EVAL_TAIL_FRAC,
    align,
    expressiveness,
    minute_curve,
    seed_mean_difference,
    seed_metrics,
    select,
)
from latent_trainer.evaluation.attribution import minute_baseline
from latent_trainer.evaluation.compare import at_times, paired_comparison, seed_pairs
from latent_trainer.evaluation.context import game_context
from latent_trainer.evaluation.crosscheck import (
    compare,
    logged_validation,
    replicate_with_draws,
)
from latent_trainer.evaluation.flat import flat_test_table
from latent_trainer.evaluation.interpret import (
    ROW_TABLES,
    InterpretSettings,
    explain_game,
    interpret_split,
    top_units,
)
from latent_trainer.evaluation.interpret_report import build_interpret_report
from latent_trainer.evaluation.metrics import accuracy, auc
from latent_trainer.evaluation.predict import (
    load_event_model,
    predict_ticks,
    reconstruction_profile,
)
from latent_trainer.evaluation.report import (
    DEFAULT_COHORT_MIN,
    build_report,
    last_ticks,
)
from latent_trainer.evaluation.split_data import (
    SPLITS,
    check_sources,
    check_training_data,
    frozen_dir,
    guard,
    load_split,
    ood_context,
    read_predictions,
    select_split_moments,
    split_dir,
    split_options,
)
from latent_trainer.evaluation.strata import per_seed
from latent_trainer.evaluation.wpa import win_curves
from latent_trainer.evaluation.wpa_report import build_wpa_report
from latent_trainer.features.data_utils import load_and_normalize, load_event_cache
from latent_trainer.features.splits import SplitManifest
from latent_trainer.features.type import EventDataBundle, EventSequenceDataset
from latent_trainer.hyperparameter_search.guided_vae import truncate_columns
from latent_trainer.models.ablations import ABLATIONS, ablation_name
from latent_trainer.models.event_guided_vae import suEventGuidedVAE
from latent_trainer.settings import (
    DATA_DIR,
    DEFAULT_MLFLOW_URI,
    LOGGING_FORMAT,
    OUTPUT_DIR,
)
from latent_trainer.tracking.mlflow_utils import file_sha256, run_provenance

logger = logging.getLogger(__name__)

KEEP_COLUMNS = [
    "replay_id",
    "label",
    "tick",
    "t_s",
    "horizon_s",
    "is_last",
    "n_ticks",
    "logit",
    "p_win",
]


def _test_dir(results: Path, split: str = "test") -> Path:
    """
    Return the held-out evaluation directory of an experiment.

    Parameters
    ----------
    results : Path
        ``final_results.json`` of the experiment.
    split : str
        ``test`` or ``ood``, by default "test".

    Returns
    -------
    Path
        ``output/eval/<experiment>/<split>``.
    """
    return OUTPUT_DIR / "eval" / results.parent.name / split


def _log_test_runs(client: MlflowClient, runs: list[dict], long: pd.DataFrame) -> None:
    """
    Log one ``test_eval_s<seed>`` MLflow run per model, next to its training run.

    Parameters
    ----------
    client : MlflowClient
        Client of the tracking store.
    runs : list[dict]
        Final runs (``seed``, ``run_id``, ``checkpoint``).
    long : pd.DataFrame
        Long per-tick test prediction table.
    """
    table = per_seed(last_ticks(long).assign(scope="final"), ["scope"])
    for run in runs:
        experiment_id = client.get_run(run["run_id"]).info.experiment_id
        created = client.create_run(
            experiment_id,
            run_name=f"test_eval_s{run['seed']}",
            tags={"stage": "test_eval", "source_run_id": run["run_id"]},
        )
        run_id = created.info.run_id
        client.log_param(run_id, "checkpoint", run["checkpoint"])
        for row in table[table["seed"] == run["seed"]].itertuples():
            for metric in ("accuracy", "auc", "log_loss", "brier", "ece", "n"):
                client.log_metric(
                    run_id, f"test_{metric}_{row.scope}", getattr(row, metric)
                )
        client.set_terminated(run_id)


def _load_runs(results: Path, seeds: tuple[int, ...]) -> list[dict]:
    """
    Read the final stage's runs, optionally only some seeds.

    Parameters
    ----------
    results : Path
        ``final_results.json`` of an experiment.
    seeds : tuple[int, ...]
        Seeds to keep; empty keeps all.

    Returns
    -------
    list[dict]
        Runs with ``seed``, ``run_id`` and ``checkpoint``.
    """
    runs = json.loads(results.read_text())["runs"]
    return [run for run in runs if not seeds or run["seed"] in seeds]


def _check_data(
    results: Path, cache: Path, splits: Path, bundle: EventDataBundle
) -> None:
    """
    Refuse to evaluate on data other than the data the models were trained on.

    Parameters
    ----------
    results : Path
        ``final_results.json``; its sibling ``best_config.json`` holds the
        training cache's hash.
    cache : Path
        Events cache to evaluate on.
    splits : Path
        Split manifest.
    bundle : EventDataBundle
        The loaded cache.

    Raises
    ------
    click.ClickException
        If the cache or the manifest differ from training.
    """
    check_training_data(results, cache, splits, bundle)


@click.group()
def cli() -> None:
    """Evaluate trained event models."""
    logging.basicConfig(level=logging.INFO, format=LOGGING_FORMAT)
    # Font subsetting while saving PDFs logs pages of INFO lines.
    logging.getLogger("fontTools").setLevel(logging.WARNING)


@cli.command()
@click.option(
    "--results",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=True,
    help="final_results.json of the experiment.",
)
@click.option(
    "--cache",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=DATA_DIR / "cached_dataset_events.pt",
    show_default=True,
)
@click.option(
    "--splits",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=DATA_DIR / "splits.json",
    show_default=True,
)
@click.option("--seed", "seeds", type=int, multiple=True, help="Only these seeds.")
@click.option("--n_draws", type=int, default=10, show_default=True)
@click.option("--draw_seed", type=int, default=0, show_default=True)
def crosscheck(
    results: Path,
    cache: Path,
    splits: Path,
    seeds: tuple[int, ...],
    n_draws: int,
    draw_seed: int,
) -> None:
    """
    Reproduce the logged validation metrics of each final run (val split only).

    Parameters
    ----------
    results : Path
        ``final_results.json`` of the experiment.
    cache : Path
        Events cache the models were trained on.
    splits : Path
        Split manifest of the cache.
    seeds : tuple[int, ...]
        Only these seeds; empty runs all.
    n_draws : int
        Seeded posterior draws per game (validation sampled ``z``).
    draw_seed : int
        Seed of the draws.

    Raises
    ------
    click.BadParameter
        If ``n_draws < 2``.
    """
    if n_draws < 2:
        raise click.BadParameter("need at least 2 draws", param_hint="--n_draws")
    bundle = load_event_cache(cache)
    _check_data(results, cache, splits, bundle)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    client = MlflowClient(DEFAULT_MLFLOW_URI)
    out_dir = OUTPUT_DIR / "eval" / results.parent.name / "val"

    tables = []
    for run in _load_runs(results, seeds):
        model = load_event_model(run["checkpoint"], device)
        checkpoint = torch.load(
            run["checkpoint"], map_location="cpu", weights_only=False
        )
        epoch = int(checkpoint["epoch"])
        ticks = predict_ticks(
            model,
            bundle.val,
            bundle.split_ids["val"],
            device,
            n_samples=n_draws,
            seed=draw_seed,
        )
        path = out_dir / f"s{run['seed']}" / "ticks.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        ticks.to_parquet(path)
        replicated = replicate_with_draws(ticks, n_draws)
        logged = logged_validation(client, run["run_id"], epoch)
        table = compare(logged, replicated)
        table.insert(0, "seed", run["seed"])
        table.insert(1, "epoch", epoch)
        tables.append(table)
        logger.info(
            "seed %d: %d ticks of %d games",
            run["seed"],
            len(ticks),
            ticks["replay_id"].nunique(),
        )

    report = pd.concat(tables, ignore_index=True)
    report.to_csv(out_dir / "crosscheck.csv", index=False)
    with pd.option_context(
        "display.width", 200, "display.float_format", "{:.4f}".format
    ):
        click.echo(report.to_string(index=False))
    worst = report["z"].abs().max()
    click.echo(f"\nWorst |z|: {worst:.2f}  ({out_dir / 'crosscheck.csv'})")


@cli.command()
@click.option(
    "--results",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=True,
    help="final_results.json of the experiment.",
)
@click.option(
    "--cache",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=DATA_DIR / "cached_dataset_events.pt",
    show_default=True,
)
@click.option(
    "--splits",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=DATA_DIR / "splits.json",
    show_default=True,
)
@click.option(
    "--metadata",
    type=click.Path(dir_okay=False, path_type=Path),
    default=OUTPUT_DIR / "eda" / "replay_metadata.parquet",
    show_default=True,
    help="EDA replay metadata (player identities and game length; test only).",
)
@click.option("--cohort_min", type=float, default=DEFAULT_COHORT_MIN, show_default=True)
@click.option("--n_boot", type=int, default=2000, show_default=True)
@click.option("--no_mlflow", is_flag=True, help="Do not log test_eval runs.")
@click.option(
    "--split",
    type=click.Choice(["test", "ood"]),
    default="test",
    show_default=True,
    help="Held-out games: the test split or the amateur shards (ood).",
)
@click.option(
    "--ood_parts", type=int, multiple=True, help="Amateur shards (default: all)."
)
@click.option("--force", is_flag=True, help="Overwrite an existing test evaluation.")
def test(
    results: Path,
    cache: Path,
    splits: Path,
    metadata: Path,
    cohort_min: float,
    n_boot: int,
    no_mlflow: bool,
    split: str,
    ood_parts: tuple[int, ...],
    force: bool,
) -> None:
    """
    Evaluate every final model on held-out games once, then write the report.

    ``test`` is the test split of the main cache; ``ood`` the amateur shards
    (no player context, no MLflow runs).

    Parameters
    ----------
    results : Path
        ``final_results.json`` of the experiment.
    cache : Path
        Events cache the models were trained on.
    splits : Path
        Split manifest of the cache.
    metadata : Path
        EDA replay metadata.
    cohort_min : float
        Cohort cutoff of the readability curve.
    n_boot : int
        Bootstrap replicates.
    no_mlflow : bool
        Skip the MLflow ``test_eval`` runs.
    split : str
        ``test`` or ``ood``.
    ood_parts : tuple[int, ...]
        Amateur shards; empty uses all.
    force : bool
        Overwrite an existing evaluation.

    Raises
    ------
    click.ClickException
        If the test split was already evaluated and ``force`` is not set.
    """
    out_dir = _test_dir(results, split)
    predictions_path = out_dir / "predictions.parquet"
    if predictions_path.exists() and not force:
        raise click.ClickException(
            f"{predictions_path} exists: the {split} split is evaluated once. "
            "Use the report command to rebuild tables, or --force to redo."
        )

    data = load_split(results, cache, splits, split, ood_parts)
    bundle = data.reference
    if split == "ood":
        context = ood_context(data.data, data.ids, bundle.race_names)
    else:
        if not metadata.exists():
            raise click.ClickException(f"{metadata} missing; run the EDA first.")
        manifest = SplitManifest.load(splits)
        context = game_context("test", bundle, manifest, pd.read_parquet(metadata))
    info = json.loads(results.read_text())
    runs = info["runs"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    frames, profiles = [], []
    for run in runs:
        model = load_event_model(run["checkpoint"], device)
        ticks = predict_ticks(model, data.data, data.ids, device)
        frames.append(ticks[KEEP_COLUMNS].assign(seed=run["seed"]))
        profiles.append(
            reconstruction_profile(model, data.data, device).assign(seed=run["seed"])
        )
        logger.info("seed %d: %s evaluated", run["seed"], split)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    long = pd.concat(frames, ignore_index=True).merge(
        context, on="replay_id", how="left", validate="many_to_one"
    )
    profile = pd.concat(profiles, ignore_index=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    long.to_parquet(predictions_path, index=False)
    profile.to_parquet(out_dir / "reconstruction_profile.parquet", index=False)
    context.to_parquet(out_dir / "context.parquet", index=False)

    provenance = run_provenance(0, bundle.splits_sha256, file_sha256(cache), cache)
    run_info = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "git_commit": provenance["prov_git_commit"],
        "git_dirty": provenance["prov_git_dirty"],
        "cache_sha256": provenance["prov_cache_sha256"],
        "splits_sha256": bundle.splits_sha256,
        "split": split,
        "sources": data.sources,
        "served_seed": info["served"]["seed"],
        "runs": runs,
        "cohort_min": cohort_min,
        "n_test_games": len(context),
    }
    (out_dir / "run_info.json").write_text(json.dumps(run_info, indent=2))
    if not no_mlflow and split == "test":
        _log_test_runs(MlflowClient(DEFAULT_MLFLOW_URI), runs, long)

    build_report(
        long, profile, context, info["served"]["seed"], out_dir, cohort_min, n_boot
    )
    click.echo(f"{split} evaluation written to {out_dir}")


@cli.command()
@click.option(
    "--results",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=True,
    help="final_results.json of the experiment.",
)
@click.option("--cohort_min", type=float, default=DEFAULT_COHORT_MIN, show_default=True)
@click.option("--n_boot", type=int, default=2000, show_default=True)
def report(results: Path, cohort_min: float, n_boot: int) -> None:
    """
    Rebuild the tables and figures from the saved test predictions (no model).

    Parameters
    ----------
    results : Path
        ``final_results.json`` of the experiment.
    cohort_min : float
        Cohort cutoff of the readability curve.
    n_boot : int
        Bootstrap replicates.
    """
    out_dir = _test_dir(results)
    run_info = json.loads((out_dir / "run_info.json").read_text())
    build_report(
        pd.read_parquet(out_dir / "predictions.parquet"),
        pd.read_parquet(out_dir / "reconstruction_profile.parquet"),
        pd.read_parquet(out_dir / "context.parquet"),
        run_info["served_seed"],
        out_dir,
        cohort_min,
        n_boot,
    )
    click.echo(f"Report rebuilt in {out_dir}")


@cli.command("compare")
@click.option(
    "--results",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=True,
    help="final_results.json of the model under test (A).",
)
@click.option(
    "--baseline",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=True,
    help="final_results.json of the model compared against (B).",
)
@click.option(
    "--times_min",
    type=float,
    multiple=True,
    default=(5.0, 10.0, 15.0),
    show_default=True,
    help="Game minutes to compare at; the whole game is always added.",
)
@click.option("--n_boot", type=int, default=2000, show_default=True)
def compare_models(
    results: Path, baseline: Path, times_min: tuple[float, ...], n_boot: int
) -> None:
    """
    Compare two experiments on their saved test predictions (no model).

    The served models are compared per game time (DeLong, McNemar, Holm over
    the times, series-clustered intervals); every seed pair is also scored.

    Parameters
    ----------
    results : Path
        ``final_results.json`` of model A.
    baseline : Path
        ``final_results.json`` of model B.
    times_min : tuple[float, ...]
        Game minutes to compare at.
    n_boot : int
        Bootstrap replicates.
    """
    times_s = [m * 60.0 for m in times_min]
    tables, served = {}, {}
    for name, path in (("a", results), ("b", baseline)):
        predictions_path = _test_dir(path) / "predictions.parquet"
        if not predictions_path.exists():
            raise click.ClickException(f"{predictions_path} missing; run test first")
        tables[name] = at_times(pd.read_parquet(predictions_path), times_s)
        served[name] = json.loads(path.read_text())["served"]["seed"]
    try:
        table = paired_comparison(
            tables["a"], tables["b"], served["a"], served["b"], n_boot
        )
        pairs, summary = seed_pairs(tables["a"], tables["b"])
    except ValueError as error:
        raise click.ClickException(str(error)) from error

    out_dir = (
        OUTPUT_DIR / "eval" / results.parent.name / f"compare_{baseline.parent.name}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "paired.csv", index=False)
    pairs.to_csv(out_dir / "seed_pairs.csv", index=False)
    summary.to_csv(out_dir / "seed_pairs_summary.csv", index=False)
    run_info = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "a": str(results),
        "b": str(baseline),
        "served_a": served["a"],
        "served_b": served["b"],
        "times_min": list(times_min),
        "n_boot": n_boot,
        "predictions_sha256_a": file_sha256(_test_dir(results) / "predictions.parquet"),
        "predictions_sha256_b": file_sha256(
            _test_dir(baseline) / "predictions.parquet"
        ),
    }
    (out_dir / "run_info.json").write_text(json.dumps(run_info, indent=2))

    shown = table.assign(
        acc_a=100 * table["acc_a"],
        acc_b=100 * table["acc_b"],
        acc_diff=100 * table["acc_diff"],
    )[
        [
            "time",
            "n",
            "acc_a",
            "acc_b",
            "acc_diff",
            "auc_a",
            "auc_b",
            "auc_diff",
            "delong_p_holm",
            "mcnemar_p_holm",
        ]
    ]
    click.echo(shown.round(4).to_string(index=False))
    click.echo(summary.round(3).to_string(index=False))
    click.echo(f"Comparison written to {out_dir}")


ARCH_PAIRED_MINUTES = (5.0, 10.0, 15.0)


def _epoch_seconds(client: MlflowClient, run_id: str) -> float:
    """
    Median wall-clock seconds per training epoch of a run.

    Parameters
    ----------
    client : MlflowClient
        Client of the tracking store.
    run_id : str
        Training run.

    Returns
    -------
    float
        Median gap between the first logs of consecutive epochs; NaN if the
        run logged fewer than two epochs.
    """
    starts: dict[int, int] = {}
    for metric in client.get_metric_history(run_id, "epoch"):
        epoch = int(metric.value)
        starts[epoch] = min(starts.get(epoch, metric.timestamp), metric.timestamp)
    ordered = [starts[e] for e in sorted(starts)]
    if len(ordered) < 2:
        return float("nan")
    gaps = [b - a for a, b in zip(ordered, ordered[1:], strict=False)]
    return float(pd.Series(gaps).median() / 1000.0)


def _logged_at_epoch(client: MlflowClient, run_id: str, key: str, epoch: int) -> float:
    """
    Value of a validation metric at the checkpoint's epoch, NaN if absent.

    Parameters
    ----------
    client : MlflowClient
        Client of the tracking store.
    run_id : str
        Training run.
    key : str
        Metric name.
    epoch : int
        Checkpoint epoch.

    Returns
    -------
    float
        The last value logged at that epoch.
    """
    steps = {
        m.step
        for m in client.get_metric_history(run_id, "epoch")
        if int(m.value) == epoch
    }
    values = [
        m.value for m in client.get_metric_history(run_id, key) if m.step in steps
    ]
    return float(values[-1]) if values else float("nan")


def _params_used(model, bundle: EventDataBundle, device: torch.device) -> int:
    """
    Count the parameters a model uses, on one validation batch.

    Parameters
    ----------
    model : LitEventGuidedVAE
        Loaded model on ``device``.
    bundle : EventDataBundle
        The training cache (its validation split serves the batch).
    device : torch.device
        Device of the model.

    Returns
    -------
    int
        Parameters that receive a gradient (see ``used_parameters``).
    """
    from latent_trainer.evaluation.architectures import used_parameters
    from latent_trainer.evaluation.predict import _loader

    _, loader = _loader(model, bundle.val, None, batch_size=4)
    batch = {key: value.to(device) for key, value in next(iter(loader)).items()}
    return used_parameters(model.model, batch)


def _score_run(
    run: dict,
    bundle: EventDataBundle,
    device: torch.device,
    client: MlflowClient,
    out_dir: Path,
    force: bool,
) -> tuple[pd.DataFrame, dict]:
    """
    Per-tick validation predictions and run facts of one seed, on the 10% tail.

    Saved next to a ``run.json``; reused when the checkpoint and tail match.

    Parameters
    ----------
    run : dict
        ``seed``, ``run_id`` and ``checkpoint`` from ``final_results.json``.
    bundle : EventDataBundle
        The training cache.
    device : torch.device
        Device of the model.
    client : MlflowClient
        Client of the tracking store.
    out_dir : Path
        ``output/eval/<experiment>/val_arch/s<seed>``.
    force : bool
        Recompute even if saved.

    Returns
    -------
    tuple[pd.DataFrame, dict]
        The predictions and ``params``, ``recon_mse`` (scaled channels, mean
        over observed player-ticks and channels), ``forecast_loss`` (as
        logged, on the row's own tail), ``s_per_epoch`` and ``epoch``.
    """
    ticks_path, info_path = out_dir / "ticks.parquet", out_dir / "run.json"
    if not force and ticks_path.exists() and info_path.exists():
        info = json.loads(info_path.read_text())
        same = (
            info["checkpoint"] == str(run["checkpoint"])
            and info["tail_frac"] == EVAL_TAIL_FRAC
        )
        if same:
            if "params_used" not in info:
                model = load_event_model(run["checkpoint"], device)
                info["params_used"] = _params_used(model, bundle, device)
                info_path.write_text(json.dumps(info, indent=2))
            return pd.read_parquet(ticks_path), info
    model = load_event_model(run["checkpoint"], device)
    checkpoint = torch.load(run["checkpoint"], map_location="cpu", weights_only=False)
    epoch = int(checkpoint["epoch"])
    ticks = predict_ticks(
        model,
        bundle.val,
        bundle.split_ids["val"],
        device,
        drop_tail_frac=EVAL_TAIL_FRAC,
    )
    profile = reconstruction_profile(
        model, bundle.val, device, drop_tail_frac=EVAL_TAIL_FRAC
    )
    # Recon: n is per minute (same for every channel).
    observed = profile.groupby("minute")["n"].first().sum()
    recon_mse = profile["sq_sum"].sum() / observed / profile["channel"].nunique()
    info = {
        "checkpoint": str(run["checkpoint"]),
        "seed": run["seed"],
        "tail_frac": EVAL_TAIL_FRAC,
        "epoch": epoch,
        "params": sum(p.numel() for p in model.model.parameters()),
        "params_used": _params_used(model, bundle, device),
        "recon_mse": float(recon_mse),
        "forecast_loss": _logged_at_epoch(
            client, run["run_id"], "val_forecast_loss", epoch
        ),
        "s_per_epoch": _epoch_seconds(client, run["run_id"]),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    ticks.to_parquet(ticks_path)
    info_path.write_text(json.dumps(info, indent=2))
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return ticks, info


@cli.command("compare-architectures")
@click.option(
    "--baseline",
    default="event_v1",
    show_default=True,
    help="Baseline experiment (row A1); rows are <baseline>_<row>.",
)
@click.option(
    "--rows",
    default=",".join(ABLATIONS),
    show_default=True,
    help="Comma-separated ablation rows; untrained rows are skipped.",
)
@click.option(
    "--cache",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=DATA_DIR / "cached_dataset_events.pt",
    show_default=True,
)
@click.option(
    "--splits",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=DATA_DIR / "splits.json",
    show_default=True,
)
@click.option("--n_boot", type=int, default=1000, show_default=True)
@click.option("--force", is_flag=True, help="Recompute saved predictions.")
def compare_architectures(
    baseline: str, rows: str, cache: Path, splits: Path, n_boot: int, force: bool
) -> None:
    """
    Compare the ablation rows with the baseline on validation; pick the served model.

    Every seed of every row is scored on the same ticks (10% tail); the
    comparison is seed mean minus baseline seed mean with series-clustered
    intervals, plus the served seeds per minute (DeLong, McNemar). The rule
    is :func:`latent_trainer.evaluation.architectures.select`.

    Parameters
    ----------
    baseline : str
        Baseline experiment name.
    rows : str
        Comma-separated ablation rows.
    cache : Path
        Events cache the models were trained on.
    splits : Path
        Split manifest.
    n_boot : int
        Bootstrap replicates.
    force : bool
        Recompute saved predictions.

    Raises
    ------
    click.BadParameter
        If a row is unknown.
    click.ClickException
        If the baseline is not trained.
    """
    wanted = [row.strip() for row in rows.split(",") if row.strip()]
    unknown = [row for row in wanted if row not in ABLATIONS]
    if unknown:
        raise click.BadParameter(f"unknown rows {unknown}", param_hint="--rows")
    hpo = OUTPUT_DIR / "hpo"
    experiments = {"A1": baseline} | {
        row: ablation_name(baseline, row) for row in wanted
    }
    present = {}
    for row, name in experiments.items():
        results = hpo / name / "final_results.json"
        if results.exists():
            present[row] = results
        elif row == "A1":
            raise click.ClickException(f"{results} missing; train the baseline first")
        else:
            click.echo(f"{row}: {name} not trained, skipped")

    bundle = load_event_cache(cache)
    for results in present.values():
        _check_data(results, cache, splits, bundle)
    manifest = SplitManifest.load(splits)
    series_of = {
        ref.replay_id: ref.series or ref.replay_id for ref in manifest.refs("val")
    }
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    client = MlflowClient(DEFAULT_MLFLOW_URI)

    ticks: dict[str, list[pd.DataFrame]] = {}
    infos: dict[str, list[dict]] = {}
    served: dict[str, int] = {}
    for row, results in present.items():
        name = results.parent.name
        final = json.loads(results.read_text())
        served[row] = int(final["served"]["seed"])
        ticks[row], infos[row] = [], []
        for run in final["runs"]:
            click.echo(f"{row} ({name}) seed {run['seed']}")
            frame, info = _score_run(
                run,
                bundle,
                device,
                client,
                OUTPUT_DIR / "eval" / name / "val_arch" / f"s{run['seed']}",
                force,
            )
            ticks[row].append(frame.assign(seed=run["seed"]))
            infos[row].append(info)

    # Align: every seed of every row on the same (game, tick) rows.
    order = list(present)
    flat = align([frame for row in order for frame in ticks[row]])
    position = 0
    for row in order:
        n = len(ticks[row])
        ticks[row] = flat[position : position + n]
        position += n
    series = ticks["A1"][0]["replay_id"].map(series_of).to_numpy()

    out_dir = OUTPUT_DIR / "eval" / "architectures_val"
    out_dir.mkdir(parents=True, exist_ok=True)
    facts = (
        "params",
        "params_used",
        "recon_mse",
        "forecast_loss",
        "s_per_epoch",
        "epoch",
    )
    per_seed_rows, curve_rows = [], []
    for row in order:
        for frame, info in zip(ticks[row], infos[row], strict=True):
            seed = int(frame["seed"].iloc[0])
            per_seed_rows.append(
                {
                    "row": row,
                    "seed": seed,
                    **seed_metrics(frame),
                    **{key: info[key] for key in facts},
                }
            )
            curve_rows.append(minute_curve(frame).assign(row=row, seed=seed))
    per_seed = pd.DataFrame(per_seed_rows)
    curves = pd.concat(curve_rows, ignore_index=True)
    curves_mean = (
        curves.groupby(["row", "time"], sort=False)["auc"]
        .agg(["mean", "std"])
        .reset_index()
    )

    def with_series(frames: list[pd.DataFrame]) -> pd.DataFrame:
        table = pd.concat(frames, ignore_index=True)
        table["series"] = table["replay_id"].map(series_of)
        return at_times(table, [m * 60.0 for m in ARCH_PAIRED_MINUTES])

    baseline_times = with_series(ticks["A1"])
    summary_rows = []
    metrics_listed = (
        "auc_all",
        "ece_all",
        "auc_last",
        "recon_mse",
        "forecast_loss",
        "s_per_epoch",
    )
    for row in order:
        mine = per_seed[per_seed["row"] == row]
        record: dict = {
            "row": row,
            "experiment": experiments[row],
            "label": "baseline" if row == "A1" else ABLATIONS[row]["label"],
            "servable": True if row == "A1" else ABLATIONS[row]["servable"],
            "n_seeds": len(mine),
            "served_seed": served[row],
            # Parameters the forward pass uses; the total includes built-but-unused ones:
            "params": int(mine["params_used"].iloc[0]),
            "params_total": int(mine["params"].iloc[0]),
        }
        for metric in metrics_listed:
            record[f"{metric}_mean"] = float(mine[metric].mean())
            record[f"{metric}_std"] = float(mine[metric].std(ddof=1))
        if row == "A1":
            for short in ("auc", "ece"):
                for suffix in ("diff", "diff_low", "diff_high"):
                    record[f"{short}_{suffix}"] = 0.0
        else:
            diff = seed_mean_difference(ticks[row], ticks["A1"], series, n_boot)
            for metric, short in (("auc_all", "auc"), ("ece_all", "ece")):
                value, low, high = diff[metric]
                record[f"{short}_diff"] = value
                record[f"{short}_diff_low"] = low
                record[f"{short}_diff_high"] = high
            paired_table = paired_comparison(
                with_series(ticks[row]),
                baseline_times,
                served[row],
                served["A1"],
                n_boot,
            )
            paired_table.to_csv(out_dir / f"paired_{row}.csv", index=False)
        record.update(expressiveness(OUTPUT_DIR / "eval" / experiments[row]))
        summary_rows.append(record)
        click.echo(
            f"{row}: AUC {record['auc_all_mean']:.4f} "
            f"(diff {record['auc_diff']:+.4f} [{record['auc_diff_low']:+.4f}, "
            f"{record['auc_diff_high']:+.4f}]), ECE {record['ece_all_mean']:.4f} "
            f"(diff {record['ece_diff']:+.4f})"
        )
    summary = pd.DataFrame(summary_rows)
    selection = select(summary)

    per_seed.to_csv(out_dir / "per_seed.csv", index=False)
    curves.to_csv(out_dir / "minute_auc_per_seed.csv", index=False)
    curves_mean.to_csv(out_dir / "minute_auc.csv", index=False)
    summary.to_csv(out_dir / "summary.csv", index=False)
    (out_dir / "selection.json").write_text(json.dumps(selection, indent=2))
    run_info = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "baseline": baseline,
        "experiments": {row: experiments[row] for row in order},
        "skipped": [row for row in experiments if row not in present],
        "cache_sha256": file_sha256(cache),
        "tail_frac": EVAL_TAIL_FRAC,
        "n_boot": n_boot,
        "paired_minutes": list(ARCH_PAIRED_MINUTES),
    }
    (out_dir / "run_info.json").write_text(json.dumps(run_info, indent=2))
    click.echo(
        f"Served model: {selection['served']} "
        f"({experiments[selection['served']]}); written to {out_dir}"
    )


@cli.command("tail-cut")
@click.option(
    "--baseline",
    default="event_v1",
    show_default=True,
    help="Baseline experiment (trained with the tail cut).",
)
@click.option(
    "--row",
    default="T0",
    show_default=True,
    help="Ablation row trained without the cut.",
)
@click.option(
    "--cache",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=DATA_DIR / "cached_dataset_events.pt",
    show_default=True,
)
@click.option(
    "--splits",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=DATA_DIR / "splits.json",
    show_default=True,
)
@click.option("--n_bins", type=int, default=10, show_default=True)
@click.option("--n_boot", type=int, default=1000, show_default=True)
@click.option(
    "--tolerance",
    type=float,
    default=1e-4,
    show_default=True,
    help="Largest logit gap allowed between full-game and cut-game predictions.",
)
def tail_cut(
    baseline: str,
    row: str,
    cache: Path,
    splits: Path,
    n_bins: int,
    n_boot: int,
    tolerance: float,
) -> None:
    """
    Score the baseline and the no-cut row on whole validation games.

    Both models read every tick of every validation game. The model is
    causal, so on the ticks the standard cut keeps the logits must equal the
    saved ``compare-architectures`` predictions (the gate). Reported: AUC and
    ECE on the cut tail alone and on the kept part, AUC at the final tick and
    at the last kept tick, AUC per share of the game, and row minus baseline
    with intervals from resampling series of games. Validation only.

    Parameters
    ----------
    baseline : str
        Baseline experiment.
    row : str
        Ablation row without the cut.
    cache : Path
        Events cache the models were trained on.
    splits : Path
        Split manifest.
    n_bins : int
        Bins of game share.
    n_boot : int
        Bootstrap replicates.
    tolerance : float
        Gate on the full-game vs cut-game logits.

    Raises
    ------
    click.ClickException
        If a model or its saved predictions are missing, or the gate fails.
    """
    from latent_trainer.evaluation.architectures import (
        game_weights,
        weighted_auc,
        weighted_ece,
    )
    from latent_trainer.evaluation.tail import (
        count_within,
        head_gap,
        share_bins,
        tail_mask,
    )

    if row not in ABLATIONS:
        raise click.ClickException(f"unknown row {row!r}")
    hpo = OUTPUT_DIR / "hpo"
    experiments = {"A1": baseline, row: ablation_name(baseline, row)}
    present = {}
    for name, experiment in experiments.items():
        results = hpo / experiment / "final_results.json"
        if not results.exists():
            raise click.ClickException(f"{results} missing; train {name} first")
        present[name] = results
    bundle = load_event_cache(cache)
    for results in present.values():
        _check_data(results, cache, splits, bundle)
    manifest = SplitManifest.load(splits)
    series_of = {
        ref.replay_id: ref.series or ref.replay_id for ref in manifest.refs("val")
    }
    replay_ids = list(bundle.split_ids["val"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Whole-game predictions; the gate checks them against the cut ones.
    frames: dict[str, list[pd.DataFrame]] = {}
    gates: dict[str, dict[int, float]] = {}
    checkpoints: dict[str, dict[int, str]] = {}
    slice_ticks_seen = set()
    for name, results in present.items():
        final = json.loads(results.read_text())
        frames[name], gates[name], checkpoints[name] = [], {}, {}
        for run in final["runs"]:
            seed = int(run["seed"])
            saved_dir = (
                OUTPUT_DIR / "eval" / experiments[name] / "val_arch" / f"s{seed}"
            )
            info_path = saved_dir / "run.json"
            if not info_path.exists():
                raise click.ClickException(
                    f"{saved_dir} missing; run compare-architectures first"
                )
            if json.loads(info_path.read_text())["checkpoint"] != str(
                run["checkpoint"]
            ):
                raise click.ClickException(f"{saved_dir} is from another checkpoint")
            model = load_event_model(run["checkpoint"], device)
            slice_ticks_seen.add(int(model.hparams["data_config"]["slice_ticks"]))
            full = predict_ticks(
                model, bundle.val, replay_ids, device, drop_tail_frac=0.0
            )
            gap = head_gap(full, pd.read_parquet(saved_dir / "ticks.parquet"))
            click.echo(f"{name} seed {seed}: {len(full)} ticks, head gap {gap:.2e}")
            if gap > tolerance:
                raise click.ClickException(
                    f"Gate failed: {name} seed {seed} logits differ by {gap:.2e} "
                    "on the kept ticks"
                )
            gates[name][seed] = gap
            checkpoints[name][seed] = str(run["checkpoint"])
            frames[name].append(full.assign(seed=seed))
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
    if len(slice_ticks_seen) != 1:
        raise click.ClickException(
            f"models slice games differently: {slice_ticks_seen}"
        )
    slice_ticks = slice_ticks_seen.pop()

    # Align every seed of both rows on the same (game, tick) rows.
    order = list(frames)
    flat = align([frame for name in order for frame in frames[name]])
    position = 0
    for name in order:
        n = len(frames[name])
        frames[name] = flat[position : position + n]
        position += n
    reference = frames["A1"][0]
    dataset = EventSequenceDataset(
        bundle.val, slice_ticks=slice_ticks, drop_tail_frac=EVAL_TAIL_FRAC
    )
    keep = {
        replay_ids[int(r)]: int(dataset.keep_slices[int(r)])
        for r in range(len(replay_ids))
    }
    tail = tail_mask(reference, keep, slice_ticks)
    bins = share_bins(reference, n_bins)
    # The last kept tick of each game (where the cut evaluation ends):
    tick = reference["tick"].to_numpy()
    kept_slices = reference["replay_id"].map(keep).to_numpy()
    kept_last = ~tail & (tick == kept_slices * slice_ticks - 1)
    final_tick = reference["is_last"].to_numpy()
    series = reference["replay_id"].map(series_of).to_numpy()
    parts = {"head": ~tail, "tail": tail} | {
        f"share_{b}": bins == b for b in range(n_bins)
    }

    def metrics(frame: pd.DataFrame) -> dict[str, float]:
        """
        AUC and ECE of one seed on each part, and AUC at two ticks.

        Parameters
        ----------
        frame : pd.DataFrame
            Aligned whole-game predictions of one seed.

        Returns
        -------
        dict[str, float]
            ``auc_<part>``, ``ece_<part>``, ``auc_final``, ``auc_kept_last``.
        """
        out = {}
        for part, mask in parts.items():
            sub = count_within(frame[mask])
            labels, logits = sub["label"].to_numpy(), sub["logit"].to_numpy(float)
            weights = game_weights(sub)
            out[f"auc_{part}"] = weighted_auc(labels, logits, weights)
            out[f"ece_{part}"] = weighted_ece(labels, logits, weights)
        for name, mask in (("final", final_tick), ("kept_last", kept_last)):
            sub = frame[mask]
            out[f"auc_{name}"] = auc(sub["label"].to_numpy(), sub["logit"].to_numpy())
        return out

    per_seed = pd.DataFrame(
        [
            {"row": name, "seed": int(frame["seed"].iloc[0])} | metrics(frame)
            for name in order
            for frame in frames[name]
        ]
    )
    # Row minus baseline per part, both on the same resampled series:
    diff_rows = []
    for part, mask in parts.items():
        subsets = {
            name: [count_within(f[mask]) for f in frames[name]] for name in order
        }
        diff = seed_mean_difference(subsets[row], subsets["A1"], series[mask], n_boot)
        record: dict = {"part": part, "n_ticks": int(mask.sum())}
        record["n_games"] = int(reference.loc[mask, "replay_id"].nunique())
        for metric, short in (("auc_all", "auc"), ("ece_all", "ece")):
            value, low, high = diff[metric]
            record |= {
                f"{short}_diff": value,
                f"{short}_low": low,
                f"{short}_high": high,
            }
        diff_rows.append(record)
    diff_table = pd.DataFrame(diff_rows)

    long = per_seed.melt(id_vars=["row", "seed"], var_name="metric")
    means = (
        long.groupby(["row", "metric"], sort=False)["value"]
        .agg(["mean", "std"])
        .reset_index()
    )
    is_share = means["metric"].str.contains("share_")
    tail_table = means[~is_share]
    share_table = means[is_share].copy()
    share_table[["kind", "bin"]] = share_table["metric"].str.extract(
        r"(auc|ece)_share_(\d+)"
    )
    share_table["bin"] = share_table["bin"].astype(int)
    share_table["share_from"] = share_table["bin"] / n_bins
    share_table["share_to"] = (share_table["bin"] + 1) / n_bins

    out_dir = OUTPUT_DIR / "eval" / "tail_cut_val"
    out_dir.mkdir(parents=True, exist_ok=True)
    per_seed.to_csv(out_dir / "per_seed.csv", index=False)
    tail_table.to_csv(out_dir / "tail.csv", index=False)
    share_table.drop(columns="metric").to_csv(out_dir / "share_curve.csv", index=False)
    diff_table.to_csv(out_dir / "diff.csv", index=False)
    provenance = run_provenance(0, "", file_sha256(cache), cache)
    (out_dir / "run_info.json").write_text(
        json.dumps(
            {
                "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "split": "val",
                "experiments": experiments,
                "checkpoints": checkpoints,
                "cut": EVAL_TAIL_FRAC,
                "slice_ticks": slice_ticks,
                "n_bins": n_bins,
                "n_boot": n_boot,
                "bootstrap": "series of games, seed 0 (seed_mean_difference)",
                "tolerance": tolerance,
                "head_gap": gates,
                "n_ticks": int(len(reference)),
                "n_tail_ticks": int(tail.sum()),
                "cache_sha256": provenance["prov_cache_sha256"],
                "git_commit": provenance["prov_git_commit"],
                "git_dirty": provenance["prov_git_dirty"],
            },
            indent=2,
        )
    )
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        click.echo("\nSeed means:")
        click.echo(tail_table.round(4).to_string(index=False))
        click.echo(f"\n{row} minus A1 (95% interval over series):")
        click.echo(diff_table.round(4).to_string(index=False))
    click.echo(f"Done. Outputs in {out_dir}/")


@cli.command("test-flat")
@click.option(
    "--results",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=True,
    help="final_results.json of a flat guided-VAE final stage.",
)
@click.option(
    "--splits",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=DATA_DIR / "splits.json",
    show_default=True,
)
@click.option("--force", is_flag=True, help="Overwrite an existing test evaluation.")
def test_flat(results: Path, splits: Path, force: bool) -> None:
    """
    Predict the test split once with every seed of a flat final stage.

    Writes ``output/eval/<experiment>/test/predictions.parquet`` in the
    per-crop layout (``condition`` = ``"full"``) that ``compare`` reads.

    Parameters
    ----------
    results : Path
        ``final_results.json`` of the flat final stage.
    splits : Path
        Split manifest.
    force : bool
        Overwrite an existing evaluation.
    """
    info = json.loads(results.read_text())
    if info.get("pipeline") != "guided_vae":
        raise click.ClickException(f"{results} is not a flat guided-VAE final stage")
    out_dir = _test_dir(results)
    if (out_dir / "predictions.parquet").exists() and not force:
        raise click.ClickException(
            f"{out_dir} already holds a test evaluation; the test split is "
            "evaluated once (use --force to overwrite)"
        )
    cache = DATA_DIR / info["dataset_filename"]
    if file_sha256(cache) != info["cache_sha256"]:
        raise click.ClickException(f"{cache} differs from the cache used in training")
    manifest = SplitManifest.load(splits)
    if info["splits_sha256"] != manifest.sha256():
        raise click.ClickException(f"{splits} is not the manifest used in training")
    cached = torch.load(str(cache), weights_only=True)
    if list(cached["test_ids"]) != manifest.ids("test"):
        raise click.ClickException(f"{cache} test rows differ from {splits}")
    series_of = {
        ref.replay_id: ref.series or ref.replay_id for ref in manifest.refs("test")
    }

    data = truncate_columns(load_and_normalize(cache), info["max_input_dim"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    long = flat_test_table(
        info["runs"],
        data.test_X,
        data.test_y,
        list(cached["test_ids"]),
        [series_of[replay_id] for replay_id in cached["test_ids"]],
        device,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    long.to_parquet(out_dir / "predictions.parquet")
    run_info = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "results": str(results),
        "served_seed": info["served"]["seed"],
        "n_games": len(cached["test_ids"]),
        "cache_sha256": info["cache_sha256"],
        "splits_sha256": info["splits_sha256"],
    }
    (out_dir / "run_info.json").write_text(json.dumps(run_info, indent=2))

    rows = []
    for seed, group in long.groupby("seed"):
        labels, logits = group["label"].to_numpy(), group["logit"].to_numpy()
        rows.append(
            {
                "seed": seed,
                "served": seed == info["served"]["seed"],
                "accuracy": 100 * accuracy(labels, logits),
                "auc": auc(labels, logits),
            }
        )
    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "per_seed.csv", index=False)
    click.echo(table.round(4).to_string(index=False))
    click.echo(f"Flat test predictions written to {out_dir}")


# Conditions explained by the interpret command: whole game and 10 minutes.
INTERPRET_CONDITIONS: dict[str, float | None] = {"full": None, "10min": 600.0}
SAVED_TABLES = (*ROW_TABLES, "gradients_channel_minute", "attention_events")


def _interpret_dir(results: Path, split: str) -> Path:
    """
    Return the interpretation directory of an experiment and split.

    Parameters
    ----------
    results : Path
        ``final_results.json`` of the experiment.
    split : str
        ``"val"`` or ``"test"``.

    Returns
    -------
    Path
        ``output/eval/<experiment>/interpret_<split>``.
    """
    return OUTPUT_DIR / "eval" / results.parent.name / f"interpret_{split}"


@cli.command()
@click.option(
    "--results",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=True,
    help="final_results.json of the experiment.",
)
@click.option(
    "--cache",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=DATA_DIR / "cached_dataset_events.pt",
    show_default=True,
)
@click.option(
    "--splits",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=DATA_DIR / "splits.json",
    show_default=True,
)
@click.option(
    "--split", type=click.Choice(["val", "test"]), default="test", show_default=True
)
@click.option("--n_units", type=int, default=60, show_default=True)
@click.option("--ig_steps", type=int, default=32, show_default=True)
@click.option("--batch_size", type=int, default=32, show_default=True)
@click.option("--force", is_flag=True, help="Overwrite an existing run.")
def interpret(
    results: Path,
    cache: Path,
    splits: Path,
    split: str,
    n_units: int,
    ig_steps: int,
    batch_size: int,
    force: bool,
) -> None:
    """
    Explain what the final models' predictions rely on, then write the report.

    Parameters
    ----------
    results : Path
        ``final_results.json`` of the experiment.
    cache : Path
        Events cache the models were trained on.
    splits : Path
        Split manifest of the cache.
    split : str
        Split to explain (develop on ``val``, report ``test``).
    n_units : int
        Most frequent training units to occlude.
    ig_steps : int
        Integrated-gradients steps.
    batch_size : int
        Games per batch.
    force : bool
        Overwrite an existing run.

    Raises
    ------
    click.ClickException
        If the split was already explained and ``force`` is not set.
    """
    out_root = _interpret_dir(results, split)
    if (out_root / "run_info.json").exists() and not force:
        raise click.ClickException(
            f"{out_root} exists. Use interpret-report to rebuild the figures, "
            "or --force to redo."
        )
    bundle = load_event_cache(cache)
    _check_data(results, cache, splits, bundle)
    info = json.loads(results.read_text())
    served = info["served"]["seed"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = {
        run["seed"]: load_event_model(run["checkpoint"], device) for run in info["runs"]
    }
    units = top_units(bundle.train, n_units)
    # Integrated-gradients baseline: the average training player per minute.
    baselines = {
        seed: minute_baseline(
            cast(suEventGuidedVAE, model.model),
            bundle.train.stat_values,
            bundle.train.stat_loops,
        )
        for seed, model in models.items()
    }
    settings = InterpretSettings(
        units=units,
        ig_steps=ig_steps,
        batch_size=batch_size,
        deletion_seed=served,
        baseline_by_minute=baselines,
    )
    served_model = models[served]
    data_config = served_model.hparams["data_config"]
    unit_names = list(served_model.hparams["unit_vocab"])
    evaluated = getattr(bundle, split)
    replay_ids = bundle.split_ids[split]

    timings = {}
    for name, crop_s in INTERPRET_CONDITIONS.items():
        start = time.time()
        tables = interpret_split(models, evaluated, crop_s, device, settings)
        condition_dir = out_root / name
        condition_dir.mkdir(parents=True, exist_ok=True)
        for table_name in SAVED_TABLES:
            tables[table_name].to_parquet(
                condition_dir / f"{table_name}.parquet", index=False
            )
        examples = build_interpret_report(tables, unit_names, served, condition_dir)

        # Feedback-style explanations of the example games, for both players.
        dataset = EventSequenceDataset(
            evaluated,
            slice_ticks=data_config["slice_ticks"],
            drop_tail_frac=data_config["drop_tail_frac"],
            crop=crop_s,
        )
        position = {int(r): i for i, r in enumerate(dataset.replay_indices)}
        explained = {
            example: {
                "replay_id": replay_ids[game],
                "label": int(evaluated.labels[game]),
                "players": [
                    explain_game(
                        served_model,
                        dataset[position[game]],
                        player,
                        units,
                        device,
                        baseline_by_minute=baselines[served],
                    )
                    for player in (0, 1)
                ],
            }
            for example, game in examples.items()
        }
        (condition_dir / "example_explanations.json").write_text(
            json.dumps(explained, indent=2)
        )
        timings[name] = round(time.time() - start, 1)
        logger.info("%s: explained in %.0f s", name, timings[name])

    provenance = run_provenance(0, bundle.splits_sha256, file_sha256(cache), cache)
    run_info = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "git_commit": provenance["prov_git_commit"],
        "git_dirty": provenance["prov_git_dirty"],
        "cache_sha256": provenance["prov_cache_sha256"],
        "split": split,
        "served_seed": served,
        "seeds": sorted(models),
        "conditions": INTERPRET_CONDITIONS,
        "units": units,
        "unit_names": unit_names,
        "ig_steps": ig_steps,
        "seconds": timings,
    }
    (out_root / "run_info.json").write_text(json.dumps(run_info, indent=2))
    click.echo(f"Interpretation written to {out_root}")


@cli.command("interpret-report")
@click.option(
    "--results",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=True,
    help="final_results.json of the experiment.",
)
@click.option(
    "--split", type=click.Choice(["val", "test"]), default="test", show_default=True
)
def interpret_report(results: Path, split: str) -> None:
    """
    Rebuild the interpretation figures and tables from the saved tables.

    Parameters
    ----------
    results : Path
        ``final_results.json`` of the experiment.
    split : str
        Split that was explained.
    """
    out_root = _interpret_dir(results, split)
    run_info = json.loads((out_root / "run_info.json").read_text())
    for name in run_info["conditions"]:
        condition_dir = out_root / name
        tables = {
            table: pd.read_parquet(condition_dir / f"{table}.parquet")
            for table in SAVED_TABLES
        }
        build_interpret_report(
            tables, run_info["unit_names"], run_info["served_seed"], condition_dir
        )
    click.echo(f"Interpretation report rebuilt in {out_root}")


def _wpa_dir(results: Path, split: str) -> Path:
    """
    Return the win-probability curve directory of an experiment and split.

    Parameters
    ----------
    results : Path
        ``final_results.json`` of the experiment.
    split : str
        Split of the curves.

    Returns
    -------
    Path
        ``output/eval/<experiment>/wpa_<split>``.
    """
    return OUTPUT_DIR / "eval" / results.parent.name / f"wpa_{split}"


def _min_crop_s(results: Path, seed: int) -> float:
    """
    Return the earliest training cutoff of one final model, in game seconds.

    Parameters
    ----------
    results : Path
        ``final_results.json`` of the experiment.
    seed : int
        Seed of the model.

    Returns
    -------
    float
        ``data_config["min_crop_s"]`` of its checkpoint; 0 if it has none.
    """
    run = next(r for r in _load_runs(results, (seed,)))
    checkpoint = torch.load(run["checkpoint"], map_location="cpu", weights_only=False)
    data_config = checkpoint["hyper_parameters"].get("data_config") or {}
    return float(data_config.get("min_crop_s", 0.0))


@cli.command()
@click.option(
    "--results",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=True,
    help="final_results.json of the experiment.",
)
@click.option(
    "--cache",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=DATA_DIR / "cached_dataset_events.pt",
    show_default=True,
)
@click.option(
    "--splits",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=DATA_DIR / "splits.json",
    show_default=True,
)
@click.option(
    "--split",
    type=click.Choice(["val", "test", "ood"]),
    default="val",
    show_default=True,
    help="Games: thresholds and the moment rule are chosen on val only.",
)
@click.option(
    "--ood_parts", type=int, multiple=True, help="Amateur shards (default: all)."
)
@click.option("--seed", "seeds", type=int, multiple=True, help="Seeds to run.")
@click.option("--all_seeds", is_flag=True, help="Run every seed (default: served).")
@click.option("--n_games", type=int, default=None, help="Only the first N games.")
@click.option(
    "--batch_games",
    type=int,
    default=16,
    show_default=True,
    help="Games per forward pass (lower it on GPU memory errors).",
)
@click.option("--force", is_flag=True, help="Overwrite an existing run.")
def wpa(
    results: Path,
    cache: Path,
    splits: Path,
    split: str,
    ood_parts: tuple[int, ...],
    seeds: tuple[int, ...],
    all_seeds: bool,
    n_games: int | None,
    batch_games: int,
    force: bool,
) -> None:
    """
    Compute per-tick win-probability curves, then write their report.

    Parameters
    ----------
    results : Path
        ``final_results.json`` of the experiment.
    cache : Path
        Events cache the models were trained on.
    splits : Path
        Split manifest of the cache.
    split : str
        ``val``, ``test`` or ``ood``.
    ood_parts : tuple[int, ...]
        Amateur shards; empty uses all.
    seeds : tuple[int, ...]
        Seeds to run; empty runs the served seed.
    all_seeds : bool
        Run every seed.
    n_games : int | None
        Only the first ``n_games`` games of the split.
    batch_games : int
        Games per forward pass.
    force : bool
        Overwrite an existing run (finished seeds are reused unless forced).

    Raises
    ------
    click.ClickException
        If the run exists and ``force`` is not set, or the served seed is not
        among the seeds run.
    """
    out_dir = _wpa_dir(results, split)
    if (out_dir / "run_info.json").exists() and not force:
        raise click.ClickException(
            f"{out_dir} exists. Use wpa-report to rebuild the figures, "
            "or --force to redo."
        )
    info = json.loads(results.read_text())
    served = info["served"]["seed"]
    runs = info["runs"] if all_seeds else _load_runs(results, seeds or (served,))
    if served not in {run["seed"] for run in runs}:
        raise click.ClickException(f"the served seed {served} must be among the seeds")

    data = load_split(results, cache, splits, split, ood_parts)
    bundle = data.reference
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    evaluated = data.data
    games = (
        None if n_games is None else list(range(min(n_games, len(evaluated.labels))))
    )

    # Each seed is saved as soon as it is done, so a failed run resumes.
    seed_dir = out_dir / "seeds"
    seed_dir.mkdir(parents=True, exist_ok=True)
    frames, timings = [], {}
    for run in runs:
        seed_path = seed_dir / f"s{run['seed']}_n{n_games or 'all'}.parquet"
        if seed_path.exists() and not force:
            logger.info("seed %d: reusing %s", run["seed"], seed_path)
            frames.append(pd.read_parquet(seed_path))
            continue
        start = time.time()
        model = load_event_model(run["checkpoint"], device)
        frame = win_curves(
            model,
            evaluated,
            data.ids,
            device,
            games=games,
            batch_games=batch_games,
        ).assign(seed=run["seed"])
        frame.to_parquet(seed_path, index=False)
        frames.append(frame)
        timings[run["seed"]] = round(time.time() - start, 1)
        logger.info("seed %d: curves in %.0f s", run["seed"], timings[run["seed"]])
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    curves = pd.concat(frames, ignore_index=True)
    curves.to_parquet(out_dir / "curves.parquet", index=False)
    min_t_s = _min_crop_s(results, served)
    build_wpa_report(curves, served, out_dir, min_t_s)

    provenance = run_provenance(0, bundle.splits_sha256, file_sha256(cache), cache)
    run_info = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "git_commit": provenance["prov_git_commit"],
        "git_dirty": provenance["prov_git_dirty"],
        "cache_sha256": provenance["prov_cache_sha256"],
        "split": split,
        "sources": data.sources,
        "served_seed": served,
        "seeds": [run["seed"] for run in runs],
        "n_games": int(curves["game"].nunique()),
        "batch_games": batch_games,
        "min_crop_s": min_t_s,
        "seconds": timings,
    }
    (out_dir / "run_info.json").write_text(json.dumps(run_info, indent=2))
    click.echo(f"Win-probability curves written to {out_dir}")


@cli.command("wpa-report")
@click.option(
    "--results",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=True,
    help="final_results.json of the experiment.",
)
@click.option("--split", type=click.Choice(["val"]), default="val", show_default=True)
def wpa_report(results: Path, split: str) -> None:
    """
    Rebuild the curve tables and figures from the saved curves.

    Parameters
    ----------
    results : Path
        ``final_results.json`` of the experiment.
    split : str
        Split of the curves.
    """
    out_dir = _wpa_dir(results, split)
    run_info = json.loads((out_dir / "run_info.json").read_text())
    served = run_info["served_seed"]
    min_t_s = run_info.get("min_crop_s")
    if min_t_s is None:
        min_t_s = _min_crop_s(results, served)
        run_info["min_crop_s"] = min_t_s
        (out_dir / "run_info.json").write_text(json.dumps(run_info, indent=2))
    build_wpa_report(
        pd.read_parquet(out_dir / "curves.parquet"), served, out_dir, min_t_s
    )
    click.echo(f"Curve report rebuilt in {out_dir}")


def _apply_calibration(
    experiment_dir: Path,
    splits: Path,
    seed: int,
    split: str,
    n_boot: int,
    force: bool,
) -> None:
    """
    Check the validation temperature on held-out ticks (nothing is refitted).

    Parameters
    ----------
    experiment_dir : Path
        ``output/eval/<experiment>``.
    splits : Path
        Split manifest (series ids of the test games).
    seed : int
        Model seed; must be the seed the temperature was fitted for.
    split : str
        ``test`` or ``ood``.
    n_boot : int
        Bootstrap replicates of the intervals.
    force : bool
        Overwrite an existing output.

    Raises
    ------
    click.ClickException
        If the validation temperature is missing or was fitted on another seed.
    """
    from latent_trainer.analysis.eda.style import apply_style, save_figure
    from latent_trainer.evaluation.calibration import (
        calibration_table,
        plot_calibration,
        reliability_table,
    )

    out_dir = split_dir(experiment_dir, "calibration", split)
    guard(out_dir, split, force)
    temperature_path = frozen_dir(experiment_dir, "calibration") / "temperature.json"
    if not temperature_path.exists():
        raise click.ClickException(f"{temperature_path} missing; calibrate val first.")
    frozen = json.loads(temperature_path.read_text())
    if int(frozen["seed"]) != seed:
        raise click.ClickException(
            f"the temperature was fitted for seed {frozen['seed']}, not {seed}"
        )
    temperature = float(frozen["temperature"])
    ticks = read_predictions(experiment_dir, split, seed)
    if split == "ood":
        ticks["series"] = ticks["replay_id"]
    else:
        manifest = SplitManifest.load(splits)
        series_of = {
            ref.replay_id: ref.series or ref.replay_id for ref in manifest.refs(split)
        }
        ticks["series"] = ticks["replay_id"].map(series_of)
    ticks["logit_cal"] = ticks["logit"] / temperature

    tables, figures = out_dir / "tables", out_dir / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    table = calibration_table(ticks, n_boot=n_boot)
    table.to_csv(tables / "calibration.csv", index=False)
    reliability = reliability_table(ticks)
    reliability.to_csv(tables / "reliability.csv", index=False)
    apply_style()
    save_figure(plot_calibration(table, reliability), figures, "calibration")
    (out_dir / "run_info.json").write_text(
        json.dumps(
            {
                "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "split": split,
                "seed": seed,
                "temperature": temperature,
                "temperature_from": str(temperature_path),
                "n_games": int(ticks["replay_id"].nunique()),
                "n_ticks": len(ticks),
            },
            indent=2,
        )
    )
    shown = table[table["scope"] != "minute"]
    shown = pd.concat([shown, table[table["minute"].isin([2, 5, 10, 15, 20])]])
    columns = ["scope", "minute", "n_games", "ece_raw", "ece_cal", "ece_cal_lo"]
    click.echo(f"Validation temperature {temperature:.3f} applied to {split}")
    click.echo(shown[columns + ["ece_cal_hi"]].round(3).to_string(index=False))
    click.echo(f"\nDone. Outputs in {out_dir}/")


@cli.command()
@click.option(
    "--results",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=True,
    help="final_results.json of the experiment.",
)
@click.option(
    "--splits",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=DATA_DIR / "splits.json",
    show_default=True,
)
@click.option("--seed", type=int, default=None, help="Model seed; default served.")
@click.option("--n_folds", type=int, default=5, show_default=True)
@click.option("--n_boot", type=int, default=1000, show_default=True)
@split_options
def calibrate(
    results: Path,
    splits: Path,
    seed: int | None,
    n_folds: int,
    n_boot: int,
    split: str,
    ood_parts: tuple[int, ...],
    force: bool,
) -> None:
    """
    Fit the temperature of the per-tick win probability on val; check it anywhere.

    Validation reads the ticks written by ``crosscheck`` and fits the
    temperature (cross-fitted scores for its own check). Test and ``ood``
    read the ticks of ``test --split`` and apply the validation temperature
    unchanged. No model is run.

    Parameters
    ----------
    results : Path
        ``final_results.json`` of the experiment.
    splits : Path
        Split manifest (series ids of the validation games).
    seed : int | None
        Model seed; None is the served seed.
    n_folds : int
        Folds of series for the cross-fitted scores.
    n_boot : int
        Bootstrap replicates of the intervals.
    split : str
        ``val`` fits; ``test`` and ``ood`` apply the validation temperature.
    ood_parts : tuple[int, ...]
        Unused (the ticks are already saved); kept for a uniform interface.
    force : bool
        Overwrite a test or ``ood`` output.

    Raises
    ------
    click.ClickException
        If the ticks or the validation temperature are missing, or the
        manifest differs from training.
    """
    from latent_trainer.analysis.eda.style import apply_style, save_figure
    from latent_trainer.evaluation.calibration import (
        calibration_table,
        cross_fit,
        fit_temperature,
        plot_calibration,
        reliability_table,
    )

    info = json.loads(results.read_text())
    seed = info["served"]["seed"] if seed is None else seed
    experiment_dir = OUTPUT_DIR / "eval" / results.parent.name
    if split != "val":
        _apply_calibration(experiment_dir, splits, seed, split, n_boot, force)
        return
    ticks_path = experiment_dir / "val" / f"s{seed}" / "ticks.parquet"
    if not ticks_path.exists():
        raise click.ClickException(f"{ticks_path} missing; run crosscheck first.")
    manifest = SplitManifest.load(splits)
    best = json.loads((results.parent / "best_config.json").read_text())
    if best.get("splits_sha256", manifest.sha256()) != manifest.sha256():
        raise click.ClickException(f"{splits} is not the manifest used in training")

    ticks = pd.read_parquet(ticks_path)
    series_of = {
        ref.replay_id: ref.series or ref.replay_id for ref in manifest.refs("val")
    }
    unknown = set(ticks["replay_id"]) - set(series_of)
    if unknown:
        raise click.ClickException(f"{len(unknown)} ticked games are not in val")
    ticks["series"] = ticks["replay_id"].map(series_of)

    labels, logits = ticks["label"].to_numpy(), ticks["logit"].to_numpy()
    ticks["logit_cal"], fold_t = cross_fit(
        labels, logits, ticks["series"].to_numpy(), n_folds
    )
    temperature = fit_temperature(labels, logits)

    out_dir = experiment_dir / "calibration_val"
    tables, figures = out_dir / "tables", out_dir / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    table = calibration_table(ticks, n_boot=n_boot)
    table.to_csv(tables / "calibration.csv", index=False)
    reliability = reliability_table(ticks)
    reliability.to_csv(tables / "reliability.csv", index=False)
    apply_style()
    save_figure(plot_calibration(table, reliability), figures, "calibration")
    (out_dir / "temperature.json").write_text(
        json.dumps(
            {
                "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "results": str(results),
                "seed": seed,
                "temperature": temperature,
                "fold_temperatures": fold_t,
                "n_folds": n_folds,
                "ticks": str(ticks_path),
                "n_games": int(ticks["replay_id"].nunique()),
                "n_ticks": len(ticks),
                "splits_sha256": manifest.sha256(),
                "usage": "p_win = sigmoid(logit / temperature)",
            },
            indent=2,
        )
    )
    shown = table[table["scope"] != "minute"].copy()
    shown = pd.concat([shown, table[table["minute"].isin([2, 5, 10, 15, 20])]])
    columns = [
        "scope",
        "minute",
        "n_games",
        "ece_raw",
        "ece_cal",
        "ece_cal_lo",
        "ece_cal_hi",
    ]
    click.echo(
        f"Temperature {temperature:.3f} (folds {', '.join(f'{t:.3f}' for t in fold_t)})"
    )
    click.echo(shown[columns].round(3).to_string(index=False))
    click.echo(f"\nDone. Outputs in {out_dir}/")


@cli.command()
@click.option(
    "--results",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=True,
    help="final_results.json of the experiment.",
)
@click.option("--delta", type=float, default=0.10, show_default=True)
@click.option(
    "--sensitivity",
    type=str,
    default="0.05,0.15",
    show_default=True,
    help="Other deltas summarised (comma-separated).",
)
@split_options
def moments(
    results: Path,
    delta: float,
    sensitivity: str,
    split: str,
    ood_parts: tuple[int, ...],
    force: bool,
) -> None:
    """
    Find the moments where games turned (no model is run).

    Reads the saved curves (``wpa --split``) and the validation temperature.
    On validation the tolerance is the quiet-tick noise floor of its curves;
    test and ``ood`` reuse the validation rule unchanged.

    Parameters
    ----------
    results : Path
        ``final_results.json`` of the experiment.
    delta : float
        Smallest change of the smoothed win probability that is a moment.
    sensitivity : str
        Other deltas whose summaries are written next to the main one.
    split : str
        ``val``, ``test`` or ``ood``.
    ood_parts : tuple[int, ...]
        Unused (the curves are already saved); kept for a uniform interface.
    force : bool
        Overwrite a test or ``ood`` output.

    Raises
    ------
    click.ClickException
        If the curves, the temperature or (held-out) the validation rule are
        missing.
    """
    from latent_trainer.analysis.eda.style import apply_style, save_figure
    from latent_trainer.evaluation.moments import (
        MomentRule,
        fight_null,
        find_moments,
        kept_steps,
        plot_moments,
        rule_dict,
        summary,
    )
    from latent_trainer.evaluation.wpa_report import noise_floor

    experiment_dir = OUTPUT_DIR / "eval" / results.parent.name
    out_dir = split_dir(experiment_dir, "moments", split)
    guard(out_dir, split, force)
    wpa_dir = split_dir(experiment_dir, "wpa", split)
    temperature_path = frozen_dir(experiment_dir, "calibration") / "temperature.json"
    for path in (wpa_dir / "curves.parquet", temperature_path):
        if not path.exists():
            raise click.ClickException(f"{path} missing; run wpa and calibrate first.")
    curves = pd.read_parquet(wpa_dir / "curves.parquet")
    calibration = json.loads(temperature_path.read_text())
    temperature = float(calibration["temperature"])
    served = int(json.loads((wpa_dir / "run_info.json").read_text())["served_seed"])
    if served != calibration["seed"]:
        raise click.ClickException("curves and temperature come from different seeds")

    # Turning points need a reversal above the quiet-tick noise (90th percentile):
    served_steps = kept_steps(curves[curves["seed"] == served], temperature)
    if split == "val":
        floor = noise_floor(served_steps)
        tolerance = float(
            floor.loc[floor["group"] == "no events, no losses", "q90"].iloc[0]
        )
    else:
        frozen = frozen_dir(experiment_dir, "moments") / "run_info.json"
        if not frozen.exists():
            raise click.ClickException(f"{frozen} missing; run moments on val first.")
        tolerance = float(json.loads(frozen.read_text())["rule"]["tolerance"])
    n_games = int(curves["game"].nunique())

    tables, figures = out_dir / "tables", out_dir / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    rows, main = [], pd.DataFrame()
    deltas = [delta, *(float(d) for d in sensitivity.split(",") if d.strip())]
    for value in deltas:
        rule = MomentRule(delta=value, tolerance=tolerance)
        found = find_moments(curves, temperature, rule)
        if found.empty:
            if value == delta:
                raise click.ClickException(
                    f"no moment of at least {value:g} in {n_games} games; the "
                    "win-probability curves are nearly flat (is the model trained?)"
                )
            rows.append({"delta": value, "main": False})
            continue
        # A moment's fight share means something only against random windows
        # of the same lengths in the same games:
        null = fight_null(served_steps, found[found["seed"] == served])
        rows.append(
            {"delta": value, "main": value == delta}
            | summary(found, n_games, served)
            | {"share_fight_random_windows": null}
        )
        if value == delta:
            main, main_rule = found, rule
    table = pd.DataFrame(rows).sort_values("delta")
    table.to_csv(tables / "summary.csv", index=False)
    main.to_parquet(out_dir / "moments.parquet")

    examples = json.loads((wpa_dir / "tables" / "examples.json").read_text())
    apply_style()
    save_figure(
        plot_moments(
            served_steps,
            main,
            {name: games[:1] for name, games in examples.items() if games},
            served,
            main_rule.window,
        ),
        figures,
        "moments_examples",
    )
    (out_dir / "run_info.json").write_text(
        json.dumps(
            {
                "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "results": str(results),
                "split": split,
                "served_seed": served,
                "seeds": sorted(int(s) for s in curves["seed"].unique()),
                "temperature": temperature,
                "rule": rule_dict(main_rule),
                "sensitivity_deltas": deltas[1:],
                "n_games": n_games,
            },
            indent=2,
        )
    )
    click.echo(f"Tolerance (quiet-tick q90): {tolerance:.4f}")
    with pd.option_context("display.width", 220):
        click.echo(table.round(3).to_string(index=False))
    click.echo(f"\nDone. Outputs in {out_dir}/")


@cli.command("moment-causes")
@click.option(
    "--results",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=True,
    help="final_results.json of the experiment.",
)
@click.option(
    "--cache",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=DATA_DIR / "cached_dataset_events.pt",
    show_default=True,
)
@click.option(
    "--splits",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=DATA_DIR / "splits.json",
    show_default=True,
)
@click.option("--n_samples", type=int, default=400, show_default=True)
@click.option(
    "--seed",
    type=int,
    default=42,
    show_default=True,
    help="Seed of the moment draw (42 = the moments of compare-moments).",
)
@click.option(
    "--tag",
    default="",
    help="Suffix of the output folder (e.g. 'all' for --n_samples 0), so the "
    "default draw's outputs stay.",
)
@split_options
def moment_causes(
    results: Path,
    cache: Path,
    splits: Path,
    n_samples: int,
    seed: int,
    tag: str,
    split: str,
    ood_parts: tuple[int, ...],
    force: bool,
) -> None:
    """
    Attribute each moment's drop to time, stat channels and units.

    Uses the same moments as ``compare-moments`` (same selection and seed),
    on the analysed split (val, test or ood).

    Parameters
    ----------
    results : Path
        ``final_results.json`` of the experiment.
    cache : Path
        Events cache the models were trained on.
    splits : Path
        Split manifest of the cache.
    n_samples : int
        Moments to analyse.
    seed : int
        Seed of the moment draw and of the random deletion order.
    tag : str
        Output folder suffix; the tuning moments are always left out (val).
    split : str
        ``val``, ``test`` or ``ood``.
    ood_parts : tuple[int, ...]
        Amateur shards; the same as the ``wpa`` run of the moments.
    force : bool
        Overwrite a test or ``ood`` output.

    Raises
    ------
    click.ClickException
        If the moments are missing.
    """
    import numpy as np

    from latent_trainer.analysis.eda.style import apply_style, save_figure
    from latent_trainer.evaluation.moment_causes import (
        explain_moment,
        plot_deletion,
        plot_top_causes,
        summarise_moments,
    )
    from latent_trainer.paths.adapter import is_advice_channel
    from latent_trainer.paths.event_data import event_collate

    info = json.loads(results.read_text())
    served = int(info["served"]["seed"])
    experiment_dir = OUTPUT_DIR / "eval" / results.parent.name
    out_dir = split_dir(experiment_dir, "moment_causes", split, tag)
    guard(out_dir, split, force)
    moments, n_tuning, moments_path = select_split_moments(
        experiment_dir, split, served, n_samples, seed, anchor="end"
    )
    click.echo(f"{len(moments)} moments ({n_tuning} tuning moments left out)")

    data = load_split(results, cache, splits, split, ood_parts)
    check_sources(split_dir(experiment_dir, "wpa", split) / "run_info.json", data)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_event_model(info["served"]["checkpoint"], device)
    vae = cast(suEventGuidedVAE, model.model)
    data_config = model.hparams["data_config"]
    games = EventSequenceDataset(
        data.data,
        slice_ticks=data_config["slice_ticks"],
        drop_tail_frac=data_config["drop_tail_frac"],
        crop=None,
    )
    collate = event_collate(model)
    channels = list(vae.transform.output_names)
    unit_names = list(model.hparams["unit_vocab"])
    rng = np.random.default_rng(seed)

    parts: dict[str, list[dict]] = {}
    started = time.time()
    for count, moment in enumerate(moments.itertuples(), start=1):
        found = explain_moment(
            vae,
            games[int(moment.game)],
            moment,
            collate,
            device,
            channels,
            unit_names,
            rng,
        )
        for name, rows in found.items():
            parts.setdefault(name, []).extend(rows)
        if count % 25 == 0 or count == len(moments):
            click.echo(f"  [{count}/{len(moments)}] {time.time() - started:.0f} s")

    tables, figures = out_dir / "tables", out_dir / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    frames = {name: pd.DataFrame(rows) for name, rows in parts.items()}
    for name, frame in frames.items():
        frame.to_parquet(out_dir / f"{name}.parquet")
    moments.to_parquet(out_dir / "moments.parquet")
    summary = summarise_moments(frames["causes"], moments, is_advice_channel).merge(
        frames["drop"], on="sample_idx"
    )
    summary.to_csv(tables / "per_moment.csv", index=False)
    deletion = (
        frames["deletion"]
        .groupby(["ranking", "fraction"])["left"]
        .agg(["median", "mean"])
        .reset_index()
    )
    deletion.to_csv(tables / "deletion.csv", index=False)
    top = summary.groupby(["top_own_channel", "fight"]).size().unstack(fill_value=0)
    top.to_csv(tables / "top_own_channel.csv")
    apply_style()
    save_figure(plot_deletion(frames["deletion"]), figures, "deletion")
    save_figure(plot_top_causes(summary), figures, "top_causes")
    (out_dir / "run_info.json").write_text(
        json.dumps(
            {
                "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "results": str(results),
                "served_seed": served,
                "split": split,
                "sources": data.sources,
                "moments": str(moments_path),
                "selection": "compare-moments --anchor end, same seed",
                "n_samples": n_samples,
                "seed": seed,
                "n_moments": len(moments),
                "seconds": round(time.time() - started, 1),
            },
            indent=2,
        )
    )
    shares = summary[
        [
            "window_share",
            "own_window_shapley",
            "opponent_window_shapley",
            "before_share_max",
        ]
    ]
    click.echo("\nShare of the drop explained (median over moments):")
    click.echo(shares.median().round(3).to_string())
    click.echo("\nDeletion (median share of the drop left):")
    click.echo(
        deletion.pivot(index="fraction", columns="ranking", values="median")
        .round(3)
        .to_string()
    )
    click.echo("\nMost frequent top own channel:")
    click.echo(summary["top_own_channel"].value_counts().head(8).to_string())
    click.echo(f"\nDone. Outputs in {out_dir}/")


@cli.command("moment-pricing")
@click.option(
    "--results",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=True,
    help="final_results.json of the experiment.",
)
@click.option(
    "--cache",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=DATA_DIR / "cached_dataset_events.pt",
    show_default=True,
)
@click.option(
    "--tag",
    default="",
    help="Folder suffix of the Part A and C runs to read, and of the output.",
)
@click.option(
    "--splits",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=DATA_DIR / "splits.json",
    show_default=True,
)
@split_options
def moment_pricing(
    results: Path,
    cache: Path,
    tag: str,
    splits: Path,
    split: str,
    ood_parts: tuple[int, ...],
    force: bool,
) -> None:
    """
    Price the held-on players' alternative at each answered moment.

    Reads Part C (``moment-neighbours``) and Part A (``moment-causes``) of the
    same split; both must come from the same moment draw.

    Parameters
    ----------
    results : Path
        ``final_results.json`` of the experiment.
    cache : Path
        Events cache the models were trained on.
    tag : str
        Folder suffix shared with the Part A and C runs.
    splits : Path
        Split manifest.
    split : str
        ``val``, ``test`` or ``ood``.
    ood_parts : tuple[int, ...]
        Amateur shards; the same as the Part A run.
    force : bool
        Overwrite a test or ``ood`` output.

    Raises
    ------
    click.ClickException
        If Part A or Part C is missing.
    """
    from latent_trainer.evaluation.moment_causes import _loop, crop_item
    from latent_trainer.evaluation.moment_pricing import price_moment
    from latent_trainer.paths.event_data import event_collate

    info = json.loads(results.read_text())
    experiment_dir = OUTPUT_DIR / "eval" / results.parent.name
    c_dir = split_dir(experiment_dir, "neighbours", split, tag)
    a_dir = split_dir(experiment_dir, "moment_causes", split, tag)
    a_table = a_dir / "tables" / "per_moment.csv"
    out_dir = split_dir(experiment_dir, "moment_pricing", split, tag)
    guard(out_dir, split, force)
    for path in (c_dir / "per_moment.csv", c_dir / "items.parquet", a_table):
        if not path.exists():
            raise click.ClickException(f"{path} missing; run Parts A and C first.")
    c_moments = pd.read_csv(c_dir / "per_moment.csv")
    c_moments = c_moments[~c_moments["abstain"]]
    items = pd.read_parquet(c_dir / "items.parquet")
    stat_items = items[items["kind"] == "stat"]
    a_top = pd.read_csv(a_table).set_index("sample_idx")["top_own_channel"]

    data = load_split(results, cache, splits, split, ood_parts)
    check_sources(a_dir / "run_info.json", data)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_event_model(info["served"]["checkpoint"], device)
    vae = cast(suEventGuidedVAE, model.model)
    data_config = model.hparams["data_config"]
    games = EventSequenceDataset(
        data.data,
        slice_ticks=data_config["slice_ticks"],
        drop_tail_frac=data_config["drop_tail_frac"],
        crop=None,
    )
    collate = event_collate(model)
    channel_index = {
        name: i for i, name in enumerate(data.reference.stat_channel_names)
    }

    rows = []
    started = time.time()
    for count, moment in enumerate(c_moments.itertuples(), start=1):
        top_c = [
            entry.split(":", 1)[1]
            for entry in str(moment.top_items).split("|")
            if entry.startswith("stat:")
        ]
        a_channel = a_top.get(moment.sample_idx)
        rows.append(
            price_moment(
                vae,
                crop_item(games[int(moment.game)], _loop(moment.end_s)),
                moment,
                stat_items[stat_items["sample_idx"] == moment.sample_idx],
                a_channel if isinstance(a_channel, str) else None,
                channel_index,
                collate,
                device,
                top_c,
            )
            | {"a_c_agree": a_channel in top_c}
        )
        if count % 50 == 0 or count == len(c_moments):
            click.echo(f"  [{count}/{len(c_moments)}] {time.time() - started:.0f} s")

    out_dir.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "per_moment.csv", index=False)
    variants = [
        v for v in ("c_top1", "c_top3", "a_top", "c_top1_dropped") if v in table
    ]
    summary = table[variants].describe(percentiles=[0.25, 0.5, 0.75]).T
    summary["share_at_least_25pct"] = [(table[v] >= 0.25).mean() for v in variants]
    summary.to_csv(out_dir / "summary.csv")
    by_agreement = table.groupby("a_c_agree")[variants].median()
    by_agreement.to_csv(out_dir / "by_agreement.csv")
    (out_dir / "run_info.json").write_text(
        json.dumps(
            {
                "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "results": str(results),
                "split": split,
                "sources": data.sources,
                "moments": len(table),
                "reference": "player's own change ramped over the window",
                "seconds": round(time.time() - started, 1),
            },
            indent=2,
        )
    )
    with pd.option_context("display.width", 200):
        click.echo("\nRecovered share of the drop (1 = drop removed):")
        click.echo(
            summary[["count", "25%", "50%", "75%", "share_at_least_25pct"]]
            .round(3)
            .to_string()
        )
        click.echo("\nMedian recovered share, by whether A's cause is in C's top 3:")
        click.echo(by_agreement.round(3).to_string())
    click.echo(
        f"\nMedian drop {table['drop'].median():.3f}, with own ramp "
        f"{table['drop_own_ramp'].median():.3f} (logit, player frame)."
    )
    click.echo(f"Done. Outputs in {out_dir}/")


@cli.command("advice-outcome")
@click.option(
    "--results",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=True,
    help="final_results.json of the experiment.",
)
@click.option(
    "--cache",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=DATA_DIR / "cached_dataset_events.pt",
    show_default=True,
)
@click.option(
    "--anchors",
    default="300,600",
    show_default=True,
    help="Fixed anchors in seconds (every validation player-state).",
)
@click.option(
    "--n_games",
    type=int,
    default=5000,
    show_default=True,
    help="Most validation games per fixed anchor (both players each; default all).",
)
@click.option("--window_s", type=float, default=120.0, show_default=True)
@click.option("--k", type=int, default=100, show_default=True)
@click.option("--n_boot", type=int, default=500, show_default=True)
@click.option("--seed", type=int, default=42, show_default=True)
@click.option(
    "--strategy_run",
    default="moments_end",
    show_default=True,
    help="paths_val run whose report.pkl holds the moment paths.",
)
@click.option(
    "--channels",
    type=click.Choice(["all", "controllable"]),
    default="all",
    show_default=True,
    help="'controllable' drops kill and loss totals (fight results).",
)
@click.option(
    "--moments",
    "moment_set",
    type=click.Choice(["drawn", "all"]),
    default="drawn",
    show_default=True,
    help=(
        "'drawn': the moments of moment-causes (the strategies' draw); 'all': "
        "every eligible moment of the split (on val, except the tuning moments)."
    ),
)
@click.option(
    "--tag",
    default="",
    help=(
        "Tag of the moment-causes run whose moments are read (e.g. all, d4000); "
        "with --moments all it only marks which moments were drawn."
    ),
)
@click.option(
    "--splits",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=DATA_DIR / "splits.json",
    show_default=True,
)
@split_options
def advice_outcome(
    results: Path,
    cache: Path,
    anchors: str,
    n_games: int,
    window_s: float,
    k: int,
    n_boot: int,
    seed: int,
    strategy_run: str,
    channels: str,
    moment_set: str,
    tag: str,
    splits: Path,
    split: str,
    ood_parts: tuple[int, ...],
    force: bool,
) -> None:
    """
    Test whether advice predicts real wins (V1).

    On the analysed split (val, test or ood); the reference population and
    neighbours are always the training games, the temperature is validation's.

    The player's actual change over the window after an anchor is aligned
    with each advice source; the real game result is regressed on the
    calibrated starting chance plus that alignment. Anchors: fixed times
    (sources A and B) and the moments of ``moment-causes`` (A, B and the
    strategies of ``--strategy_run``).

    Parameters
    ----------
    results : Path
        ``final_results.json`` of the experiment.
    cache : Path
        Events cache the models were trained on.
    anchors : str
        Comma-separated fixed anchors in seconds.
    n_games : int
        Validation games per fixed anchor.
    window_s : float
        Window after the anchor, in seconds.
    k : int
        Matched neighbours of source B.
    n_boot : int
        Bootstrap resamples of games.
    seed : int
        Seed of the draws.
    strategy_run : str
        Folder under ``paths_val`` with the moment paths.
    channels : str
        ``all`` advice channels, or ``controllable`` ones only.
    moment_set : str
        ``drawn`` moments, or ``all`` eligible ones (tuning moments excluded);
        the strategies only exist for the drawn ones.
    tag : str
        Tag of the ``moment-causes`` run whose moments are read; with
        ``all`` moments it only marks the drawn ones, and may be missing.
    splits : Path
        Split manifest.
    split : str
        ``val``, ``test`` or ``ood``.
    ood_parts : tuple[int, ...]
        Amateur shards; the same as the latent export.
    force : bool
        Overwrite a test or ``ood`` output.

    Raises
    ------
    click.ClickException
        If an input is missing.
    """
    import pickle

    import numpy as np

    from latent_trainer.analysis.eda import style
    from latent_trainer.evaluation.advice_outcome import (
        advise_states,
        alignment,
        build_population,
        compare_sources,
        decode_next,
        evaluate_source,
        is_controllable,
        plot_coefficients,
        running_rows,
        shuffled_partner,
        tercile_table,
    )
    from latent_trainer.paths.adapter import is_advice_channel
    from latent_trainer.paths.latents import TickLatents
    from latent_trainer.paths.neighbours import StateCache

    info = json.loads(results.read_text())
    served = int(info["served"]["seed"])
    experiment_dir = OUTPUT_DIR / "eval" / results.parent.name
    suffix = "" if channels == "all" else f"_{channels}"
    suffix += "" if moment_set == "drawn" else "_allmoments"
    out_dir = split_dir(experiment_dir, "advice_outcome", split, suffix.lstrip("_"))
    guard(out_dir, split, force)
    stems = {
        "train": experiment_dir / "latents" / f"train_s{served}",
        "val": experiment_dir / "latents" / f"{split}_s{served}",
    }
    temperature_path = frozen_dir(experiment_dir, "calibration") / "temperature.json"
    causes_dir = split_dir(experiment_dir, "moment_causes", split, tag)
    moments_path = causes_dir / "moments.parquet"
    run_dir = split_dir(experiment_dir, "paths", split) / strategy_run
    needed = [temperature_path, run_dir / "report.pkl"]
    # All moments come from the curves; Part A only marks the drawn ones:
    if moment_set == "drawn" or moments_path.exists():
        needed.append(moments_path)
    needed += [run_dir / "samples.csv"]
    needed += [stem.with_suffix(".json") for stem in stems.values()]
    for path in needed:
        if not path.exists():
            raise click.ClickException(f"{path} missing.")
    temperature = float(json.loads(temperature_path.read_text())["temperature"])
    rng = np.random.default_rng(seed)

    click.echo("Loading latents, cache and model ...")
    train, val = TickLatents.load(stems["train"]), TickLatents.load(stems["val"])
    train_cache, val_cache = StateCache(train), StateCache(val)
    data = load_split(results, cache, splits, split, ood_parts)
    check_sources(stems["val"].with_suffix(".json"), data)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_event_model(info["served"]["checkpoint"], device)
    vae = cast(suEventGuidedVAE, model.model)
    kept = list(vae.transform.output_names)
    names = [name for name in kept if is_advice_channel(name)]
    if channels == "controllable":
        names = [name for name in names if is_controllable(name)]
    raw_index = {name: i for i, name in enumerate(data.reference.stat_channel_names)}
    channel_set = channels
    channels = np.array([raw_index[name] for name in names])
    kept_index = np.array([kept.index(name) for name in names])

    # States: fixed anchors (sampled games, both players) and the moments:
    frames = []
    for anchor_s in (float(a) for a in anchors.split(",")):
        rows, games = running_rows(val_cache, anchor_s, window_s)
        pick = rng.choice(len(rows), min(n_games, len(rows)), replace=False)
        for side in (0, 1):
            frames.append(
                pd.DataFrame(
                    {
                        "anchor_set": f"{anchor_s / 60:g} min",
                        "sample_idx": -1,
                        "anchor_s": anchor_s,
                        "row": rows[pick],
                        "game": games[pick],
                        "player": side,
                    }
                )
            )
    if moment_set == "drawn":
        moments = pd.read_parquet(moments_path).assign(
            drawn_idx=lambda frame: frame["sample_idx"]
        )
    else:
        from latent_trainer.paths.compare.tune_event import MOMENT_KEY

        key = list(MOMENT_KEY)
        eligible, _, _ = select_split_moments(
            experiment_dir, split, served, 0, 0, anchor="end"
        )
        if moments_path.exists():
            drawn = pd.read_parquet(moments_path)
            drawn = drawn.assign(drawn_idx=drawn["sample_idx"])[[*key, "drawn_idx"]]
            moments = eligible.merge(drawn, on=key, how="left")
            moments = moments.fillna({"drawn_idx": -1})
        else:
            moments = eligible.assign(drawn_idx=-1)
        click.echo(
            f"All moments: {len(moments)} eligible after removing tuning ones, "
            f"{int((moments['drawn_idx'] >= 0).sum())} of them drawn"
        )
    kept_moments = []
    for moment in moments.itertuples():
        rows, games = running_rows(val_cache, float(moment.anchor_s), window_s)
        at = np.flatnonzero(games == moment.game)
        if len(at):
            kept_moments.append(
                {
                    "anchor_set": "moments",
                    "sample_idx": int(moment.drawn_idx),
                    "start_s": float(moment.start_s),
                    "anchor_s": float(moment.anchor_s),
                    "row": int(rows[at[0]]),
                    "game": int(moment.game),
                    "player": int(moment.player),
                }
            )
    frames.append(pd.DataFrame(kept_moments))
    states = pd.concat(frames, ignore_index=True)
    meta = val.meta
    label = meta["label"].to_numpy()[states["row"]]
    sign = np.where(states["player"] == 0, 1.0, -1.0)
    states["won"] = label == 1 - states["player"].to_numpy()
    states["logit_p"] = sign * meta["logit"].to_numpy()[states["row"]] / temperature
    click.echo(
        f"States: {states['anchor_set'].value_counts().to_dict()} "
        f"({len(moments) - len(kept_moments)} moments end within the window)"
    )

    populations: dict[float, object] = {}

    def population_at(anchor_s: float):
        if anchor_s not in populations:
            populations[anchor_s] = build_population(
                train,
                train_cache,
                data.reference.train,
                anchor_s,
                window_s,
                channels,
            )
        return populations[anchor_s]

    started = time.time()
    states, arrays = advise_states(
        states, val, data.data, population_at, channels, window_s, k=k
    )
    click.echo(
        f"Advice A/B for {len(states)} states over {len(populations)} anchors "
        f"in {time.time() - started:.0f} s"
    )

    # Strategies at moments: the decoded path end minus start at the next tick.
    report = pickle.loads((run_dir / "report.pkl").read_bytes())
    # Strategy results attach by moment (game, player, start), any draw:
    samples = pd.read_csv(run_dir / "samples.csv").set_index("sample_idx")
    race_of = samples["race"]
    moment_rows = states[states["anchor_set"] == "moments"]
    at_key = {
        (int(g), int(p), round(float(t), 3)): i
        for i, g, p, t in zip(
            moment_rows.index,
            moment_rows["game"],
            moment_rows["player"],
            moment_rows["start_s"],
        )
    }
    position = {
        int(idx): at_key[key]
        for idx, key in zip(
            samples.index,
            zip(
                samples["game"].astype(int),
                samples["player"].astype(int),
                samples["start_s"].astype(float).round(3),
            ),
        )
        if key in at_key
    }
    methods = list(dict.fromkeys(r.method_name for r in report.results))
    for method in methods:
        arrays[method] = np.full_like(arrays["A"], np.nan)
    for result in report.results:
        i = position.get(int(result.sample_idx))
        if i is None or result.error is not None:
            continue
        decoded = decode_next(
            vae,
            np.stack([result.path_z[0], result.path_z[-1]]),
            float(states.at[i, "anchor_s"]),
            int(race_of[int(result.sample_idx)]),
        )
        arrays[result.method_name][i] = (decoded[1] - decoded[0])[kept_index]

    # Shuffle partners share the anchor set, the window-long time bucket and the matchup:
    group = (
        states["anchor_set"]
        + "|"
        + (states["anchor_s"] // window_s).astype(int).astype(str)
        + "|"
        + states["race"].astype(str)
        + "|"
        + states["opponent"].astype(str)
    ).to_numpy()
    games_all = states["game"].to_numpy()
    sources = ["A", "B", *methods]
    for source in sources:
        advice = arrays[source]
        # Partners come from rows where this source gave advice:
        has = np.flatnonzero(np.isfinite(advice).any(axis=1))
        partner = np.full(len(states), -1)
        found = shuffled_partner(group[has], games_all[has], rng)
        partner[has[found >= 0]] = has[found[found >= 0]]
        states[f"align_{source}"] = [
            alignment(arrays["observed"][i], advice[i], arrays["scale"][i])
            for i in range(len(states))
        ]
        states[f"null_{source}"] = [
            alignment(arrays["observed"][i], advice[j], arrays["scale"][i])
            if j >= 0
            else np.nan
            for i, j in enumerate(partner)
        ]

    click.echo("Scoring against real outcomes ...")
    rows_out, comparisons, terciles = [], [], []
    for anchor_set, part in states.groupby("anchor_set", sort=False):
        for source in sources:
            if part[f"align_{source}"].notna().sum() < 50:
                continue
            # A is the same for everyone in a cell, so its shuffle is itself:
            null = None if source == "A" else f"null_{source}"
            rows_out.append(
                {"anchor_set": anchor_set, "source": source}
                | evaluate_source(part, f"align_{source}", null, rng, n_boot)
            )
            terciles.append(
                tercile_table(part, f"align_{source}").assign(
                    anchor_set=anchor_set, source=source
                )
            )
            if source != "A":
                comparisons.append(
                    {"anchor_set": anchor_set, "first": source, "second": "A"}
                    | compare_sources(part, f"align_{source}", "align_A", rng, n_boot)
                )

    out_dir.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(rows_out)
    summary.to_csv(out_dir / "summary.csv", index=False)
    pd.DataFrame(comparisons).to_csv(out_dir / "vs_population.csv", index=False)
    pd.concat(terciles).to_csv(out_dir / "terciles.csv", index=False)
    states.to_parquet(out_dir / "states.parquet")
    # Advice vectors per state, rows as in states.parquet (read by path-geometry):
    np.savez_compressed(out_dir / "advice.npz", **arrays)
    style.apply_style()
    style.save_figure(plot_coefficients(summary), out_dir / "figures", "coefficients")
    (out_dir / "run_info.json").write_text(
        json.dumps(
            {
                "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "results": str(results),
                "split": split,
                "sources": data.sources,
                "strategy_run": strategy_run,
                "channel_set": channel_set,
                "moment_set": moment_set,
                "anchors": anchors,
                "n_games": n_games,
                "window_s": window_s,
                "k": k,
                "n_boot": n_boot,
                "seed": seed,
                "temperature": temperature,
                "channels": names,
                "seconds": round(time.time() - started, 1),
            },
            indent=2,
        )
    )
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        click.echo("\nAlignment coefficient (log-odds per unit, adjusted for P at t):")
        columns = [
            "anchor_set",
            "source",
            "n",
            "mean_alignment",
            "coef",
            "coef_low",
            "coef_high",
            "coef_minus_shuffled_low",
            "delta_auc",
        ]
        click.echo(summary[[c for c in columns if c in summary]].round(3).to_string())
        click.echo("\nSource minus A (coefficient difference, 95% interval):")
        click.echo(pd.DataFrame(comparisons).round(3).to_string())
    click.echo(f"Done. Outputs in {out_dir}/")


@cli.command("staircase-order")
@click.option(
    "--results",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=True,
    help="final_results.json of the experiment.",
)
@click.option(
    "--cache",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=DATA_DIR / "cached_dataset_events.pt",
    show_default=True,
)
@click.option(
    "--splits",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=DATA_DIR / "splits.json",
    show_default=True,
)
@click.option(
    "--advice_run",
    default="",
    help=(
        "advice-outcome folder whose moment states are read "
        "(default advice_outcome_<split>_controllable_allmoments)."
    ),
)
@click.option(
    "--windows",
    default="120,60",
    show_default=True,
    help="Windows after the anchor, in seconds; each is scored on the same states.",
)
@click.option("--n_boot", type=int, default=500, show_default=True)
@click.option("--seed", type=int, default=42, show_default=True)
@click.option(
    "--hypotheses",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Frozen hypotheses (committed JSON); required on test and ood.",
)
@split_options
def staircase_order(
    results: Path,
    cache: Path,
    splits: Path,
    advice_run: str,
    windows: str,
    n_boot: int,
    seed: int,
    hypotheses: Path | None,
    split: str,
    ood_parts: tuple[int, ...],
    force: bool,
) -> None:
    """
    Test whether the dim a staircase fixes first predicts real wins.

    Every step of each staircase path is turned into advice on its own (the
    start with only that dim moved to the endpoint, decoded at the next tick)
    and scored like advice-outcome: ``won ~ logit_p + alignment`` with the
    player's real change over each window. The greedy first step is compared
    with a random later step, the dim with the biggest move, the last step and
    the whole advice (paired, games resampled).

    Parameters
    ----------
    results : Path
        ``final_results.json`` of the experiment.
    cache : Path
        Events cache the models were trained on.
    splits : Path
        Split manifest.
    advice_run : str
        advice-outcome folder with the moment states and the strategy run.
    windows : str
        Comma-separated windows in seconds.
    n_boot : int
        Bootstrap resamples of games.
    seed : int
        Seed of the random steps, shuffles and bootstrap.
    hypotheses : Path | None
        Frozen hypotheses to test (one-sided, Holm); required off validation.
    split : str
        ``val``, ``test`` or ``ood``.
    ood_parts : tuple[int, ...]
        Amateur shards; the same as the latent export.
    force : bool
        Overwrite a test or ``ood`` output.

    Raises
    ------
    click.ClickException
        If an input is missing, the run has no staircase paths, or the
        hypotheses are missing off validation or not committed.
    """
    import pickle

    import numpy as np

    from latent_trainer.evaluation.advice_outcome import (
        advise_states,
        alignment,
        build_population,
        decode_next,
        shuffled_partner,
    )
    from latent_trainer.evaluation.staircase_order import (
        VERSIONS,
        confirm,
        read_hypotheses,
        score_method,
        step_advice,
        step_order,
        verdict,
        version_ranks,
    )
    from latent_trainer.paths.compare.geometry import frozen_record
    from latent_trainer.paths.latents import TickLatents
    from latent_trainer.paths.neighbours import StateCache

    info = json.loads(results.read_text())
    served = int(info["served"]["seed"])
    experiment_dir = OUTPUT_DIR / "eval" / results.parent.name
    out_dir = split_dir(experiment_dir, "staircase_order", split)
    guard(out_dir, split, force)
    # Off validation the run tests the frozen hypotheses, committed beforehand:
    if split != "val" and hypotheses is None:
        raise click.ClickException(f"--hypotheses is required on {split}.")
    frozen, record = None, None
    if hypotheses is not None:
        try:
            frozen = read_hypotheses(hypotheses)
            record = frozen_record(hypotheses)
        except ValueError as error:
            raise click.ClickException(str(error)) from error
    advice_dir = experiment_dir / (
        advice_run or f"advice_outcome_{split}_controllable_allmoments"
    )
    needed = [advice_dir / name for name in ("states.parquet", "run_info.json")]
    advice_info = (
        json.loads(needed[1].read_text())
        if needed[1].exists()
        else {"strategy_run": ""}
    )
    run_dir = split_dir(experiment_dir, "paths", split) / advice_info["strategy_run"]
    stems = {
        "train": experiment_dir / "latents" / f"train_s{served}",
        "val": experiment_dir / "latents" / f"{split}_s{served}",
    }
    needed += [
        advice_dir / "advice.npz",
        run_dir / "report.pkl",
        run_dir / "samples.csv",
    ]
    needed += [stem.with_suffix(".json") for stem in stems.values()]
    for path in needed:
        if not path.exists():
            raise click.ClickException(f"{path} missing.")
    window_list = [float(w) for w in windows.split(",")]
    rng = np.random.default_rng(seed)

    click.echo("Loading latents, cache and model ...")
    train, val = TickLatents.load(stems["train"]), TickLatents.load(stems["val"])
    train_cache = StateCache(train)
    data = load_split(results, cache, splits, split, ood_parts)
    check_sources(stems["val"].with_suffix(".json"), data)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_event_model(info["served"]["checkpoint"], device)
    vae = cast(suEventGuidedVAE, model.model)
    kept = list(vae.transform.output_names)
    names = list(advice_info["channels"])
    raw_index = {name: i for i, name in enumerate(data.reference.stat_channel_names)}
    channels = np.array([raw_index[name] for name in names])
    kept_index = np.array([kept.index(name) for name in names])
    max_rank = int(vae.supervised_dim)

    # Moment states of the advice run (each has a future of its full window):
    all_states = pd.read_parquet(needed[0])
    moment_rows = np.flatnonzero(all_states["anchor_set"].to_numpy() == "moments")
    states = all_states.iloc[moment_rows].reset_index(drop=True)
    states = states[
        ["anchor_set", "sample_idx", "start_s", "anchor_s", "row", "game", "player"]
        + ["won", "logit_p"]
    ]
    if any(w > float(advice_info["window_s"]) for w in window_list):
        raise click.ClickException(
            f"windows must not exceed the advice run's {advice_info['window_s']} s."
        )

    # Step advice of every staircase at its moment (the same for every window):
    report = pickle.loads((run_dir / "report.pkl").read_bytes())
    samples = pd.read_csv(run_dir / "samples.csv").set_index("sample_idx")
    race_of = samples["race"]
    at_key = {
        (int(g), int(p), round(float(t), 3)): i
        for i, g, p, t in zip(
            states.index, states["game"], states["player"], states["start_s"]
        )
    }
    position = {
        int(idx): at_key[key]
        for idx, key in zip(
            samples.index,
            zip(
                samples["game"].astype(int),
                samples["player"].astype(int),
                samples["start_s"].astype(float).round(3),
            ),
        )
        if key in at_key
    }
    methods = [
        name
        for name in dict.fromkeys(r.method_name for r in report.results)
        if name.startswith("staircase_")
    ]
    if not methods:
        raise click.ClickException(f"No staircase paths in {run_dir}.")
    n, n_channels = len(states), len(names)
    advice = {
        method: {v: np.full((n, n_channels), np.nan) for v in VERSIONS}
        for method in methods
    }
    ranked = {method: np.full((n, max_rank, n_channels), np.nan) for method in methods}
    steps_rows = []
    started = time.time()
    for result in report.results:
        method = result.method_name
        i = position.get(int(result.sample_idx))
        if method not in advice or i is None or result.error is not None:
            continue
        path_z = np.asarray(result.path_z, dtype=float)
        order = step_order(path_z)
        if len(order) == 0:
            continue
        anchor_s = float(states.at[i, "anchor_s"])
        race = int(race_of[int(result.sample_idx)])

        def decode(z: np.ndarray, a: float = anchor_s, r: int = race) -> np.ndarray:
            return decode_next(vae, z, a, r)[:, kept_index]

        steps, full = step_advice(decode, path_z[0], path_z[-1], order)
        ranks = version_ranks(order, path_z[0], path_z[-1], rng)
        for version, rank in ranks.items():
            if rank >= 0:
                advice[method][version][i] = steps[rank]
        advice[method]["full"][i] = full
        ranked[method][i, : len(order)] = steps[:max_rank]
        steps_rows.append(
            {
                "state": i,
                "game": int(states.at[i, "game"]),
                "player": int(states.at[i, "player"]),
                "start_s": float(states.at[i, "start_s"]),
                "method": method,
                "n_dims": len(order),
                "order": " ".join(map(str, order)),
                "first_dim": int(order[0]),
                "largest_dim": int(order[ranks["largest"]]),
                "random_rank": ranks["random"] + 1 if ranks["random"] >= 0 else -1,
            }
        )
    steps_table = pd.DataFrame(steps_rows)
    click.echo(
        f"Step advice for {len(steps_table)} staircase paths on {n} moment states "
        f"in {time.time() - started:.0f} s"
    )

    summary_rows, compare_rows, rank_rows, verdict_rows, frames = [], [], [], [], []
    saved = np.load(advice_dir / "advice.npz")
    for window_s in window_list:
        populations: dict[float, object] = {}

        def population_at(
            anchor_s: float, w: float = window_s, memo: dict = populations
        ):
            if anchor_s not in memo:
                memo[anchor_s] = build_population(
                    train, train_cache, data.reference.train, anchor_s, w, channels
                )
            return memo[anchor_s]

        started = time.time()
        window_states, arrays = advise_states(
            states,
            val,
            data.data,
            population_at,
            channels,
            window_s,
            k=int(advice_info["k"]),
        )
        click.echo(
            f"Window {window_s:g} s: observed change and A over "
            f"{len(populations)} anchors in {time.time() - started:.0f} s"
        )
        if window_s == float(advice_info["window_s"]):
            # Same rows and window as the advice run: its saved change must match.
            gap = np.nanmax(np.abs(arrays["observed"] - saved["observed"][moment_rows]))
            click.echo(f"  max difference from the advice run's change: {gap:.3g}")
        observed, scale = arrays["observed"], arrays["scale"]

        def align(
            vectors: np.ndarray,
            partner: np.ndarray | None = None,
            observed: np.ndarray = observed,
            scale: np.ndarray = scale,
        ) -> list:
            rows = range(n) if partner is None else partner
            return [
                alignment(observed[i], vectors[j], scale[i]) if j >= 0 else np.nan
                for i, j in zip(range(n), rows)
            ]

        group = (
            (window_states["anchor_s"] // window_s).astype(int).astype(str)
            + "|"
            + window_states["race"].astype(str)
            + "|"
            + window_states["opponent"].astype(str)
        ).to_numpy()
        games = window_states["game"].to_numpy()
        base = window_states[["game", "player", "start_s", "won", "logit_p"]].copy()
        base["align_A"] = align(arrays["A"])
        for method in methods:
            frame = base.copy()
            # Shuffle partners: same time bucket and matchup, rows with advice:
            has = np.flatnonzero(np.isfinite(advice[method]["full"]).any(axis=1))
            partner = np.full(n, -1)
            found = shuffled_partner(group[has], games[has], rng)
            partner[has[found >= 0]] = has[found[found >= 0]]
            for version in VERSIONS:
                frame[f"align_{version}"] = align(advice[method][version])
                frame[f"null_{version}"] = align(advice[method][version], partner)
            for rank in range(max_rank):
                frame[f"align_rank{rank + 1}"] = align(ranked[method][:, rank])
            summary, compare, by_rank = score_method(frame, max_rank, rng, n_boot)
            tag = {"window_s": window_s, "method": method}
            summary_rows += [tag | row for row in summary]
            compare_rows += [tag | row for row in compare]
            rank_rows += [tag | row for row in by_rank]
            picks = steps_table[steps_table["method"] == method]
            verdict_rows.append(
                tag
                | verdict(pd.DataFrame(compare))
                | {
                    "n_paths": len(picks),
                    "share_first_is_largest": float(
                        (picks["first_dim"] == picks["largest_dim"]).mean()
                    ),
                }
            )
            frames.append(frame.assign(window_s=window_s, method=method))

    # First dims agreeing across the staircases of a state:
    firsts = steps_table.pivot_table(
        index="state", columns="method", values="first_dim", aggfunc="first"
    ).dropna()
    same_first = float((firsts.nunique(axis=1) == 1).mean()) if len(firsts) else 0.0

    out_dir.mkdir(parents=True, exist_ok=True)
    summary_table = pd.DataFrame(summary_rows)
    compare_table = pd.DataFrame(compare_rows)
    verdict_table = pd.DataFrame(verdict_rows)
    summary_table.to_csv(out_dir / "summary.csv", index=False)
    compare_table.to_csv(out_dir / "compare.csv", index=False)
    pd.DataFrame(rank_rows).to_csv(out_dir / "by_rank.csv", index=False)
    verdict_table.to_csv(out_dir / "verdict.csv", index=False)
    steps_table.to_csv(out_dir / "steps.csv", index=False)
    per_state = pd.concat(frames, ignore_index=True)
    per_state.to_parquet(out_dir / "per_state.parquet")
    confirmed = None
    if frozen is not None:
        try:
            confirmed = confirm(per_state, frozen, rng, n_boot)
        except ValueError as error:
            raise click.ClickException(str(error)) from error
        confirmed.to_csv(out_dir / "confirm.csv", index=False)
    (out_dir / "run_info.json").write_text(
        json.dumps(
            {
                "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "results": str(results),
                "split": split,
                "sources": data.sources,
                "advice_run": advice_dir.name,
                "strategy_run": advice_info["strategy_run"],
                "windows": window_list,
                "n_boot": n_boot,
                "seed": seed,
                "methods": methods,
                "channels": names,
                "share_same_first_dim": same_first,
                "hypotheses": str(hypotheses) if hypotheses else None,
                "hypotheses_commit": record,
                "pass_rule": (
                    "first minus random: interval above 0; first minus largest: "
                    "interval reaching above 0"
                ),
            },
            indent=2,
        )
    )
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        columns = ["window_s", "method", "version", "n", "coef", "coef_low"]
        columns += ["coef_high", "coef_minus_shuffled_low"]
        click.echo("\nAlignment coefficient per version:")
        click.echo(summary_table[columns].round(3).to_string())
        click.echo("\nFirst step minus the others (paired, 95% interval):")
        click.echo(compare_table.round(3).to_string())
        click.echo("\nVerdict (rule fixed before the run):")
        click.echo(verdict_table.round(3).to_string())
        if confirmed is not None:
            click.echo("\nFrozen hypotheses (one-sided, Holm):")
            click.echo(confirmed.round(4).to_string())
    click.echo(f"\nSame first dim across all staircases: {same_first:.0%} of states")
    click.echo(f"Done. Outputs in {out_dir}/")


@cli.command("free-swap")
@click.option(
    "--results",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=True,
    help="final_results.json of the experiment.",
)
@click.option(
    "--advice_run",
    default="advice_outcome_val_controllable_allmoments",
    show_default=True,
    help="advice-outcome folder whose moment states and advice are read.",
)
@click.option(
    "--graded",
    default="neural_flow,gradient_ascent",
    show_default=True,
    help="Strategies whose swapped advice is also scored against real outcomes.",
)
@click.option("--k", type=int, default=15, show_default=True)
@click.option("--n_boot", type=int, default=500, show_default=True)
@click.option("--seed", type=int, default=42, show_default=True)
def free_swap(
    results: Path, advice_run: str, graded: str, k: int, n_boot: int, seed: int
) -> None:
    """
    Test whether winners' free dims at the path end change the advice (val).

    Every strategy path ends with the player's own free dims. The end's free
    dims are replaced by the mean of its ``k`` nearest training winners (and,
    as the control, losers) of the same matchup at the anchor, nearest by
    supervised dims. Each version is decoded at the next tick, as in
    advice-outcome. Reported: how much the advice changes (cosine, size, top
    channel), and for ``--graded`` strategies whether the swapped advice
    predicts real wins better (``won ~ logit_p + alignment``, games
    resampled, shuffled partners of the same time bucket and matchup).

    Reading rule, fixed before the run: the free dims matter for the advice
    only if ``winners - original`` for the flow has an interval above 0.

    Parameters
    ----------
    results : Path
        ``final_results.json`` of the experiment.
    advice_run : str
        advice-outcome folder (validation, all moments).
    graded : str
        Comma-separated strategies scored against real outcomes.
    k : int
        Training neighbours per side.
    n_boot : int
        Bootstrap resamples of games.
    seed : int
        Seed of the shuffles and bootstrap.

    Raises
    ------
    click.ClickException
        If an input is missing or the advice run is not on validation.
    """
    import pickle

    import numpy as np

    from latent_trainer.evaluation.advice_outcome import (
        alignment,
        compare_sources,
        decode_next,
        evaluate_source,
        shuffled_partner,
    )
    from latent_trainer.evaluation.free_swap import (
        PAIRS,
        VARIANTS,
        advice_parts,
        compare_advice,
        describe,
        nearest_free,
        side_bank,
        swap_free,
    )
    from latent_trainer.paths.latents import TickLatents
    from latent_trainer.paths.neighbours import StateCache

    info = json.loads(results.read_text())
    served = int(info["served"]["seed"])
    experiment_dir = OUTPUT_DIR / "eval" / results.parent.name
    out_dir = split_dir(experiment_dir, "free_swap", "val")
    advice_dir = experiment_dir / advice_run
    needed = [advice_dir / n for n in ("states.parquet", "run_info.json", "advice.npz")]
    for path in needed:
        if not path.exists():
            raise click.ClickException(f"{path} missing.")
    advice_info = json.loads(needed[1].read_text())
    if advice_info["split"] != "val":
        raise click.ClickException("free-swap reads a validation advice run only.")
    run_dir = split_dir(experiment_dir, "paths", "val") / advice_info["strategy_run"]
    train_stem = experiment_dir / "latents" / f"train_s{served}"
    for path in (run_dir / "report.pkl", run_dir / "samples.csv"):
        if not path.exists():
            raise click.ClickException(f"{path} missing.")
    rng = np.random.default_rng(seed)

    click.echo("Loading latents, paths and model ...")
    train = TickLatents.load(train_stem)
    train_cache = StateCache(train)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vae = cast(
        suEventGuidedVAE, load_event_model(info["served"]["checkpoint"], device).model
    )
    sup = int(vae.supervised_dim)
    if sup != train.supervised_dim:
        raise click.ClickException("Training latents come from another model.")
    kept = list(vae.transform.output_names)
    names = list(advice_info["channels"])
    kept_index = np.array([kept.index(name) for name in names])

    # Moment states of the advice run, with its saved change, scale and advice:
    all_states = pd.read_parquet(needed[0])
    moment_rows = np.flatnonzero(all_states["anchor_set"].to_numpy() == "moments")
    states = all_states.iloc[moment_rows].reset_index(drop=True)
    saved = np.load(needed[2])
    observed, scale = saved["observed"][moment_rows], saved["scale"][moment_rows]
    report = pickle.loads((run_dir / "report.pkl").read_bytes())
    samples = pd.read_csv(run_dir / "samples.csv").set_index("sample_idx")
    at_key = {
        (int(g), int(p), round(float(t), 3)): i
        for i, g, p, t in zip(
            states.index, states["game"], states["player"], states["start_s"]
        )
    }
    position = {
        int(idx): at_key[key]
        for idx, key in zip(
            samples.index,
            zip(
                samples["game"].astype(int),
                samples["player"].astype(int),
                samples["start_s"].astype(float).round(3),
            ),
        )
        if key in at_key
    }
    methods = [
        name
        for name in dict.fromkeys(r.method_name for r in report.results)
        if not name.startswith("staircase_")
    ]
    graded_list = [m for m in graded.split(",") if m]
    missing = sorted(set(graded_list) - set(methods))
    if missing:
        raise click.ClickException(f"Not in {run_dir.name}: {missing}")
    n, n_channels = len(states), len(names)
    advice = {
        m: {v: np.full((n, n_channels), np.nan) for v in VARIANTS} for m in methods
    }
    banks: dict[tuple, object] = {}
    started = time.time()
    for result in report.results:
        method = result.method_name
        i = position.get(int(result.sample_idx))
        if method not in advice or i is None or result.error is not None:
            continue
        anchor_s = float(states.at[i, "anchor_s"])
        key = (anchor_s, states.at[i, "race"], states.at[i, "opponent"])
        if key not in banks:
            banks[key] = side_bank(train, train_cache, *key)
        bank = banks[key]
        start = np.asarray(result.path_z[0], dtype=np.float64)
        end = np.asarray(result.path_z[-1], dtype=np.float64)
        ends = [end] + [
            swap_free(
                end,
                nearest_free(bank.supervised[won], bank.free[won], end[:sup], k),
                sup,
            )
            for won in (True, False)
        ]
        if not np.isfinite(np.stack(ends)).all():
            continue
        race = int(samples.at[int(result.sample_idx), "race"])
        decoded = decode_next(vae, np.stack([start, *ends]), anchor_s, race)
        for v, variant in enumerate(VARIANTS):
            advice[method][variant][i] = (decoded[v + 1] - decoded[0])[kept_index]
    click.echo(
        f"Swapped advice for {len(methods)} strategies on {n} moment states "
        f"({len(banks)} banks) in {time.time() - started:.0f} s"
    )
    # The original advice must be the advice run's:
    gaps = {
        m: float(np.nanmax(np.abs(advice[m]["original"] - saved[m][moment_rows])))
        for m in methods
    }
    click.echo(
        f"  max difference from the advice run's advice: {max(gaps.values()):.3g}"
    )

    # Descriptive: how much the swap changes each strategy's advice.
    per_moment, describe_rows = [], []
    for method in methods:
        rows = []
        for i in range(n):
            if not np.isfinite(advice[method]["original"][i]).any():
                continue
            row = {"state": i, "game": int(states.at[i, "game"]), "method": method}
            for first, second in PAIRS:
                measures = compare_advice(
                    advice[method][first][i], advice[method][second][i], scale[i]
                )
                row |= {f"{name}_{first}_{second}": v for name, v in measures.items()}
            rows.append(
                row | advice_parts(*(advice[method][v][i] for v in VARIANTS), scale[i])
            )
        frame = pd.DataFrame(rows)
        columns = [c for c in frame.columns if c not in ("state", "game", "method")]
        describe_rows.append(
            describe(frame, columns, rng, n_boot).assign(method=method)
        )
        per_moment.append(frame)

    # Real outcomes: own and shuffled alignment of each version.
    group = (
        (states["anchor_s"] // float(advice_info["window_s"])).astype(int).astype(str)
        + "|"
        + states["race"].astype(str)
        + "|"
        + states["opponent"].astype(str)
    ).to_numpy()
    games = states["game"].to_numpy()
    base = states[["game", "player", "start_s", "won", "logit_p"]].copy()
    population = saved["A"][moment_rows]
    base["align_A"] = [
        alignment(observed[i], population[i], scale[i]) for i in range(n)
    ]
    summary_rows, compare_rows, graded_frames = [], [], []
    for method in graded_list:
        frame = base.copy()
        has = np.flatnonzero(np.isfinite(advice[method]["original"]).any(axis=1))
        partner = np.full(n, -1)
        found = shuffled_partner(group[has], games[has], rng)
        partner[has[found >= 0]] = has[found[found >= 0]]
        for variant in VARIANTS:
            vectors = advice[method][variant]
            frame[f"align_{variant}"] = [
                alignment(observed[i], vectors[i], scale[i]) for i in range(n)
            ]
            frame[f"null_{variant}"] = [
                alignment(observed[i], vectors[j], scale[i]) if j >= 0 else np.nan
                for i, j in enumerate(partner)
            ]
        frame = frame.dropna(subset=[f"align_{v}" for v in VARIANTS])
        for variant in VARIANTS:
            summary_rows.append(
                {"method": method, "version": variant}
                | evaluate_source(
                    frame, f"align_{variant}", f"null_{variant}", rng, n_boot
                )
            )
        for first, second in (
            ("winners", "original"),
            ("winners", "losers"),
            ("winners", "A"),
        ):
            compare_rows.append(
                {"method": method, "first": first, "second": second}
                | compare_sources(
                    frame, f"align_{first}", f"align_{second}", rng, n_boot
                )
            )
        graded_frames.append(frame.assign(method=method))

    compare_table = pd.DataFrame(compare_rows)
    decisive = compare_table[
        (compare_table["method"] == "neural_flow")
        & (compare_table["first"] == "winners")
        & (compare_table["second"] == "original")
    ]
    verdict = (
        "free dims change the advice's link with real wins"
        if len(decisive) and float(decisive["low"].iloc[0]) > 0
        else "no evidence that winners' free dims improve the advice"
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    describe_table = pd.concat(describe_rows, ignore_index=True)
    describe_table.to_csv(out_dir / "describe.csv", index=False)
    summary_table = pd.DataFrame(summary_rows)
    summary_table.to_csv(out_dir / "summary.csv", index=False)
    compare_table.to_csv(out_dir / "compare.csv", index=False)
    pd.concat(per_moment, ignore_index=True).to_parquet(out_dir / "per_moment.parquet")
    if graded_frames:
        pd.concat(graded_frames).to_parquet(out_dir / "graded.parquet")
    (out_dir / "run_info.json").write_text(
        json.dumps(
            {
                "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "results": str(results),
                "split": "val",
                "served_seed": served,
                "advice_run": advice_run,
                "strategy_run": advice_info["strategy_run"],
                "window_s": advice_info["window_s"],
                "k": k,
                "n_boot": n_boot,
                "seed": seed,
                "methods": methods,
                "graded": graded_list,
                "channels": names,
                "max_gap_from_advice_run": gaps,
                "reading_rule": (
                    "the free dims matter for the advice only if winners minus "
                    "original for neural_flow has a 95% interval above 0"
                ),
                "verdict": verdict,
            },
            indent=2,
        )
    )
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        click.echo("\nHow much the swap changes the advice (median; share for top1):")
        click.echo(describe_table.round(3).to_string())
        click.echo("\nAlignment coefficient per version (log-odds per unit, adjusted):")
        columns = ["method", "version", "n", "coef", "coef_low", "coef_high"]
        columns += ["coef_minus_shuffled", "coef_minus_shuffled_low"]
        click.echo(summary_table[columns].round(3).to_string())
        click.echo("\nPaired differences (95% interval):")
        click.echo(compare_table.round(3).to_string())
    click.echo(f"\nVerdict (rule fixed before the run): {verdict}")
    click.echo(f"Done. Outputs in {out_dir}/")


@cli.command("advice-content")
@click.option(
    "--results",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=True,
    help="final_results.json of the experiment.",
)
@click.option(
    "--advice_run",
    default="advice_outcome_val_controllable_allmoments",
    show_default=True,
    help="advice-outcome folder (validation) whose states and advice are read.",
)
@click.option("--n_boot", type=int, default=500, show_default=True)
@click.option("--seed", type=int, default=42, show_default=True)
@click.option(
    "--gate_rows",
    type=int,
    default=50,
    show_default=True,
    help="Moment rows whose strategy advice is decoded again before the run.",
)
@click.option("--force", is_flag=True, help="Overwrite an earlier output.")
def advice_content(
    results: Path, advice_run: str, n_boot: int, seed: int, gate_rows: int, force: bool
) -> None:
    """
    Describe what the advice says and whether its non-population part counts.

    Post-processes a validation advice-outcome run (``PAPER_TEST_CHECKS.md``
    Part D): D1 channels named, D2 cosine to the champions' direction A, D3
    share explained by time x matchup, D4 constant "more X" advice against
    real outcomes, D5 the advice minus A against real outcomes (shuffle
    partners recovered from the saved nulls), D6 channel rankings of single
    path steps. Stops before writing anything unless the saved alignments,
    A's coefficient and a sample of the strategy advice reproduce.

    Parameters
    ----------
    results : Path
        ``final_results.json`` of the experiment.
    advice_run : str
        advice-outcome folder (validation, all moments).
    n_boot : int
        Bootstrap resamples of games.
    seed : int
        Seed of the bootstrap and of the gate sample.
    gate_rows : int
        Rows decoded again by the gate.
    force : bool
        Overwrite an existing output.

    Raises
    ------
    click.ClickException
        If an input is missing, the run is not on validation, the output
        exists, or a gate fails.
    """
    import pickle

    import numpy as np

    from latent_trainer.evaluation import advice_content as content
    from latent_trainer.evaluation.advice_outcome import (
        alignment,
        compare_sources,
        decode_next,
        evaluate_source,
        fit_logistic,
    )
    from latent_trainer.paths.compare.geometry import resample_by_arc

    info = json.loads(results.read_text())
    served = int(info["served"]["seed"])
    experiment_dir = OUTPUT_DIR / "eval" / results.parent.name
    advice_dir = experiment_dir / advice_run
    names_in = ("states.parquet", "run_info.json", "advice.npz", "summary.csv")
    needed = {name: advice_dir / name for name in names_in}
    for need in needed.values():
        if not need.exists():
            raise click.ClickException(f"{need} missing.")
    advice_info = json.loads(needed["run_info.json"].read_text())
    if advice_info["split"] != "val":
        raise click.ClickException("advice-content reads a validation advice run only.")
    out_dir = split_dir(experiment_dir, "advice_content", "val")
    if (out_dir / "run_info.json").exists() and not force:
        raise click.ClickException(f"{out_dir} exists; pass --force to overwrite.")
    run_dir = split_dir(experiment_dir, "paths", "val") / advice_info["strategy_run"]
    for name in ("report.pkl", "samples.csv"):
        needed[name] = run_dir / name
        if not needed[name].exists():
            raise click.ClickException(f"{needed[name]} missing.")

    states = pd.read_parquet(needed["states.parquet"])
    saved = dict(np.load(needed["advice.npz"]))
    names = list(advice_info["channels"])
    observed, scale = saved["observed"], saved["scale"]
    n = len(states)
    if observed.shape != (n, len(names)):
        raise click.ClickException("advice.npz rows or channels do not match.")
    strategies = list(content.STRATEGIES)
    sources = ["A", "B", *strategies]
    missing = sorted(set(sources) - set(saved))
    if missing:
        raise click.ClickException(f"Not in advice.npz: {missing}")
    anchor_set = states["anchor_set"].to_numpy()
    anchor_s = states["anchor_s"].to_numpy(float)
    phases = content.phase_of(anchor_s)
    games = states["game"].to_numpy()
    window_s = float(advice_info["window_s"])
    cell = (
        (states["anchor_s"] // window_s).astype(int).astype(str)
        + "|"
        + states["race"].astype(str)
        + "|"
        + states["opponent"].astype(str)
    ).to_numpy()
    # The advice run's shuffle groups also split by anchor set:
    group = np.array([f"{a}|{c}" for a, c in zip(anchor_set, cell)])
    moments = anchor_set == "moments"
    gates: dict = {}

    # Gate 1: every saved alignment comes from the saved arrays.
    click.echo("Gate: alignments ...")
    try:
        gates["alignments_checked"] = content.gate_alignments(states, saved, sources)
    except ValueError as error:
        raise click.ClickException(f"Gate failed: {error}") from error

    # Gate 2: A's coefficient (a full-data fit, no bootstrap) is table 19's.
    table19 = pd.read_csv(needed["summary.csv"])
    gates["coef_A"] = {}
    for name, part in states.groupby("anchor_set", sort=False):
        data = part.dropna(subset=["align_A"])
        again = float(
            fit_logistic(
                data[["logit_p", "align_A"]].to_numpy(float),
                data["won"].to_numpy(float),
            )[2]
        )
        row = table19[(table19["anchor_set"] == name) & (table19["source"] == "A")]
        if len(row) != 1 or abs(again - float(row["coef"].iloc[0])) > 1e-12:
            raise click.ClickException(f"Gate failed: A's coefficient at {name}.")
        gates["coef_A"][name] = again

    # Gate 3: shuffle partners recovered from the saved nulls, none unmatched.
    click.echo("Gate: recovering shuffle partners ...")
    partners: dict[str, np.ndarray] = {}
    partner_rows, partner_counts = [], {}
    for source in ["B", *strategies]:
        partner, status, ties = content.recover_partners(
            states[f"null_{source}"].to_numpy(float),
            observed,
            saved[source],
            scale,
            group,
            games,
        )
        counts = pd.Series(status).value_counts().to_dict()
        partner_counts[source] = {k: int(v) for k, v in counts.items()}
        if counts.get("unmatched", 0):
            raise click.ClickException(
                f"Gate failed: {counts['unmatched']} {source} nulls match no partner."
            )
        partners[source] = partner
        partner_rows.append(
            pd.DataFrame(
                {
                    "row": np.arange(n),
                    "source": source,
                    "partner": partner,
                    "status": status.astype(str),
                    "n_candidates": [
                        max(len(t), int(p >= 0)) for t, p in zip(ties, partner)
                    ],
                }
            )
        )
    gates["partners"] = partner_counts

    # Gate 4: the strategy advice is the decoded path end minus start.
    click.echo("Loading paths and model ...")
    report = pickle.loads(needed["report.pkl"].read_bytes())
    samples = pd.read_csv(needed["samples.csv"]).set_index("sample_idx")
    at_key = {
        (int(g), int(p), round(float(t), 3)): i
        for i, g, p, t in zip(
            np.flatnonzero(moments),
            states["game"][moments],
            states["player"][moments],
            states["start_s"][moments],
        )
    }
    position = {
        int(idx): at_key[key]
        for idx, key in zip(
            samples.index,
            zip(
                samples["game"].astype(int),
                samples["player"].astype(int),
                samples["start_s"].astype(float).round(3),
            ),
        )
        if key in at_key
    }
    wanted = set(strategies) | {f"staircase_{s}" for s in strategies}
    paths: list[tuple[str, int, np.ndarray, int]] = []
    for result in report.results:
        at = position.get(int(result.sample_idx))
        if result.method_name not in wanted or at is None or result.error is not None:
            continue
        path = np.asarray(result.path_z, dtype=np.float64)
        if np.isfinite(path).all():
            race = int(samples.at[int(result.sample_idx), "race"])
            paths.append((str(result.method_name), int(at), path, race))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vae = cast(
        suEventGuidedVAE, load_event_model(info["served"]["checkpoint"], device).model
    )
    kept = list(vae.transform.output_names)
    kept_index = np.array([kept.index(name) for name in names])
    main_paths = [p for p in paths if p[0] in strategies]
    picked = np.random.default_rng(seed).choice(
        len(main_paths), size=min(gate_rows, len(main_paths)), replace=False
    )
    worst = 0.0
    for k in picked:
        method, i, path, race = main_paths[k]
        decoded = decode_next(vae, path[[0, -1]], anchor_s[i], race)
        again = (decoded[1] - decoded[0])[kept_index]
        if not np.allclose(
            again, saved[method][i], rtol=1e-5, atol=1e-6, equal_nan=True
        ):
            raise click.ClickException(
                f"Gate failed: {method} advice at row {i} does not reproduce."
            )
        worst = max(worst, float(np.nanmax(np.abs(again - saved[method][i]))))
    gates["decode_sample"] = {"rows": len(picked), "max_abs_diff": worst}
    click.echo(f"Gates passed: {json.dumps(gates['partners'])}")

    # Scaled advice; strategies only at moments, A and B everywhere.
    w = {s: content.scaled(saved[s], scale) for s in sources}
    row_sets = {s: moments if s in strategies else np.ones(n, bool) for s in sources}

    def views(source: str) -> list[tuple[str, np.ndarray]]:
        """
        Row sets reported for a source: moments, and all anchor sets for A, B.

        Parameters
        ----------
        source : str
            Advice source.

        Returns
        -------
        list[tuple[str, np.ndarray]]
            ``(name, mask)`` pairs.
        """
        out = [("moments", moments)]
        if source in ("A", "B"):
            out.append(("all_sets", row_sets[source]))
        return out

    # D1: channels named and how many.
    d1, d1_eff = [], []
    effective = {s: content.participation(w[s]) for s in sources}
    for source in sources:
        for rows_name, mask in views(source):
            d1.append(
                content.channel_table(
                    w[source][mask], names, phases[mask], source
                ).assign(rows=rows_name)
            )
            for row in content.spread_rows(
                effective[source][mask],
                phases[mask],
                {"source": source, "rows": rows_name},
            ):
                row.pop("share_above_0_9")
                d1_eff.append(
                    {
                        k
                        if k in ("source", "rows", "phase", "n")
                        else f"effective_{k}": v
                        for k, v in row.items()
                    }
                )
    # D2: cosine to A.
    d2 = []
    for source in ["B", *strategies]:
        cosine = content.row_cosine(w[source], w["A"])
        for rows_name, mask in views(source):
            for row in content.spread_rows(
                cosine[mask], phases[mask], {"source": source, "rows": rows_name}
            ):
                d2.append(
                    {
                        f"cos_{k}" if k in ("median", "q25", "q75") else k: v
                        for k, v in row.items()
                    }
                )
    # D3: share explained by the time x matchup cell.
    d3 = []
    for source in sources:
        unit = content.unit(w[source])
        for name in pd.unique(anchor_set):
            mask = (anchor_set == name) & row_sets[source]
            if mask.any():
                d3.append(
                    {"source": source, "anchor_set": name}
                    | content.cell_r2(unit[mask], cell[mask])
                )

    rng = np.random.default_rng(seed)
    frame = states[["anchor_set", "game", "player", "start_s", "won", "logit_p"]].copy()
    for source in sources:
        frame[f"align_{source}"] = states[f"align_{source}"]
    # D4: constant advice against real outcomes.
    click.echo("D4: trivial advice ...")
    trivial = {
        name: content.trivial_advice(names, scale, raised)
        for name, raised in content.TRIVIAL.items()
    }
    trivial["more_army_raw"] = content.trivial_advice(
        names, scale, content.TRIVIAL["more_army"], raw=True
    )
    for name, vectors in trivial.items():
        frame[f"align_{name}"] = [
            alignment(observed[i], vectors[i], scale[i]) for i in range(n)
        ]
    d4, d4_vs = [], []
    for name, part in frame.groupby("anchor_set", sort=False):
        for triv in trivial:
            if part[f"align_{triv}"].notna().sum() >= 50:
                d4.append(
                    {"anchor_set": name, "source": triv}
                    | evaluate_source(part, f"align_{triv}", None, rng, n_boot)
                )
        for source in ["A", *strategies]:
            if part[f"align_{source}"].notna().sum() < 50:
                continue
            for triv in trivial:
                d4_vs.append(
                    {"anchor_set": name, "first": source, "second": triv}
                    | compare_sources(
                        part, f"align_{source}", f"align_{triv}", rng, n_boot
                    )
                )
    # D5: the advice minus A, own and for the recovered partner.
    click.echo("D5: residual beyond A ...")
    for source in ["B", *strategies]:
        own = content.residual(w[source], w["A"])
        partner = partners[source]
        has = partner >= 0
        other = np.full_like(own, np.nan)
        other[has] = content.residual(
            content.scaled(saved[source][partner[has]], scale[has]), w["A"][has]
        )
        frame[f"align_res_{source}"] = [
            alignment(observed[i], own[i] * scale[i], scale[i]) for i in range(n)
        ]
        frame[f"null_res_{source}"] = [
            alignment(observed[i], other[i] * scale[i], scale[i]) for i in range(n)
        ]
    d5 = []
    for name, part in frame.groupby("anchor_set", sort=False):
        for source in ["B", *strategies]:
            if part[f"align_res_{source}"].notna().sum() >= 50:
                d5.append(
                    {"anchor_set": name, "source": source}
                    | evaluate_source(
                        part, f"align_res_{source}", f"null_res_{source}", rng, n_boot
                    )
                )
    # D6: channel rankings of single steps along each path.
    click.echo(f"D6: decoding {len(paths)} paths ...")
    started = time.time()
    rhos: dict[str, list[np.ndarray]] = {}
    same: dict[str, list[bool]] = {}
    end_gap = 0.0
    for method, i, path, race in paths:
        # Staircases keep their one-dim steps; the rest are resampled by arc:
        points = path if method.startswith("staircase_") else resample_by_arc(path, 20)
        raw = decode_next(vae, points, anchor_s[i], race)[:, kept_index]
        if method in strategies:
            gap = np.nanmax(np.abs((raw[-1] - raw[0]) - saved[method][i]), initial=0.0)
            end_gap = max(end_gap, float(gap))
        rho, top = content.step_rankings(content.scaled(raw, scale[i][None, :]))
        rhos.setdefault(method, []).append(rho)
        same.setdefault(method, []).append(top)
    d6 = pd.concat(
        [content.summarise_steps(rhos[m], same[m], m) for m in rhos], ignore_index=True
    )
    click.echo(f"  {time.time() - started:.0f} s; max end-start gap {end_gap:.3g}")

    out_dir.mkdir(parents=True, exist_ok=True)
    tables_out = {
        "d1_channels": pd.concat(d1, ignore_index=True),
        "d1_effective": pd.DataFrame(d1_eff),
        "d2_cosine_vs_A": pd.DataFrame(d2),
        "d3_player_share": pd.DataFrame(d3),
        "d4_trivial": pd.DataFrame(d4),
        "d4_vs_trivial": pd.DataFrame(d4_vs),
        "d5_residual": pd.DataFrame(d5),
        "d6_step_rankings": d6,
    }
    for name, table in tables_out.items():
        table.to_csv(out_dir / f"{name}.csv", index=False)
    pd.concat(partner_rows, ignore_index=True).to_parquet(out_dir / "partners.parquet")
    provenance = run_provenance(served, "", "", Path(""))
    (out_dir / "run_info.json").write_text(
        json.dumps(
            {
                "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "results": str(results),
                "split": "val",
                "served_seed": served,
                "advice_run": advice_run,
                "strategy_run": advice_info["strategy_run"],
                "inputs_sha256": {k: file_sha256(p) for k, p in needed.items()},
                "git_commit": provenance["prov_git_commit"],
                "git_dirty": provenance["prov_git_dirty"],
                "seed": seed,
                "n_boot": n_boot,
                "window_s": window_s,
                "phase_edges_s": list(content.PHASE_EDGES),
                "channels": names,
                "trivial": {k: list(v) for k, v in content.TRIVIAL.items()},
                "trivial_note": (
                    "more_* weight the raised channels equally in scaled units; "
                    "more_army_raw is +1 raw on both army channels"
                ),
                "d5_null": (
                    "partner advice minus row's A, both in the row's scale; "
                    "partners recovered from the advice run's saved nulls, ties "
                    "take the lowest row"
                ),
                "d6_points": "strategies resampled to 20 by arc; staircases raw",
                "d6_max_end_gap": end_gap,
                "gates": gates,
            },
            indent=2,
        )
    )
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        overall = tables_out["d2_cosine_vs_A"]
        click.echo("\nD2 cosine to A (moments, all phases):")
        click.echo(
            overall[(overall["rows"] == "moments") & (overall["phase"] == "all")]
            .round(3)
            .to_string()
        )
        click.echo("\nD3 player share:")
        click.echo(tables_out["d3_player_share"].round(3).to_string())
        columns = ["anchor_set", "source", "n", "coef", "coef_low", "coef_high"]
        click.echo("\nD4 trivial advice:")
        click.echo(tables_out["d4_trivial"][columns].round(3).to_string())
        click.echo("\nD5 residual beyond A:")
        columns += ["coef_minus_shuffled", "coef_minus_shuffled_low"]
        click.echo(tables_out["d5_residual"][columns].round(3).to_string())
        click.echo("\nD6 step rankings:")
        click.echo(d6.round(3).to_string())
    click.echo(f"Done. Outputs in {out_dir}/")


@cli.command("free-probe")
@click.option(
    "--results",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=True,
    help="final_results.json of an event or flat guided-VAE final stage.",
)
@click.option(
    "--cache",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Training cache (default: the events cache, or the flat run's own).",
)
@click.option(
    "--splits",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=DATA_DIR / "splits.json",
    show_default=True,
)
@click.option(
    "--split",
    type=click.Choice(["val", "test"]),
    default="val",
    show_default=True,
    help="Games the probes are scored on (test: served seed only, written once).",
)
@click.option(
    "--hypotheses",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Frozen hypotheses (committed JSON); required on test.",
)
@click.option("--batch_size", type=int, default=32, show_default=True)
@click.option("--max_train", type=int, default=20_000, show_default=True)
@click.option("--n_boot", type=int, default=1000, show_default=True)
@click.option("--random_state", type=int, default=42, show_default=True)
@click.option("--force", is_flag=True, help="Overwrite an existing probe run.")
def free_probe(
    results: Path,
    cache: Path | None,
    splits: Path,
    split: str,
    hypotheses: Path | None,
    batch_size: int,
    max_train: int,
    n_boot: int,
    random_state: int,
    force: bool,
) -> None:
    """
    Probe whether the outcome is still readable from the free latent dims.

    Every seed's train and validation games are encoded; probes are fitted on
    train and scored on validation, on the posterior mean and on one sample,
    linear on every view and an MLP on the adversary's input. The event model
    is probed at 5 min, 10 min and its last kept tick; the flat model has one
    whole-game state per game. With ``--split test`` only the served event
    model is probed, on the test games, and the frozen hypotheses are tested.

    Parameters
    ----------
    results : Path
        ``final_results.json`` of the final stage.
    cache : Path | None
        Training cache; None picks the default for the model.
    splits : Path
        Split manifest.
    split : str
        ``val`` or ``test``.
    hypotheses : Path | None
        Frozen hypotheses (``free_probe_hypotheses.json``).
    batch_size : int
        Event games per forward pass.
    max_train : int
        Training player-states per probe.
    n_boot : int
        Game-bootstrap replicates for the served seed's intervals.
    random_state : int
        Seed of the samples, subsamples and probes.
    force : bool
        Overwrite an existing run.

    Raises
    ------
    click.ClickException
        If the output exists, the hypotheses are missing on test or not
        committed, or the flat model is asked for on test.
    """
    import numpy as np

    from latent_trainer.evaluation.free_probe import (
        EVENT_TIMES,
        FLAT_TIME,
        confirm_probe,
        event_states,
        flat_states,
        probe_states,
        summarise,
    )
    from latent_trainer.models.lightning.lit_guided_vae import LitGuidedVAE
    from latent_trainer.paths.compare.geometry import frozen_record, read_hypotheses

    start = time.time()
    info = json.loads(results.read_text())
    out_dir = OUTPUT_DIR / "eval" / results.parent.name / f"free_probe_{split}"
    if split == "val" and (out_dir / "summary.csv").exists() and not force:
        raise click.ClickException(f"{out_dir} exists; use --force to redo.")
    guard(out_dir, split, force)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    flat = info.get("pipeline") == "guided_vae"
    served_seed = int(info["served"]["seed"])
    if split == "test" and flat:
        raise click.ClickException("the flat model is probed on validation only.")
    if split == "test" and hypotheses is None:
        raise click.ClickException("--hypotheses is required on test.")
    frozen: list[dict] = []
    record = None
    if hypotheses is not None:
        try:
            frozen = read_hypotheses(hypotheses, allowed=("auc_minus_half",))
            record = frozen_record(hypotheses)
        except ValueError as error:
            raise click.ClickException(str(error)) from error
    runs = [
        run for run in info["runs"] if split == "val" or int(run["seed"]) == served_seed
    ]

    # Data: the cache and manifest training used.
    if flat:
        cache = cache or DATA_DIR / info["dataset_filename"]
        cache_sha = file_sha256(cache)
        if cache_sha != info["cache_sha256"]:
            raise click.ClickException(f"{cache} differs from the training cache")
        splits_sha = SplitManifest.load(splits).sha256()
        if splits_sha != info["splits_sha256"]:
            raise click.ClickException(f"{splits} is not the training manifest")
        data = truncate_columns(load_and_normalize(cache), info["max_input_dim"])
    else:
        cache = cache or DATA_DIR / "cached_dataset_events.pt"
        bundle = load_event_cache(cache)
        cache_sha = check_training_data(results, cache, splits, bundle)
        splits_sha = bundle.splits_sha256

    rows = []
    boots: dict[tuple[str, str, str, str], np.ndarray] = {}
    for run in runs:
        seed = int(run["seed"])
        click.echo(f"Seed {seed}: encoding train and {split} ...")
        if flat:
            flat_model = LitGuidedVAE.load_from_checkpoint(
                run["checkpoint"], map_location=device
            )
            states = {
                FLAT_TIME: (
                    flat_states(flat_model, data.train_X, data.train_y),
                    flat_states(flat_model, data.val_X, data.val_y),
                )
            }
            del flat_model
        else:
            event_model = load_event_model(Path(run["checkpoint"]), device)
            train_by = event_states(
                event_model, bundle.train, device, EVENT_TIMES, batch_size=batch_size
            )
            val_by = event_states(
                event_model,
                getattr(bundle, split),
                device,
                EVENT_TIMES,
                batch_size=batch_size,
            )
            states = {name: (train_by[name], val_by[name]) for name in EVENT_TIMES}
            del event_model
        for name, (train, val) in states.items():
            rng = np.random.default_rng([random_state, seed])
            found: dict[tuple[str, str, str], np.ndarray] = {}
            for row in probe_states(
                train,
                val,
                rng,
                random_state,
                max_train=max_train,
                n_boot=n_boot if seed == served_seed else 0,
                boots=found,
            ):
                rows.append({"seed": seed, "time": name, **row})
            boots |= {(name, *key): boot for key, boot in found.items()}
        if device.type == "cuda":
            torch.cuda.empty_cache()

    per_seed = pd.DataFrame(rows)
    summary = summarise(per_seed, served_seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    per_seed.to_csv(out_dir / "per_seed.csv", index=False)
    summary.to_csv(out_dir / "summary.csv", index=False)
    confirmed = None
    if frozen:
        served_rows = per_seed[per_seed["seed"] == served_seed]
        confirmed = confirm_probe(frozen, served_rows, boots)
        confirmed.to_csv(out_dir / "confirm.csv", index=False)
    provenance = run_provenance(served_seed, splits_sha, cache_sha, cache)
    run_info = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "results": str(results),
        "model": "flat" if flat else "event",
        "split": split,
        "cache": str(cache),
        "cache_sha256": cache_sha,
        "splits_sha256": splits_sha,
        "seeds": [int(run["seed"]) for run in runs],
        "served_seed": served_seed,
        "max_train": max_train,
        "n_boot": n_boot,
        "random_state": random_state,
        "hypotheses": str(hypotheses) if hypotheses else None,
        "hypotheses_commit": record,
        "git_commit": provenance["prov_git_commit"],
        "git_dirty": provenance["prov_git_dirty"],
        "seconds": round(time.time() - start, 1),
    }
    (out_dir / "run_info.json").write_text(json.dumps(run_info, indent=2))
    shown = summary[summary["view"].isin(["pair", "free_pair", "free_both"])]
    click.echo(shown.round(3).to_string(index=False))
    if confirmed is not None:
        click.echo("\nFrozen hypotheses (one-sided, Holm):")
        click.echo(confirmed.round(4).to_string(index=False))
    click.echo(f"Done. Outputs in {out_dir}/")


@cli.command("readability-served")
@click.option(
    "--results",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=OUTPUT_DIR / "hpo" / "event_v1" / "final_results.json",
    show_default=True,
    help="final_results.json of the event model.",
)
@click.option(
    "--split", type=click.Choice(["test", "ood"]), default="test", show_default=True
)
@click.option("--n_boot", type=int, default=2000, show_default=True)
@click.option("--boot_seed", type=int, default=42, show_default=True)
@click.option(
    "--workers",
    type=int,
    default=1,
    show_default=True,
    help="Processes scoring ticks at once (same result for any number).",
)
@click.option("--force", is_flag=True, help="Overwrite an existing table.")
def readability_served(
    results: Path, split: str, n_boot: int, boot_seed: int, workers: int, force: bool
) -> None:
    """
    Score the served model over game time, with 95% intervals.

    Reads the saved predictions of a held-out split (no model is run) and
    writes ``<split>/tables/readability_served.csv``: the ``all`` pool of
    ``readability.csv`` for the served seed, with series-clustered intervals.
    Checks first that the seed mean of the per-seed AUC reproduces
    ``readability.csv``.

    Parameters
    ----------
    results : Path
        ``final_results.json`` of the event model.
    split : str
        ``test`` or ``ood``.
    n_boot : int
        Bootstrap replicates.
    boot_seed : int
        Seed of the resampling.
    workers : int
        Processes scoring ticks at once.
    force : bool
        Overwrite an existing table.

    Raises
    ------
    click.ClickException
        If an input is missing, the table exists, or the check fails.
    """
    import numpy as np

    from latent_trainer.evaluation.strata import (
        MIN_GAMES_PER_TICK,
        per_seed,
        served_readability,
    )

    experiment_dir = OUTPUT_DIR / "eval" / results.parent.name
    folder = experiment_dir / split
    out = folder / "tables" / "readability_served.csv"
    if out.exists() and not force:
        raise click.ClickException(f"{out} exists; use --force to redo.")
    paths = [folder / n for n in ("predictions.parquet", "run_info.json")]
    paths.append(folder / "tables" / "readability.csv")
    for path in paths:
        if not path.exists():
            raise click.ClickException(f"{path} missing; run test --split {split}")
    served = int(json.loads((folder / "run_info.json").read_text())["served_seed"])
    long = pd.read_parquet(paths[0])

    # Checks: the seed mean of the per-seed AUC reproduces readability.csv.
    saved = pd.read_csv(paths[2])
    saved = saved[saved["pool"] == "all"].set_index("tick")["auc_mean"]
    seeds = per_seed(long, ["tick"])
    seeds = seeds[seeds["n"] >= MIN_GAMES_PER_TICK]
    mean = seeds.groupby("tick")["auc"].mean()
    if not mean.index.equals(saved.index) or not np.allclose(mean, saved):
        raise click.ClickException("the seed mean does not reproduce readability.csv")

    click.echo(f"Seed {served}: {len(saved)} ticks, {n_boot} resamples of series ...")
    started = time.time()

    def progress(done: int, total: int) -> None:
        if done % 10 == 0 or done == total:
            elapsed = time.time() - started
            click.echo(f"  {done}/{total} ticks, {elapsed:.0f} s")

    table = served_readability(long, served, n_boot, boot_seed, workers, progress)
    if (
        not table["tick"]
        .reset_index(drop=True)
        .equals(saved.index.to_series().reset_index(drop=True))
    ):
        raise click.ClickException("the served ticks differ from readability.csv")
    table.to_csv(out, index=False)
    nearest = [(table["minute"] - m).abs().idxmin() for m in (2, 5, 10, 15, 20)]
    shown = table.loc[nearest]
    click.echo(
        shown[["minute", "n", "auc", "auc_low", "auc_high"]]
        .round(3)
        .to_string(index=False)
    )
    click.echo(f"Done in {time.time() - started:.0f} s. Wrote {out}")


@cli.command("tail-check")
@click.option(
    "--cache",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=DATA_DIR / "cached_dataset_events.pt",
    show_default=True,
)
@click.option(
    "--split",
    type=click.Choice(["train", "val"]),
    default="train",
    show_default=True,
)
@click.option("--seed", type=int, default=0, show_default=True)
def tail_check(cache: Path, split: str, seed: int) -> None:
    """
    Measure how much of the game's end records the result (no model).

    Per game, the loser's (and as a baseline the winner's) final collapse of
    supply and army value below a share of their peak over the last 5 min,
    summarised per game-length tercile against the 10% rule; plus the
    readability of the winner from raw stat differences by time before the
    end, in seconds and in shares of the game.

    Parameters
    ----------
    cache : Path
        Events cache.
    split : str
        Split to measure (train by default; no model is involved).
    seed : int
        Seed of the readability folds.
    """
    import matplotlib.pyplot as plt
    import numpy as np

    from latent_trainer.analysis.eda import style
    from latent_trainer.evaluation.tail import (
        THRESHOLDS,
        WINDOW_S,
        auc_curve,
        collapse_signals,
        collapse_tail,
        pair_games,
        readability,
        tail_summary,
    )

    started = time.time()
    bundle = load_event_cache(cache)
    data = getattr(bundle, split)
    games = pair_games(data)
    minutes = games.minutes
    edges = np.quantile(minutes, [1 / 3, 2 / 3])
    names = np.array(
        [
            f"short (< {edges[0]:.0f} min)",
            f"medium ({edges[0]:.0f}-{edges[1]:.0f} min)",
            f"long (> {edges[1]:.0f} min)",
        ]
    )
    groups = names[np.searchsorted(edges, minutes)]
    ten_percent_s = 0.1 * minutes * 60
    channel_index = {n: i for i, n in enumerate(bundle.stat_channel_names)}
    loser = np.where(games.won0, 1, 0)
    out_dir = OUTPUT_DIR / "eval" / f"tail_check_{split}"
    out_dir.mkdir(parents=True, exist_ok=True)

    click.echo("Collapse tails ...")
    summaries, loser_tails = [], {}
    for channel in ("foodUsed", "mineralsUsedActiveForces"):
        for threshold in THRESHOLDS:
            for side_name, side in (("loser", loser), ("winner", 1 - loser)):
                tails = collapse_tail(
                    data, games, side, channel_index[channel], threshold
                )
                if side_name == "loser":
                    loser_tails[(channel, threshold)] = tails
                summaries.append(
                    tail_summary(tails, groups, ten_percent_s).assign(
                        channel=channel, threshold=threshold, side=side_name
                    )
                )
    summary = pd.concat(summaries, ignore_index=True)
    summary.to_csv(out_dir / "collapse_tails.csv", index=False)

    curves = {}
    for unit in ("seconds", "share"):
        click.echo(f"Readability by {unit} before the end ...")
        curves[unit] = auc_curve(readability(data, games, unit, groups, seed))
        curves[unit].to_csv(out_dir / f"auc_{unit}.csv", index=False)
    signals = collapse_signals(data, games, channel_index)
    signals.to_csv(out_dir / "collapse_medians.csv", index=False)

    style.apply_style()
    fig, axes = plt.subplots(1, 2, figsize=style.figure_size("double", 0.4))
    main = loser_tails[("foodUsed", 0.8)]
    for group in names:
        tail = np.sort(main[(groups == group) & np.isfinite(main)])
        axes[0].step(
            tail, np.arange(1, len(tail) + 1) / len(tail), where="post", label=group
        )
        part = curves["seconds"][curves["seconds"]["group"] == group]
        axes[1].plot(part["before"], part["auc"], marker="o", ms=2.5, lw=1)
    axes[0].set_xlim(0, 180)
    axes[0].set_xlabel("loser's final supply collapse (s)")
    axes[0].set_ylabel("share of games")
    axes[1].invert_xaxis()
    axes[1].set_xlabel("seconds before the end")
    axes[1].set_ylabel("AUC of the winner from stat differences")
    axes[0].legend(loc="upper center", bbox_to_anchor=(1.1, -0.2), ncol=3)
    fig.tight_layout()
    style.save_figure(fig, out_dir / "figures", "tail_collapse")
    (out_dir / "run_info.json").write_text(
        json.dumps(
            {
                "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "cache": str(cache),
                "split": split,
                "n_games": len(minutes),
                "length_edges_min": edges.round(2).tolist(),
                "window_s": WINDOW_S,
                "thresholds": list(THRESHOLDS),
                "seed": seed,
                "seconds": round(time.time() - started, 1),
            },
            indent=2,
        )
    )
    columns = [
        "group",
        "n",
        "share_collapsed",
        "p50",
        "p75",
        "p90",
        "ten_percent_p50",
        "covered_by_10pct",
        "intact_removed_p50",
    ]
    with pd.option_context("display.width", 220):
        for side_name in ("loser", "winner"):
            part = summary[
                (summary["channel"] == "foodUsed")
                & (summary["threshold"] == 0.8)
                & (summary["side"] == side_name)
            ]
            click.echo(f"\nSupply collapse below 80% of the 5-min peak, {side_name}:")
            click.echo(part[columns].round(3).to_string(index=False))
    click.echo(f"Done in {time.time() - started:.0f} s. Outputs in {out_dir}/")


@cli.command("feedback-report")
@click.option(
    "--results",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=True,
    help="final_results.json of the experiment.",
)
@click.option(
    "--tag",
    default="",
    help="Folder suffix of the Part A, B and C runs ('all' for every moment).",
)
@click.option(
    "--strategy_run",
    default=None,
    help="paths_<split> folder of the strategies; default moments_end_all with "
    "--tag all, else moments_end.",
)
@click.option(
    "--advice_run",
    default=None,
    help="advice-outcome folder whose states check confidence against outcomes; "
    "default advice_outcome_<split>_controllable_allmoments.",
)
@click.option("--n_examples", type=int, default=3, show_default=True)
@click.option("--n_boot", type=int, default=500, show_default=True)
@click.option("--seed", type=int, default=42, show_default=True)
@click.option(
    "--split",
    type=click.Choice(SPLITS),
    default="val",
    show_default=True,
    help="Split whose Part A, B and C runs are assembled.",
)
@click.option("--force", is_flag=True, help="Overwrite a test or ood output.")
def feedback_report(
    results: Path,
    tag: str,
    strategy_run: str | None,
    advice_run: str | None,
    n_examples: int,
    n_boot: int,
    seed: int,
    split: str,
    force: bool,
) -> None:
    """
    Assemble feedback per moment and per game from the saved analyses.

    Joins the moments with Part A (why), the championship flow (what to do),
    Part C (what similar players did) and Part B (what it would have saved),
    assigns each moment a confidence, sums each player's moments per game,
    checks confidence against real outcomes (advice-outcome states) and
    writes rendered examples.

    Parameters
    ----------
    results : Path
        ``final_results.json`` of the experiment.
    tag : str
        Folder suffix of the Part A, B and C runs.
    strategy_run : str | None
        ``paths_<split>`` folder of the strategy run.
    advice_run : str | None
        ``advice-outcome`` folder with ``states.parquet``.
    n_examples : int
        Examples per confidence level (and games) in ``examples.md``.
    n_boot : int
        Bootstrap resamples of games for the confidence check.
    seed : int
        Seed of the example draw and the bootstrap.
    split : str
        ``val``, ``test`` or ``ood``.
    force : bool
        Overwrite a test or ``ood`` output.

    Raises
    ------
    click.ClickException
        If an input is missing, or the parts were built on different games.
    """
    import pickle

    import numpy as np

    from latent_trainer.evaluation.advice_outcome import evaluate_source
    from latent_trainer.evaluation.feedback_report import (
        build_records,
        consensus_channels,
        flow_advice,
        game_summaries,
        moment_key,
        own_causes,
        render_game,
        render_moment,
    )

    info = json.loads(results.read_text())
    experiment_dir = OUTPUT_DIR / "eval" / results.parent.name
    strategy_run = strategy_run or (
        "moments_end_all" if tag == "all" else "moments_end"
    )
    advice_run = (
        advice_run
        or split_dir(
            experiment_dir, "advice_outcome", split, "controllable_allmoments"
        ).name
    )
    out_dir = split_dir(experiment_dir, "feedback", split, tag)
    guard(out_dir, split, force)
    a_dir = split_dir(experiment_dir, "moment_causes", split, tag)
    c_dir = split_dir(experiment_dir, "neighbours", split, tag)
    b_dir = split_dir(experiment_dir, "moment_pricing", split, tag)
    run_dir = split_dir(experiment_dir, "paths", split) / strategy_run
    needed = [
        a_dir / "moments.parquet",
        a_dir / "causes.parquet",
        a_dir / "tables" / "per_moment.csv",
        c_dir / "per_moment.csv",
        c_dir / "items.parquet",
        b_dir / "per_moment.csv",
        run_dir / "samples.csv",
        run_dir / "runs.csv",
        run_dir / "report.pkl",
    ]
    for needed_path in needed:
        if not needed_path.exists():
            raise click.ClickException(f"{needed_path} missing.")
    # Parts A, B and C index the same games only if built from the same files:
    recorded = {}
    for part_dir in (a_dir, c_dir, b_dir, run_dir):
        info_path = part_dir / "run_info.json"
        if info_path.exists():
            found = json.loads(info_path.read_text()).get("sources")
            if found is not None:
                recorded[part_dir.name] = [Path(f).name for f in found]
    if len({tuple(found) for found in recorded.values()}) > 1:
        raise click.ClickException(
            f"Parts were built from different source files: {recorded}"
        )
    sources = next(iter(recorded.values()), None)
    rng = np.random.default_rng(seed)

    moments = pd.read_parquet(a_dir / "moments.parquet")
    samples = pd.read_csv(run_dir / "samples.csv")
    runs = pd.read_csv(run_dir / "runs.csv")
    # Strategy-run sample_idx to Part A's, through the moment key:
    a_of_key = dict(zip(moment_key(moments), moments["sample_idx"]))
    a_of_run = {
        int(run_idx): a_of_key[key]
        for run_idx, key in zip(samples["sample_idx"], moment_key(samples))
        if key in a_of_key
    }
    click.echo(f"{len(moments)} moments; {len(a_of_run)} of them in {strategy_run}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_event_model(info["served"]["checkpoint"], device)
    vae = cast(suEventGuidedVAE, model.model)
    report = pickle.loads((run_dir / "report.pkl").read_bytes())
    wanted = [r for r in report.results if int(r.sample_idx) in a_of_run]
    flow = flow_advice(
        vae,
        wanted,
        samples.set_index("sample_idx")["race"],
        list(vae.transform.output_names),
    )
    if len(flow):
        flow["sample_idx"] = flow["sample_idx"].map(a_of_run)
    consensus = consensus_channels(runs[runs["sample_idx"].isin(a_of_run)])
    consensus.index = consensus.index.map(a_of_run)

    records = build_records(
        moments,
        own_causes(pd.read_parquet(a_dir / "causes.parquet")),
        pd.read_csv(a_dir / "tables" / "per_moment.csv"),
        pd.read_csv(c_dir / "per_moment.csv"),
        pd.read_parquet(c_dir / "items.parquet"),
        pd.read_csv(b_dir / "per_moment.csv"),
        flow,
        consensus,
    )
    games = game_summaries(records)

    # Does following the flow's advice matter more at high confidence?
    checks = []
    states_path = experiment_dir / advice_run / "states.parquet"
    if states_path.exists():
        states = pd.read_parquet(states_path)
        states = states[states["anchor_set"] == "moments"].copy()
        level_of = dict(zip(moment_key(records), records["confidence"]))
        states["confidence"] = moment_key(states).map(level_of)
        for level in ("high", "medium", "low", None):
            part = states if level is None else states[states["confidence"] == level]
            if level is None:
                part = part[part["confidence"].notna()]
            if part["align_neural_flow"].notna().sum() < 50:
                continue
            checks.append(
                {"confidence": level or "all"}
                | evaluate_source(part, "align_neural_flow", None, rng, n_boot)
            )
    else:
        click.echo(f"{states_path} missing; confidence not checked on outcomes.")

    out_dir.mkdir(parents=True, exist_ok=True)
    stored = records.copy()
    for column in ("why", "what_to_do", "consensus", "similar"):
        stored[column] = stored[column].map(json.dumps)
    stored.to_parquet(out_dir / "moments.parquet")
    stored_games = games.copy()
    for column in ("themes", "sample_idxs"):
        stored_games[column] = stored_games[column].map(json.dumps)
    stored_games.to_parquet(out_dir / "games.parquet")
    summary = (
        records.groupby(["confidence", "fight"])
        .agg(
            n=("sample_idx", "size"),
            median_drop=("drop", "median"),
            with_advice=("what_to_do", lambda s: float(s.map(bool).mean())),
            median_recovered=("recovered", "median"),
        )
        .reset_index()
    )
    summary.to_csv(out_dir / "summary.csv", index=False)
    checks_table = pd.DataFrame(checks)
    checks_table.to_csv(out_dir / "confidence_vs_outcome.csv", index=False)

    indexed = records.set_index("sample_idx", drop=False)
    lines = [f"# Feedback examples ({split}; drawn at random)", ""]
    for level in ("high", "medium", "low"):
        pool = records[records["confidence"] == level]
        if pool.empty:
            continue
        lines += [f"## Moments with {level} confidence", ""]
        picked = rng.choice(len(pool), min(n_examples, len(pool)), replace=False)
        for i in sorted(picked):
            lines += [render_moment(pool.iloc[i]), ""]
    several = games[games["n_moments"] >= 2]
    if len(several):
        lines += ["## Games (each player's moments together)", ""]
        picked = rng.choice(len(several), min(n_examples, len(several)), replace=False)
        for i in sorted(picked):
            lines += [render_game(several.iloc[i], indexed), ""]
    (out_dir / "examples.md").write_text("\n".join(lines), encoding="utf-8")
    (out_dir / "run_info.json").write_text(
        json.dumps(
            {
                "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "results": str(results),
                "split": split,
                "sources": sources,
                "tag": tag,
                "strategy_run": strategy_run,
                "advice_run": advice_run,
                "n_moments": len(records),
                "n_games": len(games),
                "seed": seed,
            },
            indent=2,
        )
    )
    with pd.option_context("display.width", 200):
        click.echo("\nMoments by confidence:")
        click.echo(records["confidence"].value_counts().to_string())
        click.echo(summary.round(3).to_string(index=False))
        click.echo(
            f"\nGames: {len(games)} player-games, median "
            f"{games['n_moments'].median():.0f} moment(s); "
            f"{(games['n_high'] > 0).mean():.0%} with high-confidence advice."
        )
        if len(checks_table):
            click.echo("\nFollowing the flow's advice vs real outcomes, by confidence:")
            click.echo(
                checks_table[["confidence", "n", "coef", "coef_low", "coef_high"]]
                .round(3)
                .to_string(index=False)
            )
    click.echo(f"Done. Outputs in {out_dir}/")


if __name__ == "__main__":
    cli()
