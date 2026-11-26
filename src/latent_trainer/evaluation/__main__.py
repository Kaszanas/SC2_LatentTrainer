"""
Evaluate trained event models.

Usage:
    uv run --extra cuda python -m latent_trainer.evaluation crosscheck --results output/hpo/event_v1/final_results.json
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import click
import pandas as pd
import torch
from mlflow import MlflowClient

from latent_trainer.evaluation.crosscheck import (
    compare,
    logged_validation,
    replicate_with_draws,
)
from latent_trainer.evaluation.predict import (
    conditions,
    load_event_model,
    predict_event,
)
from latent_trainer.features.data_utils import load_event_cache
from latent_trainer.features.splits import SplitManifest
from latent_trainer.features.type import EventDataBundle
from latent_trainer.settings import (
    DATA_DIR,
    DEFAULT_MLFLOW_URI,
    LOGGING_FORMAT,
    OUTPUT_DIR,
)
from latent_trainer.tracking.mlflow_utils import file_sha256

logger = logging.getLogger(__name__)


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
    best = json.loads((results.parent / "best_config.json").read_text())
    expected = best["cache_sha256"]
    actual = file_sha256(cache)
    if actual != expected:
        raise click.ClickException(
            f"{cache} has sha256 {actual[:12]}, training used {expected[:12]}"
        )
    manifest_hash = SplitManifest.load(splits).sha256()
    if bundle.splits_sha256 != manifest_hash:
        raise click.ClickException(
            f"cache split hash {bundle.splits_sha256[:12]} "
            f"!= {splits} {manifest_hash[:12]}"
        )


@click.group()
def cli() -> None:
    """Evaluate trained event models."""
    logging.basicConfig(level=logging.INFO, format=LOGGING_FORMAT)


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
        conds = conditions(model.hparams["data_config"]["val_cutoffs_min"])

        replicated = {}
        for condition in conds:
            frame = predict_event(
                model,
                bundle.val,
                bundle.split_ids["val"],
                condition,
                device,
                n_samples=n_draws,
                seed=draw_seed,
            )
            path = out_dir / f"s{run['seed']}" / f"{condition.name}.parquet"
            path.parent.mkdir(parents=True, exist_ok=True)
            frame.to_parquet(path)
            replicated[condition.name] = replicate_with_draws(
                frame, model.kl_beta, n_draws
            )
            logger.info("seed %d %s: %d games", run["seed"], condition.name, len(frame))

        tags = [c.name for c in conds]
        logged = logged_validation(client, run["run_id"], epoch, tags)
        table = compare(logged, replicated)
        table.insert(0, "seed", run["seed"])
        table.insert(1, "epoch", epoch)
        tables.append(table)

    report = pd.concat(tables, ignore_index=True)
    report.to_csv(out_dir / "crosscheck.csv", index=False)
    with pd.option_context(
        "display.width", 200, "display.float_format", "{:.4f}".format
    ):
        click.echo(report.to_string(index=False))
    worst = report["z"].abs().max()
    click.echo(f"\nWorst |z|: {worst:.2f}  ({out_dir / 'crosscheck.csv'})")


if __name__ == "__main__":
    cli()
