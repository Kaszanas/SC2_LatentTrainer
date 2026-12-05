"""
Rebuild every result from the data: one command, resumable.

Usage:
    uv run --extra cuda python -m latent_trainer.pipeline run --dry_run
    uv run --extra cuda python -m latent_trainer.pipeline run
    uv run --extra cuda python -m latent_trainer.pipeline run --stages held_out
    uv run --extra cuda python -m latent_trainer.pipeline archive --apply
"""

from __future__ import annotations

import time
from pathlib import Path

import click

from latent_trainer.pipeline.runner import (
    archive,
    archive_moves,
    run_stages,
    select_stages,
)
from latent_trainer.pipeline.stages import FROZEN_CONFIG, Context, all_stages
from latent_trainer.settings import DATA_DIR, OUTPUT_DIR


@click.group()
def cli() -> None:
    """Reproduction pipeline of the event model."""


@cli.command("run")
@click.option(
    "--stages",
    default="all",
    show_default=True,
    help="Comma-separated stages or groups (data, train, architecture, served, "
    "seeds, tables, held_out); 'all' leaves out held_out (test and ood).",
)
@click.option("--dry_run", is_flag=True, help="Print the commands only.")
@click.option("--redo", multiple=True, help="Run a finished stage again (repeatable).")
@click.option(
    "--cache",
    type=click.Path(dir_okay=False, path_type=Path),
    default=DATA_DIR / "cached_dataset_events.pt",
    show_default=True,
    help="Events cache the models train on (in data/).",
)
@click.option(
    "--splits",
    type=click.Path(dir_okay=False, path_type=Path),
    default=DATA_DIR / "splits.json",
    show_default=True,
    help="Split manifest of the cache (created by the first stage if missing).",
)
@click.option("--experiment", default="event_v1", show_default=True)
@click.option(
    "--frozen_config",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=FROZEN_CONFIG,
    show_default=True,
    help="Training config used when hpo/<experiment>/best_config.json is missing.",
)
@click.option("--max_epochs", type=int, default=None, help="Epoch cap (smoke runs).")
@click.option("--gpus_per_trial", type=float, default=0.25, show_default=True)
def cmd_run(
    stages: str,
    dry_run: bool,
    redo: tuple[str, ...],
    cache: Path,
    splits: Path,
    experiment: str,
    frozen_config: Path,
    max_epochs: int | None,
    gpus_per_trial: float,
) -> None:
    """
    Run the pipeline from the first unfinished stage.

    Parameters
    ----------
    stages : str
        Stages or groups to run.
    dry_run : bool
        Print the commands only.
    redo : tuple[str, ...]
        Finished stages to run again.
    cache : Path
        Events cache.
    splits : Path
        Split manifest.
    experiment : str
        Baseline experiment.
    frozen_config : Path
        Training config of the final stage.
    max_epochs : int | None
        Epoch cap.
    gpus_per_trial : float
        GPU share of an ablation run.

    Raises
    ------
    click.BadParameter
        If the cache is not in ``data/``.
    """
    cache = cache.resolve()
    if cache.parent != DATA_DIR:
        raise click.BadParameter(f"the cache must be in {DATA_DIR}")
    ctx = Context(
        output=OUTPUT_DIR,
        data=DATA_DIR,
        cache=cache,
        experiment=experiment,
        frozen_config=frozen_config,
        max_epochs=max_epochs,
        gpus_per_trial=gpus_per_trial,
        manifest=splits.resolve(),
    )
    selected = select_stages(all_stages(ctx.rows), stages)
    unknown = set(redo) - {stage.name for stage in selected}
    if unknown:
        raise click.BadParameter(f"--redo names stages not selected: {sorted(unknown)}")
    click.echo(f"Output root: {OUTPUT_DIR}; {len(selected)} stages")
    run_stages(selected, ctx, OUTPUT_DIR / "pipeline", dry_run=dry_run, redo=redo)


@cli.command("archive")
@click.option(
    "--label",
    default=time.strftime("%Y-%m-%d"),
    show_default=True,
    help="Folder under archive/.",
)
@click.option("--apply", is_flag=True, help="Move the files (default: list only).")
def cmd_archive(label: str, apply: bool) -> None:
    """
    Move output/, mlflow.db and optuna_study.db to archive/<label>/.

    Nothing is deleted; ``data/`` (caches, splits.json) stays.

    Parameters
    ----------
    label : str
        Archive folder name.
    apply : bool
        Move the files; without it only list them.
    """
    root = Path.cwd()
    moves = archive_moves(root, label)
    for source, destination in moves:
        click.echo(f"{'move' if apply else 'would move'} {source} -> {destination}")
    if apply:
        archive(moves)
        click.echo("Done.")
    else:
        click.echo("Dry run; add --apply to move.")


if __name__ == "__main__":
    cli()
