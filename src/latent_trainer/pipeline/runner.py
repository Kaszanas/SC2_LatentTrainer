"""Run pipeline stages in order, resuming after the last finished one."""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import click

from latent_trainer.pipeline.stages import ALL_GROUPS, GROUPS, Context, Pending, Stage


def select_stages(stages: Sequence[Stage], names: str) -> list[Stage]:
    """
    Return the requested stages in run order.

    Parameters
    ----------
    stages : Sequence[Stage]
        Every stage.
    names : str
        Comma-separated stage or group names; ``all`` is every group except
        ``held_out``, which runs only when named.

    Returns
    -------
    list[Stage]
        The selected stages.

    Raises
    ------
    click.BadParameter
        If a name is neither a stage nor a group.
    """
    known = {stage.name for stage in stages}
    wanted: set[str] = set()
    for name in (part.strip() for part in names.split(",") if part.strip()):
        if name == "all":
            wanted.update(s.name for s in stages if s.group in ALL_GROUPS)
        elif name in GROUPS:
            wanted.update(s.name for s in stages if s.group == name)
        elif name in known:
            wanted.add(name)
        else:
            raise click.BadParameter(f"unknown stage or group {name!r}")
    return [stage for stage in stages if stage.name in wanted]


def _git_commit() -> str | None:
    try:
        found = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return found.stdout.strip()


def run_stages(
    stages: Sequence[Stage],
    ctx: Context,
    marker_dir: Path,
    dry_run: bool = False,
    redo: Sequence[str] = (),
    echo: Callable[[str], None] = click.echo,
) -> None:
    """
    Run stages in order; a stage with a done-marker is skipped.

    Each stage's commands are printed before they run. A finished stage
    writes ``<marker_dir>/<name>.json`` (commands, git commit, times); a
    failing command stops the run without a marker, so the next run resumes
    at that stage.

    Parameters
    ----------
    stages : Sequence[Stage]
        Stages to run, in order.
    ctx : Context
        Paths and settings.
    marker_dir : Path
        Folder of the done-markers.
    dry_run : bool
        Print the commands only; inputs not produced yet print as pending.
    redo : Sequence[str]
        Stages to run again although they are done.
    echo : Callable[[str], None]
        Output function.

    Raises
    ------
    click.ClickException
        If a stage's input is missing or one of its commands fails.
    """
    for stage in stages:
        marker = marker_dir / f"{stage.name}.json"
        if marker.exists() and stage.name not in redo:
            echo(f"[done] {stage.name}")
            continue
        if stage.present is not None and stage.present(ctx):
            echo(f"[present] {stage.name}: its files exist; not rebuilt")
            continue
        try:
            steps = stage.build(ctx)
        except Pending as missing:
            if dry_run:
                echo(f"[{stage.name}] <pending: {missing}>")
                continue
            raise click.ClickException(f"{stage.name} needs {missing}") from None
        echo(f"[{stage.name}] {len(steps)} command(s)")
        started = time.time()
        for step in steps:
            echo(f"  {step.text()}")
            if dry_run:
                continue
            try:
                step.execute()
            except subprocess.CalledProcessError as failed:
                raise click.ClickException(
                    f"{stage.name} failed (exit {failed.returncode}) at:\n  "
                    f"{step.text()}\nFix it and rerun; finished stages are skipped."
                ) from None
        if dry_run:
            continue
        marker_dir.mkdir(parents=True, exist_ok=True)
        marker.write_text(
            json.dumps(
                {
                    "stage": stage.name,
                    "group": stage.group,
                    "commands": [step.text() for step in steps],
                    "git_commit": _git_commit(),
                    "started": time.strftime(
                        "%Y-%m-%dT%H:%M:%S", time.localtime(started)
                    ),
                    "finished": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "seconds": round(time.time() - started, 1),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        echo(f"[done] {stage.name} in {time.time() - started:.0f} s")


ARCHIVED = ("output", "mlflow.db", "optuna_study.db")


def archive_moves(root: Path, label: str) -> list[tuple[Path, Path]]:
    """
    Return what ``archive`` moves: the outputs and both databases.

    Parameters
    ----------
    root : Path
        Repository root.
    label : str
        Archive folder name under ``archive/``.

    Returns
    -------
    list[tuple[Path, Path]]
        (source, destination) of every existing item.

    Raises
    ------
    click.ClickException
        If the archive folder exists already.
    """
    target = root / "archive" / label
    if target.exists():
        raise click.ClickException(f"{target} exists; choose another --label")
    return [(root / name, target / name) for name in ARCHIVED if (root / name).exists()]


def archive(moves: Sequence[tuple[Path, Path]]) -> None:
    """
    Move every item; nothing is deleted.

    Parameters
    ----------
    moves : Sequence[tuple[Path, Path]]
        (source, destination) pairs from :func:`archive_moves`.
    """
    for source, destination in moves:
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source), str(destination))
