"""
Rename or delete everything one event-model experiment left behind.

An experiment named ``NAME`` writes:

* folders ``output/hpo/NAME``, ``output/checkpoints/NAME``,
  ``output/eval/NAME`` and ``output/ray_results/NAME_<stage>[...]``;
* the MLflow experiment ``NAME`` (in ``mlflow.db``);
* the Optuna study ``NAME_search`` (in ``optuna_study.db``).

Renaming moves all of them to ``NEW`` and rewrites the checkpoint paths stored
in the JSON files of the hpo and eval folders, so the evaluation commands keep
working on the renamed experiment. Deleting removes them for good (MLflow runs
are purged with ``mlflow gc``). Without ``--apply`` the script only prints
what it would do.

Usage:
    uv run --extra cuda python scripts/archive_experiment.py event_v1 --rename event_v1_bidir
    uv run --extra cuda python scripts/archive_experiment.py event_v1 --rename event_v1_bidir --apply
    uv run --extra cuda python scripts/archive_experiment.py event_v1_bidir --delete --apply
"""

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

import optuna
from mlflow import MlflowClient

from latent_trainer.settings import DEFAULT_MLFLOW_URI, OUTPUT_DIR

OPTUNA_DB = f"sqlite:///{Path('optuna_study.db').resolve().as_posix()}"
STAGES = ("search", "confirm", "final")


def experiment_folders(name: str) -> list[Path]:
    """
    Return the existing output folders of an experiment.

    Parameters
    ----------
    name : str
        Experiment name.

    Returns
    -------
    list[Path]
        hpo, checkpoint, eval and Ray result folders that exist.
    """
    folders = [OUTPUT_DIR / kind / name for kind in ("hpo", "checkpoints", "eval")]
    # Ray folders are "<name>_<stage>" with an optional resume suffix; the
    # stage list keeps "event_v1" from matching "event_v1_bidir_search".
    pattern = re.compile(rf"^{re.escape(name)}_({'|'.join(STAGES)})(_.*)?$")
    ray_root = OUTPUT_DIR / "ray_results"
    if ray_root.exists():
        folders += sorted(p for p in ray_root.iterdir() if pattern.match(p.name))
    return [folder for folder in folders if folder.exists()]


def renamed(folder: Path, name: str, new: str) -> Path:
    """
    Return a folder's path after renaming the experiment.

    Parameters
    ----------
    folder : Path
        Folder of experiment ``name``.
    name : str
        Current experiment name.
    new : str
        New experiment name.

    Returns
    -------
    Path
        The same folder with the experiment prefix replaced.
    """
    return folder.with_name(new + folder.name[len(name) :])


def rewrite_paths(root: Path, name: str, new: str, apply: bool) -> None:
    """
    Point the checkpoint paths stored in a folder's JSON files to the new name.

    Parameters
    ----------
    root : Path
        Folder to scan (recursively).
    name : str
        Current experiment name.
    new : str
        New experiment name.
    apply : bool
        Write the files; otherwise only report them.
    """
    # Paths are stored with escaped Windows separators or forward slashes.
    pattern = re.compile(rf"(checkpoints(?:\\\\|/)){re.escape(name)}(?=\\\\|/)")
    for path in sorted(root.rglob("*.json")):
        text = path.read_text()
        updated, count = pattern.subn(lambda m: m.group(1) + new, text)
        if count:
            print(f"  rewrite {count} checkpoint path(s) in {path}")
            if apply:
                path.write_text(updated)


def main() -> int:
    """
    Run the command line.

    Returns
    -------
    int
        Exit status.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("name", help="Experiment to rename or delete.")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--rename", metavar="NEW", help="New experiment name.")
    action.add_argument("--delete", action="store_true", help="Delete for good.")
    parser.add_argument("--apply", action="store_true", help="Do it (default: dry run).")
    args = parser.parse_args()
    name, new, apply = args.name, args.rename, args.apply

    client = MlflowClient(DEFAULT_MLFLOW_URI)
    experiment = client.get_experiment_by_name(name)
    studies = [
        s.study_name
        for s in optuna.get_all_study_summaries(OPTUNA_DB)
        if s.study_name == f"{name}_search"
    ]
    folders = experiment_folders(name)

    if new is not None:
        clashes = experiment_folders(new)
        if clashes or client.get_experiment_by_name(new) is not None:
            print(f"'{new}' already exists: {clashes or 'MLflow experiment'}")
            return 1

    print(("Applying" if apply else "Dry run") + f": {name}")
    for folder in folders:
        if new is not None:
            target = renamed(folder, name, new)
            print(f"  move {folder} -> {target}")
            if apply:
                folder.rename(target)
            if folder.parent.name in ("hpo", "eval"):
                rewrite_paths(target if apply else folder, name, new, apply)
        else:
            print(f"  delete {folder}")
            if apply:
                shutil.rmtree(folder)

    if experiment is not None:
        if new is not None:
            print(f"  MLflow: rename experiment {experiment.experiment_id} to {new}")
            if apply:
                client.rename_experiment(experiment.experiment_id, new)
        else:
            print(f"  MLflow: delete and purge experiment {experiment.experiment_id}")
            if apply:
                client.delete_experiment(experiment.experiment_id)
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "mlflow",
                        "gc",
                        "--backend-store-uri",
                        DEFAULT_MLFLOW_URI,
                        # Needed with --experiment-ids by recent MLflow.
                        "--tracking-uri",
                        DEFAULT_MLFLOW_URI,
                        "--experiment-ids",
                        experiment.experiment_id,
                    ],
                    check=True,
                )

    for study in studies:
        if new is not None:
            target = f"{new}_search"
            print(f"  Optuna: copy study {study} -> {target}, then delete {study}")
            if apply:
                optuna.copy_study(
                    from_study_name=study,
                    from_storage=OPTUNA_DB,
                    to_storage=OPTUNA_DB,
                    to_study_name=target,
                )
        else:
            print(f"  Optuna: delete study {study}")
        if apply:
            optuna.delete_study(study_name=study, storage=OPTUNA_DB)

    if not apply:
        print("Nothing changed; add --apply to do it.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
