"""Five-seed strategy table: the same paths run with every final model."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import click
import numpy as np
import pandas as pd

# Columns that name an analysed sample independently of the model:
SAMPLE_KEYS = (("replay_index", "loser"), ("game", "player", "start_s"))
# run_info keys every seed's run must share (the flow differs by design):
SAME_SETTINGS = (
    "split",
    "sources",
    "config",
    "anchor_min",
    "anchor",
    "moments",
    "n_samples",
    "n_steps",
    "top_k",
    "seed",
    "methods",
)
METRICS = (
    "gain",
    "positive",
    "knn_change",
    "rescored_end",
    "features_changed",
    "error_rate",
)


def seed_run_dir(out_dir: Path, model_seed: int, served: int) -> Path:
    """
    Return the folder of one model seed's run.

    Parameters
    ----------
    out_dir : Path
        Folder of the served seed's run.
    model_seed : int
        Seed of the model that runs the paths.
    served : int
        Served seed.

    Returns
    -------
    Path
        ``out_dir`` for the served seed, else ``<out_dir>_s<seed>``.
    """
    if model_seed == served:
        return out_dir
    return out_dir.with_name(f"{out_dir.name}_s{model_seed}")


def check_flow_seed(flow_checkpoint: Path, results: Path, model_seed: int) -> None:
    """
    Refuse a flow trained on another model's latents.

    Parameters
    ----------
    flow_checkpoint : Path
        Flow checkpoint of ``train-flow-event``.
    results : Path
        ``final_results.json`` of the model that runs the paths.
    model_seed : int
        Seed of that model.

    Raises
    ------
    click.ClickException
        If the flow's ``run_info.json`` is missing or names another model.
    """
    info_path = flow_checkpoint.parent / "run_info.json"
    if not info_path.exists():
        raise click.ClickException(
            f"{info_path} missing; cannot tell which model the flow was trained on"
        )
    info = json.loads(info_path.read_text())
    trained_on = Path(str(info.get("results", "")).replace("\\", "/")).parent.name
    if trained_on != results.parent.name or info.get("seed") != model_seed:
        raise click.ClickException(
            f"the flow {flow_checkpoint} was trained on {trained_on} seed "
            f"{info.get('seed')}, this run uses {results.parent.name} seed "
            f"{model_seed}; train one with train-flow-event --seed {model_seed}"
        )


def check_same_settings(run_infos: Mapping[int, dict], served: int) -> None:
    """
    Refuse seed runs that differ in anything but the model.

    Parameters
    ----------
    run_infos : Mapping[int, dict]
        ``run_info.json`` per model seed.
    served : int
        Served seed (runs written before ``--model_seed`` existed record none).

    Raises
    ------
    click.ClickException
        If a run belongs to another seed, or the runs differ in a setting.
    """
    for seed, info in run_infos.items():
        if int(info.get("model_seed", served)) != seed:
            raise click.ClickException(
                f"the run of seed {seed} records model seed {info.get('model_seed')}"
            )
    seeds = sorted(run_infos)
    first = run_infos[seeds[0]]
    for seed in seeds[1:]:
        info = run_infos[seed]
        differ = [key for key in SAME_SETTINGS if info.get(key) != first.get(key)]
        if bool(info.get("flow_checkpoint")) != bool(first.get("flow_checkpoint")):
            differ.append("flow_checkpoint")
        if differ:
            raise click.ClickException(
                f"seeds {seeds[0]} and {seed} ran with different {differ}"
            )


def seed_metrics(runs: pd.DataFrame) -> pd.DataFrame:
    """
    Summarise one seed's runs per method.

    Parameters
    ----------
    runs : pd.DataFrame
        ``runs.csv`` of ``compare-event`` or ``compare-moments``.

    Returns
    -------
    pd.DataFrame
        One row per method: mean gain, share of positive gains, mean change in
        the distance to the k nearest winners, mean re-scored end P(win),
        median features changed, share of failed runs, and runs.
    """
    rows = []
    for method, group in runs.groupby("method_name", sort=False):
        good = group[group["error"].isna()]
        knn = good["dist_to_knn_win_end"] - good["dist_to_knn_win_start"]
        rows.append(
            {
                "method": method,
                "gain": good["p_win_gain"].mean(),
                "positive": (good["p_win_gain"] > 0).mean(),
                "knn_change": knn.mean(),
                "rescored_end": good["p_win_rescored_end"].mean(),
                "features_changed": good["n_features_changed"].median(),
                "error_rate": 1.0 - len(good) / len(group),
                "n_runs": len(group),
            }
        )
    return pd.DataFrame(rows)


def sample_keys(samples: pd.DataFrame) -> set[tuple]:
    """
    Return the model-independent keys of a run's samples.

    Parameters
    ----------
    samples : pd.DataFrame
        ``samples.csv`` of a run.

    Returns
    -------
    set[tuple]
        One key per sample.

    Raises
    ------
    ValueError
        If the table has none of the known key columns.
    """
    for columns in SAMPLE_KEYS:
        if set(columns) <= set(samples.columns):
            return set(samples[list(columns)].itertuples(index=False, name=None))
    raise ValueError(f"no sample key among {list(samples.columns)}")


def check_paired(samples: Mapping[int, pd.DataFrame]) -> None:
    """
    Refuse seeds that ran on different samples.

    Parameters
    ----------
    samples : Mapping[int, pd.DataFrame]
        ``samples.csv`` per model seed.

    Raises
    ------
    click.ClickException
        If any seed's samples differ from the first seed's.
    """
    seeds = sorted(samples)
    first = sample_keys(samples[seeds[0]])
    for seed in seeds[1:]:
        keys = sample_keys(samples[seed])
        if keys != first:
            raise click.ClickException(
                f"seed {seed} ran on other samples than seed {seeds[0]} "
                f"({len(keys - first)} new, {len(first - keys)} missing); "
                "rerun with the same --seed and --n_samples"
            )


def combine_seeds(per_seed: pd.DataFrame) -> pd.DataFrame:
    """
    Return the mean and spread of each metric over the model seeds.

    Parameters
    ----------
    per_seed : pd.DataFrame
        :func:`seed_metrics` rows with a ``model_seed`` column.

    Returns
    -------
    pd.DataFrame
        One row per method (first-seen order): ``<metric>_mean`` and
        ``<metric>_std`` (sample std; 0 with one seed), and ``n_seeds``.
    """
    rows = []
    for method, group in per_seed.groupby("method", sort=False):
        row: dict[str, object] = {"method": method, "n_seeds": len(group)}
        for metric in METRICS:
            values = group[metric].to_numpy(float)
            row[f"{metric}_mean"] = float(np.mean(values))
            row[f"{metric}_std"] = (
                float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
            )
        rows.append(row)
    return pd.DataFrame(rows)
