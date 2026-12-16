"""
Which games an evaluation command analyses: validation, test or out-of-distribution.

Everything chosen on validation (temperature, moment rule, tuned strategy
settings, flow, confidence rule) is read from the ``*_val`` outputs and only
applied to test and ``ood``; the reference games (winners, population,
neighbours) are always the training split of the main cache. Test and ``ood``
outputs are written once: a command refuses to overwrite them without
``--force``.

``ood`` is the amateur SC2GGSet draw, built as test-only shards on the
training vocabulary (``features --transform events --test_only``); the
shards are merged in memory. Amateur games have no series ids, so each game
is its own cluster in the bootstraps.
"""

from __future__ import annotations

import functools
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import click
import numpy as np
import pandas as pd
import torch

from latent_trainer.evaluation.context import (
    EXPERIENCE_EDGES,
    EXPERIENCE_LABELS,
    duration_bucket,
    matchup,
)
from latent_trainer.features.data_utils import load_event_cache
from latent_trainer.features.perception_action_cycle import GAME_LOOPS_PER_SECOND
from latent_trainer.features.preprocess_events import TEST_ONLY_SPLITS
from latent_trainer.features.splits import SplitManifest
from latent_trainer.features.type import EventDataBundle, EventSplit
from latent_trainer.settings import DATA_DIR
from latent_trainer.tracking.mlflow_utils import file_sha256

SPLITS = ("val", "test", "ood")
OOD_GLOB = "cached_dataset_events_sc2ggset_merged_n100000_s42_part*.pt"
RUN_MARKER = "run_info.json"


def split_dir(experiment_dir: Path, name: str, split: str, tag: str = "") -> Path:
    """
    Return an output directory of one evaluation step on one split.

    Parameters
    ----------
    experiment_dir : Path
        ``output/eval/<experiment>``.
    name : str
        Step name, e.g. ``"moments"``.
    split : str
        ``val``, ``test`` or ``ood``.
    tag : str
        Optional run tag, by default "".

    Returns
    -------
    Path
        ``<experiment_dir>/<name>_<split>[_<tag>]``.
    """
    return experiment_dir / (f"{name}_{split}" + (f"_{tag}" if tag else ""))


def frozen_dir(experiment_dir: Path, name: str) -> Path:
    """
    Return the validation output a setting is frozen from.

    Parameters
    ----------
    experiment_dir : Path
        ``output/eval/<experiment>``.
    name : str
        Step name, e.g. ``"calibration"``.

    Returns
    -------
    Path
        ``<experiment_dir>/<name>_val``.
    """
    return split_dir(experiment_dir, name, "val")


def final_checkpoint(results: Path, seed: int | None) -> tuple[int, Path]:
    """
    Return the seed and checkpoint of one final model.

    Parameters
    ----------
    results : Path
        ``final_results.json`` of the experiment.
    seed : int | None
        Seed of the model; None is the served seed.

    Returns
    -------
    tuple[int, Path]
        Seed and checkpoint path.

    Raises
    ------
    click.ClickException
        If no final model has that seed.
    """
    info = json.loads(results.read_text())
    seed = int(info["served"]["seed"]) if seed is None else seed
    for run in info["runs"]:
        if int(run["seed"]) == seed:
            return seed, Path(run["checkpoint"])
    raise click.ClickException(f"no final model with seed {seed} in {results}")


def predictions_path(experiment_dir: Path, split: str, seed: int) -> Path:
    """
    Return where one seed's per-tick predictions of a split are saved.

    Validation ticks are written per seed by ``crosscheck``; test and ``ood``
    by ``test --split``, all seeds in one table.

    Parameters
    ----------
    experiment_dir : Path
        ``output/eval/<experiment>``.
    split : str
        ``val``, ``test`` or ``ood``.
    seed : int
        Model seed.

    Returns
    -------
    Path
        The parquet file.
    """
    if split == "val":
        return experiment_dir / "val" / f"s{seed}" / "ticks.parquet"
    return experiment_dir / split / "predictions.parquet"


def read_predictions(experiment_dir: Path, split: str, seed: int) -> pd.DataFrame:
    """
    Read one seed's per-tick predictions of a split.

    Parameters
    ----------
    experiment_dir : Path
        ``output/eval/<experiment>``.
    split : str
        ``val``, ``test`` or ``ood``.
    seed : int
        Model seed.

    Returns
    -------
    pd.DataFrame
        The predictions of that seed.

    Raises
    ------
    click.ClickException
        If they were not written yet.
    """
    path = predictions_path(experiment_dir, split, seed)
    if not path.exists():
        step = "crosscheck" if split == "val" else f"test --split {split}"
        raise click.ClickException(f"{path} missing; run {step} first.")
    ticks = pd.read_parquet(path)
    if "seed" in ticks.columns:
        ticks = ticks[ticks["seed"] == seed].reset_index(drop=True)
    return ticks


def guard(out_dir: Path, split: str, force: bool, marker: str = RUN_MARKER) -> None:
    """
    Refuse to overwrite a test or ``ood`` output: those splits are run once.

    Parameters
    ----------
    out_dir : Path
        Output directory of the step.
    split : str
        ``val``, ``test`` or ``ood``.
    force : bool
        Overwrite anyway.
    marker : str
        File whose presence means the step ran, by default ``run_info.json``.

    Raises
    ------
    click.ClickException
        If the split is held out, the output exists and ``force`` is not set.
    """
    if split != "val" and (out_dir / marker).exists() and not force:
        raise click.ClickException(
            f"{out_dir} exists: the {split} split is analysed once. "
            "Use --force to redo."
        )


def refuse_held_out(split: str, step: str) -> None:
    """
    Refuse a step that chooses something (tuning, flows, figures) off validation.

    Parameters
    ----------
    split : str
        Requested split.
    step : str
        Command name, for the message.

    Raises
    ------
    click.BadParameter
        If ``split`` is not ``val``.
    """
    if split != "val":
        raise click.BadParameter(
            f"{step} chooses settings, so it runs on validation only",
            param_hint="--split",
        )


def merge_splits(parts: Sequence[EventSplit]) -> EventSplit:
    """
    Concatenate splits, shifting each part's CSR offsets.

    Parameters
    ----------
    parts : Sequence[EventSplit]
        Splits in order.

    Returns
    -------
    EventSplit
        One split holding every replay of every part, in order.
    """
    if len(parts) == 1:
        return parts[0]

    def offsets(name: str, values: str) -> torch.Tensor:
        pieces, shift = [], 0
        for i, part in enumerate(parts):
            off = getattr(part, name)
            pieces.append((off if i == 0 else off[1:]) + shift)
            shift += int(getattr(part, values).shape[0])
        return torch.cat(pieces)

    plain = [
        "stat_values",
        "stat_loops",
        "stat_tick",
        "evt_type",
        "evt_unit",
        "evt_loops",
        "evt_tick",
        "labels",
        "race",
    ]
    fields: dict[str, Any] = {
        name: torch.cat([getattr(part, name) for part in parts]) for name in plain
    }
    fields["stat_offsets"] = offsets("stat_offsets", "stat_values")
    fields["evt_offsets"] = offsets("evt_offsets", "evt_type")
    return EventSplit(**fields)


def ood_paths(parts: Sequence[int] = (), data_dir: Path = DATA_DIR) -> list[Path]:
    """
    Return the amateur shards, optionally only some of them.

    Parameters
    ----------
    parts : Sequence[int]
        Shard numbers to keep; empty keeps all.
    data_dir : Path
        Folder of the caches, by default ``data/``.

    Returns
    -------
    list[Path]
        Shard caches in shard order.

    Raises
    ------
    click.ClickException
        If no shard (or a requested one) is found.
    """
    paths = sorted(data_dir.glob(OOD_GLOB))
    if parts:
        wanted = {f"_part{p:02d}.pt" for p in parts}
        paths = [p for p in paths if any(p.name.endswith(w) for w in wanted)]
        if len(paths) != len(wanted):
            raise click.ClickException(f"shards {sorted(parts)} not all in {data_dir}")
    if not paths:
        raise click.ClickException(f"no {OOD_GLOB} in {data_dir}")
    return paths


def load_ood(
    paths: Sequence[Path], training_sha256: str
) -> tuple[EventSplit, list[str]]:
    """
    Load and merge amateur shards built on the training cache's vocabulary.

    Parameters
    ----------
    paths : Sequence[Path]
        Shard caches.
    training_sha256 : str
        Hash of the cache the model was trained on.

    Returns
    -------
    tuple[EventSplit, list[str]]
        The merged games and their replay ids.

    Raises
    ------
    click.ClickException
        If a shard's sidecar is missing, it was built on another training
        cache, it is not test-only, or replay ids repeat across shards.
    """
    splits, ids = [], []
    for path in paths:
        sidecar = path.with_suffix(".json")
        if not sidecar.exists():
            raise click.ClickException(f"{sidecar} missing")
        reference = json.loads(sidecar.read_text()).get("reference_sha256")
        if reference != training_sha256:
            raise click.ClickException(
                f"{path.name} was built on cache {str(reference)[:12]}, "
                f"the model was trained on {training_sha256[:12]}"
            )
        bundle = load_event_cache(path)
        if bundle.splits_sha256 != TEST_ONLY_SPLITS:
            raise click.ClickException(f"{path.name} is not a test-only cache")
        splits.append(bundle.test)
        ids.extend(bundle.split_ids["test"])
    if len(set(ids)) != len(ids):
        raise click.ClickException("replay ids repeat across the shards")
    return merge_splits(splits), ids


def training_cache_sha(results: Path) -> str:
    """
    Return the sha256 of the cache the final models were trained on.

    ``final_results.json`` records it; runs written before it did fall back
    to ``best_config.json`` (the search's cache, the same file for them).

    Parameters
    ----------
    results : Path
        ``final_results.json``.

    Returns
    -------
    str
        The cache's sha256.
    """
    final = json.loads(results.read_text())
    if "cache_sha256" in final:
        return str(final["cache_sha256"])
    best = json.loads((results.parent / "best_config.json").read_text())
    return str(best["cache_sha256"])


def check_training_data(
    results: Path, cache: Path, splits: Path, bundle: EventDataBundle
) -> str:
    """
    Refuse to evaluate with a cache or manifest other than training's.

    Parameters
    ----------
    results : Path
        ``final_results.json`` (see :func:`training_cache_sha`).
    cache : Path
        Main events cache.
    splits : Path
        Split manifest.
    bundle : EventDataBundle
        The loaded main cache.

    Returns
    -------
    str
        The cache's sha256.

    Raises
    ------
    click.ClickException
        If the cache or the manifest differ from training.
    """
    expected = training_cache_sha(results)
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
    return actual


@dataclass
class SplitData:
    """
    The analysed games of one split and the reference they are read against.

    Parameters
    ----------
    split : str
        ``val``, ``test`` or ``ood``.
    reference : EventDataBundle
        The main (training) cache; its ``train`` split is the reference.
    data : EventSplit
        The analysed games.
    ids : list[str]
        Replay id per analysed game, in order.
    series : dict[str, str]
        Series id per analysed game (the game itself for ``ood``).
    sources : list[str]
        Cache files the analysed games come from.
    """

    split: str
    reference: EventDataBundle
    data: EventSplit
    ids: list[str]
    series: dict[str, str]
    sources: list[str]


def load_split(
    results: Path,
    cache: Path,
    splits: Path,
    split: str,
    ood_parts: Sequence[int] = (),
) -> SplitData:
    """
    Load the main cache (checked against training) and the analysed split.

    Parameters
    ----------
    results : Path
        ``final_results.json`` of the experiment.
    cache : Path
        Main events cache.
    splits : Path
        Split manifest.
    split : str
        ``val``, ``test`` or ``ood``.
    ood_parts : Sequence[int]
        Amateur shards to use; empty uses all.

    Returns
    -------
    SplitData
        Reference and analysed games.
    """
    bundle = load_event_cache(cache)
    cache_sha = check_training_data(results, cache, splits, bundle)
    if split == "ood":
        paths = ood_paths(ood_parts)
        data, ids = load_ood(paths, cache_sha)
        return SplitData(
            split, bundle, data, ids, {i: i for i in ids}, [str(p) for p in paths]
        )
    manifest = SplitManifest.load(splits)
    series = {
        ref.replay_id: ref.series or ref.replay_id for ref in manifest.refs(split)
    }
    return SplitData(
        split,
        bundle,
        getattr(bundle, split),
        list(bundle.split_ids[split]),
        series,
        [str(cache)],
    )


def ood_context(
    data: EventSplit, ids: Sequence[str], race_names: Sequence[str]
) -> pd.DataFrame:
    """
    Build the context of amateur games, in the columns of ``game_context``.

    No player identities are linked to the training games, so every game
    counts as unseen and as its own series. Duration is the last stat tick.

    Parameters
    ----------
    data : EventSplit
        Amateur games.
    ids : Sequence[str]
        Their replay ids.
    race_names : Sequence[str]
        Race names of the cache.

    Returns
    -------
    pd.DataFrame
        One row per game, as ``evaluation.context.game_context``.
    """
    races = data.race.numpy()
    ends = data.stat_offsets[1:].numpy() - 1
    last_loop = data.stat_loops.numpy()[ends]
    rows = [
        {
            "replay_id": replay_id,
            "series": replay_id,
            "matchup": matchup(race_names[races[2 * r]], race_names[races[2 * r + 1]]),
            "duration_s": float(max(last_loop[2 * r], last_loop[2 * r + 1]))
            / GAME_LOOPS_PER_SECOND,
            "seen_players": 0,
            "train_games_min": 0,
            "series_in_train": False,
        }
        for r, replay_id in enumerate(ids)
    ]
    context = pd.DataFrame(rows)
    context["duration_bucket"] = duration_bucket(context["duration_s"])
    context["experience_bucket"] = pd.cut(
        context["train_games_min"],
        bins=list(EXPERIENCE_EDGES),
        labels=list(EXPERIENCE_LABELS),
        right=False,
    )
    context["seen_players"] = context["seen_players"].astype(np.int8)
    return context


def split_options(command: Callable) -> Callable:
    """
    Add ``--split``, ``--ood_parts`` and ``--force`` to a command.

    Parameters
    ----------
    command : Callable
        Click command function taking ``split``, ``ood_parts`` and ``force``.

    Returns
    -------
    Callable
        The decorated command.
    """
    options = [
        click.option(
            "--split",
            type=click.Choice(SPLITS),
            default="val",
            show_default=True,
            help="Games analysed; test and ood use the settings frozen on val.",
        ),
        click.option(
            "--ood_parts",
            type=int,
            multiple=True,
            help="Amateur shards to use (default: all).",
        ),
        click.option("--force", is_flag=True, help="Overwrite a test or ood output."),
    ]
    return functools.reduce(lambda f, option: option(f), reversed(options), command)


def check_sources(info_path: Path, data: SplitData) -> None:
    """
    Refuse to mix outputs built on different games of the same split.

    Moments and latents index games by their position in the analysed split,
    so a later step must load the same cache files (for ``ood``, the same
    shards) as the step that wrote them. Outputs that predate the record are
    accepted.

    Parameters
    ----------
    info_path : Path
        ``run_info.json`` (or latent ``.json``) of the earlier step.
    data : SplitData
        Games this run loaded.

    Raises
    ------
    click.ClickException
        If the earlier step recorded other source files.
    """
    if not info_path.exists():
        return
    recorded = json.loads(info_path.read_text()).get("sources")
    if recorded is None:
        return
    earlier = [Path(s).name for s in recorded]
    now = [Path(s).name for s in data.sources]
    if earlier != now:
        raise click.ClickException(
            f"{info_path} was built from {earlier}, this run loads {now}; "
            "use the same --ood_parts"
        )


def select_split_moments(
    experiment_dir: Path,
    split: str,
    served: int,
    n_samples: int,
    seed: int,
    anchor: str = "end",
    keep_tuning: bool = False,
    moments_path: Path | None = None,
) -> tuple[pd.DataFrame, int, Path]:
    """
    Draw the analysed moments of a split, as every moment step does.

    The tune-event moments are validation games, so they are left out on
    validation only (after the draw, so the draw itself is unchanged).

    Parameters
    ----------
    experiment_dir : Path
        ``output/eval/<experiment>``.
    split : str
        ``val``, ``test`` or ``ood``.
    served : int
        Served model seed.
    n_samples : int
        Moments to draw; 0 keeps all.
    seed : int
        Seed of the draw.
    anchor : str
        ``end`` or ``start``, by default "end".
    keep_tuning : bool
        Keep the tuning moments, by default False.
    moments_path : Path | None
        Moments table; default ``moments_<split>/moments.parquet``.

    Returns
    -------
    tuple[pd.DataFrame, int, Path]
        The moments, how many tuning moments were left out, and the table read.

    Raises
    ------
    click.ClickException
        If the moments table is missing.
    """
    from latent_trainer.paths.compare.tune_event import drop_tuning_moments
    from latent_trainer.paths.moment_paths import select_moments

    path = (
        moments_path or split_dir(experiment_dir, "moments", split) / "moments.parquet"
    )
    if not path.exists():
        raise click.ClickException(
            f"{path} missing; run moments --split {split} first."
        )
    moments = select_moments(
        pd.read_parquet(path), served, n_samples, seed, anchor=anchor
    )
    n_tuning = 0
    if split == "val" and not keep_tuning:
        moments, n_tuning = drop_tuning_moments(
            moments, frozen_dir(experiment_dir, "tune") / "tuning_moments.parquet"
        )
    return moments, n_tuning, path
