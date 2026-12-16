"""
Build the ``events`` cache: ragged per-player event streams for the sequence model.

Split membership comes from ``splits.json`` via ``extract_with_manifest``, which
also guarantees index-ordered rows.  The unit vocabulary is the sorted set of
names seen in the *training* split, built after extraction, so ids never depend
on worker scheduling and nothing about val/test leaks into it; names first seen
outside train map to ``<UNK>``, exactly as unseen names will at serving time.
"""

from __future__ import annotations

import logging
import os
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from latent_trainer.features.event_transform import (
    EVENT_TYPE_NAMES,
    N_STAT_CHANNELS,
    RACE_NAMES,
    RESERVED_UNIT_TOKENS,
    STAT_CHANNEL_NAMES,
    TICK_INTERVAL_LOOPS,
    UNK_UNIT_TOKEN,
    ReplayEventSample,
    event_transform,
)
from latent_trainer.features.extraction import (
    _log_errors,
    extract_ordered,
    extract_with_manifest,
    load_source_dataset,
)
from latent_trainer.features.splits import SPLIT_NAMES
from latent_trainer.features.type import EventCacheFileSpec
from latent_trainer.settings import DATA_DIR

logger = logging.getLogger(__name__)

TRANSFORM_NAME = "events"


def build_unit_vocab(train_samples: list[ReplayEventSample]) -> list[str]:
    """
    Union the training replays' local vocabularies into one sorted vocabulary.

    Only the training split is used, so the vocabulary carries no information
    about val/test. Sorting makes ids independent of worker scheduling and
    sample order; the reserved tokens stay first so id 0 is always padding and
    id 1 is ``<UNK>``.

    Parameters
    ----------
    train_samples : list[ReplayEventSample]
        The training split's extracted samples.

    Returns
    -------
    list[str]
        ``["<PAD>", "<UNK>", *sorted(names)]``.
    """
    names: set[str] = set()
    for sample in train_samples:
        names.update(sample.local_vocab)

    return [*RESERVED_UNIT_TOKENS, *sorted(names)]


def unseen_unit_counts(
    samples: list[ReplayEventSample], unit_vocab: list[str]
) -> Counter[str]:
    """
    Count the events whose unit/upgrade name is not in the vocabulary.

    These are the events :func:`_flatten_split` maps to ``<UNK>``; the cache
    keeps only the id, so this is where their names can still be reported.

    Parameters
    ----------
    samples : list[ReplayEventSample]
        A split's samples.
    unit_vocab : list[str]
        The global (training) vocabulary.

    Returns
    -------
    Counter[str]
        Events per unseen name.
    """
    known = set(unit_vocab)
    counts: Counter[str] = Counter()
    for sample in samples:
        for player in sample.players:
            for local_id in player.evt_unit_local.tolist():
                name = sample.local_vocab[local_id]
                if name not in known:
                    counts[name] += 1
    return counts


def _flatten_split(
    samples: list[ReplayEventSample],
    unit_vocab: list[str],
) -> dict[str, torch.Tensor]:
    """
    Concatenate a split's streams into flat arrays plus CSR-style offsets.

    Parameters
    ----------
    samples : list[ReplayEventSample]
        The split's samples, in manifest order.
    unit_vocab : list[str]
        Global vocabulary used to remap each replay's local unit ids; names not
        in it map to ``<UNK>``.

    Returns
    -------
    dict[str, torch.Tensor]
        The eleven per-split fields of :class:`EventCacheFileSpec`, unprefixed.
    """
    global_id = {name: index for index, name in enumerate(unit_vocab)}
    unk_id = global_id[UNK_UNIT_TOKEN]
    race: list[int] = []

    stat_values: list[np.ndarray] = []
    stat_loops: list[np.ndarray] = []
    stat_tick: list[np.ndarray] = []
    stat_offsets: list[int] = [0]

    evt_type: list[np.ndarray] = []
    evt_unit: list[np.ndarray] = []
    evt_loops: list[np.ndarray] = []
    evt_tick: list[np.ndarray] = []
    evt_offsets: list[int] = [0]

    labels: list[int] = []

    for sample in samples:
        # Local -> global id remap, one small lookup table per replay.
        local_to_global = np.asarray(
            [global_id.get(name, unk_id) for name in sample.local_vocab],
            dtype=np.int64,
        )

        for player in sample.players:
            race.append(player.race)
            stat_values.append(player.stat_values)
            stat_loops.append(player.stat_loops)
            stat_tick.append(player.stat_tick)
            stat_offsets.append(stat_offsets[-1] + player.stat_values.shape[0])

            evt_type.append(player.evt_type)
            evt_unit.append(
                local_to_global[player.evt_unit_local]
                if player.evt_unit_local.size
                else np.empty(0, dtype=np.int64)
            )
            evt_loops.append(player.evt_loops)
            evt_tick.append(player.evt_tick)
            evt_offsets.append(evt_offsets[-1] + player.evt_type.shape[0])

        labels.append(sample.label)

    def _cat(arrays: list[np.ndarray], dtype: torch.dtype) -> torch.Tensor:
        if not arrays:
            return torch.empty(0, dtype=dtype)
        values = np.concatenate(arrays)
        # Range check: a narrowing cast would wrap silently.
        info = torch.iinfo(dtype)
        if values.size and (values.min() < info.min or values.max() > info.max):
            raise OverflowError(
                f"values in [{values.min()}, {values.max()}] do not fit {dtype}"
            )
        return torch.from_numpy(values).to(dtype)

    empty_stats = torch.empty((0, N_STAT_CHANNELS), dtype=torch.float32)

    return {
        "stat_values": (
            torch.from_numpy(np.concatenate(stat_values)).float()
            if stat_values
            else empty_stats
        ),
        "stat_loops": _cat(stat_loops, torch.int32),
        "stat_tick": _cat(stat_tick, torch.int32),
        "stat_offsets": torch.tensor(stat_offsets, dtype=torch.int64),
        "evt_type": _cat(evt_type, torch.int8),
        "evt_unit": _cat(evt_unit, torch.int16),
        "evt_loops": _cat(evt_loops, torch.int32),
        "evt_tick": _cat(evt_tick, torch.int32),
        "evt_offsets": torch.tensor(evt_offsets, dtype=torch.int64),
        "labels": torch.tensor(labels, dtype=torch.int64),
        "race": torch.tensor(race, dtype=torch.int8),
    }


def preprocess_event_dataset(
    single_json_dataset_path: Path | str,
    splits_path: Path | str,
    create_splits: bool = False,
    output_directory: Path | str = DATA_DIR,
    n_workers: int = 8,
    chunk_size: int = 64,
    n_samples: int = 0,
    seed: int = 42,
) -> None:
    """
    Extract event streams for every manifest replay and cache them ragged.

    Writes ``cached_dataset_events[_<n>].pt`` to ``output_directory``.

    Parameters
    ----------
    single_json_dataset_path : Path | str
        Path to the single-JSON SC2EGSet file.
    splits_path : Path | str
        Location of ``splits.json``.
    create_splits : bool
        Create the manifest from the replays this run keeps, by default False.
    output_directory : Path | str
        Directory for the cache file, by default ``DATA_DIR``.
    n_workers : int
        Worker processes, by default 8.
    chunk_size : int
        Replays per worker task, by default 64.
    n_samples : int
        If > 0, extract a seeded subset, by default 0.
    seed : int
        Seed for split creation and sampling, by default 42.
    """
    logger.info(
        f"SC2EGSet event-stream extraction: n_workers={n_workers}, "
        f"chunk_size={chunk_size}, n_samples={n_samples}"
    )

    result = extract_with_manifest(
        load_source_dataset(single_json_dataset_path),
        event_transform,
        transform_name=TRANSFORM_NAME,
        dataset_file=Path(single_json_dataset_path).name,
        splits_path=Path(splits_path),
        create_splits=create_splits,
        n_samples=n_samples,
        seed=seed,
        n_workers=n_workers,
        chunk_size=chunk_size,
    )
    samples: dict[str, list[ReplayEventSample]] = result.outputs

    unit_vocab = build_unit_vocab(samples["train"])
    logger.info(
        f"  Unit vocabulary (train only): {len(unit_vocab)} entries (incl. 2 reserved)"
    )

    flattened = {
        split: _flatten_split(samples[split], unit_vocab) for split in SPLIT_NAMES
    }
    unk_id = unit_vocab.index(UNK_UNIT_TOKEN)
    for split in ("val", "test"):
        evt_unit = flattened[split]["evt_unit"]
        n_unk = int((evt_unit == unk_id).sum())
        logger.info(f"  {split} events mapped to <UNK>: {n_unk:,} of {len(evt_unit):,}")
        for name, count in unseen_unit_counts(samples[split], unit_vocab).most_common():
            logger.info(f"    {name}: {count:,}")
    spec_fields = {
        f"{split}_{name}": tensor
        for split, streams in flattened.items()
        for name, tensor in streams.items()
    }

    manifest = result.manifest
    file_spec = EventCacheFileSpec(
        **spec_fields,
        stat_channel_names=list(STAT_CHANNEL_NAMES),
        race_names=list(RACE_NAMES),
        unit_vocab=unit_vocab,
        event_type_names=list(EVENT_TYPE_NAMES),
        tick_interval_loops=TICK_INTERVAL_LOOPS,
        transform=TRANSFORM_NAME,
        train_ids=manifest.ids("train"),
        val_ids=manifest.ids("val"),
        test_ids=manifest.ids("test"),
        splits_sha256=manifest.sha256(),
    )

    os.makedirs(output_directory, exist_ok=True)
    suffix = f"_{n_samples}" if n_samples > 0 else ""
    path_to_save = (
        Path(output_directory) / f"cached_dataset_{TRANSFORM_NAME}{suffix}.pt"
    )
    torch.save(asdict(file_spec), path_to_save)

    file_size_mb = os.path.getsize(path_to_save) / (1024 * 1024)
    n_ticks = int(flattened["train"]["stat_offsets"][-1])
    n_events = int(flattened["train"]["evt_offsets"][-1])

    logger.info("=" * 60)
    logger.info("Event-stream pre-processing complete!")
    for split in SPLIT_NAMES:
        logger.info(f"  {split:<6} replays:   {len(samples[split])}")
    logger.info(f"  Skipped / errors: {result.n_skipped} / {result.n_errors}")
    logger.info(
        f"  Train stat ticks: {n_ticks:,} over {2 * len(samples['train']):,} streams"
    )
    logger.info(f"  Train events:     {n_events:,}")
    logger.info(f"  Unit vocabulary:  {len(unit_vocab)}")
    logger.info(f"  Splits sha256:    {manifest.sha256()}")
    logger.info(f"  Cache file:       {path_to_save} ({file_size_mb:.1f} MB)")
    logger.info("=" * 60)


# Marker stored as ``splits_sha256`` of a test-only cache (no manifest).
TEST_ONLY_SPLITS = "test-only"


def build_test_only_cache(
    samples: list[ReplayEventSample],
    replay_ids: list[str],
    reference: dict,
) -> tuple[EventCacheFileSpec, Counter]:
    """
    Build a test-only cache on the vocabulary of a reference (training) cache.

    A model trained on the reference cache can only read this cache if unit
    ids, channels, event types and races mean the same in both, so the unit
    vocabulary is taken from the reference and the rest must match. Names the
    reference never saw map to ``<UNK>``, as at serving time.

    Parameters
    ----------
    samples : list[ReplayEventSample]
        Extracted replays, in source order.
    replay_ids : list[str]
        Stable id of each replay.
    reference : dict
        The reference cache as saved (``EventCacheFileSpec`` fields).

    Returns
    -------
    tuple[EventCacheFileSpec, Counter]
        The cache (everything in ``test``, empty ``train``/``val``) and the
        event counts of unit names outside the vocabulary.

    Raises
    ------
    ValueError
        If the reference's channels, event types, races or tick differ from
        this extractor's, ids repeat, or a replay is also in the reference.
    """
    expected = {
        "stat_channel_names": list(STAT_CHANNEL_NAMES),
        "event_type_names": list(EVENT_TYPE_NAMES),
        "race_names": list(RACE_NAMES),
        "tick_interval_loops": TICK_INTERVAL_LOOPS,
    }
    for key, value in expected.items():
        if reference[key] != value:
            raise ValueError(f"reference cache {key} differs from this extractor's")
    if len(set(replay_ids)) != len(replay_ids):
        raise ValueError("replay ids repeat")
    known = {
        replay_id
        for split in SPLIT_NAMES
        for replay_id in reference.get(f"{split}_ids", [])
    }
    shared = known.intersection(replay_ids)
    if shared:
        raise ValueError(
            f"{len(shared)} replays are also in the reference cache, "
            f"e.g. {sorted(shared)[0]}"
        )
    unit_vocab = list(reference["unit_vocab"])
    flattened = {
        "train": _flatten_split([], unit_vocab),
        "val": _flatten_split([], unit_vocab),
        "test": _flatten_split(samples, unit_vocab),
    }
    spec = EventCacheFileSpec(
        **{
            f"{split}_{name}": tensor
            for split, streams in flattened.items()
            for name, tensor in streams.items()
        },
        stat_channel_names=list(STAT_CHANNEL_NAMES),
        race_names=list(RACE_NAMES),
        unit_vocab=unit_vocab,
        event_type_names=list(EVENT_TYPE_NAMES),
        tick_interval_loops=TICK_INTERVAL_LOOPS,
        transform=TRANSFORM_NAME,
        train_ids=[],
        val_ids=[],
        test_ids=list(replay_ids),
        splits_sha256=TEST_ONLY_SPLITS,
    )
    return spec, unseen_unit_counts(samples, unit_vocab)


def sample_indices(n_total: int, n_samples: int, seed: int) -> np.ndarray:
    """
    Pick source indices for a test-only cache.

    Parameters
    ----------
    n_total : int
        Replays in the source file.
    n_samples : int
        Replays to draw; 0 (or at least ``n_total``) takes all.
    seed : int
        Seed of the draw.

    Returns
    -------
    np.ndarray
        Sorted indices (sorted, so the file is read front to back).
    """
    if n_samples <= 0 or n_samples >= n_total:
        return np.arange(n_total)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n_total, n_samples, replace=False))


def shard_bounds(n: int, shard_size: int) -> list[tuple[int, int]]:
    """
    Split ``range(n)`` into consecutive shards.

    Parameters
    ----------
    n : int
        Items.
    shard_size : int
        Items per shard; 0 keeps one shard.

    Returns
    -------
    list[tuple[int, int]]
        ``(start, stop)`` of each shard.
    """
    if shard_size <= 0 or n <= shard_size:
        return [(0, n)]
    return [(i, min(i + shard_size, n)) for i in range(0, n, shard_size)]


def preprocess_event_dataset_test_only(
    single_json_dataset_path: Path | str,
    reference_cache: Path | str,
    output_directory: Path | str = DATA_DIR,
    n_workers: int = 8,
    chunk_size: int = 64,
    n_samples: int = 0,
    seed: int = 42,
    shard_size: int = 0,
) -> list[Path]:
    """
    Extract replays of an independent dataset into test-only cache shards.

    For out-of-distribution evaluation (e.g. amateur SC2GGSet games): no
    manifest, every kept replay in ``test``, the unit vocabulary of the
    reference (training) cache. Skipped and failed replays are counted, not
    fatal. Each shard is ``cached_dataset_events_<stem>[_n<n>_s<seed>]
    [_part<i>].pt`` with a ``.json`` sidecar (counts, the drawn source
    indices, the reference's sha256); a shard already on disk is skipped, so
    an interrupted run resumes.

    Parameters
    ----------
    single_json_dataset_path : Path | str
        Single-JSON or JSONL replay file.
    reference_cache : Path | str
        The ``events`` cache the model was trained on.
    output_directory : Path | str
        Directory for the cache files, by default ``DATA_DIR``.
    n_workers : int
        Worker processes, by default 8.
    chunk_size : int
        Replays per worker task, by default 64.
    n_samples : int
        Replays to draw (seeded); 0 takes all, by default 0.
    seed : int
        Seed of the draw, by default 42.
    shard_size : int
        Drawn replays per shard; 0 writes one file, by default 0.

    Returns
    -------
    list[Path]
        The shard files, written now or found on disk.
    """
    import json

    from latent_trainer.tracking.mlflow_utils import file_sha256

    source = Path(single_json_dataset_path)
    logger.info(f"Test-only event extraction from {source}")
    dataset = load_source_dataset(source)
    indices = sample_indices(len(dataset), n_samples, seed)
    bounds = shard_bounds(len(indices), shard_size)
    stem = f"cached_dataset_{TRANSFORM_NAME}_{source.stem}"
    if n_samples > 0:
        stem += f"_n{len(indices)}_s{seed}"
    logger.info(
        f"  {len(indices):,} of {len(dataset):,} replays in {len(bounds)} shard(s)"
    )
    os.makedirs(output_directory, exist_ok=True)
    reference = torch.load(str(reference_cache), weights_only=False, mmap=True)
    reference_sha = file_sha256(Path(reference_cache))

    paths = []
    for part, (lo, hi) in enumerate(bounds):
        name = stem if len(bounds) == 1 else f"{stem}_part{part:02d}"
        path_to_save = Path(output_directory) / f"{name}.pt"
        paths.append(path_to_save)
        if path_to_save.exists() and path_to_save.with_suffix(".json").exists():
            logger.info(f"  Shard {part}: {path_to_save.name} exists, skipped")
            continue
        shard = indices[lo:hi].tolist()
        records = extract_ordered(
            dataset,
            shard,
            event_transform,
            n_workers=n_workers,
            chunk_size=chunk_size,
            desc=f"extract shard {part + 1}/{len(bounds)}",
        )
        _log_errors(records)
        kept = [record for record in records if record.kept]
        spec, unseen = build_test_only_cache(
            [record.output for record in kept],
            [str(record.replay_id) for record in kept],
            reference,
        )
        n_events = int(spec.test_evt_unit.numel())
        n_unk = sum(unseen.values())
        logger.info(
            f"  Shard {part}: kept {len(kept)} of {len(records)}; "
            f"<UNK> {n_unk:,} of {n_events:,} events"
        )
        torch.save(asdict(spec), path_to_save)
        # Sidecar last: a shard counts as done only once both files exist.
        path_to_save.with_suffix(".json").write_text(
            json.dumps(
                {
                    "source": str(source),
                    "n_source_total": len(dataset),
                    "n_samples": n_samples,
                    "seed": seed,
                    "part": part,
                    "n_parts": len(bounds),
                    "n_drawn": len(records),
                    "n_kept": len(kept),
                    "n_skipped": sum(record.skipped for record in records),
                    "n_errors": sum(record.error is not None for record in records),
                    "unk_events": n_unk,
                    "events": n_events,
                    "unseen_units": dict(unseen.most_common()),
                    "source_indices": shard,
                    "reference_cache": str(reference_cache),
                    "reference_sha256": reference_sha,
                },
                indent=2,
            )
        )
    logger.info("=" * 60)
    logger.info("Test-only event pre-processing complete!")
    for path in paths:
        logger.info(f"  {path}")
    logger.info("=" * 60)
    return paths
