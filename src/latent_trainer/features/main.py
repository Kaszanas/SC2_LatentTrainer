"""CLI entry point for building the feature caches."""

import functools
import logging
from pathlib import Path
from typing import Callable

import click
import lightning as pl

from latent_trainer.features.event_transform import event_transform
from latent_trainer.features.preprocess_dataset import (
    TransformEnumFunction,
    preprocess_dataset,
    preprocess_dataset_test_only,
)
from latent_trainer.features.preprocess_events import (
    preprocess_event_dataset,
    preprocess_event_dataset_test_only,
)
from latent_trainer.features.rich_transform import ALL_FEATURE_BLOCKS, rich_transform
from latent_trainer.settings import DATA_DIR, LOGGING_FORMAT, SEED


@click.command(
    help="Pre-process the SC2_Dataset in a JSON format and cache transformed tensors to disk."
)
@click.option(
    "--transform",
    type=TransformEnumFunction(["rich", "averaged_economy", "granular", "events"]),
    default="rich",
    show_default=True,
    help=(
        "Transform to use: 'rich' (temporal+meta, 196 features/player), "
        "'averaged_economy' (averaged economy, 39 features/player), "
        "'granular' (20 x 5%-of-game bins + meta, 781 features/player -- "
        "for leakage-localization sweeps; slice the cache at training time "
        "instead of reprocessing per sweep point), or "
        "'events' (raw PlayerStats + UnitBorn/UnitInit/UnitDied/Upgrade "
        "streams at full 7.1s temporal resolution, cached ragged for the "
        "sequence pipeline -- no binning, no aggregation)."
    ),
)
@click.option(
    "--single_json_dataset_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path, resolve_path=True),
    default=Path("H:/sc2egset_merged/sc2egset_merged.json").resolve(),
    help="Path to the single JSON dataset file.",
)
@click.option(
    "--n_workers",
    type=int,
    default=24,
    show_default=True,
    help="Number of parallel workers for processing replays.",
)
@click.option(
    "--n_samples",
    type=int,
    default=0,
    show_default=True,
    help="Total games to randomly sample before processing. 0 = use all.",
)
@click.option(
    "--seed",
    type=int,
    default=42,
    show_default=True,
    help="Random seed for reproducible sampling.",
)
@click.option(
    "--splits_path",
    type=click.Path(dir_okay=False, path_type=Path, resolve_path=True),
    default=(DATA_DIR / "splits.json").resolve(),
    show_default=True,
    help="Train/val/test split manifest shared by every cache.",
)
@click.option(
    "--create_splits",
    is_flag=True,
    default=False,
    help=(
        "Create the split manifest from the replays this run keeps (seeded random "
        "80/10/10). Refuses to overwrite an existing manifest."
    ),
)
@click.option(
    "--test_only",
    is_flag=True,
    default=False,
    help=(
        "Extract a test-only dataset. Pools all split indices, samples n_samples from "
        "the full pool, and stores everything in test_features/test_labels with empty "
        "train/val. Output: cached_dataset_<transform>_test_<n>.pt. "
        "Use this for path-charting evaluation on an independent dataset. "
        "With '--transform events': every replay is kept, on --reference_cache's "
        "unit vocabulary; output cached_dataset_events_<source stem>.pt."
    ),
)
@click.option(
    "--reference_cache",
    type=click.Path(dir_okay=False, path_type=Path, resolve_path=True),
    default=(DATA_DIR / "cached_dataset_events.pt").resolve(),
    show_default=True,
    help=(
        "With '--transform events --test_only': the events cache the model was "
        "trained on; its unit vocabulary is reused and its replays are excluded."
    ),
)
@click.option(
    "--shard_size",
    type=int,
    default=10_000,
    show_default=True,
    help="With '--transform events --test_only': drawn replays per cache shard.",
)
@click.option(
    "--feature_blocks",
    default=None,
    help=(
        "Comma-separated subset of the 'rich' transform's feature blocks to include: "
        f"{','.join(ALL_FEATURE_BLOCKS)}. Only applies to '--transform rich'. "
        "Default (omit this flag): all blocks, i.e. unchanged 196-feature/player output. "
        "Use e.g. 'early,mid,meta' to drop the leakage-prone final/late/econDelta blocks "
        "for a leakage-audit cache; the output filename gets a matching suffix."
    ),
)
def main(
    transform: Callable,
    single_json_dataset_path: Path,
    n_workers: int,
    n_samples: int,
    seed: int,
    splits_path: Path,
    create_splits: bool,
    test_only: bool,
    reference_cache: Path,
    shard_size: int,
    feature_blocks: str | None,
) -> None:
    """
    Pre-process the single-JSON SC2EGSet dataset and cache the transformed tensors.

    Parameters
    ----------
    transform : Callable
        Transform selected by ``--transform``: ``rich``, ``averaged_economy``,
        ``granular`` or ``events``.
    single_json_dataset_path : Path
        Path to the single-JSON dataset file.
    n_workers : int
        Parallel worker processes.
    n_samples : int
        Number of replays to sample; 0 uses all.
    seed : int
        Seed for split creation and sampling.
    splits_path : Path
        Split manifest shared by every cache.
    create_splits : bool
        Create the split manifest from the replays this run keeps.
    test_only : bool
        Build a test-only cache from all replays.
    reference_cache : Path
        Training ``events`` cache whose vocabulary a test-only ``events``
        cache reuses.
    shard_size : int
        Drawn replays per test-only ``events`` cache shard.
    feature_blocks : str | None
        Comma-separated subset of ``rich`` feature blocks; None keeps all.

    Raises
    ------
    click.BadParameter
        If an option does not apply to the chosen transform or mode, or a feature
        block is unknown.
    """
    transform_name = TransformEnumFunction._TRANSFORM_NAMES[transform]

    if feature_blocks is not None:
        if transform is not rich_transform:
            raise click.BadParameter(
                "--feature_blocks only applies to '--transform rich'."
            )
        blocks = tuple(b.strip() for b in feature_blocks.split(","))
        unknown = set(blocks) - set(ALL_FEATURE_BLOCKS)
        if unknown:
            raise click.BadParameter(
                f"Unknown feature block(s) {sorted(unknown)}; "
                f"valid blocks: {ALL_FEATURE_BLOCKS}"
            )
        transform = functools.partial(rich_transform, feature_blocks=blocks)
        transform_name = f"{transform_name}_{'-'.join(blocks)}"

    logging.basicConfig(
        level=logging.INFO,
        format=LOGGING_FORMAT,
    )

    pl.seed_everything(SEED)

    # The event transform is ragged (a variable number of stat ticks and events
    # per player), so it cannot go through the dense `torch.stack` assembly the
    # other three transforms share. It has its own entrypoint and its own cache
    # layout; --feature_blocks does not apply to it.
    if transform is event_transform:
        if test_only:
            if create_splits:
                raise click.BadParameter(
                    "--create_splits does not apply to an events --test_only cache."
                )
            if not reference_cache.exists():
                raise click.BadParameter(f"{reference_cache} does not exist.")
            preprocess_event_dataset_test_only(
                single_json_dataset_path=single_json_dataset_path,
                reference_cache=reference_cache,
                output_directory=DATA_DIR,
                n_workers=n_workers,
                n_samples=n_samples,
                seed=seed,
                shard_size=shard_size,
            )
            return
        preprocess_event_dataset(
            output_directory=DATA_DIR,
            single_json_dataset_path=single_json_dataset_path,
            splits_path=splits_path,
            create_splits=create_splits,
            n_workers=n_workers,
            n_samples=n_samples,
            seed=seed,
        )
        return

    # Deliberately unguarded. This used to sit inside a bare `except Exception`
    # that logged and then exited 0, so a preprocessing run that produced
    # nothing at all still looked successful -- which is exactly how a NameError
    # in the --test_only path survived unnoticed for every transform. A failure
    # here should fail the command.
    if test_only:
        if create_splits:
            raise click.BadParameter("--create_splits does not apply to --test_only.")
        preprocess_dataset_test_only(
            output_directory=DATA_DIR,
            single_json_dataset_path=single_json_dataset_path,
            transform_fn=transform,
            transform_name=transform_name,
            n_workers=n_workers,
            n_samples=n_samples,
            seed=seed,
        )
    else:
        preprocess_dataset(
            output_directory=DATA_DIR,
            single_json_dataset_path=single_json_dataset_path,
            splits_path=splits_path,
            create_splits=create_splits,
            transform_fn=transform,
            transform_name=transform_name,
            n_workers=n_workers,
            n_samples=n_samples,
            seed=seed,
        )


if __name__ == "__main__":
    main()
