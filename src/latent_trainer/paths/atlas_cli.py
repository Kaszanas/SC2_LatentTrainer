"""Click commands of the latent atlas: export per-tick latents, then draw them."""

from __future__ import annotations

import json
import time
from pathlib import Path

import click
import numpy as np
import torch

from latent_trainer.evaluation.split_data import split_options
from latent_trainer.settings import DATA_DIR, OUTPUT_DIR

DEFAULT_RESULTS = OUTPUT_DIR / "hpo" / "event_v1" / "final_results.json"
DEFAULT_MINUTES = "1,2,3,5,8,10,12"


def _checkpoint(results: Path, seed: int | None) -> tuple[int, Path]:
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
    seed = info["served"]["seed"] if seed is None else seed
    for run in info["runs"]:
        if run["seed"] == seed:
            return seed, Path(run["checkpoint"])
    raise click.ClickException(f"no final model with seed {seed} in {results}")


def _latents_dir(results: Path) -> Path:
    """
    Return the latent export directory of an experiment.

    Parameters
    ----------
    results : Path
        ``final_results.json`` of the experiment.

    Returns
    -------
    Path
        ``output/eval/<experiment>/latents``.
    """
    return OUTPUT_DIR / "eval" / results.parent.name / "latents"


# export-latents
@click.command("export-latents")
@click.option(
    "--results",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=DEFAULT_RESULTS,
    show_default=True,
    help="final_results.json of the event model.",
)
@click.option(
    "--cache",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=DATA_DIR / "cached_dataset_events.pt",
    show_default=True,
)
@click.option(
    "--split",
    "splits",
    type=click.Choice(["val", "train", "test", "ood"]),
    multiple=True,
    default=("val", "train"),
    show_default=True,
    help="Splits to export; test and ood once, for their held-out runs.",
)
@click.option(
    "--ood_parts", type=int, multiple=True, help="Amateur shards (default: all)."
)
@click.option("--seed", type=int, default=None, help="Model seed (default: served).")
@click.option("--batch_size", type=int, default=32, show_default=True)
@click.option("--force", is_flag=True, help="Overwrite existing exports.")
def cmd_export_latents(
    results: Path,
    cache: Path,
    splits: tuple[str, ...],
    ood_parts: tuple[int, ...],
    seed: int | None,
    batch_size: int,
    force: bool,
) -> None:
    """
    Export both players' latents at every tick of every game of a split.

    ``ood`` reads the amateur shards built on this cache's vocabulary.

    Parameters
    ----------
    results : Path
        ``final_results.json`` of the event model.
    cache : Path
        ``events`` cache the model was trained on.
    splits : tuple[str, ...]
        Splits to export.
    ood_parts : tuple[int, ...]
        Amateur shards for ``ood``; empty uses all.
    seed : int | None
        Model seed; None is the served seed.
    batch_size : int
        Games per forward pass.
    force : bool
        Overwrite existing exports.

    Raises
    ------
    click.ClickException
        If the cache differs from the one the model was trained on, or an
        export exists and ``force`` is not set.
    """
    from latent_trainer.evaluation.predict import load_event_model
    from latent_trainer.evaluation.split_data import load_ood, ood_paths
    from latent_trainer.features.data_utils import load_event_cache
    from latent_trainer.paths.latents import encode_ticks
    from latent_trainer.tracking.mlflow_utils import file_sha256, run_provenance

    seed, checkpoint = _checkpoint(results, seed)
    out_dir = _latents_dir(results)
    stems = {split: out_dir / f"{split}_s{seed}" for split in splits}
    existing = [s for s in stems.values() if s.with_suffix(".json").exists()]
    if existing and not force:
        raise click.ClickException(f"{existing[0]} exists; use --force to redo.")

    click.echo("Checking the cache against training ...")
    cache_sha = file_sha256(cache)
    best = json.loads((results.parent / "best_config.json").read_text())
    if cache_sha != best["cache_sha256"]:
        raise click.ClickException(
            f"{cache} has sha256 {cache_sha[:12]}, "
            f"training used {best['cache_sha256'][:12]}"
        )
    bundle = load_event_cache(cache)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_event_model(checkpoint, device)
    provenance = run_provenance(seed, bundle.splits_sha256, cache_sha, cache)

    for split, stem in stems.items():
        start = time.time()
        sources = [str(cache)]
        if split == "ood":
            paths = ood_paths(ood_parts)
            data, ids = load_ood(paths, cache_sha)
            sources = [str(path) for path in paths]
        else:
            data, ids = getattr(bundle, split), bundle.split_ids[split]
        click.echo(f"Encoding {split} ...")
        latents = encode_ticks(model, data, ids, device, batch_size=batch_size)
        latents.save(
            stem,
            {
                "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "results": str(results),
                "checkpoint": str(checkpoint),
                "seed": seed,
                "split": split,
                "cache": str(cache),
                "sources": sources,
                "cache_sha256": cache_sha,
                "splits_sha256": bundle.splits_sha256,
                "git_commit": provenance["prov_git_commit"],
                "git_dirty": provenance["prov_git_dirty"],
                "seconds": round(time.time() - start, 1),
            },
        )
        click.echo(
            f"  {split}: {latents.meta['game'].nunique()} games, "
            f"{len(latents.meta)} ticks -> {stem}.npz"
        )


# atlas
@click.command("atlas")
@click.option(
    "--results",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=DEFAULT_RESULTS,
    show_default=True,
    help="final_results.json of the event model (its exported latents are read).",
)
@click.option("--seed", type=int, default=None, help="Model seed (default: served).")
@click.option(
    "--minutes",
    type=str,
    default=DEFAULT_MINUTES,
    show_default=True,
    help="Comma-separated snapshot game minutes.",
)
@click.option(
    "--probe_step_s",
    type=float,
    default=30.0,
    show_default=True,
    help="Probe the latents every this many game seconds.",
)
@click.option(
    "--probe_max_min",
    type=float,
    default=20.0,
    show_default=True,
    help="Last game minute probed.",
)
@click.option(
    "--max_points",
    type=int,
    default=30_000,
    show_default=True,
    help="Training player-states each projection is fitted on.",
)
@click.option(
    "--matchup",
    type=str,
    default=None,
    help="Only one matchup (e.g. PvT); default pools every matchup.",
)
@click.option(
    "--methods",
    type=str,
    default="outcome,pca,umap",
    show_default=True,
    help="Comma-separated projections.",
)
@click.option(
    "--per_group",
    type=int,
    default=1,
    show_default=True,
    help="Example games per WPA group in the trajectory figure.",
)
@click.option("--style", type=str, default="default", show_default=True)
@click.option("--random_state", type=int, default=42, show_default=True)
@click.option(
    "--output_dir",
    type=click.Path(path_type=Path),
    default=None,
    help="Defaults to output/eval/<experiment>/atlas_val[/<matchup>].",
)
def cmd_atlas(
    results: Path,
    seed: int | None,
    minutes: str,
    probe_step_s: float,
    probe_max_min: float,
    max_points: int,
    matchup: str | None,
    methods: str,
    per_group: int,
    style: str,
    random_state: int,
    output_dir: Path | None,
) -> None:
    """
    Draw the latent atlas of validation games from the exported latents.

    Projections and probes are fitted on training latents only.

    Parameters
    ----------
    results : Path
        ``final_results.json`` of the event model.
    seed : int | None
        Model seed; None is the served seed.
    minutes : str
        Snapshot minutes.
    probe_step_s : float
        Probe spacing in game seconds.
    probe_max_min : float
        Last probed game minute.
    max_points : int
        Training player-states per projection fit.
    matchup : str | None
        Only this matchup.
    methods : str
        Projections to draw.
    per_group : int
        Example games per WPA group in the trajectory figure.
    style : str
        Paper style preset.
    random_state : int
        Seed of samples, UMAP and probes.
    output_dir : Path | None
        Output directory.

    Raises
    ------
    click.ClickException
        If the latents were not exported, or a matchup has no games.
    """
    from latent_trainer.analysis.eda.style import apply_style, save_figure
    from latent_trainer.paths.atlas import (
        END,
        fit_projections,
        plot_separation,
        plot_snapshots,
        plot_trajectories,
        probe_table,
        snapshot_table,
        trajectory_table,
    )
    from latent_trainer.paths.latents import TickLatents

    seed, _ = _checkpoint(results, seed)
    stems = {
        split: _latents_dir(results) / f"{split}_s{seed}" for split in ("train", "val")
    }
    for stem in stems.values():
        if not stem.with_suffix(".json").exists():
            raise click.ClickException(f"{stem}.npz missing; run export-latents first.")
    snapshot_minutes = tuple(float(m) for m in minutes.split(","))
    method_names = tuple(m.strip() for m in methods.split(",") if m.strip())
    experiment = results.parent.name
    output_dir = output_dir or (
        OUTPUT_DIR / "eval" / experiment / "atlas_val" / (matchup or "")
    )
    tables = output_dir / "tables"
    figures = output_dir / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    apply_style(style)

    click.echo("Loading latents ...")
    train, val = TickLatents.load(stems["train"]), TickLatents.load(stems["val"])
    if matchup is not None:
        for latents in (train, val):
            keep = np.flatnonzero(latents.meta["matchup"].to_numpy() == matchup)
            latents.mu = latents.mu[keep]
            latents.meta = latents.meta.iloc[keep].reset_index(drop=True)
        if len(val.meta) == 0 or len(train.meta) == 0:
            raise click.ClickException(f"no games of matchup {matchup}")

    click.echo(
        f"Fitting projections ({', '.join(method_names)}) on training states ..."
    )
    projections = fit_projections(
        train,
        max_s=max(snapshot_minutes) * 60.0,
        max_points=max_points,
        seed=random_state,
        methods=method_names,
    )
    # Last column: each game's end state, as in the paper's maps.
    snapshots = snapshot_table(val, projections, (*snapshot_minutes, END))
    snapshots.to_csv(tables / "snapshots.csv", index=False)
    for method in method_names:
        save_figure(
            plot_snapshots(snapshots, projections, method),
            figures,
            f"snapshots_{method}",
        )
        save_figure(
            plot_snapshots(
                snapshots, projections, method, color_by="race", views=("free",)
            ),
            figures,
            f"snapshots_{method}_free_by_race",
        )

    click.echo("Probing the latents over game time ...")
    times = np.arange(probe_step_s, probe_max_min * 60.0 + 1e-6, probe_step_s)
    probe = probe_table(train, val, times, seed=random_state)
    probe.to_csv(tables / "probe.csv", index=False)
    save_figure(plot_separation(probe), figures, "separation")

    examples_path = (
        OUTPUT_DIR / "eval" / experiment / "wpa_val" / "tables" / "examples.json"
    )
    trajectory_games = None
    if examples_path.exists() and matchup is None:
        examples = json.loads(examples_path.read_text())
        trajectory_games = {
            group: games[:per_group] for group, games in examples.items() if games
        }
        # Own - opponent on the winner axis: x reads as "how far ahead".
        method = "outcome" if "outcome" in method_names else method_names[0]
        projection = projections[("pair", method)]
        tracks = trajectory_table(val, projection, trajectory_games)
        tracks.to_csv(tables / "trajectories.csv", index=False)
        background = snapshots[
            (snapshots["view"] == "pair")
            & (snapshots["method"] == method)
            & (snapshots["minute"] != END)
        ]
        save_figure(
            plot_trajectories(tracks, background, projection),
            figures,
            f"trajectories_{method}",
        )
    else:
        click.echo("  trajectories skipped (no WPA examples.json, or a matchup filter)")

    (output_dir / "run_info.json").write_text(
        json.dumps(
            {
                "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "results": str(results),
                "seed": seed,
                "latents": {split: str(stem) for split, stem in stems.items()},
                "matchup": matchup,
                "minutes": list(snapshot_minutes),
                "methods": list(method_names),
                "probe_step_s": probe_step_s,
                "probe_max_min": probe_max_min,
                "max_points": max_points,
                "random_state": random_state,
                "trajectory_games": trajectory_games,
                "explained_variance": {
                    f"{name}_{method}": list(p.explained)
                    for (name, method), p in projections.items()
                    if p.explained is not None
                },
            },
            indent=2,
        )
    )
    columns = [
        "t_s",
        "n_val",
        "auc_model",
        "auc_supervised",
        "auc_pair",
        "auc_free",
        "auc_free_pair",
        "race_acc_free",
        "race_majority",
    ]
    shown = probe[probe["t_s"].isin([m * 60.0 for m in snapshot_minutes])]
    click.echo("\nValidation AUC by view (probes fitted on train):")
    click.echo(shown[columns].round(3).to_string(index=False))
    click.echo(f"\nDone. Outputs in {output_dir}/")


# train-flow-event
@click.command("train-flow-event")
@click.option(
    "--results",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=DEFAULT_RESULTS,
    show_default=True,
    help="final_results.json of the event model.",
)
@click.option("--seed", type=int, default=None, help="Model seed; default served.")
@click.option("--epochs", type=int, default=60, show_default=True)
@click.option("--batch_size", type=int, default=256, show_default=True)
@click.option("--hidden_dim", type=int, default=256, show_default=True)
@click.option("--learning_rate", type=float, default=1e-3, show_default=True)
@click.option("--patience", type=int, default=8, show_default=True)
@click.option("--random_state", type=int, default=42, show_default=True)
@click.option(
    "--output_dir",
    type=click.Path(path_type=Path),
    default=None,
    help="Defaults to output/checkpoints/<experiment>_flow/s<seed>/.",
)
@click.option(
    "--check_only",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Skip training; re-run the transport check of this flow checkpoint.",
)
def cmd_train_flow_event(
    results: Path,
    seed: int | None,
    epochs: int,
    batch_size: int,
    hidden_dim: int,
    learning_rate: float,
    patience: int,
    random_state: int,
    output_dir: Path | None,
    check_only: Path | None,
) -> None:
    """
    Train the championship flow on the exported latents, then check its transport.

    Training states come from the training export; the validation export is
    used for early stopping and for the transport check (validation losers
    sent toward validation winners of the same time and matchup).

    Parameters
    ----------
    results : Path
        ``final_results.json`` of the event model.
    seed : int | None
        Model seed; None is the served seed.
    epochs : int
        Most epochs.
    batch_size : int
        Losers per batch (one time and matchup bucket each).
    hidden_dim : int
        Width of the velocity network.
    learning_rate : float
        Adam learning rate.
    patience : int
        Early-stopping patience.
    random_state : int
        Seed of the batches and the weights.
    output_dir : Path | None
        Checkpoint directory.
    check_only : Path | None
        A trained flow checkpoint whose transport check is re-run (its
        directory's ``run_info.json`` keeps the training settings).

    Raises
    ------
    click.ClickException
        If the latents were not exported.
    """
    from latent_trainer.paths.flow import LitOTFlowMatching
    from latent_trainer.paths.flow_event import (
        championship_states,
        train_championship_flow,
        transport_quality,
    )
    from latent_trainer.paths.latents import TickLatents
    from latent_trainer.settings import CHECKPOINTS_DIR

    seed, _ = _checkpoint(results, seed)
    stems = {
        split: _latents_dir(results) / f"{split}_s{seed}" for split in ("train", "val")
    }
    for stem in stems.values():
        if not stem.with_suffix(".json").exists():
            raise click.ClickException(f"{stem}.npz missing; run export-latents first.")
    experiment = results.parent.name
    if check_only is not None:
        output_dir = output_dir or check_only.parent
    output_dir = output_dir or CHECKPOINTS_DIR / f"{experiment}_flow" / f"s{seed}"
    output_dir.mkdir(parents=True, exist_ok=True)

    click.echo("Loading latents ...")
    val = TickLatents.load(stems["val"])
    started = time.time()
    info_path = output_dir / "run_info.json"
    if check_only is None:
        flow, best = train_championship_flow(
            TickLatents.load(stems["train"]),
            val,
            output_dir,
            batch_size=batch_size,
            epochs=epochs,
            hidden_dim=hidden_dim,
            learning_rate=learning_rate,
            patience=patience,
            seed=random_state,
        )
        click.echo(f"Best checkpoint: {best}")
        info = {
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "results": str(results),
            "seed": seed,
            "latents": {split: str(stem) for split, stem in stems.items()},
            "checkpoint": str(best),
            "epochs": epochs,
            "batch_size": batch_size,
            "hidden_dim": hidden_dim,
            "learning_rate": learning_rate,
            "random_state": random_state,
            "seconds": round(time.time() - started, 1),
        }
    else:
        flow, best = LitOTFlowMatching.load_from_checkpoint(check_only), check_only
        info = json.loads(info_path.read_text()) if info_path.exists() else {}
        info["checked"] = time.strftime("%Y-%m-%dT%H:%M:%S")

    click.echo("Checking the transport on validation buckets ...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    quality = transport_quality(flow.to(device), championship_states(val))
    quality.to_csv(output_dir / "transport_quality.csv", index=False)
    weights = quality["n"] / quality["n"].sum()
    summary = {
        column: float((quality[column] * weights).sum())
        for column in quality.columns
        if column.startswith(("mmd_", "nearest_"))
    }
    info |= {
        "transport_weighted": summary,
        "mmd_estimator": "unbiased",
        "n_buckets": len(quality),
    }
    info_path.write_text(json.dumps(info, indent=2))
    click.echo("\nTransport on validation (bucket-weighted means; lower is better):")
    for name in ("none", "centroid", "flow"):
        click.echo(
            f"  {name:>8}: MMD^2 {summary[f'mmd_{name}']:.4f}   "
            f"nearest winner {summary[f'nearest_{name}']:.3f}"
        )
    click.echo(f"\nDone. Checkpoint and tables in {output_dir}/")


# moment-neighbours
@click.command("moment-neighbours")
@click.option(
    "--results",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=DEFAULT_RESULTS,
    show_default=True,
    help="final_results.json of the event model.",
)
@click.option(
    "--cache",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=DATA_DIR / "cached_dataset_events.pt",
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
@click.option("--k", type=int, default=100, show_default=True)
@click.option("--delta", type=float, default=0.10, show_default=True)
@click.option("--min_group", type=int, default=10, show_default=True)
@click.option(
    "--tag",
    default="",
    help="Suffix of the output folder (e.g. 'all' for --n_samples 0), so the "
    "default draw's outputs stay.",
)
@click.option(
    "--splits",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=DATA_DIR / "splits.json",
    show_default=True,
)
@split_options
def cmd_moment_neighbours(
    results: Path,
    cache: Path,
    n_samples: int,
    seed: int,
    k: int,
    delta: float,
    min_group: int,
    tag: str,
    splits: Path,
    split: str,
    ood_parts: tuple[int, ...],
    force: bool,
) -> None:
    """
    Compare each moment's player with matched training players.

    On the moments of the analysed split (val, test or ood); the neighbours
    are always training players.

    Uses the moments of ``compare-moments`` (end anchor, same seed). Neighbours
    are matched on both players' supervised latents at the window's start;
    what they did is read from the raw cache.

    Parameters
    ----------
    results : Path
        ``final_results.json`` of the event model.
    cache : Path
        ``events`` cache.
    n_samples : int
        Moments to analyse.
    seed : int
        Seed of the moment draw and of the bootstrap.
    k : int
        Neighbours per moment.
    delta : float
        Win-chance fall that counts as dropping.
    min_group : int
        Fewest held-on and dropped neighbours to answer.
    tag : str
        Output folder suffix; the tuning moments are always left out (val).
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
        If the moments, latents or temperature are missing.
    """
    import pandas as pd

    from latent_trainer.evaluation.split_data import (
        check_sources,
        frozen_dir,
        guard,
        load_split,
        select_split_moments,
        split_dir,
    )
    from latent_trainer.paths.adapter import is_advice_channel
    from latent_trainer.paths.latents import TickLatents
    from latent_trainer.paths.neighbours import (
        EVENT_KINDS,
        StateCache,
        explain_with_neighbours,
        top_differences,
    )

    seed_model, _ = _checkpoint(results, None)
    experiment_dir = OUTPUT_DIR / "eval" / results.parent.name
    out_dir = split_dir(experiment_dir, "neighbours", split, tag)
    guard(out_dir, split, force)
    temperature_path = frozen_dir(experiment_dir, "calibration") / "temperature.json"
    stems = {
        "train": _latents_dir(results) / f"train_s{seed_model}",
        "val": _latents_dir(results) / f"{split}_s{seed_model}",
    }
    needed = [temperature_path]
    needed += [stem.with_suffix(".json") for stem in stems.values()]
    for path in needed:
        if not path.exists():
            raise click.ClickException(f"{path} missing.")
    moments, n_tuning, _ = select_split_moments(
        experiment_dir, split, seed_model, n_samples, seed, anchor="end"
    )
    click.echo(f"{len(moments)} moments ({n_tuning} tuning moments left out)")
    temperature = float(json.loads(temperature_path.read_text())["temperature"])
    click.echo("Loading latents and cache ...")
    train, val = TickLatents.load(stems["train"]), TickLatents.load(stems["val"])
    data = load_split(results, cache, splits, split, ood_parts)
    check_sources(stems["val"].with_suffix(".json"), data)
    bundle = data.reference
    type_ids = {name: i for i, name in enumerate(bundle.event_type_names)}
    kind_types = {
        kind: np.array([type_ids[name] for name in names])
        for kind, names in EVENT_KINDS.items()
    }
    train_cache, val_cache = StateCache(train), StateCache(val)
    rng = np.random.default_rng(seed)
    summaries, items = [], []
    started = time.time()
    for count, moment in enumerate(moments.itertuples(), start=1):
        summary, found = explain_with_neighbours(
            moment,
            train,
            val,
            bundle.train,
            data.data,
            train_cache,
            val_cache,
            list(bundle.stat_channel_names),
            list(bundle.unit_vocab),
            kind_types,
            temperature,
            rng,
            k=k,
            delta=delta,
            min_group=min_group,
        )
        top = top_differences(found, is_advice_channel)
        stat_top = top[top["kind"] == "stat"] if len(top) else top
        if len(stat_top):
            summary["top_item"] = stat_top.iloc[0]["item"]
            summary["top_effect"] = stat_top.iloc[0]["effect"]
        summary["top_items"] = "|".join(f"{r.kind}:{r.item}" for r in top.itertuples())
        summaries.append(summary)
        items.append(found)
        if count % 50 == 0 or count == len(moments):
            click.echo(f"  [{count}/{len(moments)}] {time.time() - started:.0f} s")

    out_dir.mkdir(parents=True, exist_ok=True)
    columns = ["sample_idx", "game", "player", "kind", "fight", "start_s", "end_s"]
    per_moment = pd.DataFrame(summaries).merge(moments[columns], on="sample_idx")
    per_moment.to_csv(out_dir / "per_moment.csv", index=False)
    found_items = [frame for frame in items if len(frame)]
    if found_items:
        pd.concat(found_items, ignore_index=True).to_parquet(out_dir / "items.parquet")

    # Agreement with Part A (same moments, same sample_idx):
    causes = (
        split_dir(experiment_dir, "moment_causes", split, tag)
        / "tables"
        / "per_moment.csv"
    )
    agreement = None
    causes_info = causes.parent.parent / "run_info.json"
    same_draw = causes_info.exists() and {
        key: json.loads(causes_info.read_text()).get(key)
        for key in ("n_samples", "seed")
    } == {"n_samples": n_samples, "seed": seed}
    # sample_idx only names the same moments when both used the same draw:
    if causes.exists() and same_draw and "top_item" in per_moment:
        part_a = pd.read_csv(causes)[["sample_idx", "top_own_channel"]]
        joined = per_moment.merge(part_a, on="sample_idx")
        answered = joined[~joined["abstain"] & joined["top_item"].notna()]
        in_top3 = [
            f"stat:{a}" in str(items_).split("|")
            for a, items_ in zip(answered["top_own_channel"], answered["top_items"])
        ]
        agreement = {
            "moments": len(answered),
            "top1": float((answered["top_item"] == answered["top_own_channel"]).mean()),
            "a_in_c_top3": float(np.mean(in_top3)) if in_top3 else None,
        }
    (out_dir / "run_info.json").write_text(
        json.dumps(
            {
                "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "results": str(results),
                "seed_model": seed_model,
                "split": split,
                "sources": data.sources,
                "moments": "compare-moments --anchor end, same seed",
                "n_samples": n_samples,
                "seed": seed,
                "k": k,
                "delta": delta,
                "min_group": min_group,
                "temperature": temperature,
                "agreement_with_part_a": agreement,
                "seconds": round(time.time() - started, 1),
            },
            indent=2,
        )
    )
    answered = per_moment[~per_moment["abstain"]]
    click.echo(
        f"\nAnswered {len(answered)} of {len(per_moment)} moments "
        f"(median held {answered['n_held'].median():.0f}, "
        f"dropped {answered['n_dropped'].median():.0f} of {k} neighbours)"
    )
    click.echo(
        "Moments with at least one separated difference: "
        f"{(answered['top_items'] != '').mean():.0%}"
    )
    if "top_item" in answered:
        click.echo("Most frequent top stat difference:")
        click.echo(answered["top_item"].value_counts().head(8).to_string())
    if agreement:
        click.echo(
            f"\nAgreement with Part A: same top channel {agreement['top1']:.0%}; "
            f"A's top cause in C's top 3 {agreement['a_in_c_top3']:.0%}"
        )
    click.echo(f"\nDone. Outputs in {out_dir}/")
