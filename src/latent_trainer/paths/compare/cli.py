"""CLI commands: compare, tune, compare-datasets."""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path

import click
import numpy as np
import pandas as pd
import pytorch_lightning as pl
import torch

from latent_trainer.evaluation.split_data import (
    SPLITS,
    final_checkpoint,
    split_options,
)
from latent_trainer.paths.compare.aggregate import jaccard_between_methods, summarise
from latent_trainer.paths.compare.cross_dataset import (
    build_cross_dataset,
    render_all_cross,
)
from latent_trainer.paths.compare.latex import write_jaccard_table, write_summary_table
from latent_trainer.paths.compare.orchestrator import (
    load_report,
    run_comparison,
    save_report,
)
from latent_trainer.paths.compare.plots import render_all
from latent_trainer.paths.compare.results import DEFAULT_METHOD_SPECS, MethodSpec
from latent_trainer.paths.compare.seeds import (
    check_flow_seed,
    check_paired,
    check_same_settings,
    combine_seeds,
    seed_metrics,
    seed_run_dir,
)
from latent_trainer.paths.compare.tune import (
    apply_config,
    load_config,
    save_config,
    tune_all_methods,
)
from latent_trainer.paths.options import global_options as _global_options
from latent_trainer.settings import DATA_DIR, OUTPUT_DIR


def _parse_methods(methods_str: str) -> list[MethodSpec]:
    """
    Resolve a ``--methods`` value to method specs.

    Parameters
    ----------
    methods_str : str
        Comma-separated method names, or ``"all"``.

    Returns
    -------
    list[MethodSpec]
        Matching default method specs.

    Raises
    ------
    click.UsageError
        If a method name is unknown.
    """
    if methods_str.strip().lower() == "all":
        return list(DEFAULT_METHOD_SPECS)
    requested = {m.strip() for m in methods_str.split(",")}
    result = [s for s in DEFAULT_METHOD_SPECS if s.name in requested]
    unknown = requested - {s.name for s in result}
    if unknown:
        raise click.UsageError(
            f"Unknown method(s): {', '.join(sorted(unknown))}. "
            f"Valid: {', '.join(s.name for s in DEFAULT_METHOD_SPECS)}"
        )
    return result


# compare
@click.command("compare")
@_global_options
@click.option(
    "--n_samples",
    type=int,
    default=0,
    show_default=True,
    help="Samples to evaluate. 0 = all available.",
)
@click.option("--seed", type=int, default=42, show_default=True)
@click.option(
    "--methods",
    type=str,
    default="all",
    show_default=True,
    help="Comma-separated method names, or 'all'. "
    "Valid: linear_centroid, linear_nearest, gradient_ascent, "
    "optimal_transport, neural_flow.",
)
@click.option(
    "--flow_checkpoint",
    type=click.Path(exists=True, dir_okay=False, path_type=Path, resolve_path=True),
    default=None,
    help="Required for neural_flow; skipped if absent.",
)
@click.option(
    "--config",
    type=click.Path(exists=True, dir_okay=False, path_type=Path, resolve_path=True),
    default=None,
    help="JSON config from 'tune --output_config' to override per-method hyperparameters.",
)
@click.option(
    "--output_dir",
    type=click.Path(path_type=Path, resolve_path=True),
    default=None,
    help="Directory for plots and tables. Defaults to output/compare/.",
)
@click.option(
    "--save_raw",
    is_flag=True,
    default=False,
    help="Pickle the full ComparisonReport for later re-plotting.",
)
def cmd_compare(
    model_path: Path,
    dataset_filename: str,
    sample_idx: int | None,
    n_steps: int,
    top_k: int,
    n_samples: int,
    seed: int,
    methods: str,
    flow_checkpoint: Path | None,
    config: Path | None,
    output_dir: Path | None,
    save_raw: bool,
):
    """
    Aggregate path-charting metrics across samples and methods.

    Parameters
    ----------
    model_path : Path
        Guided VAE checkpoint.
    dataset_filename : str
        Dense cache file name inside ``DATA_DIR``.
    sample_idx : int | None
        Shared global option; not used by this command.
    n_steps : int
        Waypoints per path.
    top_k : int
        Features per feedback table.
    n_samples : int
        Samples to evaluate; 0 uses all.
    seed : int
        Random seed.
    methods : str
        Comma-separated method names or ``"all"``.
    flow_checkpoint : Path | None
        Flow checkpoint, required for ``neural_flow`` (skipped if absent).
    config : Path | None
        JSON from ``tune --output_config`` overriding method hyperparameters.
    output_dir : Path | None
        Output directory; None uses ``output/compare/``.
    save_raw : bool
        Pickle the full ``ComparisonReport`` for re-plotting.
    """
    pl.seed_everything(seed)

    output_dir = output_dir or (OUTPUT_DIR / "compare")
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = DATA_DIR / dataset_filename

    method_specs = _parse_methods(methods)

    if config is not None:
        cfg = load_config(config)
        method_specs = apply_config(method_specs, cfg)
        print(f"Loaded config from {config}")

    print(f"Methods: {[s.name for s in method_specs]}")
    print(f"Output: {output_dir}")

    report = run_comparison(
        model_path=model_path,
        dataset_path=dataset_path,
        method_specs=method_specs,
        n_samples=n_samples,
        n_steps=n_steps,
        top_k=top_k,
        seed=seed,
        flow_checkpoint=flow_checkpoint,
    )

    if save_raw:
        save_report(report, output_dir)

    stats = summarise(report)

    print("\nGenerating plots...")
    render_all(report, stats, output_dir=output_dir)

    print("Generating LaTeX tables...")
    write_summary_table(
        stats,
        output_path=output_dir / "table_summary.tex",
        n_samples=report.n_samples_evaluated,
    )
    jac_df = jaccard_between_methods(report, signal="raw")
    write_jaccard_table(jac_df, output_path=output_dir / "table_jaccard.tex")

    print("\nSummary:")
    _print_summary(stats)
    print(f"\nDone. Outputs in {output_dir}/")


# tune
@click.command("tune")
@_global_options
@click.option(
    "--methods",
    type=str,
    default="all",
    show_default=True,
    help="Methods to tune, comma-separated or 'all'. "
    "neural_flow skipped if no --flow_checkpoint.",
)
@click.option(
    "--n_trials",
    type=int,
    default=30,
    show_default=True,
    help="Optuna trials per method.",
)
@click.option(
    "--n_samples",
    type=int,
    default=0,
    show_default=True,
    help="Samples per trial. 0 = all.",
)
@click.option(
    "--metric",
    type=click.Choice(["auc", "success_rate", "p_win_gain"]),
    default="auc",
    show_default=True,
    help="Metric to maximise.",
)
@click.option(
    "--output_config",
    type=click.Path(path_type=Path, resolve_path=True),
    default=None,
    help="Write best params as JSON (use with compare --config).",
)
@click.option(
    "--flow_checkpoint",
    type=click.Path(exists=True, dir_okay=False, path_type=Path, resolve_path=True),
    default=None,
)
@click.option("--seed", type=int, default=42, show_default=True)
def cmd_tune(
    model_path: Path,
    dataset_filename: str,
    sample_idx: int | None,
    n_steps: int,
    top_k: int,
    methods: str,
    n_trials: int,
    n_samples: int,
    metric: str,
    output_config: Path | None,
    flow_checkpoint: Path | None,
    seed: int,
):
    """
    Tune each method's hyperparameters with Optuna.

    Parameters
    ----------
    model_path : Path
        Guided VAE checkpoint.
    dataset_filename : str
        Dense cache file name inside ``DATA_DIR``.
    sample_idx : int | None
        Shared global option; not used by this command.
    n_steps : int
        Waypoints per path.
    top_k : int
        Features per feedback table.
    methods : str
        Methods to tune, comma-separated or ``"all"``.
    n_trials : int
        Optuna trials per method.
    n_samples : int
        Samples per trial; 0 uses all.
    metric : str
        Metric to maximise, e.g. ``"auc"``.
    output_config : Path | None
        Write the best parameters as JSON for ``compare --config``.
    flow_checkpoint : Path | None
        Flow checkpoint; ``neural_flow`` is skipped without it.
    seed : int
        Random seed.
    """
    dataset_path = DATA_DIR / dataset_filename
    method_specs = _parse_methods(methods)

    # Drop neural_flow if no checkpoint
    if flow_checkpoint is None:
        skipped = [s for s in method_specs if s.requires_flow_checkpoint]
        if skipped:
            print(f"Skipping {[s.name for s in skipped]} (no --flow_checkpoint).")
        method_specs = [s for s in method_specs if not s.requires_flow_checkpoint]

    print(
        f"Tuning {[s.name for s in method_specs]} - {n_trials} trials x {n_samples} samples each"
    )

    best = tune_all_methods(
        method_specs=method_specs,
        model_path=model_path,
        dataset_path=dataset_path,
        n_trials=n_trials,
        n_samples=n_samples,
        n_steps=n_steps,
        top_k=top_k,
        metric=metric,
        seed=seed,
        flow_checkpoint=flow_checkpoint,
    )

    output_config = output_config or (OUTPUT_DIR / "compare" / "best_configs.json")
    save_config(best, output_config)
    print(f"\nDone. Run: compare --config {output_config}")


# Points per path of the event runs (axis paths keep their corners):
N_STEPS = 60
# Methods of the event runs; neural_flow and its staircase need a flow:
EVENT_METHODS = ",".join(
    s.name for s in DEFAULT_METHOD_SPECS if s.name != "neural_flow"
)
# Methods tune-event searches (staircases have nothing to tune):
TUNED_METHODS = ",".join(
    s.name for s in DEFAULT_METHOD_SPECS if s.strategy != "staircase"
)


def _with_flow(
    method_specs: list[MethodSpec],
    flow_checkpoint: Path | None,
    results: Path,
    model_seed: int,
) -> tuple[list[MethodSpec], object | None]:
    """
    Load a championship flow and make sure ``neural_flow`` is among the methods.

    Parameters
    ----------
    method_specs : list[MethodSpec]
        Requested methods.
    flow_checkpoint : Path | None
        Flow checkpoint; None leaves the methods unchanged (without
        ``neural_flow``, which needs a flow).
    results : Path
        ``final_results.json`` of the model that runs the paths.
    model_seed : int
        Seed of that model; the flow must have been trained on its latents.

    Returns
    -------
    tuple[list[MethodSpec], object | None]
        The methods and the loaded flow (in eval mode on the best device).
    """
    from latent_trainer.paths.flow import LitOTFlowMatching

    if flow_checkpoint is None:
        skipped = [s.name for s in method_specs if s.requires_flow_checkpoint]
        if skipped:
            print(f"Skipping {skipped} (no --flow_checkpoint).")
        return [s for s in method_specs if not s.requires_flow_checkpoint], None
    check_flow_seed(flow_checkpoint, results, model_seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    flow = LitOTFlowMatching.load_from_checkpoint(flow_checkpoint, map_location=device)
    flow.eval()
    if not any(s.name == "neural_flow" for s in method_specs):
        method_specs = [
            *method_specs,
            *(s for s in DEFAULT_METHOD_SPECS if s.name == "neural_flow"),
        ]
    return method_specs, flow


def _run_table(report) -> pd.DataFrame:
    """
    Return one row per (sample, method) with every scalar metric.

    Parameters
    ----------
    report : ComparisonReport
        Comparison results.

    Returns
    -------
    pd.DataFrame
        Scalar fields of each ``PathRunResult``; top-k features joined by ``|``.
    """
    rows = []
    for result in report.results:
        row = {}
        for field in dataclasses.fields(result):
            value = getattr(result, field.name)
            if isinstance(value, tuple):
                row[field.name] = "|".join(value)
            elif not isinstance(value, np.ndarray):
                row[field.name] = value
        rows.append(row)
    return pd.DataFrame(rows)


# compare-event
@click.command("compare-event")
@click.option(
    "--results",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=OUTPUT_DIR / "hpo" / "event_v1" / "final_results.json",
    show_default=True,
    help="final_results.json of the event model; its served checkpoint is used.",
)
@click.option(
    "--cache",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=DATA_DIR / "cached_dataset_events.pt",
    show_default=True,
    help="events cache: validation games are analysed, training games are the reference.",
)
@click.option(
    "--anchor_min",
    type=float,
    default=5.0,
    show_default=True,
    help="Game minute of the analysed state (its last tick at or before it).",
)
@click.option("--n_samples", type=int, default=200, show_default=True)
@click.option("--n_steps", type=int, default=N_STEPS, show_default=True)
@click.option("--top_k", type=int, default=10, show_default=True)
@click.option("--seed", type=int, default=42, show_default=True)
@click.option(
    "--methods",
    type=str,
    default=EVENT_METHODS,
    show_default=True,
    help="Comma-separated method names (neural_flow is added with --flow_checkpoint).",
)
@click.option(
    "--config",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="JSON from 'tune --output_config' overriding method hyperparameters.",
)
@click.option(
    "--output_dir",
    type=click.Path(path_type=Path),
    default=None,
    help="Defaults to output/eval/<experiment>/paths_val/<anchor>min/.",
)
@click.option(
    "--flow_checkpoint",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Championship flow (train-flow-event); adds neural_flow to the methods.",
)
@click.option(
    "--model_seed",
    type=int,
    default=None,
    help="Final model that runs the paths (default: served); others write to "
    "<output>_s<seed>.",
)
@click.option(
    "--splits",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=DATA_DIR / "splits.json",
    show_default=True,
)
@split_options
def cmd_compare_event(
    results: Path,
    cache: Path,
    anchor_min: float,
    n_samples: int,
    n_steps: int,
    top_k: int,
    seed: int,
    methods: str,
    config: Path | None,
    output_dir: Path | None,
    flow_checkpoint: Path | None,
    model_seed: int | None,
    splits: Path,
    split: str,
    ood_parts: tuple[int, ...],
    force: bool,
) -> None:
    """
    Run the paper's path comparison on the event model at one game minute.

    Losers come from the analysed split (val, test or ood), the reference
    winners from the training split. Held-out splits use the method settings
    tuned on validation (``--config``). Writes the paper's tables and plots,
    a per-run CSV and the pickled report.

    Parameters
    ----------
    results : Path
        ``final_results.json`` of the event model.
    cache : Path
        ``events`` cache.
    anchor_min : float
        Anchor in game minutes.
    n_samples : int
        Losers to analyse; 0 uses all eligible.
    n_steps : int
        Waypoints per path.
    top_k : int
        Features per feedback table.
    seed : int
        Seed of the sample selection.
    methods : str
        Comma-separated method names.
    config : Path | None
        Tuned method hyperparameters.
    output_dir : Path | None
        Output directory.
    flow_checkpoint : Path | None
        Championship flow checkpoint.
    model_seed : int | None
        Seed of the final model that runs the paths; None is the served seed.
        Other seeds write to ``<output_dir>_s<seed>`` on the same samples.
    splits : Path
        Split manifest.
    split : str
        ``val``, ``test`` or ``ood``.
    ood_parts : tuple[int, ...]
        Amateur shards; empty uses all.
    force : bool
        Overwrite a test or ``ood`` output.
    """
    from latent_trainer.evaluation.split_data import guard, load_split, split_dir
    from latent_trainer.paths.event_data import run_event_comparison

    pl.seed_everything(seed)
    info = json.loads(results.read_text())
    served = int(info["served"]["seed"])
    model_seed, checkpoint = final_checkpoint(results, model_seed)
    experiment = results.parent.name
    output_dir = seed_run_dir(
        output_dir
        or split_dir(OUTPUT_DIR / "eval" / experiment, "paths", split)
        / f"{anchor_min:g}min",
        model_seed,
        served,
    )
    guard(output_dir, split, force)
    data = load_split(results, cache, splits, split, ood_parts)
    output_dir.mkdir(parents=True, exist_ok=True)

    method_specs = _parse_methods(methods)
    method_specs, flow_model = _with_flow(
        method_specs, flow_checkpoint, results, model_seed
    )
    if config is not None:
        method_specs = apply_config(method_specs, load_config(config))
    print(f"Methods: {[s.name for s in method_specs]}")
    print(f"Output: {output_dir}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    report, records, unranked = run_event_comparison(
        checkpoint=checkpoint,
        reference=data.reference,
        analysed_split=data.data,
        dataset_path=cache,
        anchor_s=anchor_min * 60.0,
        method_specs=method_specs,
        n_samples=n_samples,
        n_steps=n_steps,
        top_k=top_k,
        seed=seed,
        device=device,
        flow_model=flow_model,
    )
    save_report(report, output_dir)
    _run_table(report).to_csv(output_dir / "runs.csv", index=False)
    sample_table = pd.DataFrame(records)
    if len(sample_table):
        sample_table["replay_id"] = [data.ids[i] for i in sample_table["replay_index"]]
    sample_table.to_csv(output_dir / "samples.csv", index=False)
    (output_dir / "run_info.json").write_text(
        json.dumps(
            {
                "results": str(results),
                "checkpoint": str(checkpoint),
                "served_seed": served,
                "model_seed": model_seed,
                "cache": str(cache),
                "split": split,
                "sources": data.sources,
                "config": str(config) if config else None,
                "anchor_min": anchor_min,
                "flow_checkpoint": str(flow_checkpoint) if flow_checkpoint else None,
                "n_samples": n_samples,
                "n_steps": n_steps,
                "top_k": top_k,
                "seed": seed,
                "methods": [s.name for s in method_specs],
                "unranked_channels": unranked,
            },
            indent=2,
        )
    )

    stats = summarise(report)
    print("\nGenerating plots...")
    render_all(report, stats, output_dir=output_dir)
    print("Generating LaTeX tables...")
    write_summary_table(
        stats,
        output_path=output_dir / "table_summary.tex",
        n_samples=report.n_samples_evaluated,
    )
    jac_df = jaccard_between_methods(report, signal="raw")
    write_jaccard_table(jac_df, output_path=output_dir / "table_jaccard.tex")
    print("\nSummary:")
    _print_summary(stats)
    print(f"\nDone. Outputs in {output_dir}/")


# compare-moments
@click.command("compare-moments")
@click.option(
    "--results",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=OUTPUT_DIR / "hpo" / "event_v1" / "final_results.json",
    show_default=True,
    help="final_results.json of the event model; its served checkpoint is used.",
)
@click.option(
    "--cache",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=DATA_DIR / "cached_dataset_events.pt",
    show_default=True,
)
@click.option(
    "--moments",
    "moments_path",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Defaults to output/eval/<experiment>/moments_val/moments.parquet.",
)
@click.option(
    "--anchor",
    type=click.Choice(["end", "start"]),
    default="end",
    show_default=True,
    help="end: the state just after the drop (how to recover); start: just before.",
)
@click.option("--n_samples", type=int, default=400, show_default=True)
@click.option("--n_steps", type=int, default=N_STEPS, show_default=True)
@click.option("--top_k", type=int, default=10, show_default=True)
@click.option("--seed", type=int, default=42, show_default=True)
@click.option("--methods", type=str, default=EVENT_METHODS, show_default=True)
@click.option(
    "--config",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="JSON from 'tune --output_config' overriding method hyperparameters.",
)
@click.option(
    "--output_dir",
    type=click.Path(path_type=Path),
    default=None,
    help="Defaults to output/eval/<experiment>/paths_val/moments_<anchor>/.",
)
@click.option(
    "--flow_checkpoint",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Championship flow (train-flow-event); adds neural_flow to the methods.",
)
@click.option(
    "--model_seed",
    type=int,
    default=None,
    help="Final model that runs the paths (default: served); others write to "
    "<output>_s<seed>.",
)
@click.option(
    "--keep_tuning",
    is_flag=True,
    default=False,
    help="Keep the tune-event tuning moments (left out by default).",
)
@click.option(
    "--splits",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=DATA_DIR / "splits.json",
    show_default=True,
)
@split_options
def cmd_compare_moments(
    results: Path,
    cache: Path,
    moments_path: Path | None,
    anchor: str,
    n_samples: int,
    n_steps: int,
    top_k: int,
    seed: int,
    methods: str,
    config: Path | None,
    output_dir: Path | None,
    flow_checkpoint: Path | None,
    model_seed: int | None,
    keep_tuning: bool,
    splits: Path,
    split: str,
    ood_parts: tuple[int, ...],
    force: bool,
) -> None:
    """
    Run the paper's path comparison from the moments where games turned.

    On the moments of the analysed split (val, test or ood; held-out splits
    use the validation-tuned ``--config``). Each early, stable moment caused
    by the player starts a
    path from that player's state just after the drop (its end rounded up to
    the 30 s decode grid) or just before it (its start rounded down);
    reference winners come from the exported training latents at the same
    tick.

    Parameters
    ----------
    results : Path
        ``final_results.json`` of the event model.
    cache : Path
        ``events`` cache.
    moments_path : Path | None
        Moments table of the ``moments`` command.
    anchor : str
        ``end`` (after the drop) or ``start`` (before it).
    n_samples : int
        Moments to analyse (seeded draw); 0 uses all.
    n_steps : int
        Waypoints per path.
    top_k : int
        Features per feedback table.
    seed : int
        Seed of the draw and of the methods.
    methods : str
        Comma-separated method names.
    config : Path | None
        Tuned method hyperparameters.
    output_dir : Path | None
        Output directory.
    flow_checkpoint : Path | None
        Championship flow checkpoint.
    model_seed : int | None
        Seed of the final model that runs the paths; None is the served seed.
        Other seeds write to ``<output_dir>_s<seed>`` on the same samples.
    keep_tuning : bool
        Keep the moments ``tune-event`` tuned on; they are dropped after the
        draw by default (validation only), so a draw without them is unchanged.
    splits : Path
        Split manifest.
    split : str
        ``val``, ``test`` or ``ood``.
    ood_parts : tuple[int, ...]
        Amateur shards; the same as the ``wpa`` run of the moments.
    force : bool
        Overwrite a test or ``ood`` output.

    Raises
    ------
    click.ClickException
        If the moments or the exported latents are missing.
    """
    from latent_trainer.evaluation.predict import load_event_model
    from latent_trainer.evaluation.split_data import (
        check_sources,
        guard,
        load_split,
        select_split_moments,
        split_dir,
    )
    from latent_trainer.paths.compare.results import ComparisonReport
    from latent_trainer.paths.latents import TickLatents
    from latent_trainer.paths.moment_paths import analyse_moments, moment_breakdown

    pl.seed_everything(seed)
    info = json.loads(results.read_text())
    served = int(info["served"]["seed"])
    model_seed, checkpoint = final_checkpoint(results, model_seed)
    experiment_dir = OUTPUT_DIR / "eval" / results.parent.name
    latents_stem = experiment_dir / "latents" / f"train_s{model_seed}"
    if not latents_stem.with_suffix(".json").exists():
        raise click.ClickException(
            f"{latents_stem}.json missing; run export-latents --seed {model_seed} "
            "first."
        )
    output_dir = seed_run_dir(
        output_dir or split_dir(experiment_dir, "paths", split) / f"moments_{anchor}",
        model_seed,
        served,
    )
    guard(output_dir, split, force)
    method_specs = _parse_methods(methods)
    method_specs, flow_model = _with_flow(
        method_specs, flow_checkpoint, results, model_seed
    )
    if config is not None:
        method_specs = apply_config(method_specs, load_config(config))

    moments, n_tuning, moments_path = select_split_moments(
        experiment_dir,
        split,
        served,
        n_samples,
        seed,
        anchor=anchor,
        keep_tuning=keep_tuning,
        moments_path=moments_path,
    )
    print(f"Tuning moments left out: {n_tuning}")
    print(
        f"Methods: {[s.name for s in method_specs]}; {len(moments)} moments in "
        f"{moments['anchor_s'].nunique()} anchor buckets"
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_event_model(checkpoint, device)
    data = load_split(results, cache, splits, split, ood_parts)
    check_sources(split_dir(experiment_dir, "wpa", split) / "run_info.json", data)
    output_dir.mkdir(parents=True, exist_ok=True)
    found, records, unranked = analyse_moments(
        model=model,
        train=data.reference.train,
        val=data.data,
        train_latents=TickLatents.load(latents_stem),
        moments=moments,
        method_specs=method_specs,
        n_steps=n_steps,
        top_k=top_k,
        device=device,
        flow_model=flow_model,
    )
    record_table = pd.DataFrame(records)
    analysed = int(record_table["analysed"].sum())
    report = ComparisonReport(
        n_samples_requested=n_samples,
        n_samples_evaluated=analysed,
        methods=tuple(method_specs),
        results=tuple(found),
        seed=seed,
        model_path=checkpoint,
        dataset_path=cache,
    )
    save_report(report, output_dir)
    runs = _run_table(report)
    runs.to_csv(output_dir / "runs.csv", index=False)
    record_table.to_csv(output_dir / "samples.csv", index=False)
    breakdown = moment_breakdown(runs, record_table)
    breakdown.to_csv(output_dir / "breakdown.csv", index=False)
    (output_dir / "run_info.json").write_text(
        json.dumps(
            {
                "results": str(results),
                "checkpoint": str(checkpoint),
                "served_seed": served,
                "model_seed": model_seed,
                "cache": str(cache),
                "split": split,
                "sources": data.sources,
                "config": str(config) if config else None,
                "moments": str(moments_path),
                "train_latents": str(latents_stem),
                "selection": "seed == served, early, stable, cause == own",
                "anchor": anchor,
                "flow_checkpoint": str(flow_checkpoint) if flow_checkpoint else None,
                "n_samples": n_samples,
                "n_selected": len(moments),
                "tuning_left_out": n_tuning,
                "n_analysed": analysed,
                "n_steps": n_steps,
                "top_k": top_k,
                "seed": seed,
                "methods": [s.name for s in method_specs],
                "unranked_channels": {f"{k:g}": v for k, v in unranked.items()},
            },
            indent=2,
        )
    )

    stats = summarise(report)
    print("\nGenerating plots...")
    render_all(report, stats, output_dir=output_dir)
    write_summary_table(
        stats, output_path=output_dir / "table_summary.tex", n_samples=analysed
    )
    jac_df = jaccard_between_methods(report, signal="raw")
    write_jaccard_table(jac_df, output_path=output_dir / "table_jaccard.tex")
    print(f"\nAnalysed {analysed} of {len(moments)} moments (others: no bank).")
    _print_summary(stats)
    with pd.option_context("display.width", 200):
        print(breakdown[breakdown["group"] != "all"].round(3).to_string(index=False))
    print(f"\nDone. Outputs in {output_dir}/")


# tune-event
@click.command("tune-event")
@click.option(
    "--results",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=OUTPUT_DIR / "hpo" / "event_v1" / "final_results.json",
    show_default=True,
    help="final_results.json of the event model; its served checkpoint is used.",
)
@click.option(
    "--cache",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=DATA_DIR / "cached_dataset_events.pt",
    show_default=True,
)
@click.option(
    "--flow_checkpoint",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Championship flow; without it neural_flow is not tuned.",
)
@click.option(
    "--methods",
    type=str,
    default=TUNED_METHODS,
    show_default=True,
)
@click.option("--n_moments", type=int, default=150, show_default=True)
@click.option("--n_trials", type=int, default=30, show_default=True)
@click.option("--penalty", type=float, default=2.0, show_default=True)
@click.option("--n_steps", type=int, default=N_STEPS, show_default=True)
@click.option("--top_k", type=int, default=10, show_default=True)
@click.option("--seed", type=int, default=7, show_default=True)
@click.option(
    "--reported_n",
    type=int,
    default=400,
    show_default=True,
    help="--n_samples of the reported compare-moments run (left out of tuning).",
)
@click.option(
    "--reported_seed",
    type=int,
    default=42,
    show_default=True,
    help="--seed of the reported compare-moments run.",
)
@click.option(
    "--output_dir",
    type=click.Path(path_type=Path),
    default=None,
    help="Defaults to output/eval/<experiment>/tune_val/.",
)
def cmd_tune_event(
    results: Path,
    cache: Path,
    flow_checkpoint: Path | None,
    methods: str,
    n_moments: int,
    n_trials: int,
    penalty: float,
    n_steps: int,
    top_k: int,
    seed: int,
    reported_n: int,
    reported_seed: int,
    output_dir: Path | None,
) -> None:
    """
    Tune every path method on held-out moments with one plausibility-aware rule.

    Validation only. Tuning moments are drawn from the moments eligible for
    feedback after removing the reported sample of ``compare-moments``; the
    objective is mean P(win) gain minus ``penalty`` times the mean drift away
    from the nearest real winners. Writes ``best_configs.json`` for
    ``--config``.

    Parameters
    ----------
    results : Path
        ``final_results.json`` of the event model.
    cache : Path
        ``events`` cache.
    flow_checkpoint : Path | None
        Championship flow checkpoint.
    methods : str
        Comma-separated methods to tune.
    n_moments : int
        Tuning moments.
    n_trials : int
        Optuna trials per method.
    penalty : float
        Weight of the drift in the objective.
    n_steps : int
        Waypoints per path.
    top_k : int
        Features per feedback table.
    seed : int
        Seed of the tuning draw and of the samplers.
    reported_n : int
        Size of the reported moment sample.
    reported_seed : int
        Seed of the reported moment sample.
    output_dir : Path | None
        Output directory.

    Raises
    ------
    click.ClickException
        If the moments or the exported latents are missing.
    """
    import time
    from types import SimpleNamespace

    from latent_trainer.analysis.eda.style import apply_style, save_figure
    from latent_trainer.evaluation.predict import load_event_model
    from latent_trainer.features.data_utils import load_event_cache
    from latent_trainer.paths.compare.tune_event import (
        plot_tradeoff,
        tune_event_method,
        tuning_moments,
    )
    from latent_trainer.paths.latents import TickLatents
    from latent_trainer.paths.moment_paths import (
        prepare_moment_buckets,
        run_moment_buckets,
    )

    pl.seed_everything(seed)
    info = json.loads(results.read_text())
    served = int(info["served"]["seed"])
    experiment_dir = OUTPUT_DIR / "eval" / results.parent.name
    moments_path = experiment_dir / "moments_val" / "moments.parquet"
    latents_stem = experiment_dir / "latents" / f"train_s{served}"
    for path in (moments_path, latents_stem.with_suffix(".json")):
        if not path.exists():
            raise click.ClickException(
                f"{path} missing; run moments and export-latents first."
            )
    output_dir = output_dir or experiment_dir / "tune_val"
    output_dir.mkdir(parents=True, exist_ok=True)
    method_specs, flow_model = _with_flow(
        _parse_methods(methods), flow_checkpoint, results, served
    )

    moments = tuning_moments(
        pd.read_parquet(moments_path),
        served,
        n_moments,
        seed,
        reported_n,
        reported_seed,
    )
    print(f"Tuning {[s.name for s in method_specs]} on {len(moments)} moments")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_event_model(Path(info["served"]["checkpoint"]), device)
    bundle = load_event_cache(cache)
    buckets = prepare_moment_buckets(
        model=model,
        train=bundle.train,
        val=bundle.val,
        train_latents=TickLatents.load(latents_stem),
        moments=moments,
        device=device,
    )

    def evaluate(spec: MethodSpec) -> pd.DataFrame:
        found, _, _ = run_moment_buckets(
            model=model,
            buckets=buckets,
            method_specs=[spec],
            n_steps=n_steps,
            top_k=top_k,
            flow_model=flow_model,
        )
        return _run_table(SimpleNamespace(results=found))

    best: dict[str, dict] = {}
    trials = []
    started = time.time()
    moments.to_parquet(output_dir / "tuning_moments.parquet")
    for spec in method_specs:
        print(f"\n{spec.name}: {n_trials} trials ...")
        params, table = tune_event_method(spec, evaluate, n_trials, penalty, seed)
        best[spec.name] = params
        trials.append(table)
        top = table.loc[table["objective"].idxmax()]
        print(
            f"  best objective {top['objective']:.3f} (gain {top['gain']:.3f}, "
            f"drift {top['drift']:.3f}); {params}"
        )
        # Saved after every method, so an interrupted run keeps what finished:
        pd.concat(trials, ignore_index=True).to_csv(
            output_dir / "trials.csv", index=False
        )
        save_config(best, output_dir / "best_configs.json")
    all_trials = pd.concat(trials, ignore_index=True)
    apply_style()
    save_figure(
        plot_tradeoff(all_trials, [s.name for s in method_specs]),
        output_dir / "figures",
        "tradeoff",
    )
    (output_dir / "run_info.json").write_text(
        json.dumps(
            {
                "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "results": str(results),
                "served_seed": served,
                "flow_checkpoint": str(flow_checkpoint) if flow_checkpoint else None,
                "methods": [s.name for s in method_specs],
                "n_moments": len(moments),
                "n_trials": n_trials,
                "penalty": penalty,
                "objective": "mean gain - penalty * mean max(0, knn_end - knn_start)",
                "seed": seed,
                "reported_sample": {"n": reported_n, "seed": reported_seed},
                "seconds": round(time.time() - started, 1),
            },
            indent=2,
        )
    )
    print(f"\nDone. Use --config {output_dir / 'best_configs.json'}")


# compare-datasets
@click.command("compare-datasets")
@click.option(
    "--reports",
    multiple=True,
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path, resolve_path=True),
    help="Paths to report.pkl files from 'compare --save_raw'.",
)
@click.option(
    "--labels",
    multiple=True,
    default=(),
    help="Dataset labels (same order as --reports). Defaults to 'Dataset 1', 'Dataset 2', ...",
)
@click.option(
    "--output_dir",
    type=click.Path(path_type=Path, resolve_path=True),
    default=None,
    help="Output directory. Defaults to output/cross_dataset/.",
)
def cmd_compare_datasets(
    reports: tuple[Path, ...],
    labels: tuple[str, ...],
    output_dir: Path | None,
):
    """
    Compare saved ``ComparisonReport`` pickles across datasets.

    Run ``compare --save_raw`` once per dataset first; this produces
    side-by-side plots and a LaTeX table.

    Parameters
    ----------
    reports : tuple[Path, ...]
        ``report.pkl`` files.
    labels : tuple[str, ...]
        Dataset labels in the same order; empty uses ``Dataset 1``, ...
    output_dir : Path | None
        Output directory; None uses ``output/cross_dataset/``.

    Raises
    ------
    click.UsageError
        If the number of labels and reports differ.
    """
    output_dir = output_dir or (OUTPUT_DIR / "cross_dataset")
    output_dir.mkdir(parents=True, exist_ok=True)

    if not labels:
        labels = tuple(f"Dataset {i + 1}" for i in range(len(reports)))
    if len(labels) != len(reports):
        raise click.UsageError("--labels must have the same count as --reports.")

    print("Loading reports...")
    loaded = []
    for p, lbl in zip(reports, labels):
        r = load_report(p)
        loaded.append(r)
        print(f"  {lbl}: {r.n_samples_evaluated} samples, {len(r.methods)} methods")

    cdc = build_cross_dataset(loaded, labels)
    render_all_cross(cdc, output_dir=output_dir)
    print(f"\nDone. Outputs in {output_dir}/")


@click.command("replot")
@click.argument(
    "report_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path, resolve_path=True),
)
@click.option(
    "--output_dir",
    type=click.Path(path_type=Path, resolve_path=True),
    default=None,
    help="Directory for plots and tables. Defaults to the same directory as report.pkl.",
)
def cmd_replot(report_path: Path, output_dir: Path | None) -> None:
    """
    Re-render all plots and LaTeX tables from a saved ``report.pkl``.

    Parameters
    ----------
    report_path : Path
        Report pickled by ``compare --save_raw``.
    output_dir : Path | None
        Output directory; None uses the report's directory.
    """
    output_dir = output_dir or report_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading report from {report_path}...")
    report = load_report(report_path)
    stats = summarise(report)

    print("Generating plots...")
    render_all(report, stats, output_dir=output_dir)

    print("Generating LaTeX tables...")
    write_summary_table(
        stats,
        output_path=output_dir / "table_summary.tex",
        n_samples=report.n_samples_evaluated,
    )
    jac_df = jaccard_between_methods(report, signal="raw")
    write_jaccard_table(jac_df, output_path=output_dir / "table_jaccard.tex")

    print("\nSummary:")
    _print_summary(stats)
    print(f"\nDone. Outputs in {output_dir}/")


def _print_summary(stats) -> None:
    """
    Print the per-method summary table to stdout.

    Parameters
    ----------
    stats : Sequence[MethodStats]
        Output of :func:`summarise`.
    """
    if not stats:
        return
    threshold = stats[0].p_win_threshold
    print(
        f"  SD-adjusted threshold: {threshold:.3f}  (0.5 + sd, sd = {threshold - 0.5:.3f})"
    )
    header = (
        f"  {'Method':<24} {'Uncond.':>8}  {'Cond.':>7}  {'SD-adj.':>8}  "
        f"{'Crossover alpha':>15}  {'P(win) start':>13}  {'P(win) end':>11}  {'dP(win)':>10}  {'AUC':>8}"
    )
    print(header)
    print("  " + "-" * 112)
    for s in stats:
        ca = (
            f"{s.crossover_alpha_mean:.3f}"
            if not math.isnan(s.crossover_alpha_mean)
            else "-"
        )
        pw_s = (
            f"{s.p_win_start_mean:.3f}" if not math.isnan(s.p_win_start_mean) else "-"
        )
        pw_e = f"{s.p_win_end_mean:.3f}" if not math.isnan(s.p_win_end_mean) else "-"
        cond = (
            f"{s.cond_success_rate:.1%}" if not math.isnan(s.cond_success_rate) else "-"
        )
        sd_adj = (
            f"{s.sd_adj_success_rate:.1%}"
            if not math.isnan(s.sd_adj_success_rate)
            else "-"
        )
        print(
            f"  {s.display_name:<24} {s.success_rate:>7.1%}  {cond:>7}  {sd_adj:>8}  "
            f"{ca:>15}  {pw_s:>13}  {pw_e:>11}  {s.p_win_gain_mean:>+10.3f}  {s.auc_mean:>8.3f}"
        )


# strategies-5seed
@click.command("strategies-5seed")
@click.option(
    "--results",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=OUTPUT_DIR / "hpo" / "event_v1" / "final_results.json",
    show_default=True,
    help="final_results.json of the event model; every final seed is read.",
)
@click.option(
    "--run",
    "run_name",
    type=str,
    required=True,
    help="The served seed's run folder under paths_<split>/, e.g. 5min or "
    "moments_end; the other seeds' runs are <run>_s<seed>.",
)
@click.option("--split", type=click.Choice(SPLITS), default="val", show_default=True)
@click.option(
    "--force", is_flag=True, default=False, help="Overwrite a test or ood output."
)
def cmd_strategies_5seed(results: Path, run_name: str, split: str, force: bool) -> None:
    """
    Combine one path run over every final model seed.

    Each seed's ``compare-event`` or ``compare-moments`` run (``--model_seed``)
    must use the same settings and samples, so the seeds are compared on
    identical inputs. Writes ``per_seed.csv`` (one row per seed and method)
    and ``strategies_5seed.csv`` (mean and std over the seeds) to
    ``paths_<split>/<run>_5seed/``.

    Parameters
    ----------
    results : Path
        ``final_results.json`` of the event model.
    run_name : str
        The served seed's run folder.
    split : str
        ``val``, ``test`` or ``ood``.
    force : bool
        Overwrite a test or ``ood`` output.

    Raises
    ------
    click.ClickException
        If a seed's run is missing, or the runs differ in settings or samples.
    """
    from latent_trainer.evaluation.split_data import guard, split_dir

    info = json.loads(results.read_text())
    served = int(info["served"]["seed"])
    seeds = sorted(int(run["seed"]) for run in info["runs"])
    paths_dir = split_dir(OUTPUT_DIR / "eval" / results.parent.name, "paths", split)
    folders = {seed: seed_run_dir(paths_dir / run_name, seed, served) for seed in seeds}
    missing = [
        f"seed {seed}: {folder}"
        for seed, folder in folders.items()
        if not (folder / "runs.csv").exists()
    ]
    if missing:
        raise click.ClickException(
            "runs missing (compare-* --model_seed <seed>):\n  " + "\n  ".join(missing)
        )
    out_dir = paths_dir / f"{run_name}_5seed"
    guard(out_dir, split, force)
    check_same_settings(
        {s: json.loads((f / "run_info.json").read_text()) for s, f in folders.items()},
        served,
    )
    check_paired({s: pd.read_csv(f / "samples.csv") for s, f in folders.items()})
    per_seed = pd.concat(
        [
            seed_metrics(pd.read_csv(folder / "runs.csv")).assign(model_seed=seed)
            for seed, folder in folders.items()
        ],
        ignore_index=True,
    )
    table = combine_seeds(per_seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    per_seed.to_csv(out_dir / "per_seed.csv", index=False)
    table.to_csv(out_dir / "strategies_5seed.csv", index=False)
    (out_dir / "run_info.json").write_text(
        json.dumps(
            {
                "results": str(results),
                "split": split,
                "run": run_name,
                "served_seed": served,
                "seeds": seeds,
                "runs": {str(s): str(f) for s, f in folders.items()},
            },
            indent=2,
        )
    )
    print(f"{run_name} ({split}), {len(seeds)} model seeds, mean +- std:")
    for row in table.itertuples(index=False):
        print(
            f"  {row.method:>18}: gain {row.gain_mean:+.3f} +- {row.gain_std:.3f}  "
            f"positive {row.positive_mean:.2f}  "
            f"kNN change {row.knn_change_mean:+.3f} +- {row.knn_change_std:.3f}  "
            f"features {row.features_changed_mean:.1f}"
        )
    print(f"Done. Tables in {out_dir}/")
