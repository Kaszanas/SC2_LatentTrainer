"""CLI command: path-geometry (shape, focus and personalisation of saved paths)."""

from __future__ import annotations

import copy
import json
import pickle
import time
from pathlib import Path
from typing import cast

import click
import numpy as np
import pandas as pd
import torch

from latent_trainer.evaluation.split_data import (
    SPLITS,
    final_checkpoint,
    guard,
    split_dir,
)
from latent_trainer.paths.compare.geometry import (
    FALLBACK_WINDOW_S,
    OUTCOME_METRICS,
    PathSetting,
    add_personalisation,
    feedback_focus,
    frozen_record,
    holm,
    model_decoder,
    one_sided_p,
    outcome_link,
    path_metrics,
    read_hypotheses,
    scaled_tick_spread,
)
from latent_trainer.paths.compare.seeds import seed_run_dir
from latent_trainer.settings import DATA_DIR, OUTPUT_DIR

# Every metric summarised (the outcome ones plus descriptive extras):
SUMMARY_METRICS = (
    *OUTCOME_METRICS,
    "turn_deg_raw",
    "step_cv",
    "latent_top3_white",
    "feedback_times",
    "p_win_gain",
)
PRINTED = (
    "tortuosity",
    "turn_deg",
    "latent_pr",
    "stat_top3",
    "window_share",
    "cos_centroid",
    "cos_group",
    "cos_A",
)


def _settings(samples: pd.DataFrame, run_info: dict) -> pd.DataFrame:
    """
    Anchor, window, races and moment key of each sample of a run.

    Parameters
    ----------
    samples : pd.DataFrame
        The run's ``samples.csv``.
    run_info : dict
        Its ``run_info.json``.

    Returns
    -------
    pd.DataFrame
        Indexed by ``sample_idx``: ``anchor_s, window_start_s, race,
        opponent_race, game, player, start_s``.
    """
    if "anchor_s" in samples:
        out = pd.DataFrame(
            {
                "anchor_s": samples["anchor_s"],
                "window_start_s": samples["start_s"],
                "race": samples["race"],
                "opponent_race": samples["opponent_race"],
                "game": samples["game"],
                "player": samples["player"],
                "start_s": samples["start_s"],
            }
        )
    else:
        anchor = float(run_info["anchor_min"]) * 60
        out = pd.DataFrame(
            {
                "anchor_s": anchor,
                "window_start_s": anchor - FALLBACK_WINDOW_S,
                "race": samples["loser_race"],
                "opponent_race": samples["opponent_race"],
                "game": samples["replay_index"],
                "player": samples["loser"],
                "start_s": np.nan,
            }
        )
    return out.set_axis(samples["sample_idx"].to_numpy())


def _run_rows(folder: Path, run: str, model_seed: int, model: dict) -> pd.DataFrame:
    """
    Metrics of every path of one strategy run.

    Parameters
    ----------
    folder : Path
        The run's folder (``report.pkl``, ``samples.csv``, ``run_info.json``).
    run : str
        Run name (the served seed's folder name).
    model_seed : int
        Seed of the model that charted the paths.
    model : dict
        ``decoder, spread, channels, supervised_dim, latent_scale`` of that model.

    Returns
    -------
    pd.DataFrame
        One row per successful path.
    """
    report = pickle.loads((folder / "report.pkl").read_bytes())
    settings = _settings(
        pd.read_csv(folder / "samples.csv"),
        json.loads((folder / "run_info.json").read_text()),
    )
    rows, moves = [], []
    for result in report.results:
        if result.error is not None:
            continue
        s = settings.loc[int(result.sample_idx)]
        metrics, move = path_metrics(
            result.path_z,
            result.p_win_curve,
            PathSetting(
                anchor_s=float(s["anchor_s"]),
                window_start_s=float(s["window_start_s"]),
                race=int(s["race"]),
            ),
            model["supervised_dim"],
            model["latent_scale"],
            model["decoder"],
            model["spread"],
            model["channels"],
        )
        channels, times = feedback_focus(result.top_k_features_raw)
        rows.append(
            {
                "run": run,
                "model_seed": model_seed,
                "sample_idx": int(result.sample_idx),
                "method": result.method_name,
                **s.to_dict(),
                "p_win_start": float(result.p_win_start),
                "p_win_gain": float(result.p_win_gain),
                **metrics,
                "feedback_channels": float(channels),
                "feedback_times": float(times),
            }
        )
        moves.append(move)
    return add_personalisation(pd.DataFrame(rows), np.array(moves))


def _load_model(
    results: Path, seed: int, train, experiment_dir: Path, device: torch.device
) -> dict:
    """
    Load one final model and what the metrics need from it.

    Parameters
    ----------
    results : Path
        ``final_results.json``.
    seed : int
        Model seed.
    train : EventSplit
        Raw training split (per-tick spread).
    experiment_dir : Path
        ``output/eval/<experiment>`` (the seed's training export).
    device : torch.device
        Device of the decoder.

    Returns
    -------
    dict
        ``decoder, spread, channels, supervised_dim, latent_scale, names``.

    Raises
    ------
    click.ClickException
        If the seed's training export is missing.
    """
    from latent_trainer.evaluation.advice_outcome import is_controllable
    from latent_trainer.evaluation.predict import load_event_model
    from latent_trainer.models.event_guided_vae import suEventGuidedVAE
    from latent_trainer.paths.adapter import is_advice_channel
    from latent_trainer.paths.latents import TickLatents

    _, checkpoint = final_checkpoint(results, seed)
    vae = cast(suEventGuidedVAE, load_event_model(checkpoint, device).model)
    names = list(vae.transform.output_names)
    channels = np.array(
        [i for i, n in enumerate(names) if is_advice_channel(n) and is_controllable(n)]
    )
    spread = scaled_tick_spread(
        train.stat_values, train.stat_tick, copy.deepcopy(vae.transform).cpu()
    )
    stem = experiment_dir / "latents" / f"train_s{seed}"
    if not stem.with_suffix(".npz").exists():
        raise click.ClickException(
            f"{stem}.npz missing; run export-latents --seed {seed}"
        )
    sup = int(vae.supervised_dim)
    mu = TickLatents.load(stem).mu[:, :, :sup].astype(np.float64)
    latent_scale = mu.reshape(-1, sup).std(axis=0)
    return {
        "decoder": model_decoder(vae, device),
        "spread": spread,
        "channels": channels,
        "supervised_dim": sup,
        "latent_scale": np.where(latent_scale > 0, latent_scale, 1.0),
        "names": [names[i] for i in channels],
    }


def _summaries(per_path: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Per run, seed and method: median and IQR; and the mean over seeds.

    Parameters
    ----------
    per_path : pd.DataFrame
        All paths.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        ``summary`` (long: run, model_seed, method, metric, n, median, q25,
        q75) and ``summary_seeds`` (run, method, metric, n_seeds, mean, std of
        the per-seed medians; runs read with more than one seed only).
    """
    long = per_path.melt(
        id_vars=["run", "model_seed", "method"],
        value_vars=[m for m in SUMMARY_METRICS if m in per_path],
        var_name="metric",
    ).dropna(subset=["value"])
    grouped = long.groupby(["run", "model_seed", "method", "metric"], sort=False)
    summary = grouped["value"].agg(
        n="size",
        median="median",
        q25=lambda v: v.quantile(0.25),
        q75=lambda v: v.quantile(0.75),
    )
    summary = summary.reset_index()
    seeds = summary.groupby(["run", "method", "metric"], sort=False)["median"].agg(
        n_seeds="size", mean="mean", std="std"
    )
    seeds = seeds.reset_index()
    return summary, seeds[seeds["n_seeds"] > 1].reset_index(drop=True)


def _outcome_frame(
    per_path: pd.DataFrame, advice_dir: Path, outcome_run: str, served: int
) -> pd.DataFrame:
    """
    Join the outcome run's paths with the real-outcome test's moments.

    Parameters
    ----------
    per_path : pd.DataFrame
        All paths.
    advice_dir : Path
        ``advice-outcome`` output with ``states.parquet`` and ``advice.npz``.
    outcome_run : str
        The run the advice test read (``--strategy_run``).
    served : int
        Served seed.

    Returns
    -------
    pd.DataFrame
        The outcome run's paths with ``won, logit_p, align`` and ``cos_A``.

    Raises
    ------
    click.ClickException
        If the advice test read another run or lacks its advice vectors.
    """
    from latent_trainer.evaluation.advice_outcome import alignment

    info = json.loads((advice_dir / "run_info.json").read_text())
    if info.get("strategy_run") != outcome_run:
        raise click.ClickException(
            f"{advice_dir} read {info.get('strategy_run')}, not {outcome_run}"
        )
    if not (advice_dir / "advice.npz").exists():
        raise click.ClickException(
            f"{advice_dir / 'advice.npz'} missing; rerun advice-outcome"
        )
    states = pd.read_parquet(advice_dir / "states.parquet")
    advice = np.load(advice_dir / "advice.npz")
    moments = states[states["anchor_set"] == "moments"]
    at = {
        (int(g), int(p), round(float(t), 3)): i
        for i, g, p, t in zip(
            moments.index, moments["game"], moments["player"], moments["start_s"]
        )
    }
    paths = per_path[
        (per_path["run"] == outcome_run) & (per_path["model_seed"] == served)
    ].copy()
    paths["state"] = [
        at.get((int(g), int(p), round(float(t), 3)), -1)
        for g, p, t in zip(paths["game"], paths["player"], paths["start_s"])
    ]
    paths = paths[paths["state"] >= 0].reset_index(drop=True)
    rows = paths["state"].to_numpy()
    paths["game"] = states.loc[rows, "game"].to_numpy()
    paths["won"] = states.loc[rows, "won"].to_numpy()
    paths["logit_p"] = states.loc[rows, "logit_p"].to_numpy()
    paths["align"] = [
        states.at[i, f"align_{m}"] if f"align_{m}" in states else np.nan
        for i, m in zip(rows, paths["method"])
    ]
    paths["cos_A"] = [
        alignment(advice["A"][i], advice[m][i], advice["scale"][i])
        if m in advice
        else np.nan
        for i, m in zip(rows, paths["method"])
    ]
    return paths


def _confirm(frozen: list[dict], boots: dict, interactions: list[dict]) -> list[dict]:
    """
    Test the frozen hypotheses: one-sided bootstrap p, Holm-adjusted.

    Parameters
    ----------
    frozen : list[dict]
        ``method, metric, sign`` from :func:`read_hypotheses`.
    boots : dict
        Interaction bootstrap per ``(method, metric)``.
    interactions : list[dict]
        Interaction estimates with ``method`` and ``metric``.

    Returns
    -------
    list[dict]
        One row per hypothesis; untestable ones get NaN and are not adjusted.
    """
    estimate = {(r["method"], r["metric"]): r for r in interactions}
    keys = [(h["method"], h["metric"]) for h in frozen]
    p_values = [
        one_sided_p(boots[key], h["sign"]) if key in boots else float("nan")
        for key, h in zip(keys, frozen)
    ]
    adjusted = iter(holm([p for p in p_values if np.isfinite(p)]))
    rows = []
    for key, h, p in zip(keys, frozen, p_values):
        row = estimate.get(key, {})
        p_holm = next(adjusted) if np.isfinite(p) else float("nan")
        rows.append(
            {
                "method": h["method"],
                "metric": h["metric"],
                "sign": "+" if h["sign"] > 0 else "-",
                "coef": row.get("coef", np.nan),
                "coef_low": row.get("coef_low", np.nan),
                "coef_high": row.get("coef_high", np.nan),
                "p": p,
                "p_holm": p_holm,
                "supported": bool(p_holm < 0.05),
            }
        )
    return rows


def _plot(summary: pd.DataFrame, run: str, seed: int):
    """
    Median and IQR of each metric per strategy, for one run.

    Parameters
    ----------
    summary : pd.DataFrame
        Long summary of :func:`_summaries`.
    run : str
        Run shown.
    seed : int
        Model seed shown.

    Returns
    -------
    matplotlib.figure.Figure
        One small panel per metric.
    """
    import matplotlib.pyplot as plt

    from latent_trainer.analysis.eda import style

    part = summary[(summary["run"] == run) & (summary["model_seed"] == seed)]
    metrics = [m for m in SUMMARY_METRICS if m in set(part["metric"])]
    methods = list(dict.fromkeys(part["method"]))
    n_cols = 4
    n_rows = int(np.ceil(len(metrics) / n_cols))
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=style.figure_size("double", 0.22 * n_rows),
        squeeze=False,
        sharey=True,
    )
    y = np.arange(len(methods))[::-1]
    for ax, metric in zip(axes.flat, metrics):
        rows = part[part["metric"] == metric].set_index("method").reindex(methods)
        ax.errorbar(
            rows["median"],
            y,
            xerr=[rows["median"] - rows["q25"], rows["q75"] - rows["median"]],
            fmt="o",
            color=style.NEUTRAL_COLOR,
            ms=3,
            lw=1,
        )
        ax.set_title(metric, fontsize="small")
        ax.set_yticks(y, methods)
    for ax in list(axes.flat)[len(metrics) :]:
        ax.set_visible(False)
    fig.tight_layout()
    return fig


@click.command("path-geometry")
@click.option(
    "--results",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=OUTPUT_DIR / "hpo" / "event_v1" / "final_results.json",
    show_default=True,
    help="final_results.json of the event model.",
)
@click.option(
    "--cache",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=DATA_DIR / "cached_dataset_events.pt",
    show_default=True,
    help="Training cache (the per-tick spread of each channel).",
)
@click.option("--split", type=click.Choice(SPLITS), default="val", show_default=True)
@click.option(
    "--runs",
    default="5min,10min,moments_end,moments_end_all",
    show_default=True,
    help="Served seed's run folders under paths_<split>/.",
)
@click.option(
    "--seed_runs",
    default="",
    help="Runs also read for every other final seed (<run>_s<seed>), e.g. "
    "5min,10min,moments_end.",
)
@click.option(
    "--outcome_run",
    default="moments_end_all",
    show_default=True,
    help="Run related to real outcomes; empty skips the outcome link.",
)
@click.option(
    "--advice_run",
    default="",
    help="advice-outcome folder of the outcome run; default "
    "advice_outcome_<split>_controllable_allmoments.",
)
@click.option(
    "--hypotheses",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Frozen hypotheses (committed JSON); tested one-sided with Holm.",
)
@click.option("--n_boot", type=int, default=1000, show_default=True)
@click.option("--seed", type=int, default=42, show_default=True)
@click.option(
    "--force", is_flag=True, default=False, help="Overwrite a test or ood output."
)
def cmd_path_geometry(
    results: Path,
    cache: Path,
    split: str,
    runs: str,
    seed_runs: str,
    outcome_run: str,
    advice_run: str,
    hypotheses: Path | None,
    n_boot: int,
    seed: int,
    force: bool,
) -> None:
    """
    Measure how the strategies chart their paths, and relate it to real wins.

    Reads saved strategy runs only (no strategy is rerun). Per path:
    smoothness, focus in the latent and in decoded stats, the time profile of
    the decoded change, and how personal the direction is. On the outcome run
    each metric is related to the real-outcome alignment coefficient (thirds,
    and an interaction model). Writes ``path_geometry_<split>/``.

    Parameters
    ----------
    results : Path
        ``final_results.json`` of the event model.
    cache : Path
        Events cache (training split).
    split : str
        ``val``, ``test`` or ``ood``.
    runs : str
        Served seed's runs.
    seed_runs : str
        Runs read for every final seed.
    outcome_run : str
        Run related to real outcomes.
    advice_run : str
        ``advice-outcome`` folder of the outcome run.
    hypotheses : Path | None
        Frozen hypotheses to test.
    n_boot : int
        Bootstrap resamples of games.
    seed : int
        Seed of the bootstrap.
    force : bool
        Overwrite a test or ``ood`` output.

    Raises
    ------
    click.ClickException
        If a run or input is missing, or the hypotheses are not committed.
    """
    from latent_trainer.analysis.eda import style
    from latent_trainer.features.data_utils import load_event_cache

    started = time.time()
    info = json.loads(results.read_text())
    served = int(info["served"]["seed"])
    seeds = sorted(int(run["seed"]) for run in info["runs"])
    experiment_dir = OUTPUT_DIR / "eval" / results.parent.name
    paths_dir = split_dir(experiment_dir, "paths", split)
    out_dir = split_dir(experiment_dir, "path_geometry", split)
    guard(out_dir, split, force)
    run_names = [r for r in runs.split(",") if r]
    every_seed = [r for r in seed_runs.split(",") if r]
    folders = [(run, served, paths_dir / run) for run in run_names]
    folders += [
        (run, s, seed_run_dir(paths_dir / run, s, served))
        for run in every_seed
        for s in seeds
        if s != served
    ]
    missing = [str(f) for _, _, f in folders if not (f / "report.pkl").exists()]
    if missing:
        raise click.ClickException("runs missing:\n  " + "\n  ".join(missing))
    record = None
    frozen: list[dict] = []
    if hypotheses is not None:
        try:
            frozen = read_hypotheses(hypotheses)
            record = frozen_record(hypotheses)
        except ValueError as error:
            raise click.ClickException(str(error)) from error
    advice_dir = experiment_dir / (
        advice_run or f"advice_outcome_{split}_controllable_allmoments"
    )
    if outcome_run and not (advice_dir / "states.parquet").exists():
        raise click.ClickException(f"{advice_dir / 'states.parquet'} missing")

    click.echo("Loading the training cache ...")
    train = load_event_cache(cache).train
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    parts = []
    for model_seed in sorted({s for _, s, _ in folders}):
        model = _load_model(results, model_seed, train, experiment_dir, device)
        for run, s, folder in folders:
            if s != model_seed:
                continue
            tick = time.time()
            frame = _run_rows(folder, run, model_seed, model)
            click.echo(
                f"  {folder.name}: {len(frame)} paths in {time.time() - tick:.0f} s"
            )
            parts.append(frame)
    per_path = pd.concat(parts, ignore_index=True)

    rng = np.random.default_rng(seed)
    thirds, interactions, boots = [], [], {}
    if outcome_run:
        click.echo("Relating the metrics to real outcomes ...")
        tick = time.time()
        outcome = _outcome_frame(per_path, advice_dir, outcome_run, served)
        per_path = per_path.merge(
            outcome[["run", "model_seed", "sample_idx", "method", "cos_A"]],
            on=["run", "model_seed", "sample_idx", "method"],
            how="left",
        )
        for method, part in outcome.groupby("method", sort=False):
            for metric in OUTCOME_METRICS:
                link = outcome_link(part, metric, rng, n_boot)
                if link is None:
                    continue
                key = {"method": method, "metric": metric}
                thirds.append(link.thirds.assign(**key))
                interactions.append(key | link.interaction)
                boots[(method, metric)] = link.boot
        click.echo(
            f"  {len(outcome)} paths matched, {len(interactions)} links "
            f"in {time.time() - tick:.0f} s"
        )
    confirm = _confirm(frozen, boots, interactions) if frozen else []

    summary, summary_seeds = _summaries(per_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    per_path.to_parquet(out_dir / "per_path.parquet")
    summary.to_csv(out_dir / "summary.csv", index=False)
    summary_seeds.to_csv(out_dir / "summary_seeds.csv", index=False)
    if thirds:
        pd.concat(thirds).to_csv(out_dir / "outcome_thirds.csv", index=False)
        pd.DataFrame(interactions).to_csv(
            out_dir / "outcome_interaction.csv", index=False
        )
    if confirm:
        pd.DataFrame(confirm).to_csv(out_dir / "confirm.csv", index=False)
    style.apply_style()
    shown = outcome_run or run_names[0]
    style.save_figure(_plot(summary, shown, served), out_dir / "figures", "geometry")
    (out_dir / "run_info.json").write_text(
        json.dumps(
            {
                "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "results": str(results),
                "split": split,
                "served_seed": served,
                "runs": run_names,
                "seed_runs": every_seed,
                "outcome_run": outcome_run,
                "advice_run": str(advice_dir) if outcome_run else "",
                "hypotheses": str(hypotheses) if hypotheses else None,
                "hypotheses_commit": record,
                "n_boot": n_boot,
                "seed": seed,
                "n_paths": len(per_path),
                "seconds": round(time.time() - started, 1),
            },
            indent=2,
        )
    )
    main = summary[(summary["run"] == shown) & (summary["model_seed"] == served)]
    table = main.pivot(index="method", columns="metric", values="median")
    with pd.option_context("display.width", 200):
        click.echo(f"\n{shown}, served seed, medians:")
        click.echo(table[[c for c in PRINTED if c in table]].round(3).to_string())
        if confirm:
            click.echo("\nFrozen hypotheses:")
            click.echo(pd.DataFrame(confirm).round(4).to_string(index=False))
    click.echo(f"Done in {time.time() - started:.0f} s. Outputs in {out_dir}/")
