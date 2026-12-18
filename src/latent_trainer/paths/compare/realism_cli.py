"""CLI command: path-realism (decoded latent route vs straight stat-space line)."""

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
    load_split,
    split_dir,
    training_cache_sha,
)
from latent_trainer.features.event_transform import TICK_INTERVAL_LOOPS
from latent_trainer.features.perception_action_cycle import GAME_LOOPS_PER_SECOND
from latent_trainer.paths.adapter import anchor_loop
from latent_trainer.paths.compare.geometry import (
    frozen_record,
    model_decoder,
    read_hypotheses,
)
from latent_trainer.paths.compare.geometry_cli import _settings
from latent_trainer.paths.compare.realism import (
    K_NEAREST,
    METRIC,
    N_ROUTE,
    STRATEGIES,
    ReferenceBanks,
    confirm,
    kth_distance,
    observed_state,
    path_realism,
    route_points,
    summarise,
)
from latent_trainer.settings import DATA_DIR, OUTPUT_DIR


@click.command("path-realism")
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
    help="Main events cache (training reference and spread).",
)
@click.option(
    "--splits",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=DATA_DIR / "splits.json",
    show_default=True,
)
@click.option("--split", type=click.Choice(SPLITS), default="val", show_default=True)
@click.option("--ood_parts", type=int, multiple=True, help="Amateur shards (all).")
@click.option(
    "--run",
    default="moments_end_all",
    show_default=True,
    help="Served seed's strategy run under paths_<split>/ (amateurs: "
    "moments_end_d4000).",
)
@click.option(
    "--hypotheses",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Frozen hypotheses (committed JSON); required on test and ood.",
)
@click.option(
    "--max_samples",
    type=int,
    default=0,
    help="Moments drawn at random (0: all); validation debugging only.",
)
@click.option("--n_boot", type=int, default=1000, show_default=True)
@click.option("--seed", type=int, default=42, show_default=True)
@click.option("--force", is_flag=True, help="Overwrite a test or ood output.")
def cmd_path_realism(
    results: Path,
    cache: Path,
    splits: Path,
    split: str,
    ood_parts: tuple[int, ...],
    run: str,
    hypotheses: Path | None,
    max_samples: int,
    n_boot: int,
    seed: int,
    force: bool,
) -> None:
    """
    Compare each decoded latent route with the straight stat-space line.

    Reads a saved strategy run (no strategy is rerun). Per path of the five
    paper strategies: the route resampled to 20 points and decoded at the
    anchor tick, the straight line between its decoded endpoints, and each
    point's distance to the 10th nearest training state of the same tick and
    matchup (channels scaled by the training spread at that tick). Writes
    ``realism_<split>/``; with ``--hypotheses`` it tests the frozen file.

    Parameters
    ----------
    results : Path
        ``final_results.json`` of the event model.
    cache : Path
        Main events cache.
    splits : Path
        Split manifest.
    split : str
        ``val``, ``test`` or ``ood``.
    ood_parts : tuple[int, ...]
        Amateur shards; the same as the strategy run's.
    run : str
        Strategy run folder.
    hypotheses : Path | None
        Frozen hypotheses.
    max_samples : int
        Moments drawn (validation only); 0 keeps all.
    n_boot : int
        Bootstrap resamples of games.
    seed : int
        Seed of the draw and the bootstrap.
    force : bool
        Overwrite a test or ``ood`` output.

    Raises
    ------
    click.ClickException
        If an input is missing, the hypotheses are missing off validation or
        not committed, a subsample is asked for off validation, or the run's
        games do not match the loaded split.
    """
    from latent_trainer.evaluation.predict import load_event_model
    from latent_trainer.models.event_guided_vae import suEventGuidedVAE
    from latent_trainer.tracking.mlflow_utils import run_provenance

    started = time.time()
    info = json.loads(results.read_text())
    served = int(info["served"]["seed"])
    experiment_dir = OUTPUT_DIR / "eval" / results.parent.name
    folder = split_dir(experiment_dir, "paths", split) / run
    out_dir = split_dir(experiment_dir, "realism", split)
    guard(out_dir, split, force)
    if split != "val" and hypotheses is None:
        raise click.ClickException(f"--hypotheses is required on {split}.")
    if split != "val" and max_samples:
        raise click.ClickException("--max_samples is for validation debugging only.")
    for name in ("report.pkl", "samples.csv", "run_info.json"):
        if not (folder / name).exists():
            raise click.ClickException(f"{folder / name} missing.")
    frozen: list[dict] = []
    record = None
    if hypotheses is not None:
        try:
            frozen = read_hypotheses(hypotheses, allowed=(METRIC,))
            record = frozen_record(hypotheses)
        except ValueError as error:
            raise click.ClickException(str(error)) from error

    click.echo("Loading the caches and the model ...")
    data = load_split(results, cache, splits, split, ood_parts)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, checkpoint = final_checkpoint(results, served)
    vae = cast(suEventGuidedVAE, load_event_model(checkpoint, device).model)
    transform = copy.deepcopy(vae.transform).cpu()
    train = data.reference.train
    decoder = model_decoder(vae, device)
    banks = ReferenceBanks(train, transform)

    samples = pd.read_csv(folder / "samples.csv")
    settings = _settings(samples, json.loads((folder / "run_info.json").read_text()))
    replay_of = samples.set_index("sample_idx")["replay_id"]
    report = pickle.loads((folder / "report.pkl").read_bytes())
    by_sample: dict[int, list] = {}
    for result in report.results:
        if result.error is None and result.method_name in STRATEGIES:
            by_sample.setdefault(int(result.sample_idx), []).append(result)
    chosen = sorted(by_sample)
    if max_samples and max_samples < len(chosen):
        draw = np.random.default_rng(seed).choice(chosen, max_samples, replace=False)
        chosen = sorted(int(i) for i in draw)

    click.echo(f"Scoring the paths of {len(chosen)} moments ...")
    tick_started = time.time()
    rows = []
    for sample_idx in chosen:
        s = settings.loc[sample_idx]
        game, player = int(s["game"]), int(s["player"])
        # Checks: the run's game is the loaded split's game.
        if data.ids[game] != replay_of[sample_idx]:
            raise click.ClickException(
                f"sample {sample_idx}: game {game} is {data.ids[game]}, "
                f"the run says {replay_of[sample_idx]}"
            )
        race, opponent = int(s["race"]), int(s["opponent_race"])
        tick = anchor_loop(float(s["anchor_s"])) // TICK_INTERVAL_LOOPS
        scale = banks.spread(tick)
        use = np.isfinite(scale)
        bank = banks.at(tick, race, opponent)[:, use] / scale[use]
        # Reference: the player's own observed state at the anchor tick.
        real = observed_state(data.data, game, player, tick)
        with torch.no_grad():
            real_model = transform(torch.as_tensor(real[None], dtype=torch.float32))
        real_scaled = real_model.double().numpy()[:, use] / scale[use]
        d_real = float(kth_distance(real_scaled, bank, K_NEAREST)[0])
        paths = by_sample[sample_idx]
        routes = np.concatenate([route_points(r.path_z, N_ROUTE) for r in paths])
        seconds = np.array([tick * TICK_INTERVAL_LOOPS / GAME_LOOPS_PER_SECOND])
        decoded = decoder(routes, seconds, race)[:, 0, :].astype(np.float64)
        decoded = decoded[:, use] / scale[use]
        for i, result in enumerate(paths):
            route = decoded[i * N_ROUTE : (i + 1) * N_ROUTE]
            rows.append(
                {
                    "sample_idx": sample_idx,
                    "method": result.method_name,
                    "game": game,
                    "player": player,
                    "anchor_s": float(s["anchor_s"]),
                    "tick": tick,
                    "race": race,
                    "opponent_race": opponent,
                    "bank_size": len(bank),
                    "n_channels": int(use.sum()),
                    "d_real": d_real,
                    **path_realism(route, bank, K_NEAREST),
                }
            )
    per_path = pd.DataFrame(rows)
    click.echo(
        f"  {len(per_path)} paths in {time.time() - tick_started:.0f} s; "
        f"{int(per_path[METRIC].isna().sum())} without a ratio"
    )

    rng = np.random.default_rng(seed)
    summary, thirds, boots = summarise(per_path, rng, n_boot)
    confirmed = confirm(frozen, summary, boots) if frozen else None

    out_dir.mkdir(parents=True, exist_ok=True)
    per_path.to_parquet(out_dir / "per_path.parquet")
    summary.to_csv(out_dir / "summary.csv", index=False)
    thirds.to_csv(out_dir / "by_chord.csv", index=False)
    if confirmed is not None:
        confirmed.to_csv(out_dir / "confirm.csv", index=False)
    provenance = run_provenance(
        served, data.reference.splits_sha256, training_cache_sha(results), cache
    )
    (out_dir / "run_info.json").write_text(
        json.dumps(
            {
                "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "results": str(results),
                "split": split,
                "sources": data.sources,
                "served_seed": served,
                "run": run,
                "methods": list(STRATEGIES),
                "k": K_NEAREST,
                "n_points": N_ROUTE,
                "n_paths": len(per_path),
                "n_moments": len(chosen),
                "max_samples": max_samples,
                "n_boot": n_boot,
                "seed": seed,
                "hypotheses": str(hypotheses) if hypotheses else None,
                "hypotheses_commit": record,
                "git_commit": provenance["prov_git_commit"],
                "git_dirty": provenance["prov_git_dirty"],
                "seconds": round(time.time() - started, 1),
            },
            indent=2,
        )
    )
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        click.echo("\nPer strategy (R < 0: the decoded route is more realistic):")
        click.echo(summary.round(3).to_string(index=False))
        if confirmed is not None:
            click.echo("\nFrozen hypotheses (one-sided, Holm):")
            click.echo(confirmed.round(4).to_string(index=False))
    click.echo(f"Done in {time.time() - started:.0f} s. Outputs in {out_dir}/")
