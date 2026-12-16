"""Outer loop: runs all methods across N samples and returns a ComparisonReport."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from sklearn.neighbors import KernelDensity

from latent_trainer.paths.compare.results import (
    ComparisonReport,
    MethodSpec,
    PathRunResult,
)
from latent_trainer.paths.compare.runners import run_method
from latent_trainer.paths.data import (
    build_path_context,
    compute_loss_latents,
    compute_win_latents,
    encode_player,
    get_supervised_dim,
    load_model_and_data,
)


def run_comparison(
    *,
    model_path: Path,
    dataset_path: Path,
    method_specs: Sequence[MethodSpec],
    n_samples: int,
    n_steps: int,
    top_k: int,
    seed: int,
    flow_checkpoint: Path | None,
) -> ComparisonReport:
    """
    Run every method on the same samples and collect per-run metrics.

    Both players are encoded once and the encodings reused for all samples.

    Parameters
    ----------
    model_path : Path
        Guided VAE checkpoint.
    dataset_path : Path
        Dense cache (its test split is used).
    method_specs : Sequence[MethodSpec]
        Methods to run.
    n_samples : int
        Samples to analyse; 0 uses all.
    n_steps : int
        Waypoints per path.
    top_k : int
        Features per feedback table.
    seed : int
        Seed for sample selection.
    flow_checkpoint : Path | None
        Flow checkpoint for ``neural_flow`` methods.

    Returns
    -------
    ComparisonReport
        All per-run results and the run configuration.
    """
    # Load model and data once:
    print("Loading model and data...")
    guided_vae, X, y = load_model_and_data(
        model_path=model_path,
        cached_dataset_filepath=dataset_path,
    )
    labels = y.cpu().numpy()
    labels_tensor = y
    print(f"  Dataset size: {len(X)} samples")

    # Encode both players once:
    print("Encoding latent space...")
    latents_p0 = encode_player(vae=guided_vae.model, data=X[:, 0, :])
    latents_p1 = encode_player(vae=guided_vae.model, data=X[:, 1, :])

    # Compute shared tensors once:
    win_latents = compute_win_latents(
        labels_tensor=labels_tensor,
        latents_p0=latents_p0,
        latents_p1=latents_p1,
    )
    loss_latents = compute_loss_latents(
        labels_tensor=labels_tensor,
        latents_p0=latents_p0,
        latents_p1=latents_p1,
    )
    all_latents = torch.cat([latents_p0, latents_p1], dim=0)

    # Fit KDE on winning latents (supervised dims only) once — used for geometry metrics.
    # Using supervised dims ensures the density metric reflects proximity to the winning
    # cluster in the outcome-relevant subspace, not the class-agnostic free dims.
    sup_dim = get_supervised_dim(guided_vae)
    win_np = win_latents.detach().cpu().numpy()
    win_kde = KernelDensity(kernel="gaussian", bandwidth=0.5).fit(win_np[:, :sup_dim])
    print(f"  Winning latents: {len(win_np)}")

    # Filter / sample indices:
    all_indices = np.arange(len(labels))
    if n_samples == 0 or n_samples >= len(all_indices):
        sample_indices = all_indices
    else:
        rng = np.random.default_rng(seed)
        sample_indices = rng.choice(all_indices, size=n_samples, replace=False)
        sample_indices = np.sort(sample_indices)

    n_evaluated = len(sample_indices)
    print(
        f"  Evaluating {n_evaluated} samples x {len(method_specs)} methods "
        f"= {n_evaluated * len(method_specs)} runs"
    )

    # Load flow model once if needed:
    flow_model = None
    needs_flow = any(s.requires_flow_checkpoint for s in method_specs)
    if needs_flow:
        if flow_checkpoint is None:
            print(
                "  WARNING: neural_flow spec present but no --flow_checkpoint provided - skipping."
            )
            method_specs = [s for s in method_specs if not s.requires_flow_checkpoint]
        else:
            from latent_trainer.paths.flow import LitOTFlowMatching

            print(f"  Loading flow model from {flow_checkpoint}...")
            flow_model = LitOTFlowMatching.load_from_checkpoint(flow_checkpoint)
            flow_model.eval()
            flow_model = flow_model.to(
                torch.device("cuda" if torch.cuda.is_available() else "cpu")
            )

    # Main loop:
    results: list[PathRunResult] = []
    for run_idx, chosen in enumerate(sample_indices):
        chosen = int(chosen)
        ctx = build_path_context(
            guided_vae=guided_vae,
            X=X,
            labels=labels,
            labels_tensor=labels_tensor,
            latents_p0=latents_p0,
            latents_p1=latents_p1,
            chosen=chosen,
        )
        earlier: dict[str, np.ndarray] = {}
        # Staircases follow their base strategy's path, so they run last:
        for spec in sorted(method_specs, key=lambda s: s.strategy == "staircase"):
            result = run_method(
                spec=spec,
                ctx=ctx,
                n_steps=n_steps,
                top_k=top_k,
                flow_model=flow_model,
                win_latents=win_latents,
                loss_latents=loss_latents,
                all_latents=all_latents,
                win_kde=win_kde,
                earlier=earlier,
            )
            results.append(result)
            if result.error is None:
                earlier[spec.name] = result.path_z
            status = "OK" if result.error is None else "FAIL"
            print(
                f"  [{run_idx + 1}/{n_evaluated}] sample={chosen} "
                f"method={spec.name:<22} {status}  "
                f"P(win): {result.p_win_start:.3f} -> {result.p_win_end:.3f}"
                + (
                    f"  crossover@{result.crossover_alpha:.2f}"
                    if result.success
                    else "  no crossover"
                )
            )
            if result.error is not None and run_idx == 0:
                print(f"  [ERROR traceback for first failure]\n{result.error}")

    return ComparisonReport(
        n_samples_requested=n_samples,
        n_samples_evaluated=n_evaluated,
        methods=tuple(method_specs),
        results=tuple(results),
        seed=seed,
        model_path=model_path,
        dataset_path=dataset_path,
    )


def save_report(report: ComparisonReport, output_dir: Path) -> Path:
    """
    Pickle a comparison report to ``output_dir/report.pkl``.

    Parameters
    ----------
    report : ComparisonReport
        Report to save.
    output_dir : Path
        Destination directory.

    Returns
    -------
    Path
        Path of the written file.
    """
    path = output_dir / "report.pkl"
    with open(path, "wb") as f:
        pickle.dump(report, f)
    print(f"  Report saved to {path}")
    return path


def load_report(path: Path) -> ComparisonReport:
    """
    Load a report pickled by :func:`save_report`.

    Only load files you created: unpickling runs arbitrary code.

    Parameters
    ----------
    path : Path
        ``report.pkl`` file.

    Returns
    -------
    ComparisonReport
        The loaded report.
    """
    with open(path, "rb") as f:
        return pickle.load(f)
