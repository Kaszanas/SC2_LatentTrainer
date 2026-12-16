"""
Three-signal feedback analysis for latent-space paths.

Given a path through latent space (from any strategy) and a decoder +
score function, computes three complementary feedback signals:

1. **Raw delta** (start → end) — overall direction of change.
2. **Minimum-viable delta** — change only up to the P(win)=0.5 crossover.
3. **P(win)-gain-weighted delta** — features weighted by how much
   P(win) improved at each step.

The module is model-agnostic: it accepts callables for decoding and
scoring so it works with any model architecture.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import torch


def compute_feedback(
    path_z: np.ndarray,
    *,
    decode_fn: Callable[[torch.Tensor], torch.Tensor],
    score_fn: Callable[[torch.Tensor], torch.Tensor],
    norm_mean: np.ndarray | torch.Tensor,
    norm_std: np.ndarray | torch.Tensor,
    feature_names: list[str],
    top_k: int = 10,
    method_name: str = "",
    device: torch.device | None = None,
    rank_scale: np.ndarray | None = None,
) -> dict:
    """
    Compute three-signal feedback along a latent-space path.

    Parameters
    ----------
    path_z : np.ndarray
        Path waypoints, ``[n_waypoints, latent_dim]``.
    decode_fn : Callable[[torch.Tensor], torch.Tensor]
        ``z [N, D] -> x_hat [N, F]`` in normalised feature space; called under
        ``torch.no_grad()``.
    score_fn : Callable[[torch.Tensor], torch.Tensor]
        ``z [N, D] -> P(win)`` of shape ``[N]`` or ``[N, 1]``.
    norm_mean : np.ndarray | torch.Tensor
        Training feature mean, ``[1, F]`` or ``[F]``.
    norm_std : np.ndarray | torch.Tensor
        Training feature std, ``[1, F]`` or ``[F]``.
    feature_names : list[str]
        Feature names, length ``F``.
    top_k : int
        Features in each ranked table, by default 10.
    method_name : str
        Label of the path method, e.g. ``"OT"``, by default "".
    device : torch.device | None
        Device the path is moved to before decoding, by default None.
    rank_scale : np.ndarray | None
        Per-feature training SD in original units, ``[F]``. When given, the
        tables rank features by ``|delta| / rank_scale`` (so channels of
        different units compare) and rows gain ``delta_sd``; None ranks by
        ``|delta|`` in original units (the paper), by default None.

    Returns
    -------
    dict
        Ranked tables ``raw``, ``minimum_viable`` and ``gain_weighted`` with
        their labels, plus raw arrays (``_raw_delta`` etc.) and ``_p_vals``.
    """
    if isinstance(norm_mean, torch.Tensor):
        norm_mean = norm_mean.cpu().numpy()
    if isinstance(norm_std, torch.Tensor):
        norm_std = norm_std.cpu().numpy()

    norm_mean = np.asarray(norm_mean).reshape(1, -1)
    norm_std = np.asarray(norm_std).reshape(1, -1)

    path_tensor = torch.tensor(path_z, dtype=torch.float32)
    if device is not None:
        path_tensor = path_tensor.to(device)

    with torch.no_grad():
        x_decoded = decode_fn(path_tensor).cpu().numpy()
        p_vals = score_fn(path_tensor).cpu().numpy().squeeze()

    # Inverse-transform to original feature scale
    x_orig = x_decoded * norm_std + norm_mean
    x_start = x_orig[0]
    x_end = x_orig[-1]

    # Signal 1: Raw start → end delta
    raw_delta = x_end - x_start

    # Signal 2: Minimum-viable delta (stop at P(win) ≥ 0.5 crossover)
    cross_idx = np.where(np.diff(np.sign(p_vals - 0.5)))[0]
    if len(cross_idx) > 0:
        threshold_wp = cross_idx[0] + 1
        mv_delta = x_orig[threshold_wp] - x_start
        mv_p = p_vals[threshold_wp]
        mv_label = f"waypoint {threshold_wp}/{len(p_vals) - 1}  (P(win)={mv_p:.3f})"
    else:
        mid = len(p_vals) // 2
        mv_delta = x_orig[mid] - x_start
        mv_p = p_vals[mid]
        mv_label = f"midpoint (P(win)={mv_p:.3f}, no crossing found)"

    # Signal 3: P(win)-gain-weighted delta
    p_gains = np.diff(p_vals).clip(min=0)
    x_steps = np.diff(x_orig, axis=0)
    if p_gains.sum() > 0:
        weighted_delta = (x_steps * p_gains[:, None]).sum(0) / p_gains.sum()
    else:
        weighted_delta = raw_delta.copy()

    # Build ranked feedback tables (raw units, or training SDs if a scale is given):
    scale = None if rank_scale is None else np.asarray(rank_scale).reshape(-1)

    def _rank_table(delta: np.ndarray, label: str):
        size = np.abs(delta) if scale is None else np.abs(delta) / scale
        # Only features that changed are ranked: ties at zero would fill the
        # table in arbitrary order (a path that barely moves has no feedback).
        size = np.where(np.isfinite(size), size, 0.0)
        ranked = np.argsort(size)[::-1]
        ranked = ranked[size[ranked] > 0]
        rows = []
        for i in ranked[:top_k]:
            row = {
                "priority": int(np.where(ranked == i)[0][0]) + 1,
                "feature": feature_names[i],
                "current": float(x_start[i]),
                "target": float(x_start[i] + delta[i]),
                "delta": float(delta[i]),
                "direction": "+" if delta[i] > 0 else "-",
            }
            if scale is not None:
                row["delta_sd"] = float(delta[i] / scale[i])
            rows.append(row)
        return rows, label

    raw_rows, raw_lbl = _rank_table(raw_delta, "Full path  (start -> end)")
    mv_rows, mv_lbl = _rank_table(mv_delta, f"Minimum viable  ({mv_label})")
    wgt_rows, wgt_lbl = _rank_table(weighted_delta, "P(win)-gain weighted")

    return {
        "method": method_name,
        "raw": raw_rows,
        "raw_label": raw_lbl,
        "minimum_viable": mv_rows,
        "mv_label": mv_lbl,
        "gain_weighted": wgt_rows,
        "wgt_label": wgt_lbl,
        "_raw_delta": raw_delta,
        "_mv_delta": mv_delta,
        "_weighted_delta": weighted_delta,
        "_x_start": x_start,
        "_x_orig": x_orig,
        "_p_vals": p_vals,
        "_mv_crossover_wp": int(cross_idx[0]) if len(cross_idx) > 0 else None,
    }


def print_feedback_report(feedback: dict, *, top_k: int = 10) -> None:
    """
    Print the three ranked feedback tables to stdout.

    Parameters
    ----------
    feedback : dict
        Output of :func:`compute_feedback`.
    top_k : int
        Rows printed per table, by default 10.
    """
    method = feedback.get("method", "")
    header = f"  {'Feature':<22}  {'Current':>9}  {'Target':>9}  {'Delta':>9}"
    sep = "  " + "-" * 54

    print(f"\n{'=' * 60}")
    print(f"  [{method}] FEEDBACK REPORT  --  top {top_k} features")
    print(f"{'=' * 60}")

    for key, lbl_key in [
        ("raw", "raw_label"),
        ("minimum_viable", "mv_label"),
        ("gain_weighted", "wgt_label"),
    ]:
        print(f"\n  -- {feedback[lbl_key]}")
        print(header)
        print(sep)
        for r in feedback[key]:
            print(
                f"  {r['feature']:<22}  {r['current']:>9.3f}"
                f"  {r['target']:>9.3f}  {r['direction']} {abs(r['delta']):>7.3f}"
            )
