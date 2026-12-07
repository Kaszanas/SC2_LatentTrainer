"""
Axis-by-axis ("Manhattan") paths: one latent dim at a time.

* :func:`path_staircase` walks from the start to another strategy's endpoint
  one supervised dim at a time. The next dim is the one whose full move gives
  the highest P(win) from the current point, so the route says what to fix
  first; the endpoint (and so the gain) is the base strategy's.
* :func:`path_coordinate_ascent` climbs P(win) by moving one dim per step: the
  dim with the steepest slope of the win logit plus a density term, within a
  budget of dims it may touch; it stops at the target P(win).

Both keep the corners of the route (where the moving dim changes), so a path
keeps its shape when it is thinned to the run's number of points.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch

from latent_trainer.paths.strategies.gradient_ascent import _kde_log_density


def _score(
    score_fn: Callable[[torch.Tensor], torch.Tensor], z: np.ndarray
) -> np.ndarray:
    """
    P(win) of latents.

    Parameters
    ----------
    score_fn : Callable[[torch.Tensor], torch.Tensor]
        P(win) of ``[N, D]`` latents.
    z : np.ndarray
        ``[N, D]`` latents.

    Returns
    -------
    np.ndarray
        ``[N]`` probabilities.
    """
    with torch.no_grad():
        return score_fn(torch.as_tensor(z, dtype=torch.float32)).cpu().numpy()


def path_staircase(
    z_start: np.ndarray,
    z_end: np.ndarray,
    *,
    score_fn: Callable[[torch.Tensor], torch.Tensor],
    steps_per_dim: int = 4,
) -> np.ndarray:
    """
    Walk to an endpoint one dim at a time, the most useful dim first.

    Parameters
    ----------
    z_start, z_end : np.ndarray
        ``[D]`` start and the base strategy's endpoint (supervised dims).
    score_fn : Callable[[torch.Tensor], torch.Tensor]
        P(win) of ``[N, D]`` latents.
    steps_per_dim : int
        Points along each dim's move, by default 4.

    Returns
    -------
    np.ndarray
        ``[1 + steps_per_dim * n_moved, D]``; ends exactly at ``z_end``.
    """
    z = np.asarray(z_start, dtype=float).copy()
    end = np.asarray(z_end, dtype=float)
    remaining = [j for j in range(len(z)) if end[j] != z[j]]
    path = [z.copy()]
    while remaining:
        # Each candidate finishes one remaining dim from the current point:
        candidates = np.repeat(z[None], len(remaining), axis=0)
        candidates[np.arange(len(remaining)), remaining] = end[remaining]
        j = remaining[int(np.argmax(_score(score_fn, candidates)))]
        start = z[j]
        for k in range(1, steps_per_dim + 1):
            z[j] = start + (end[j] - start) * k / steps_per_dim
            path.append(z.copy())
        z[j] = end[j]
        remaining.remove(j)
    return np.array(path)


def thin_axis_path(path: np.ndarray, max_points: int) -> np.ndarray:
    """
    Keep the corners of an axis-by-axis path, and fill up to ``max_points``.

    Parameters
    ----------
    path : np.ndarray
        ``[n, D]`` points, consecutive points differing in one dim.
    max_points : int
        Most points kept.

    Returns
    -------
    np.ndarray
        The first and last points and every corner (the last point before the
        moving dim changes), then evenly spaced others while room remains; if
        the corners alone are too many, evenly spaced corners.
    """
    if len(path) <= max_points:
        return path
    moving = np.argmax(np.abs(np.diff(path, axis=0)), axis=1)
    corners = np.flatnonzero(np.diff(moving) != 0) + 1
    keep = np.unique(np.concatenate([[0, len(path) - 1], corners]))
    if len(keep) > max_points:
        keep = keep[np.linspace(0, len(keep) - 1, max_points).round().astype(int)]
    else:
        others = np.setdiff1d(np.arange(len(path)), keep)
        room = max_points - len(keep)
        pick = others[np.linspace(0, len(others) - 1, room).round().astype(int)]
        keep = np.union1d(keep, pick)
    return path[np.unique(keep)]


def path_coordinate_ascent(
    z_start: np.ndarray,
    *,
    logit_fn: Callable[[torch.Tensor], torch.Tensor],
    score_fn: Callable[[torch.Tensor], torch.Tensor],
    Z_ref: np.ndarray,
    step: float = 0.1,
    max_steps: int = 100,
    max_dims: int = 4,
    density_weight: float = 0.3,
    kde_bandwidth: float = 0.5,
    convergence_threshold: float = 0.95,
    max_points: int = 60,
    device: torch.device | None = None,
) -> np.ndarray:
    """
    Climb P(win) one dim per step, within a budget of dims.

    Parameters
    ----------
    z_start : np.ndarray
        ``[D]`` starting latent (supervised dims).
    logit_fn : Callable[[torch.Tensor], torch.Tensor]
        Win logit of ``[N, D]`` latents (the slope).
    score_fn : Callable[[torch.Tensor], torch.Tensor]
        P(win) of ``[N, D]`` latents (the stopping check).
    Z_ref : np.ndarray
        ``[N, D]`` reference winners for the density term.
    step : float
        Move per step along the chosen dim, by default 0.1.
    max_steps : int
        Most steps, by default 100.
    max_dims : int
        Most distinct dims the path may move, by default 4.
    density_weight : float
        Weight of the winners' log-density slope, by default 0.3.
    kde_bandwidth : float
        Bandwidth of that density, by default 0.5.
    convergence_threshold : float
        P(win) at which to stop, by default 0.95.
    max_points : int
        Most points returned (corners kept), by default 60.
    device : torch.device | None
        Device; None picks CUDA if available.

    Returns
    -------
    np.ndarray
        ``[n, D]`` from the start; consecutive points differ in one dim.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ref = torch.as_tensor(Z_ref, dtype=torch.float32, device=device)
    z = torch.as_tensor(np.asarray(z_start), dtype=torch.float32, device=device)
    used: list[int] = []
    path = [z.cpu().numpy().copy()]
    for _ in range(max_steps):
        with torch.no_grad():
            if float(score_fn(z[None]).squeeze()) >= convergence_threshold:
                break
        point = z.clone().requires_grad_(True)
        logit_fn(point[None]).sum().backward()
        slope = point.grad.detach().clone()  # type: ignore[union-attr]
        point = z.clone().requires_grad_(True)
        _kde_log_density(point, ref, kde_bandwidth).backward()
        slope += density_weight * point.grad.detach()  # type: ignore[union-attr]
        size = slope.abs()
        if len(used) >= max_dims:
            allowed = torch.zeros_like(size, dtype=torch.bool)
            allowed[used] = True
            size = torch.where(allowed, size, torch.zeros_like(size))
        j = int(torch.argmax(size))
        if float(size[j]) <= 0:
            break
        z = z.clone()
        z[j] += step * torch.sign(slope[j])
        if j not in used:
            used.append(j)
        path.append(z.cpu().numpy().copy())
    return thin_axis_path(np.array(path), max_points)
