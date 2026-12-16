"""
OT-Flow Matching model for losing→winning latent transport.

Implements Conditional Flow Matching with Optimal Transport mini-batch pairing
(Lipman et al. 2022 / Tong et al. 2023).  For each mini-batch the EMD transport
plan is computed to pair losing and winning latents optimally before the
standard linear-interpolant / constant-velocity training objective is applied.

The flow can optionally be conditioned on the game time and the matchup
(``n_matchups > 0``): the event model's "championship flow" transports a
player's state at game time ``tau`` onto the winners of the same matchup at
the same time. Without conditions it is the paper's flow, unchanged.
"""

from __future__ import annotations

import math

import numpy as np
import ot
import torch
import torch.nn as nn
import torch.nn.functional as F
from lightning import LightningModule

# Periods (game minutes) of the Fourier features of the game-time condition:
TIME_PERIODS: tuple[float, ...] = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0)
MATCHUP_EMBEDDING = 8


class VelocityMLP(nn.Module):
    """
    Time-conditioned velocity field ``v(z, t[, c]) -> dz/dt``.

    Parameters
    ----------
    latent_dim : int
        Latent dimensionality.
    hidden_dim : int
        Hidden layer width, by default 256.
    cond_dim : int
        Width of an extra condition vector, by default 0 (none).
    """

    def __init__(
        self, latent_dim: int, hidden_dim: int = 256, cond_dim: int = 0
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim + 1 + cond_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(
        self, z: torch.Tensor, t: torch.Tensor, cond: torch.Tensor | None = None
    ) -> torch.Tensor:
        """
        Evaluate the velocity field.

        Parameters
        ----------
        z : torch.Tensor
            Latents, ``[N, latent_dim]``.
        t : torch.Tensor
            Times in ``[0, 1]``, ``[N, 1]``.
        cond : torch.Tensor | None
            Condition vectors ``[N, cond_dim]``, by default None.

        Returns
        -------
        torch.Tensor
            Velocities, ``[N, latent_dim]``.
        """
        parts = [z, t] if cond is None else [z, t, cond]
        return self.net(torch.cat(parts, dim=-1))


def ot_pair(z0: torch.Tensor, z1: torch.Tensor) -> torch.Tensor:
    """
    Re-order ``z1`` by the exact EMD plan so row ``i`` is ``z0[i]``'s partner.

    Parameters
    ----------
    z0, z1 : torch.Tensor
        Source and target latents, ``[B, D]`` each.

    Returns
    -------
    torch.Tensor
        ``z1`` paired to ``z0``.
    """
    z0_np = z0.detach().cpu().numpy()
    z1_np = z1.detach().cpu().numpy()
    M = ot.dist(z0_np, z1_np, metric="sqeuclidean")
    a, b = ot.unif(len(z0_np)), ot.unif(len(z1_np))
    T = ot.emd(a, b, M)
    best_indices = np.argmax(T, axis=1)
    return z1[best_indices]


class LitOTFlowMatching(LightningModule):
    """
    Lightning module for OT-paired flow matching from losing to winning latents.

    Each training mini-batch is re-paired with the exact EMD transport plan, so
    the velocity field follows the shortest trajectories between the two
    distributions. With ``n_matchups > 0`` the field is also conditioned on
    game minutes (Fourier features) and a matchup id (embedding); batches then
    carry ``(z_losing, z_winning, minutes, matchup)`` and come from one
    (time, matchup) bucket each, so the pairing stays within a situation.

    Parameters
    ----------
    latent_dim : int
        Latent dimensionality.
    hidden_dim : int
        Hidden width of the velocity network, by default 256.
    learning_rate : float
        Adam learning rate, by default 1e-3.
    n_matchups : int
        Number of matchup ids; 0 (the default) is the unconditioned flow.
    """

    def __init__(
        self,
        latent_dim: int,
        hidden_dim: int = 256,
        learning_rate: float = 1e-3,
        n_matchups: int = 0,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()
        self.learning_rate = learning_rate
        self.n_matchups = n_matchups
        cond_dim = 0
        if n_matchups > 0:
            self.matchup_embedding = nn.Embedding(n_matchups, MATCHUP_EMBEDDING)
            cond_dim = MATCHUP_EMBEDDING + 2 * len(TIME_PERIODS)
            self.register_buffer(
                "frequencies",
                torch.tensor([2 * math.pi / p for p in TIME_PERIODS]),
                persistent=False,
            )
        self.net = VelocityMLP(
            latent_dim=latent_dim, hidden_dim=hidden_dim, cond_dim=cond_dim
        )

    @property
    def conditional(self) -> bool:
        """Return whether the field is conditioned on time and matchup."""
        return self.n_matchups > 0

    def condition(self, minutes: torch.Tensor, matchup: torch.Tensor) -> torch.Tensor:
        """
        Encode game minutes and matchup ids as condition vectors.

        Parameters
        ----------
        minutes : torch.Tensor
            Game minutes ``[N]``.
        matchup : torch.Tensor
            Matchup ids ``[N]``.

        Returns
        -------
        torch.Tensor
            ``[N, cond_dim]``.
        """
        angles = minutes.float().unsqueeze(-1) * self.frequencies
        return torch.cat(
            [
                torch.sin(angles),
                torch.cos(angles),
                self.matchup_embedding(matchup.long()),
            ],
            dim=-1,
        )

    def forward(
        self, z: torch.Tensor, t: torch.Tensor, cond: torch.Tensor | None = None
    ) -> torch.Tensor:
        """
        Evaluate the velocity field.

        Parameters
        ----------
        z : torch.Tensor
            Latents, ``[N, latent_dim]``.
        t : torch.Tensor
            Times in ``[0, 1]``, ``[N, 1]``.
        cond : torch.Tensor | None
            Encoded conditions (see :meth:`condition`), by default None.

        Returns
        -------
        torch.Tensor
            Velocities, ``[N, latent_dim]``.
        """
        return self.net(z, t, cond)

    def _flow_loss(self, batch: tuple, pair: bool) -> torch.Tensor:
        """
        Flow-matching MSE on one batch.

        Parameters
        ----------
        batch : tuple
            ``(z0, z1)`` or ``(z0, z1, minutes, matchup)``.
        pair : bool
            Re-pair ``z1`` to ``z0`` by exact OT first.

        Returns
        -------
        torch.Tensor
            MSE between predicted and target velocities.
        """
        z0, z1 = batch[0], batch[1]
        cond = self.condition(batch[2], batch[3]) if len(batch) == 4 else None
        if pair:
            z1 = ot_pair(z0, z1)
        t = torch.rand((z0.shape[0], 1), device=self.device)
        z_t = (1 - t) * z0 + t * z1
        return F.mse_loss(self(z_t, t, cond), z1 - z0)

    def training_step(self, batch: tuple, batch_idx: int) -> torch.Tensor:
        """
        Re-pair the batch by exact OT and regress the straight-line velocity.

        Parameters
        ----------
        batch : tuple
            ``(z_losing, z_winning)``, each ``[B, latent_dim]``, plus
            ``(minutes, matchup)`` ``[B]`` for a conditioned flow.
        batch_idx : int
            Index of the batch.

        Returns
        -------
        torch.Tensor
            MSE between predicted and target velocities.
        """
        loss = self._flow_loss(batch, pair=True)
        self.log("train_loss", loss, prog_bar=True, on_step=False, on_epoch=True)
        return loss

    def validation_step(self, batch: tuple, batch_idx: int) -> None:
        """
        Log the flow-matching MSE on a validation batch.

        The unconditioned flow scores the batch as given (no re-pairing), as
        the paper did; the conditioned flow re-pairs within the bucket, as in
        training, so the validation loss measures the same objective.

        Parameters
        ----------
        batch : tuple
            As in :meth:`training_step`.
        batch_idx : int
            Index of the batch.
        """
        loss = self._flow_loss(batch, pair=len(batch) == 4)
        self.log("val_loss", loss, prog_bar=True, on_step=False, on_epoch=True)

    def configure_optimizers(self):
        """
        Create the Adam optimizer.

        Returns
        -------
        torch.optim.Adam
            Optimizer over all parameters.
        """
        return torch.optim.Adam(self.parameters(), lr=self.learning_rate)

    def _cond_for(
        self, n: int, condition: tuple[float, int] | None, device: torch.device
    ) -> torch.Tensor | None:
        """
        Encode one (minutes, matchup) condition for ``n`` rows.

        Parameters
        ----------
        n : int
            Rows.
        condition : tuple[float, int] | None
            ``(game minutes, matchup id)``, or None for no condition.
        device : torch.device
            Device.

        Returns
        -------
        torch.Tensor | None
            ``[n, cond_dim]`` or None.

        Raises
        ------
        ValueError
            If a conditioned flow gets no condition, or the other way round.
        """
        if condition is None:
            if self.conditional:
                raise ValueError("this flow needs a (minutes, matchup) condition")
            return None
        if not self.conditional:
            raise ValueError("this flow takes no condition")
        minutes = torch.full((n,), float(condition[0]), device=device)
        matchup = torch.full((n,), int(condition[1]), device=device, dtype=torch.long)
        return self.condition(minutes, matchup)

    @torch.no_grad()
    def predict_path(
        self,
        z_start: np.ndarray,
        steps: int = 20,
        t_max: float = 1.0,
        condition: tuple[float, int] | None = None,
    ) -> np.ndarray:
        """
        Euler integration from z_start through the learned velocity field.

        Parameters
        ----------
        z_start:
            Starting latent vector, shape ``(latent_dim,)``.
        steps:
            Number of Euler integration steps.
        t_max:
            Integration end time (default 1.0 = full transport).
        condition:
            ``(game minutes, matchup id)`` for a conditioned flow, by default
            None.

        Returns
        -------
        np.ndarray
            Trajectory of shape ``(steps + 1, latent_dim)``.
        """
        self.eval()
        device = next(self.parameters()).device
        z = torch.as_tensor(z_start, device=device, dtype=torch.float32)
        if z.dim() == 1:
            z = z.unsqueeze(0)
        cond = self._cond_for(z.shape[0], condition, device)

        dt = t_max / steps
        trajectory = [z.cpu().numpy().squeeze()]

        for i in range(steps):
            t = torch.full((z.shape[0], 1), i / steps, device=device)
            v = self(z, t, cond)
            z = z + v * dt
            trajectory.append(z.cpu().numpy().squeeze())

        return np.array(trajectory)

    def predict_path_guided(
        self,
        z_start: np.ndarray,
        score_fn,
        guidance_scale: float = 0.05,
        steps: int = 20,
        t_max: float = 1.0,
        condition: tuple[float, int] | None = None,
    ) -> np.ndarray:
        """
        Euler integration with classifier guidance.

        At each step the velocity field is augmented by the gradient of the
        score function (P(win)) with respect to the current latent.  This
        steers the path toward the high-P(win) subset of the winning
        distribution rather than the unweighted average.

        Parameters
        ----------
        z_start:
            Starting latent vector, shape ``(latent_dim,)``.
        score_fn:
            Callable ``(z: Tensor[batch, latent_dim]) → Tensor[batch]``
            returning P(win) ∈ [0, 1].  Must support autograd.
        guidance_scale:
            Weight on the score gradient relative to the flow velocity.
            Larger values push harder toward high-P(win) regions but may
            leave the learned manifold.
        steps:
            Number of Euler integration steps.
        t_max:
            Integration end time.
        condition:
            ``(game minutes, matchup id)`` for a conditioned flow, by default
            None.

        Returns
        -------
        np.ndarray
            Trajectory of shape ``(steps + 1, latent_dim)``.
        """
        self.eval()
        device = next(self.parameters()).device
        z = torch.as_tensor(z_start, device=device, dtype=torch.float32)
        if z.dim() == 1:
            z = z.unsqueeze(0)
        cond = self._cond_for(z.shape[0], condition, device)

        dt = t_max / steps
        trajectory = [z.detach().cpu().numpy().squeeze()]

        for i in range(steps):
            t = torch.full((z.shape[0], 1), i / steps, device=device)

            with torch.no_grad():
                v = self(z, t, cond)

            # Classifier guidance: ∇_z P(win), normalised to unit norm so that
            # guidance_scale is a consistent fraction of the flow step size
            # regardless of how large or small the raw gradient happens to be.
            z_g = z.detach().requires_grad_(True)
            score = score_fn(z_g)
            score.sum().backward()
            grad = z_g.grad.detach()
            grad_unit = grad / (grad.norm(dim=-1, keepdim=True) + 1e-8)

            z = z.detach() + dt * (v + guidance_scale * grad_unit)
            trajectory.append(z.detach().cpu().numpy().squeeze())

        return np.array(trajectory)


class ConditionedFlow:
    """
    A conditioned flow bound to one (minutes, matchup) condition.

    It has the unconditioned flow's ``predict_path`` and
    ``predict_path_guided`` signatures, so the paper's path code runs it
    unchanged.

    Parameters
    ----------
    flow : LitOTFlowMatching
        A conditioned flow.
    minutes : float
        Game minutes of the analysed state.
    matchup : int
        Matchup id (see ``paths.flow_event.matchup_id``).
    """

    def __init__(self, flow: LitOTFlowMatching, minutes: float, matchup: int) -> None:
        self.flow = flow
        self.condition = (float(minutes), int(matchup))

    def predict_path(
        self, z_start: np.ndarray, steps: int = 20, t_max: float = 1.0
    ) -> np.ndarray:
        """
        Integrate the bound flow (see :meth:`LitOTFlowMatching.predict_path`).

        Parameters
        ----------
        z_start : np.ndarray
            Starting latent.
        steps : int
            Euler steps, by default 20.
        t_max : float
            Integration end time, by default 1.0.

        Returns
        -------
        np.ndarray
            Trajectory ``(steps + 1, latent_dim)``.
        """
        return self.flow.predict_path(z_start, steps, t_max, condition=self.condition)

    def predict_path_guided(
        self,
        z_start: np.ndarray,
        score_fn,
        guidance_scale: float = 0.05,
        steps: int = 20,
        t_max: float = 1.0,
    ) -> np.ndarray:
        """
        Integrate the bound flow with classifier guidance.

        Parameters
        ----------
        z_start : np.ndarray
            Starting latent.
        score_fn : Callable
            P(win) of latents, differentiable.
        guidance_scale : float
            Weight of the guidance, by default 0.05.
        steps : int
            Euler steps, by default 20.
        t_max : float
            Integration end time, by default 1.0.

        Returns
        -------
        np.ndarray
            Trajectory ``(steps + 1, latent_dim)``.
        """
        return self.flow.predict_path_guided(
            z_start,
            score_fn,
            guidance_scale=guidance_scale,
            steps=steps,
            t_max=t_max,
            condition=self.condition,
        )
