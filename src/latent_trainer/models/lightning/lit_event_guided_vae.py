"""Lightning module training the causal event-stream guided VAE."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from latent_trainer.features.perception_action_cycle import GAME_LOOPS_PER_SECOND
from latent_trainer.models.event_guided_vae import (
    PairHead,
    pair_mask,
    suEventGuidedVAE,
)
from latent_trainer.models.lightning.guided_base import GuidedAdversarialModule


def pair_rows(batch: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    List the (game, tick) rows both players have, with per-game weights.

    Every game gets the same total weight, however long it is, and the
    weights of a batch sum to 1.

    Parameters
    ----------
    batch : dict
        Output of ``collate_event_sequences``.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        Game index ``[N]``, tick index ``[N]`` and weight ``[N]``.
    """
    mask = pair_mask(batch)
    games, ticks = mask.nonzero(as_tuple=True)
    per_game = mask.sum(dim=1).float()
    n_games = (per_game > 0).sum().clamp(min=1)
    weight = 1.0 / (per_game[games] * n_games)
    return games, ticks, weight


def tick_weights(batch: dict) -> torch.Tensor:
    """
    Return the per-game weights as a ``[B, S]`` grid (zero off the pair mask).

    Parameters
    ----------
    batch : dict
        Output of ``collate_event_sequences``.

    Returns
    -------
    torch.Tensor
        Weights summing to 1 over the batch.
    """
    mask = pair_mask(batch).float()
    per_game = mask.sum(dim=1, keepdim=True)
    n_games = (per_game > 0).sum().clamp(min=1)
    return mask / (per_game.clamp(min=1) * n_games)


def cutoff_ticks(
    batch: dict, cutoff_s: float | None
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Return each game's last shared tick at a game time, and which games reach it.

    Reads the per-tick outputs at one game time (e.g. to compare with a model
    trained for that horizon); a game counts only if it lasts until then.
    ``None`` takes every game at its last shared tick.

    Parameters
    ----------
    batch : dict
        Output of ``collate_event_sequences``.
    cutoff_s : float | None
        Cutoff in game seconds; None for the whole game.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        Tick index ``[B]`` and inclusion mask ``[B]``.
    """
    mask = pair_mask(batch)
    loops = batch["slice_loops"][:, 0]
    positions = torch.arange(mask.shape[1], device=mask.device)
    last = torch.where(mask, positions, -1).amax(dim=1)
    if cutoff_s is None:
        return last.clamp(min=0), last >= 0
    cutoff_loop = round(cutoff_s * GAME_LOOPS_PER_SECOND)
    before = mask & (loops <= cutoff_loop)
    tick = torch.where(before, positions, -1).amax(dim=1)
    games = torch.arange(mask.shape[0], device=mask.device)
    reaches = (last >= 0) & (loops[games, last.clamp(min=0)] >= cutoff_loop)
    return tick.clamp(min=0), reaches & (tick >= 0)


class LitEventGuidedVAE(GuidedAdversarialModule):
    """
    Lightning module for the causal :class:`suEventGuidedVAE`.

    Every tick both players have is a training row: the outcome head, the
    adversary and the reconstruction all work per tick, each game weighted
    equally (see :func:`pair_rows`). The VAE loss is the masked MSE of each
    tick's latent decoded at that tick and at earlier ticks, plus
    ``forecast_weight`` times the MSE of its next-tick forecast, plus
    ``beta * KL`` (``beta`` ramping linearly from 0 to ``kl_beta`` over
    ``kl_warmup_steps`` training batches). Both heads output logits (safe
    under bf16 autocast) and are antisymmetric in the players. Call
    :meth:`fit_input_transform` on the raw training stats before training;
    the fitted scaling is saved in the checkpoint.

    Parameters
    ----------
    channel_names : list[str]
        Raw stat channel names, in cache order.
    unit_vocab : list[str]
        Unit/upgrade vocabulary (saved for inference).
    event_type_names : list[str]
        Event type vocabulary.
    race_names : list[str]
        Race vocabulary.
    d_model : int
        Model width, by default 128.
    n_heads : int
        Attention heads, by default 4.
    n_layers : int
        Level-2 transformer layers, by default 4.
    ffn_mult : int
        Feed-forward width multiple, by default 4.
    dropout : float
        Dropout, by default 0.1.
    latent_dim : int
        Latent size per player, by default 32.
    supervised_dim : int
        Latent dims per player read by the outcome head, by default 8.
    decoder_width : int
        Decoder hidden width, by default 256.
    decoder_layers : int
        Decoder hidden layers, by default 3.
    learning_rate : float
        Learning rate of the VAE optimizers, by default 3e-4.
    weight_decay : float
        Weight decay of the VAE optimizers, by default 1e-4.
    learning_rate_cls : float
        Learning rate of the adversary, by default 1e-4.
    weight_decay_cls : float
        Weight decay of the adversary, by default 1e-4.
    classification_weight : float
        Weight of the outcome and adversarial losses, by default 10.0.
    kl_beta : float
        Final KL weight, by default 1.0.
    kl_warmup_steps : int
        Training batches over which the KL weight ramps up; 0 disables the
        warm-up, by default 0.
    forecast_weight : float
        Weight of the next-tick forecast loss, by default 1.0.
    level1_mode : str
        Within-tick design (``suEventGuidedVAE.level1_mode``), by default
        ``"query"``.
    joint : bool
        Cross-player attention at level 2 (``suEventGuidedVAE.joint``), by
        default False.
    adversary_on_mu : bool
        The adversary also reads the noise-free latent ``mu``, not only
        samples, so the free dims are cleared of outcome information where the
        downstream analyses read them, by default False.
    data_config : dict | None
        Dataset settings to record with the model (``slice_ticks``,
        ``drop_tail_frac``, ``max_events_per_slice``), by default None.
    objective_weights : dict[str, float] | None
        Weights of ``val_vae_loss`` and ``val_cls_loss`` in ``val_objective``,
        by default 0.5 each.

    Notes
    -----
    Validation runs whole games once and scores every tick, exactly as
    training does: ``val_cls_loss`` and ``val_acc`` are means over all ticks,
    each game weighted equally, so no game time is singled out.
    ``val_acc_final`` is the accuracy at each game's last tick (a diagnostic).
    ``val_objective`` is the weighted sum of ``val_vae_loss`` and
    ``val_cls_loss`` (``objective_weights``).
    """

    def __init__(
        self,
        channel_names: list[str],
        unit_vocab: list[str],
        event_type_names: list[str],
        race_names: list[str],
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 4,
        ffn_mult: int = 4,
        dropout: float = 0.1,
        latent_dim: int = 32,
        supervised_dim: int = 8,
        decoder_width: int = 256,
        decoder_layers: int = 3,
        learning_rate: float = 3e-4,
        weight_decay: float = 1e-4,
        learning_rate_cls: float = 1e-4,
        weight_decay_cls: float = 1e-4,
        classification_weight: float = 10.0,
        kl_beta: float = 1.0,
        kl_warmup_steps: int = 0,
        forecast_weight: float = 1.0,
        level1_mode: str = "query",
        joint: bool = False,
        adversary_on_mu: bool = False,
        data_config: dict | None = None,
        objective_weights: dict[str, float] | None = None,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()
        self.objective_weights = objective_weights or {
            "val_vae_loss": 0.5,
            "val_cls_loss": 0.5,
        }
        self._val_sums: dict[str, torch.Tensor | float] = {}
        self._row_weight: torch.Tensor | None = None

        self.supervised_dim = supervised_dim
        self.latent_dim = latent_dim
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.learning_rate_cls = learning_rate_cls
        self.weight_decay_cls = weight_decay_cls
        self.classification_weight = classification_weight
        self.kl_beta = kl_beta
        self.kl_warmup_steps = kl_warmup_steps
        self.forecast_weight = forecast_weight
        self.adversary_on_mu = adversary_on_mu
        self.automatic_optimization = False

        self.model = suEventGuidedVAE(
            channel_names=channel_names,
            n_units=len(unit_vocab),
            n_event_types=len(event_type_names),
            n_races=len(race_names),
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            ffn_mult=ffn_mult,
            dropout=dropout,
            latent_dim=latent_dim,
            supervised_dim=supervised_dim,
            decoder_width=decoder_width,
            decoder_layers=decoder_layers,
            level1_mode=level1_mode,
            joint=joint,
        )
        self.adversarial_classifier = PairHead(latent_dim - supervised_dim)
        # Training batches seen, for the KL warm-up; a buffer so it is checkpointed.
        self.register_buffer("kl_step", torch.tensor(0, dtype=torch.long))

    def fit_input_transform(self, raw_train_stats: torch.Tensor) -> LitEventGuidedVAE:
        """
        Fit the model's input scaling on the raw training stat values.

        Parameters
        ----------
        raw_train_stats : torch.Tensor
            ``bundle.train.stat_values`` ``[N, C]``.

        Returns
        -------
        LitEventGuidedVAE
            ``self``.
        """
        self.model.transform.fit(raw_train_stats)
        return self

    def forward(self, batch: dict) -> dict[str, torch.Tensor]:
        """
        Run the underlying :class:`suEventGuidedVAE`.

        Parameters
        ----------
        batch : dict
            Output of ``collate_event_sequences``.

        Returns
        -------
        dict[str, torch.Tensor]
            See :meth:`suEventGuidedVAE.forward`.
        """
        return self.model(batch)

    def _current_beta(self) -> float | torch.Tensor:
        """
        Return the KL weight for this step (full weight outside training).

        Computed on the device from the ``kl_step`` buffer, so it never waits
        for the GPU.

        Returns
        -------
        float | torch.Tensor
            ``kl_beta`` scaled by the warm-up progress while training.
        """
        if not self.training or self.kl_warmup_steps <= 0:
            return self.kl_beta
        progress = (self.kl_step.float() / self.kl_warmup_steps).clamp(max=1.0)
        return self.kl_beta * progress

    def _losses(self, batch: dict) -> tuple[torch.Tensor, dict, dict]:
        """
        Run the model and compute the per-game-weighted VAE loss.

        Parameters
        ----------
        batch : dict
            Output of ``collate_event_sequences``.

        Returns
        -------
        tuple[torch.Tensor, dict, dict]
            ``recon + forecast_weight * forecast + beta * kl``, the model's
            outputs, and ``recon_loss``, ``forecast_loss``, ``kl`` and
            ``kl_beta`` for logging.
        """
        out = self.model(batch)
        weight = tick_weights(batch).unsqueeze(1) / 2  # [B, 1, S]; both players
        valid = out["recon_valid"].float()  # [B, 2, S, Q]
        error = ((out["recon"].float() - out["target"].float()) ** 2).mean(dim=-1)

        def weighted_mean(
            cells: torch.Tensor, cell_valid: torch.Tensor
        ) -> torch.Tensor:
            counts = cell_valid.sum(-1)
            per_tick = (cells * cell_valid).sum(-1) / counts.clamp(min=1)
            tick_weight = weight * (counts > 0).float()
            return (per_tick * tick_weight).sum() / tick_weight.sum().clamp(min=1e-12)

        recon_loss = weighted_mean(error[..., :-1], valid[..., :-1])
        forecast_loss = weighted_mean(error[..., -1:], valid[..., -1:])
        mu, logvar = out["mu"].float(), out["logvar"].float()
        kl_cells = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).mean(dim=-1)
        kl = (kl_cells * weight).sum() / weight.sum().clamp(min=1e-12)
        beta = self._current_beta()
        if self.training:
            self.kl_step += 1
        loss = recon_loss + self.forecast_weight * forecast_loss + beta * kl
        logs = {
            "recon_loss": recon_loss,
            "forecast_loss": forecast_loss,
            "kl": kl,
            "kl_beta": beta,
        }
        return loss, out, logs

    # Validation over every tick from one pass:
    def on_validation_epoch_start(self) -> None:
        """Reset the validation sums."""
        self._val_sums = {}

    def validation_step(self, batch: dict, batch_idx: int, dataloader_idx: int = 0):
        """
        Accumulate one batch's per-tick losses, each game weighted equally.

        Parameters
        ----------
        batch : dict
            Output of ``collate_event_sequences`` (whole games).
        batch_idx : int
            Index of the batch.
        dataloader_idx : int
            Index of the validation dataloader (one is used), by default 0.

        Returns
        -------
        torch.Tensor
            VAE loss plus the weighted classification loss.
        """
        vae_loss, out, extra = self._losses(batch)
        label = batch["label"].float()
        n_games = float(label.shape[0])

        # Every tick, each game weighing 1 / n_games (as in training).
        weight = tick_weights(batch)  # [B, S], sums to 1
        tick_label = label.unsqueeze(1).expand_as(weight)
        logit = out["logit"].float()
        bce = F.binary_cross_entropy_with_logits(logit, tick_label, reduction="none")
        correct = ((logit > 0).float() == tick_label).float()
        cls_loss = (bce * weight).sum()

        # The last tick of each game, as a diagnostic.
        tick, included = cutoff_ticks(batch, None)
        games = torch.arange(label.shape[0], device=label.device)
        final_correct = ((logit[games, tick] > 0).float() == label).float()

        sums = self._val_sums
        whole_batch = {
            "vae": vae_loss,
            "recon": extra["recon_loss"],
            "forecast": extra["forecast_loss"],
            "kl": extra["kl"],
            "cls": cls_loss,
            "correct": (correct * weight).sum(),
        }
        # Sums stay on the device; they are read once per epoch.
        for name, value in whole_batch.items():
            sums[name] = sums.get(name, 0.0) + value.detach().double() * n_games
        sums["n"] = sums.get("n", 0.0) + n_games
        sums["final_correct"] = sums.get("final_correct", 0.0) + (
            (final_correct * included).sum().double()
        )
        sums["final_n"] = sums.get("final_n", 0.0) + included.sum().double()
        return vae_loss + cls_loss * self.classification_weight

    def on_validation_epoch_end(self) -> None:
        """Log the validation metrics and ``val_objective``."""
        sums = self._val_sums
        n = float(sums.get("n", 0.0))
        if n == 0:
            return
        metrics = {
            "val_vae_loss": float(sums["vae"]) / n,
            "val_cls_loss": float(sums["cls"]) / n,
            "val_acc": float(sums["correct"]) / n * 100,
            "val_acc_final": float(sums["final_correct"])
            / max(float(sums["final_n"]), 1.0)
            * 100,
            "val_recon_loss": float(sums["recon"]) / n,
            "val_forecast_loss": float(sums["forecast"]) / n,
            "val_kl": float(sums["kl"]) / n,
        }
        metrics["val_loss"] = (
            metrics["val_vae_loss"]
            + metrics["val_cls_loss"] * self.classification_weight
        )
        for name, value in metrics.items():
            self.log(name, value, prog_bar=name != "val_kl", sync_dist=True)
        objective = sum(w * metrics[m] for m, w in self.objective_weights.items())
        self.log("val_objective", objective, prog_bar=True, sync_dist=True)

    # Hooks of GuidedAdversarialModule (rows are (game, tick) pairs):
    def _unpack(self, batch: dict) -> tuple[dict, torch.Tensor]:
        """
        Return the batch with its tick rows and the ``[N, 1]`` row labels.

        Parameters
        ----------
        batch : dict
            Output of ``collate_event_sequences``.

        Returns
        -------
        tuple[dict, torch.Tensor]
            The batch (plus ``row_game``, ``row_tick``) and the labels of its
            rows; the rows' weights are kept for :meth:`_outcome_loss`.
        """
        games, ticks, weight = pair_rows(batch)
        self._row_weight = weight
        inputs = {**batch, "row_game": games, "row_tick": ticks}
        return inputs, self._prepare_label(batch["label"][games])

    def _vae_forward(self, inputs: dict) -> tuple[torch.Tensor, torch.Tensor, dict]:
        """
        Run the VAE and return the outcome logit of every row.

        Parameters
        ----------
        inputs : dict
            Output of :meth:`_unpack`.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor, dict]
            VAE loss, row logits ``[N, 1]`` and logs.
        """
        loss, out, logs = self._losses(inputs)
        logit = out["logit"][inputs["row_game"], inputs["row_tick"]].unsqueeze(1)
        return loss, logit, logs

    def _outcome_loss(
        self, outcome: torch.Tensor, target: torch.Tensor
    ) -> torch.Tensor:
        """
        Return the per-game-weighted BCE of row logits against row targets.

        Parameters
        ----------
        outcome : torch.Tensor
            Logits ``[N, 1]``.
        target : torch.Tensor
            Target probabilities ``[N, 1]``.

        Returns
        -------
        torch.Tensor
            Weighted mean binary cross-entropy (plain mean if the rows are not
            the current batch's).
        """
        bce = F.binary_cross_entropy_with_logits(
            outcome.float(), target, reduction="none"
        )[:, 0]
        weight = self._row_weight
        if weight is None or weight.shape[0] != bce.shape[0]:
            return bce.mean()
        return (bce * weight).sum()

    def _predicts_player_1(self, outcome: torch.Tensor) -> torch.Tensor:
        """
        Threshold a logit at 0.

        Parameters
        ----------
        outcome : torch.Tensor
            Logits ``[N, 1]``.

        Returns
        -------
        torch.Tensor
            0/1 predictions as float.
        """
        return (outcome > 0).float()

    def _sample_z(self, inputs: dict) -> torch.Tensor:
        """
        Encode and sample per-player latents at every row.

        Parameters
        ----------
        inputs : dict
            Output of :meth:`_unpack`.

        Returns
        -------
        torch.Tensor
            Latents ``[N, 2, latent_dim]``.
        """
        mu, logvar = self.model.encode(inputs)
        z = self.model.reparameterize(mu, logvar)
        return z[inputs["row_game"], :, inputs["row_tick"]]

    def _adversary_latents(self, inputs: dict) -> list[torch.Tensor]:
        """
        Return the latents the adversary reads: samples, and ``mu`` if enabled.

        Parameters
        ----------
        inputs : dict
            Output of :meth:`_unpack`.

        Returns
        -------
        list[torch.Tensor]
            One or two ``[N, 2, latent_dim]`` tensors over the same rows, so
            each keeps the rows' per-game weights.
        """
        if not self.adversary_on_mu:
            return [self._sample_z(inputs)]
        mu, logvar = self.model.encode(inputs)
        z = self.model.reparameterize(mu, logvar)
        rows = (inputs["row_game"], slice(None), inputs["row_tick"])
        return [z[rows], mu[rows]]
