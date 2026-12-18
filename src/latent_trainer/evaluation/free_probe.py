"""
Post-hoc probes of whether the outcome is still readable from the free dims.

The guided VAE trains an adversary on the free dims to hold them at chance.
That adversary is co-trained with the encoder, sees one sampled ``z`` and is
reported on the training games, so it can sit at 50% while the outcome stays
recoverable. Here a fresh probe is fitted on frozen latents of the training
games and scored on the validation games: on the posterior mean (what every
downstream step uses) and on one sample (what the adversary saw), with a
linear probe and, on the adversary's own input, a small MLP.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import cast

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from latent_trainer.evaluation.predict import EVAL_BATCH_SIZE, _loader, autocast_context
from latent_trainer.features.perception_action_cycle import GAME_LOOPS_PER_SECOND
from latent_trainer.features.type import EventSplit
from latent_trainer.models.event_guided_vae import pair_mask, suEventGuidedVAE

VIEWS: tuple[str, ...] = ("supervised", "pair", "free", "free_pair", "free_both")
# Linear probe on every view; the MLP only on the adversary's input:
PROBES: tuple[tuple[str, str], ...] = (
    *((view, "linear") for view in VIEWS),
    ("free_both", "mlp"),
)
LATENTS: tuple[str, ...] = ("mean", "sample")
# Event model probe times (None = each game's last kept tick, the flat model's view):
EVENT_TIMES: dict[str, float | None] = {"5min": 300.0, "10min": 600.0, "end": None}
FLAT_TIME = "end"
MLP_HIDDEN: tuple[int, ...] = (64,)


@dataclass
class GameStates:
    """
    Both players' latent posterior at one state per game.

    Parameters
    ----------
    mu : np.ndarray
        Posterior means ``[G, 2, L]``; index 0 is playerID 1.
    logvar : np.ndarray
        Posterior log-variances ``[G, 2, L]``.
    label : np.ndarray
        ``[G]``; 1 means index 0 (playerID 1) won, as in every cache.
    supervised_dim : int
        Leading dims the outcome head reads.
    """

    mu: np.ndarray
    logvar: np.ndarray
    label: np.ndarray
    supervised_dim: int

    def sampled(self, rng: np.random.Generator) -> GameStates:
        """
        Return one reparameterised draw in place of the mean.

        Parameters
        ----------
        rng : np.random.Generator
            Source of the noise.

        Returns
        -------
        GameStates
            ``mu + exp(logvar / 2) * eps``; ``logvar`` and labels kept.
        """
        noise = rng.standard_normal(self.mu.shape).astype(np.float32)
        return replace(self, mu=self.mu + np.exp(0.5 * self.logvar) * noise)


def player_view(states: GameStates, name: str) -> tuple[np.ndarray, np.ndarray]:
    """
    Return one view of every player-state and whether that player won.

    Rows are all index-0 players first, then all index-1 players, so game
    ``g`` owns rows ``g`` and ``g + G``.

    Parameters
    ----------
    states : GameStates
        One state per game.
    name : str
        ``supervised`` (own supervised dims), ``pair`` (own minus opponent
        supervised dims), ``free`` (own free dims), ``free_pair`` (own minus
        opponent free dims) or ``free_both`` (own then opponent free dims, the
        adversary's input).

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Features ``[2G, d]`` float32 and ``won`` ``[2G]`` bool.

    Raises
    ------
    ValueError
        If ``name`` is not a known view.
    """
    sup = states.supervised_dim
    features, won = [], []
    for player in (0, 1):
        own, opp = states.mu[:, player], states.mu[:, 1 - player]
        if name == "supervised":
            x = own[:, :sup]
        elif name == "pair":
            x = own[:, :sup] - opp[:, :sup]
        elif name == "free":
            x = own[:, sup:]
        elif name == "free_pair":
            x = own[:, sup:] - opp[:, sup:]
        elif name == "free_both":
            x = np.concatenate([own[:, sup:], opp[:, sup:]], axis=1)
        else:
            raise ValueError(f"unknown view {name!r}")
        features.append(x)
        won.append(states.label == (1 if player == 0 else 0))
    return np.concatenate(features).astype(np.float32), np.concatenate(won)


def fit_probe(
    x_train: np.ndarray, y_train: np.ndarray, x_val: np.ndarray, kind: str, seed: int
) -> np.ndarray:
    """
    Fit a standardised probe on training states and score validation states.

    Parameters
    ----------
    x_train : np.ndarray
        Training features.
    y_train : np.ndarray
        Training labels.
    x_val : np.ndarray
        Features to score.
    kind : str
        ``linear`` (logistic regression, the atlas's probe) or ``mlp``.
    seed : int
        Seed of the solver.

    Returns
    -------
    np.ndarray
        ``[len(x_val)]`` probability of a win.

    Raises
    ------
    ValueError
        If ``kind`` is unknown.
    """
    if kind == "linear":
        head = LogisticRegression(max_iter=2000, random_state=seed)
    elif kind == "mlp":
        head = MLPClassifier(
            hidden_layer_sizes=MLP_HIDDEN,
            early_stopping=True,
            max_iter=500,
            random_state=seed,
        )
    else:
        raise ValueError(f"unknown probe {kind!r}")
    probe = make_pipeline(StandardScaler(), head)
    probe.fit(x_train, y_train)
    return probe.predict_proba(x_val)[:, 1]


def game_boot(
    won: np.ndarray, score: np.ndarray, rng: np.random.Generator, n_boot: int
) -> np.ndarray:
    """
    AUCs of game resamples (both players of a game drawn together).

    Parameters
    ----------
    won : np.ndarray
        ``[2G]`` labels in :func:`player_view`'s row order.
    score : np.ndarray
        ``[2G]`` probe scores.
    rng : np.random.Generator
        Source of the resamples.
    n_boot : int
        Replicates.

    Returns
    -------
    np.ndarray
        ``[n_boot]`` AUCs.
    """
    n_games = len(won) // 2
    values = []
    for _ in range(n_boot):
        games = rng.integers(0, n_games, n_games)
        rows = np.concatenate([games, games + n_games])
        values.append(roc_auc_score(won[rows], score[rows]))
    return np.array(values)


def game_interval(
    won: np.ndarray, score: np.ndarray, rng: np.random.Generator, n_boot: int
) -> tuple[float, float]:
    """
    95% interval of the AUC by resampling games (both players together).

    Parameters
    ----------
    won : np.ndarray
        ``[2G]`` labels in :func:`player_view`'s row order.
    score : np.ndarray
        ``[2G]`` probe scores.
    rng : np.random.Generator
        Source of the resamples.
    n_boot : int
        Replicates.

    Returns
    -------
    tuple[float, float]
        2.5% and 97.5% quantiles.
    """
    low, high = np.quantile(game_boot(won, score, rng, n_boot), [0.025, 0.975])
    return float(low), float(high)


def probe_states(
    train: GameStates,
    val: GameStates,
    rng: np.random.Generator,
    seed: int,
    max_train: int = 20_000,
    n_boot: int = 0,
    boots: dict[tuple[str, str, str], np.ndarray] | None = None,
) -> list[dict]:
    """
    Probe every view on the mean and on one sample of the latents.

    Parameters
    ----------
    train : GameStates
        Training games' states (the probes' fit).
    val : GameStates
        Validation games' states (the probes' score).
    rng : np.random.Generator
        Source of the samples, the training subsample and the bootstrap.
    seed : int
        Seed of the probe solvers.
    max_train : int
        Training player-states per probe, by default 20000.
    n_boot : int
        Bootstrap replicates for the intervals; 0 skips them.
    boots : dict | None
        Filled with the bootstrap AUCs per ``(latent, view, probe)`` when
        given (and ``n_boot`` > 0).

    Returns
    -------
    list[dict]
        One row per (latent, view, probe): ``auc``, ``low``, ``high``,
        ``n_train``, ``n_val_games``.
    """
    n_rows = 2 * len(train.label)
    keep = np.arange(n_rows)
    if n_rows > max_train:
        keep = np.sort(rng.choice(n_rows, max_train, replace=False))
    pairs = {
        "mean": (train, val),
        "sample": (train.sampled(rng), val.sampled(rng)),
    }
    rows = []
    for latent in LATENTS:
        fit_on, score_on = pairs[latent]
        for name, kind in PROBES:
            x_train, y_train = player_view(fit_on, name)
            x_val, y_val = player_view(score_on, name)
            score = fit_probe(x_train[keep], y_train[keep], x_val, kind, seed)
            low, high = np.nan, np.nan
            if n_boot:
                boot = game_boot(y_val, score, rng, n_boot)
                low, high = (float(q) for q in np.quantile(boot, [0.025, 0.975]))
                if boots is not None:
                    boots[(latent, name, kind)] = boot
            rows.append(
                {
                    "latent": latent,
                    "view": name,
                    "probe": kind,
                    "auc": float(roc_auc_score(y_val, score)),
                    "low": low,
                    "high": high,
                    "n_train": len(keep),
                    "n_val_games": len(val.label),
                }
            )
    return rows


@torch.no_grad()
def flat_states(
    model, features: torch.Tensor, labels: torch.Tensor, batch_size: int = 1024
) -> GameStates:
    """
    Encode a flat guided VAE's games (one whole-game state per game).

    Parameters
    ----------
    model : LitGuidedVAE
        Trained model, on its device.
    features : torch.Tensor
        Normalised features ``[G, 2, F]`` with the model's input width.
    labels : torch.Tensor
        ``[G]`` labels (1 = playerID 1 won).
    batch_size : int
        Games per forward pass, by default 1024.

    Returns
    -------
    GameStates
        Posterior means and log-variances.
    """
    model.eval()
    device = next(model.parameters()).device
    mus, logvars = [], []
    for start in range(0, len(features), batch_size):
        mu, logvar = model.model.encode(features[start : start + batch_size].to(device))
        mus.append(mu.float().cpu().numpy())
        logvars.append(logvar.float().cpu().numpy())
    return GameStates(
        mu=np.concatenate(mus),
        logvar=np.concatenate(logvars),
        label=labels.long().cpu().numpy(),
        supervised_dim=int(model.model.supervised_dim),
    )


@torch.no_grad()
def event_states(
    model,
    split: EventSplit,
    device: torch.device,
    times: dict[str, float | None],
    batch_size: int = EVAL_BATCH_SIZE,
    bf16: bool = True,
) -> dict[str, GameStates]:
    """
    Encode an event model's games once and keep each game's state at given times.

    A game counts at a time when its horizon reaches it, and its state is the
    last tick at or before it (the rule of ``paths.latents.at_cutoff``); None
    is the game's last kept tick.

    Parameters
    ----------
    model : LitEventGuidedVAE
        Trained model in eval mode on ``device``.
    split : EventSplit
        Split to encode.
    device : torch.device
        Device of the model.
    times : dict[str, float | None]
        Name -> game seconds (None = last kept tick).
    batch_size : int
        Games per batch, by default 32.
    bf16 : bool
        Run under bf16 autocast on CUDA, as training did, by default True.

    Returns
    -------
    dict[str, GameStates]
        One entry per time, games in split order.
    """
    dataset, loader = _loader(model, split, None, batch_size)
    vae = cast(suEventGuidedVAE, model.model)
    autocast = autocast_context(device, bf16)
    cutoffs = {
        name: None if t is None else round(t * GAME_LOOPS_PER_SECOND)
        for name, t in times.items()
    }
    kept: dict[str, dict[str, list]] = {
        name: {"mu": [], "logvar": [], "label": []} for name in times
    }
    position = 0
    for cpu_batch in loader:
        batch = {key: value.to(device) for key, value in cpu_batch.items()}
        with autocast:
            mu, logvar = vae.encode(batch)
        mu_np = mu.float().cpu().numpy()  # [B, 2, S, L]
        logvar_np = logvar.float().cpu().numpy()
        shared = pair_mask(cpu_batch).numpy()
        loops = cpu_batch["slice_loops"][:, 0].numpy()
        labels = cpu_batch["label"].numpy()
        for row in range(shared.shape[0]):
            replay = int(dataset.replay_indices[position])
            position += 1
            ticks = np.flatnonzero(shared[row])
            horizon = int(dataset.horizon_loops[replay])
            for name, cutoff in cutoffs.items():
                if cutoff is None:
                    tick = ticks[-1]
                else:
                    inside = ticks[loops[row, ticks] <= cutoff]
                    if horizon < cutoff or len(inside) == 0:
                        continue
                    tick = inside[-1]
                kept[name]["mu"].append(mu_np[row, :, tick])
                kept[name]["logvar"].append(logvar_np[row, :, tick])
                kept[name]["label"].append(int(labels[row]))
    return {
        name: GameStates(
            mu=np.stack(parts["mu"]),
            logvar=np.stack(parts["logvar"]),
            label=np.asarray(parts["label"]),
            supervised_dim=int(vae.supervised_dim),
        )
        for name, parts in kept.items()
    }


def summarise(per_seed: pd.DataFrame, served_seed: int) -> pd.DataFrame:
    """
    Mean and std over seeds, with the served seed's interval.

    Parameters
    ----------
    per_seed : pd.DataFrame
        Rows of :func:`probe_states` with ``seed`` and ``time``.
    served_seed : int
        Seed whose bootstrap interval is reported.

    Returns
    -------
    pd.DataFrame
        ``time, latent, view, probe, auc_mean, auc_std, n_seeds, served_auc,
        served_low, served_high``.
    """
    keys = ["time", "latent", "view", "probe"]
    summary = (
        per_seed.groupby(keys, sort=False)["auc"]
        .agg(auc_mean="mean", auc_std="std", n_seeds="count")
        .reset_index()
    )
    served = per_seed[per_seed["seed"] == served_seed][[*keys, "auc", "low", "high"]]
    served = served.rename(
        columns={"auc": "served_auc", "low": "served_low", "high": "served_high"}
    )
    return summary.merge(served, on=keys, how="left")


def confirm_probe(
    frozen: list[dict],
    served: pd.DataFrame,
    boots: dict[tuple[str, str, str, str], np.ndarray],
) -> pd.DataFrame:
    """
    Test frozen probe hypotheses: one-sided bootstrap p, Holm-adjusted.

    A hypothesis' method is ``<view>_<probe>_<latent>_<time>`` (e.g.
    ``free_pair_linear_mean_end``); its metric ``auc_minus_half`` is the AUC
    minus 0.5.

    Parameters
    ----------
    frozen : list[dict]
        ``method, metric, sign`` from ``read_hypotheses``.
    served : pd.DataFrame
        The served seed's rows of :func:`probe_states` with ``time``.
    boots : dict
        Bootstrap AUCs per ``(time, latent, view, probe)``.

    Returns
    -------
    pd.DataFrame
        One row per hypothesis: ``method, metric, sign, auc, low, high, p,
        p_holm, supported``; an unknown method gets NaN and is not adjusted.
    """
    from latent_trainer.paths.compare.geometry import holm, one_sided_p

    keys = {
        f"{view}_{probe}_{latent}_{time}": (time, latent, view, probe)
        for time, latent, view, probe in boots
    }
    rows, p_values = [], []
    for h in frozen:
        key = keys.get(h["method"])
        p = np.nan if key is None else one_sided_p(boots[key] - 0.5, h["sign"])
        p_values.append(p)
        match = pd.DataFrame()
        if key is not None:
            time, latent, view, probe = key
            match = served[
                (served["time"] == time)
                & (served["latent"] == latent)
                & (served["view"] == view)
                & (served["probe"] == probe)
            ]
        rows.append(
            {
                "method": h["method"],
                "metric": h["metric"],
                "sign": "+" if h["sign"] > 0 else "-",
                "auc": float(match["auc"].iloc[0]) if len(match) else np.nan,
                "low": float(match["low"].iloc[0]) if len(match) else np.nan,
                "high": float(match["high"].iloc[0]) if len(match) else np.nan,
                "p": p,
            }
        )
    adjusted = iter(holm([p for p in p_values if np.isfinite(p)]))
    for row in rows:
        row["p_holm"] = next(adjusted) if np.isfinite(row["p"]) else np.nan
        row["supported"] = bool(row["p_holm"] < 0.05)
    return pd.DataFrame(rows)
