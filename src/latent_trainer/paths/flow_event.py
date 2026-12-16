"""
Championship flow: transport a player's state onto the winners of the same situation.

The paper's neural flow moves a loser's whole-game latent toward the winners'
distribution. The causal event model has a latent at every tick, so here the
flow is conditioned on the game time and the matchup
(:class:`~latent_trainer.paths.flow.LitOTFlowMatching` with ``n_matchups``):
at game time ``tau`` it transports losing states onto the states of the
players who won the same matchup, at the same time. Tournament winners are
the reference (a "championship model").

States come from the exported training latents (one per game and 30 s grid
time, by :func:`~latent_trainer.paths.latents.at_cutoff`), as the supervised
dims of each player's own latent, like the paper's flow. A bucket is
(grid time, own race, opponent race); every batch is drawn from one bucket,
so the OT pairing never pairs states of different situations. The validation
export is used for early stopping and for the transport check only.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, IterableDataset

from latent_trainer.features.event_transform import RACE_IDS, RACE_NAMES
from latent_trainer.paths.adapter import GRID_STEP_S
from latent_trainer.paths.flow import LitOTFlowMatching
from latent_trainer.paths.latents import TickLatents, at_cutoff

MAX_S = 25 * 60.0
MIN_BUCKET = 32
N_MATCHUPS = len(RACE_NAMES) ** 2


def matchup_id(race: int, opponent_race: int) -> int:
    """
    Return the id of a (own race, opponent race) matchup.

    Parameters
    ----------
    race : int
        The player's race id.
    opponent_race : int
        The opponent's race id.

    Returns
    -------
    int
        ``race * 3 + opponent_race``, in ``[0, 9)``.
    """
    return int(race) * len(RACE_NAMES) + int(opponent_race)


@dataclass
class ChampionshipStates:
    """
    Both players' own supervised latents at the grid times of every game.

    Parameters
    ----------
    z : np.ndarray
        ``[N, supervised_dim]`` float32.
    winner : np.ndarray
        Whether the state's player won the game, ``[N]``.
    minutes : np.ndarray
        Grid time in game minutes, ``[N]``.
    matchup : np.ndarray
        :func:`matchup_id` of (player's race, opponent's race), ``[N]``.
    game : np.ndarray
        Replay index in the split, ``[N]``.
    """

    z: np.ndarray
    winner: np.ndarray
    minutes: np.ndarray
    matchup: np.ndarray
    game: np.ndarray


def championship_states(
    latents: TickLatents, grid_s: float = GRID_STEP_S, max_s: float = MAX_S
) -> ChampionshipStates:
    """
    Take every game's two player states at each grid time it reaches.

    Parameters
    ----------
    latents : TickLatents
        Exported latents of one split.
    grid_s : float
        Grid step in game seconds, by default the decode grid (30 s).
    max_s : float
        Last grid time, by default 25 min.

    Returns
    -------
    ChampionshipStates
        Two rows (winner and loser) per game and grid time.
    """
    sup = latents.supervised_dim
    parts: dict[str, list[np.ndarray]] = {
        key: [] for key in ("z", "winner", "minutes", "matchup", "game")
    }
    for tau in np.arange(grid_s, max_s + 1e-6, grid_s):
        rows = at_cutoff(latents.meta, float(tau))
        if len(rows) == 0:
            break
        meta = latents.meta.iloc[rows]
        race = np.stack(
            [meta[f"race_{p}"].map(RACE_IDS).to_numpy() for p in (0, 1)], axis=1
        )
        # Label 1 means player 0 won:
        winner = np.where(meta["label"].to_numpy() == 1, 0, 1)
        index = np.arange(len(rows))
        for player, won in ((winner, True), (1 - winner, False)):
            parts["z"].append(latents.mu[rows, player, :sup])
            parts["winner"].append(np.full(len(rows), won))
            parts["minutes"].append(np.full(len(rows), tau / 60.0, dtype=np.float32))
            parts["matchup"].append(
                race[index, player] * len(RACE_NAMES) + race[index, 1 - player]
            )
            parts["game"].append(meta["game"].to_numpy())
    return ChampionshipStates(
        z=np.concatenate(parts["z"]).astype(np.float32),
        winner=np.concatenate(parts["winner"]),
        minutes=np.concatenate(parts["minutes"]).astype(np.float32),
        matchup=np.concatenate(parts["matchup"]).astype(np.int64),
        game=np.concatenate(parts["game"]).astype(np.int64),
    )


def buckets(
    states: ChampionshipStates, min_bucket: int = MIN_BUCKET
) -> dict[tuple[float, int], tuple[np.ndarray, np.ndarray]]:
    """
    Group losing and winning states by (grid minutes, matchup).

    Parameters
    ----------
    states : ChampionshipStates
        States of one split.
    min_bucket : int
        Losers and winners a bucket needs, by default 32.

    Returns
    -------
    dict[tuple[float, int], tuple[np.ndarray, np.ndarray]]
        Bucket key to (loser rows, winner rows), only buckets with enough of
        both.
    """
    frame = pd.DataFrame(
        {"minutes": states.minutes, "matchup": states.matchup, "winner": states.winner}
    )
    out = {}
    for (minutes, matchup), group in frame.groupby(["minutes", "matchup"], sort=True):
        losers = group.index[~group["winner"]].to_numpy()
        winners = group.index[group["winner"]].to_numpy()
        if len(losers) >= min_bucket and len(winners) >= min_bucket:
            out[(float(minutes), int(matchup))] = (losers, winners)
    return out


class BucketBatches(IterableDataset):
    """
    Batches of (losers, winners) drawn from one (time, matchup) bucket each.

    Buckets are picked in proportion to their losers. Training draws new
    batches every epoch; validation (``fixed=True``) repeats the same ones.

    Parameters
    ----------
    states : ChampionshipStates
        States of one split.
    batch_size : int
        Losers (and winners) per batch.
    n_batches : int
        Batches per epoch.
    seed : int
        Seed of the draws.
    fixed : bool
        Repeat the same batches every epoch, by default False.
    min_bucket : int
        Losers and winners a bucket needs, by default 32.
    """

    def __init__(
        self,
        states: ChampionshipStates,
        batch_size: int,
        n_batches: int,
        seed: int,
        fixed: bool = False,
        min_bucket: int = MIN_BUCKET,
    ) -> None:
        super().__init__()
        self.states = states
        self.batch_size = batch_size
        self.n_batches = n_batches
        self.seed = seed
        self.fixed = fixed
        self.epoch = 0
        self.buckets = buckets(states, min_bucket)
        if not self.buckets:
            raise ValueError(
                f"no (time, matchup) bucket has {min_bucket} losers and "
                f"{min_bucket} winners among {len(states.z)} states; too few games"
            )
        self.keys = list(self.buckets)
        sizes = np.array([len(self.buckets[k][0]) for k in self.keys], dtype=float)
        self.weights = sizes / sizes.sum()

    def __len__(self) -> int:
        return self.n_batches

    def __iter__(self):
        rng = np.random.default_rng(self.seed + (0 if self.fixed else self.epoch))
        self.epoch += 1
        z = torch.from_numpy(self.states.z)
        for _ in range(self.n_batches):
            key = self.keys[rng.choice(len(self.keys), p=self.weights)]
            losers, winners = self.buckets[key]
            pick_l = rng.choice(
                losers, self.batch_size, replace=len(losers) < self.batch_size
            )
            pick_w = rng.choice(
                winners, self.batch_size, replace=len(winners) < self.batch_size
            )
            yield (
                z[pick_l],
                z[pick_w],
                torch.full((self.batch_size,), key[0]),
                torch.full((self.batch_size,), key[1], dtype=torch.long),
            )


def train_championship_flow(
    train: TickLatents,
    val: TickLatents,
    out_dir: Path,
    *,
    batch_size: int = 256,
    epochs: int = 60,
    hidden_dim: int = 256,
    learning_rate: float = 1e-3,
    patience: int = 8,
    seed: int = 42,
    loggers: list | None = None,
) -> tuple[LitOTFlowMatching, Path]:
    """
    Train the conditioned flow on training states, early-stopped on validation.

    Parameters
    ----------
    train : TickLatents
        Exported training latents.
    val : TickLatents
        Exported validation latents (early stopping only).
    out_dir : Path
        Checkpoint directory.
    batch_size : int
        Losers per batch, by default 256.
    epochs : int
        Most epochs, by default 60.
    hidden_dim : int
        Width of the velocity network, by default 256.
    learning_rate : float
        Adam learning rate, by default 1e-3.
    patience : int
        Early-stopping patience in epochs, by default 8.
    seed : int
        Seed of the batches and the weights, by default 42.
    loggers : list | None
        Lightning loggers, by default None (none).

    Returns
    -------
    tuple[LitOTFlowMatching, Path]
        The best model (by validation loss) and its checkpoint.
    """
    from lightning import Trainer, seed_everything
    from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint

    seed_everything(seed)
    train_states = championship_states(train)
    val_states = championship_states(val)
    n_train = max(1, int((~train_states.winner).sum()) // batch_size)
    n_val = max(1, int((~val_states.winner).sum()) // batch_size)
    train_data = BucketBatches(train_states, batch_size, n_train, seed)
    val_data = BucketBatches(val_states, batch_size, n_val, seed + 1, fixed=True)

    model = LitOTFlowMatching(
        latent_dim=train.supervised_dim,
        hidden_dim=hidden_dim,
        learning_rate=learning_rate,
        n_matchups=N_MATCHUPS,
    )
    checkpoint = ModelCheckpoint(
        dirpath=out_dir,
        filename="flow-{epoch:02d}-{val_loss:.4f}",
        monitor="val_loss",
        mode="min",
        save_top_k=1,
    )
    trainer = Trainer(
        max_epochs=epochs,
        logger=loggers or False,
        callbacks=[checkpoint, EarlyStopping(monitor="val_loss", patience=patience)],
        accelerator="auto",
        devices=1,
        enable_progress_bar=True,
        log_every_n_steps=50,
    )
    trainer.fit(
        model,
        train_dataloaders=DataLoader(train_data, batch_size=None),
        val_dataloaders=DataLoader(val_data, batch_size=None),
    )
    best = Path(checkpoint.best_model_path)
    return LitOTFlowMatching.load_from_checkpoint(best), best


def _mmd(x: np.ndarray, y: np.ndarray, bandwidth: float) -> float:
    """
    Squared MMD between two samples with an RBF kernel (unbiased estimate).

    The within-sample means leave out each point's kernel with itself, so
    two samples of one distribution score about 0 (it can be slightly
    negative) instead of a positive floor that grows as samples shrink.

    Parameters
    ----------
    x, y : np.ndarray
        Samples ``[n, d]`` and ``[m, d]``, each with at least 2 rows.
    bandwidth : float
        Kernel bandwidth.

    Returns
    -------
    float
        Unbiased squared MMD estimate.
    """

    def gram(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        d2 = ((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)
        return np.exp(-d2 / (2 * bandwidth**2))

    def within(a: np.ndarray) -> float:
        k = gram(a, a)
        n = len(a)
        return float((k.sum() - np.trace(k)) / (n * (n - 1)))

    return within(x) + within(y) - 2 * float(gram(x, y).mean())


def _nearest(x: np.ndarray, y: np.ndarray) -> float:
    """
    Mean distance from each row of ``x`` to its nearest row of ``y``.

    Parameters
    ----------
    x, y : np.ndarray
        ``[n, d]`` and ``[m, d]``.

    Returns
    -------
    float
        Mean nearest-neighbour distance.
    """
    d2 = ((x[:, None, :] - y[None, :, :]) ** 2).sum(-1)
    return float(np.sqrt(d2.min(axis=1)).mean())


def transport_quality(
    flow: LitOTFlowMatching,
    states: ChampionshipStates,
    steps: int = 20,
    max_per_bucket: int = 200,
    seed: int = 0,
) -> pd.DataFrame:
    """
    Check where the flow sends each bucket's losers, against its winners.

    Each bucket's losers are integrated to ``s = 1``; their endpoints are
    compared with the same bucket's winners by squared MMD (unbiased, RBF,
    median bandwidth of the winners) and by the mean distance to the nearest
    winner. Baselines: the losers left where they are, and shifted by the
    difference of the bucket means (the centroid shift).

    Parameters
    ----------
    flow : LitOTFlowMatching
        A conditioned flow.
    states : ChampionshipStates
        States of a held-out split.
    steps : int
        Euler steps, by default 20.
    max_per_bucket : int
        Losers and winners sampled per bucket, by default 200.
    seed : int
        Seed of the sample, by default 0.

    Returns
    -------
    pd.DataFrame
        Per bucket: ``minutes, matchup, n``, then ``mmd_*`` and ``nearest_*``
        for ``none``, ``centroid`` and ``flow``.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for (minutes, matchup), (losers, winners) in buckets(states).items():
        losers = rng.choice(losers, min(len(losers), max_per_bucket), replace=False)
        winners = rng.choice(winners, min(len(winners), max_per_bucket), replace=False)
        start, target = states.z[losers], states.z[winners]
        path = flow.predict_path(start, steps=steps, condition=(minutes, matchup))
        moved = {
            "none": start,
            "centroid": start + (target.mean(0) - start.mean(0)),
            "flow": np.asarray(path[-1]).reshape(start.shape),
        }
        spread = np.sqrt(((target[:, None] - target[None]) ** 2).sum(-1))
        bandwidth = float(np.median(spread[spread > 0])) or 1.0
        row = {"minutes": minutes, "matchup": matchup, "n": len(losers)}
        for name, points in moved.items():
            row[f"mmd_{name}"] = _mmd(points, target, bandwidth)
            row[f"nearest_{name}"] = _nearest(points, target)
        rows.append(row)
    return pd.DataFrame(rows)
