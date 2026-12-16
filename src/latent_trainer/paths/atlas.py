"""
Latent atlas of the causal event model: the paper's latent maps per game minute.

Points are player-states (one player of one game at one time). Three views of
each latent are compared: the supervised dims the outcome head reads, the free
dims (which should not tell winners from losers), and own minus opponent
supervised dims (the pair state). Projections are fitted once, on training
states pooled over time, so every minute is drawn in the same frame. Every
figure is drawn from a table that is saved next to it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, cast

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import Patch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from latent_trainer.analysis.eda.style import (
    INK,
    INK_SECONDARY,
    OUTCOME_COLORS,
    OUTCOME_LINESTYLES,
    RACE_COLORS,
    RACE_LABELS,
    figure_size,
)
from latent_trainer.paths.latents import (
    PROBE_VIEWS,
    VIEWS,
    TickLatents,
    at_cutoff,
    player_states,
    view,
)

PROJECTIONS: tuple[str, ...] = ("outcome", "pca", "umap")
# Snapshot "minute" that stands for each game's last tick:
END = float("inf")
VIEW_LABELS: dict[str, str] = {
    "supervised": "Supervised dims",
    "free": "Free dims",
    "pair": "Own - opponent",
    "free_pair": "Free dims, own - opponent",
}
# One colour per view (categorical slots 1-3), fixed in every figure:
VIEW_COLORS: dict[str, str] = {
    "supervised": "#2a78d6",
    "pair": "#eb6834",
    "free": "#1baf7a",
    "free_pair": "#1baf7a",
}
# Contours enclose these shares of each group's density:
CONTOUR_LEVELS = (0.25, 0.5, 0.75)
# Filled densities as in the paper's latent maps (paths/plot.py):
FILL_LEVELS = 8
FILL_THRESH = 0.05
FILL_ALPHA = 0.45
MIN_STATES = 20


@dataclass
class Projection:
    """
    A 2-D projection fitted on training states of one view.

    Parameters
    ----------
    view : str
        View the projection was fitted on.
    method : str
        ``"outcome"``, ``"pca"`` or ``"umap"``.
    model : object
        Fitted reducer with a ``transform`` method.
    label : str
        Axis label prefix (``"PC"`` or ``"UMAP"``).
    explained : tuple[float, float] | None
        PCA's explained-variance ratio per axis; None for UMAP.
    names : tuple[str, str] | None
        Full axis labels, overriding ``label`` and ``explained``.
    """

    view: str
    method: str
    model: object
    label: str
    explained: tuple[float, float] | None
    names: tuple[str, str] | None = None

    def transform(self, x: np.ndarray) -> np.ndarray:
        """
        Project latents of this view.

        Parameters
        ----------
        x : np.ndarray
            ``[N, dims]``.

        Returns
        -------
        np.ndarray
            ``[N, 2]``.
        """
        return np.asarray(self.model.transform(x))  # type: ignore[attr-defined]

    def axis_label(self, axis: int) -> str:
        """
        Return the label of one axis.

        Parameters
        ----------
        axis : int
            0 or 1.

        Returns
        -------
        str
            E.g. ``"PC1 (34%)"`` or ``"UMAP2"``.
        """
        if self.names is not None:
            return self.names[axis]
        text = f"{self.label}{axis + 1}"
        if self.explained is not None:
            text += f" ({self.explained[axis]:.0%})"
        return text


class OutcomeAxes:
    """
    A linear 2-D frame whose x-axis is the direction that tells winners apart.

    x is the projection on the (unit) weight vector of a standardised
    logistic regression of ``won``, mapped back to latent units; y is the
    first principal component of what x does not explain (x regressed out
    of every dim), so x and y are uncorrelated on the training states.
    Fitted on training states.

    Parameters
    ----------
    x : np.ndarray
        Training states of one view, ``[N, dims]``.
    won : np.ndarray
        Whether each state's player won, ``[N]``.
    seed : int
        Seed of the solver.
    """

    def __init__(self, x: np.ndarray, won: np.ndarray, seed: int) -> None:
        self.mean = x.mean(0)
        scale = x.std(0) + 1e-8
        probe = LogisticRegression(max_iter=2000, random_state=seed)
        probe.fit((x - self.mean) / scale, won)
        # Weights on standardised inputs, as a direction in latent units:
        direction = probe.coef_[0] / scale
        self.direction = direction / np.linalg.norm(direction)
        centered = x - self.mean
        along = centered @ self.direction
        # Per-dim slope on x; removing it leaves dims uncorrelated with x:
        self.loading = centered.T @ along / float(along @ along)
        residual = centered - np.outer(along, self.loading)
        self.pca = PCA(n_components=1, random_state=seed).fit(residual)
        total = float((centered**2).sum(1).mean())
        self.explained = (
            float((along**2).mean()) / total,
            float(self.pca.explained_variance_[0]) / total,
        )

    def transform(self, x: np.ndarray) -> np.ndarray:
        """
        Project states into the frame.

        Parameters
        ----------
        x : np.ndarray
            ``[N, dims]``.

        Returns
        -------
        np.ndarray
            ``[N, 2]``: outcome axis, residual PC1.
        """
        centered = x - self.mean
        along = centered @ self.direction
        residual = centered - np.outer(along, self.loading)
        return np.column_stack([along, self.pca.transform(residual)[:, 0]])


def pooled_states(
    latents: TickLatents, max_s: float, max_points: int, seed: int
) -> pd.DataFrame:
    """
    Sample player-states over all ticks up to a game time.

    Parameters
    ----------
    latents : TickLatents
        Exported latents (training).
    max_s : float
        Last game second included.
    max_points : int
        Player-states to keep (two per sampled tick row).
    seed : int
        Seed of the sample.

    Returns
    -------
    pd.DataFrame
        Output of :func:`player_states` for the sampled rows.
    """
    rows = np.flatnonzero(latents.meta["t_s"].to_numpy() <= max_s)
    n_rows = min(len(rows), max(1, max_points // 2))
    rng = np.random.default_rng(seed)
    rows = np.sort(rng.choice(rows, size=n_rows, replace=False))
    return player_states(latents, rows)


def fit_projections(
    train: TickLatents,
    max_s: float,
    max_points: int = 30_000,
    seed: int = 42,
    methods: tuple[str, ...] = PROJECTIONS,
) -> dict[tuple[str, str], Projection]:
    """
    Fit one projection per (view, method) on pooled training states.

    Parameters
    ----------
    train : TickLatents
        Training latents; validation never enters a fit.
    max_s : float
        Last game second of the pooled states.
    max_points : int
        Player-states fitted on, by default 30000.
    seed : int
        Seed of the sample and of UMAP, by default 42.
    methods : tuple[str, ...]
        ``"outcome"`` (x = the winner direction, see :class:`OutcomeAxes`),
        ``"pca"`` and/or ``"umap"``.

    Returns
    -------
    dict[tuple[str, str], Projection]
        Keyed by ``(view, method)``.

    Raises
    ------
    ValueError
        If a method is unknown.
    """
    states = pooled_states(train, max_s, max_points, seed)
    won = states["won"].to_numpy()
    fitted = {}
    for name in VIEWS:
        x = view(train, states, name)
        for method in methods:
            if method == "outcome":
                axes = OutcomeAxes(x, won, seed)
                fitted[(name, method)] = Projection(
                    name,
                    method,
                    axes,
                    "",
                    axes.explained,
                    names=("Winner axis", "Other PC1"),
                )
            elif method == "pca":
                pca = PCA(n_components=2, random_state=seed).fit(x)
                ratio = pca.explained_variance_ratio_
                fitted[(name, method)] = Projection(
                    name, method, pca, "PC", (float(ratio[0]), float(ratio[1]))
                )
            elif method == "umap":
                from umap import UMAP

                reducer = UMAP(
                    n_components=2, random_state=seed, n_neighbors=15, min_dist=0.1
                ).fit(x)
                fitted[(name, method)] = Projection(name, method, reducer, "UMAP", None)
            else:
                raise ValueError(f"unknown projection {method!r}")
    return fitted


def snapshot_table(
    latents: TickLatents,
    projections: dict[tuple[str, str], Projection],
    minutes: tuple[float, ...],
) -> pd.DataFrame:
    """
    Project every game's state at each snapshot minute.

    Parameters
    ----------
    latents : TickLatents
        Latents to draw (validation).
    projections : dict[tuple[str, str], Projection]
        Output of :func:`fit_projections`.
    minutes : tuple[float, ...]
        Snapshot game minutes; ``END`` (inf) is each game's last tick, the
        end-of-game state of the paper's maps.

    Returns
    -------
    pd.DataFrame
        ``view, method, minute, game, player, won, race, matchup, x, y``.
    """
    frames = []
    for minute in minutes:
        if minute == END:
            rows = latents.meta.groupby("game", sort=True)["tick"].idxmax().to_numpy()
        else:
            rows = at_cutoff(latents.meta, minute * 60.0)
        if len(rows) == 0:
            continue
        states = player_states(latents, rows)
        for (name, method), projection in projections.items():
            coords = projection.transform(view(latents, states, name))
            frames.append(
                states[["game", "player", "won", "race", "matchup"]].assign(
                    view=name,
                    method=method,
                    minute=minute,
                    x=coords[:, 0],
                    y=coords[:, 1],
                )
            )
    columns = ["view", "method", "minute", "game", "player", "won", "race"]
    return pd.concat(frames, ignore_index=True)[[*columns, "matchup", "x", "y"]]


def _probe(
    x_train: np.ndarray, y_train: np.ndarray, x_val: np.ndarray, seed: int
) -> np.ndarray:
    """
    Fit a standardised logistic regression and predict class probabilities.

    Parameters
    ----------
    x_train : np.ndarray
        Training features.
    y_train : np.ndarray
        Training labels.
    x_val : np.ndarray
        Features to score.
    seed : int
        Seed of the solver.

    Returns
    -------
    np.ndarray
        ``[len(x_val), n_classes]`` probabilities, classes sorted.
    """
    probe = make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=2000, random_state=seed)
    )
    probe.fit(x_train, y_train)
    return probe.predict_proba(x_val)


def probe_table(
    train: TickLatents,
    val: TickLatents,
    times_s: np.ndarray,
    max_train: int = 20_000,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Measure how well each view tells winners from losers, and races apart.

    At each time, a logistic regression is fitted on the training games'
    states there and scored on the validation games' states there.

    Parameters
    ----------
    train : TickLatents
        Training latents.
    val : TickLatents
        Validation latents.
    times_s : np.ndarray
        Game seconds to probe at.
    max_train : int
        Training player-states per time, by default 20000.
    seed : int
        Seed of the subsample and the solver, by default 42.

    Returns
    -------
    pd.DataFrame
        Per time: ``t_s, n_train, n_val, auc_model`` (the model's own
        logit), ``auc_<view>`` per probed view (``PROBE_VIEWS``),
        ``race_acc_free``,
        ``race_acc_supervised`` and ``race_majority`` (accuracy of always
        guessing the commonest race).
    """
    rng = np.random.default_rng(seed)
    rows = []
    for t_s in times_s:
        train_states = player_states(train, at_cutoff(train.meta, float(t_s)))
        val_states = player_states(val, at_cutoff(val.meta, float(t_s)))
        if len(train_states) < MIN_STATES or len(val_states) < MIN_STATES:
            continue
        if len(train_states) > max_train:
            keep = np.sort(rng.choice(len(train_states), max_train, replace=False))
            train_states = train_states.iloc[keep].reset_index(drop=True)
        won_train = train_states["won"].to_numpy()
        won_val = val_states["won"].to_numpy()
        row = {
            "t_s": float(t_s),
            "n_train": len(train_states),
            "n_val": len(val_states),
            "auc_model": roc_auc_score(won_val, val_states["own_logit"]),
        }
        for name in PROBE_VIEWS:
            proba = _probe(
                view(train, train_states, name),
                won_train,
                view(val, val_states, name),
                seed,
            )
            row[f"auc_{name}"] = roc_auc_score(won_val, proba[:, 1])
        race_train = train_states["race"].to_numpy()
        race_val = val_states["race"].to_numpy()
        classes = np.unique(race_train)
        for name in ("free", "supervised"):
            proba = _probe(
                view(train, train_states, name),
                race_train,
                view(val, val_states, name),
                seed,
            )
            row[f"race_acc_{name}"] = float(
                np.mean(classes[proba.argmax(1)] == race_val)
            )
        row["race_majority"] = float(
            pd.Series(race_val).value_counts(normalize=True).iloc[0]
        )
        rows.append(row)
    return pd.DataFrame(rows)


def _limits(values: np.ndarray) -> tuple[float, float]:
    """
    Return axis limits covering the central 99% of values, padded by 15%.

    The pad leaves room for the density tails beyond the outermost points.

    Parameters
    ----------
    values : np.ndarray
        Coordinates along one axis.

    Returns
    -------
    tuple[float, float]
        ``(low, high)``.
    """
    low, high = np.percentile(values, [0.5, 99.5])
    pad = 0.15 * (high - low or 1.0)
    return float(low - pad), float(high + pad)


def _draw_groups(
    ax: plt.Axes,
    panel: pd.DataFrame,
    groups: dict[str, tuple[np.ndarray, str]],
    max_points: int,
    seed: int,
    alpha: float = 1.0,
    filled: bool = False,
) -> None:
    """
    Draw each group's density on one panel.

    Filled: the paper's look, shaded density levels in a light-to-full ramp
    of the group colour plus the outer contour, no points; later groups are
    drawn on top. Otherwise points plus three contour lines.

    Parameters
    ----------
    ax : plt.Axes
        Panel.
    panel : pd.DataFrame
        Rows with ``x`` and ``y``.
    groups : dict[str, tuple[np.ndarray, str]]
        Group name to (row mask, colour), in drawing order.
    max_points : int
        Points drawn per group (contours use every point).
    seed : int
        Seed of the drawn subsample.
    alpha : float
        Opacity multiplier, lower for a background, by default 1.0.
    filled : bool
        Draw filled densities without points, by default False.
    """
    rng = np.random.default_rng(seed)
    for mask, color in groups.values():
        points = panel[mask]
        if len(points) == 0:
            continue
        if filled:
            if len(points) < MIN_STATES:
                continue
            x, y = points["x"].to_numpy(), points["y"].to_numpy()
            sns.kdeplot(
                x=x,
                y=y,
                fill=True,
                levels=FILL_LEVELS,
                thresh=FILL_THRESH,
                cmap=_ramp(color),
                alpha=FILL_ALPHA * alpha,
                ax=ax,
            )
            sns.kdeplot(
                x=x,
                y=y,
                levels=[FILL_THRESH],
                color=color,
                linewidths=0.6,
                alpha=alpha,
                ax=ax,
            )
            continue
        shown = points
        if len(points) > max_points:
            shown = points.iloc[rng.choice(len(points), max_points, replace=False)]
        ax.scatter(
            shown["x"],
            shown["y"],
            s=1.0,
            color=color,
            alpha=0.18 * alpha,
            linewidths=0,
            rasterized=True,
        )
        if len(points) >= MIN_STATES:
            sns.kdeplot(
                x=points["x"].to_numpy(),
                y=points["y"].to_numpy(),
                levels=list(CONTOUR_LEVELS),
                color=color,
                linewidths=0.8,
                alpha=alpha,
                ax=ax,
            )


def _ramp(color: str) -> LinearSegmentedColormap:
    """
    Return a colormap from a pale tint of a colour to the colour itself.

    Parameters
    ----------
    color : str
        Full colour.

    Returns
    -------
    LinearSegmentedColormap
        Ramp for the density levels.
    """
    full = np.array(to_rgb(color))
    pale = 1.0 - 0.2 * (1.0 - full)
    return LinearSegmentedColormap.from_list(f"ramp_{color}", [pale, full])


def _outcome_groups(panel: pd.DataFrame) -> dict[str, tuple[np.ndarray, str]]:
    """
    Split rows into eventual losers and winners (winners drawn on top).

    Parameters
    ----------
    panel : pd.DataFrame
        Rows with a boolean ``won``.

    Returns
    -------
    dict[str, tuple[np.ndarray, str]]
        ``loser`` and ``winner`` masks with their colours.
    """
    won = panel["won"].to_numpy(bool)
    return {
        "loser": (~won, OUTCOME_COLORS["loser"]),
        "winner": (won, OUTCOME_COLORS["winner"]),
    }


def _outcome_patches() -> list[Patch]:
    """
    Return legend handles for the filled winner and loser densities.

    Returns
    -------
    list[Patch]
        One handle per outcome.
    """
    return [
        Patch(
            facecolor=OUTCOME_COLORS[group],
            edgecolor=OUTCOME_COLORS[group],
            alpha=FILL_ALPHA,
            label=f"Eventual {group}",
        )
        for group in ("winner", "loser")
    ]


def _outcome_handles() -> list[plt.Line2D]:
    """
    Return legend handles for eventual winners' and losers' tracks.

    Returns
    -------
    list[plt.Line2D]
        One handle per outcome.
    """
    return [
        plt.Line2D(
            [],
            [],
            color=OUTCOME_COLORS[group],
            linestyle=cast(Any, OUTCOME_LINESTYLES[group]),
            label=f"Eventual {group}",
        )
        for group in ("winner", "loser")
    ]


def plot_snapshots(
    table: pd.DataFrame,
    projections: dict[tuple[str, str], Projection],
    method: str,
    color_by: str = "outcome",
    views: tuple[str, ...] = VIEWS,
    max_points: int = 1500,
    seed: int = 0,
) -> plt.Figure:
    """
    Draw the snapshot grid: one row per view, one column per minute.

    Parameters
    ----------
    table : pd.DataFrame
        Output of :func:`snapshot_table`.
    projections : dict[tuple[str, str], Projection]
        The fitted projections (for axis labels).
    method : str
        Projection to draw.
    color_by : str
        ``"outcome"`` (eventual winner vs loser) or ``"race"``.
    views : tuple[str, ...]
        Views to draw, top to bottom.
    max_points : int
        Points drawn per group and panel, by default 1500.
    seed : int
        Seed of the drawn subsample, by default 0.

    Returns
    -------
    plt.Figure
        The figure.
    """
    data = table[table["method"] == method]
    minutes = sorted(data["minute"].unique())
    width, _ = figure_size("double")
    side = width / len(minutes)
    fig, axes = plt.subplots(
        len(views),
        len(minutes),
        figsize=(width, side * len(views) + 0.6),
        squeeze=False,
    )
    for r, name in enumerate(views):
        rows = data[data["view"] == name]
        x_lim, y_lim = _limits(rows["x"].to_numpy()), _limits(rows["y"].to_numpy())
        projection = projections[(name, method)]
        for c, minute in enumerate(minutes):
            ax = axes[r, c]
            panel = rows[rows["minute"] == minute]
            if color_by == "race":
                groups = {
                    race: (panel["race"].to_numpy() == race, color)
                    for race, color in RACE_COLORS.items()
                }
            else:
                groups = _outcome_groups(panel)
            _draw_groups(
                ax, panel, groups, max_points, seed, filled=color_by == "outcome"
            )
            ax.set_xlim(*x_lim)
            ax.set_ylim(*y_lim)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_xlabel("")
            ax.set_ylabel("")
            if r == 0:
                when = "End of game" if minute == END else f"{minute:g} min"
                ax.set_title(f"{when}\n{panel['game'].nunique()} games")
            # Each row has its own projection, so its first panel names both axes:
            if c == 0:
                ax.set_ylabel(f"{VIEW_LABELS[name]}\n{projection.axis_label(1)}")
                ax.set_xlabel(projection.axis_label(0))
    if color_by == "race":
        handles: list[Any] = [
            plt.Line2D([], [], color=color, label=RACE_LABELS[race])
            for race, color in RACE_COLORS.items()
        ]
    else:
        handles = list(_outcome_patches())
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=len(handles),
        bbox_to_anchor=(0.5, 0.0),
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return fig


def plot_separation(probe: pd.DataFrame) -> plt.Figure:
    """
    Draw winner-loser separation and race readability over game time.

    Parameters
    ----------
    probe : pd.DataFrame
        Output of :func:`probe_table`.

    Returns
    -------
    plt.Figure
        Two panels: AUC per view next to the model's, and race accuracy.
    """
    fig, (left, right) = plt.subplots(1, 2, figsize=figure_size("double", 0.46))
    minutes = probe["t_s"] / 60.0
    below = {"loc": "upper center", "bbox_to_anchor": (0.5, -0.2), "ncol": 2}

    left.plot(minutes, probe["auc_model"], color=INK, linewidth=1.6, label="Model")
    for name in ("supervised", "pair", "free", "free_pair"):
        if f"auc_{name}" not in probe:
            continue
        left.plot(
            minutes,
            probe[f"auc_{name}"],
            color=VIEW_COLORS[name],
            linestyle="--" if name == "free_pair" else "-",
            label=f"Probe: {VIEW_LABELS[name].lower()}",
        )
    left.axhline(0.5, color=INK_SECONDARY, linestyle=":", linewidth=0.8)
    left.set_xlabel("Game time (min)")
    left.set_ylabel("Validation AUC, eventual winner")
    left.legend(**below)

    for name in ("supervised", "free"):
        right.plot(
            minutes,
            probe[f"race_acc_{name}"],
            color=VIEW_COLORS[name],
            label=f"Probe: {VIEW_LABELS[name].lower()}",
        )
    right.plot(
        minutes,
        probe["race_majority"],
        color=INK_SECONDARY,
        linestyle=":",
        label="Commonest race",
    )
    right.set_ylim(0, 1.02)
    right.set_xlabel("Game time (min)")
    right.set_ylabel("Validation race accuracy")
    right.legend(**below)
    fig.tight_layout()
    return fig


def trajectory_table(
    latents: TickLatents,
    projection: Projection,
    games: dict[str, list[int]],
) -> pd.DataFrame:
    """
    Project every tick of chosen games, for both players.

    Parameters
    ----------
    latents : TickLatents
        Latents of the games' split (validation).
    projection : Projection
        Projection of the view to draw.
    games : dict[str, list[int]]
        Group name to game indices (``meta["game"]``).

    Returns
    -------
    pd.DataFrame
        ``group, game, replay_id, player, won, t_s, own_p_win, x, y``.
    """
    frames = []
    game_column = latents.meta["game"].to_numpy()
    for group, indices in games.items():
        for game in indices:
            rows = np.flatnonzero(game_column == game)
            if len(rows) == 0:
                continue
            states = player_states(latents, rows)
            coords = projection.transform(view(latents, states, projection.view))
            frames.append(
                states[["game", "player", "won", "t_s"]].assign(
                    group=group,
                    replay_id=latents.meta["replay_id"].iloc[rows[0]],
                    own_p_win=1.0 / (1.0 + np.exp(-states["own_logit"].to_numpy())),
                    x=coords[:, 0],
                    y=coords[:, 1],
                )
            )
    columns = ["group", "game", "replay_id", "player", "won", "t_s", "own_p_win"]
    return pd.concat(frames, ignore_index=True)[[*columns, "x", "y"]]


def plot_trajectories(
    tracks: pd.DataFrame,
    background: pd.DataFrame,
    projection: Projection,
    max_points: int = 1500,
    seed: int = 0,
) -> plt.Figure:
    """
    Draw each game's two tracks over the population, next to its P(win) curve.

    The paper's two-panel map + P(win) figure, with the real game in place
    of the counterfactual path.

    Parameters
    ----------
    tracks : pd.DataFrame
        Output of :func:`trajectory_table` (one game per row of panels).
    background : pd.DataFrame
        Snapshot rows (``x, y, won``) of the same view and projection, pooled
        over minutes, drawn as faint filled winner and loser densities.
    projection : Projection
        The projection (for axis labels).
    max_points : int
        Background points per group, by default 1500.
    seed : int
        Seed of the drawn background, by default 0.

    Returns
    -------
    plt.Figure
        One row per game.
    """
    keys = list(dict.fromkeys(zip(tracks["group"], tracks["game"])))
    width, _ = figure_size("double")
    fig, axes = plt.subplots(
        len(keys),
        2,
        figsize=(width, 2.2 * len(keys) + 0.4),
        squeeze=False,
        gridspec_kw={"width_ratios": (1.0, 1.6)},
    )
    x_lim = _limits(background["x"].to_numpy())
    y_lim = _limits(background["y"].to_numpy())
    groups = _outcome_groups(background)
    for r, (group, game) in enumerate(keys):
        latent_ax, curve_ax = axes[r]
        _draw_groups(
            latent_ax, background, groups, max_points, seed, alpha=0.6, filled=True
        )
        game_rows = tracks[(tracks["group"] == group) & (tracks["game"] == game)]
        for player in (0, 1):
            track = game_rows[game_rows["player"] == player].sort_values("t_s")
            outcome = "winner" if bool(track["won"].iloc[0]) else "loser"
            color = OUTCOME_COLORS[outcome]
            latent_ax.plot(
                track["x"],
                track["y"],
                color=color,
                linestyle=OUTCOME_LINESTYLES[outcome],
                linewidth=1.0,
                zorder=5,
            )
            # One marker per whole minute (the tick at or just before it):
            minute = (track["t_s"] // 60.0).to_numpy()
            first = np.r_[True, minute[1:] != minute[:-1]]
            latent_ax.scatter(
                track["x"][first],
                track["y"][first],
                s=8,
                color=color,
                edgecolors="white",
                linewidths=0.4,
                zorder=6,
            )
            latent_ax.scatter(
                track["x"].iloc[[0]],
                track["y"].iloc[[0]],
                s=24,
                marker="s",
                color=color,
                edgecolors="white",
                linewidths=0.6,
                zorder=7,
            )
            if outcome == "winner":
                curve_ax.plot(
                    track["t_s"] / 60.0,
                    track["own_p_win"],
                    color=color,
                    linewidth=1.2,
                )
        latent_ax.set_xlim(*x_lim)
        latent_ax.set_ylim(*y_lim)
        latent_ax.set_xticks([])
        latent_ax.set_yticks([])
        latent_ax.set_xlabel(projection.axis_label(0) if r == len(keys) - 1 else "")
        latent_ax.set_ylabel(f"{group}\n{projection.axis_label(1)}")
        curve_ax.axhline(0.5, color=INK_SECONDARY, linestyle=":", linewidth=0.8)
        curve_ax.set_ylim(0, 1)
        curve_ax.set_ylabel("P(eventual winner wins)")
        curve_ax.set_xlabel("Game time (min)" if r == len(keys) - 1 else "")
    handles = _outcome_handles()
    handles.append(
        plt.Line2D(
            [], [], color=INK_SECONDARY, marker="s", linestyle="", label="Game start"
        )
    )
    handles.append(
        plt.Line2D(
            [], [], color=INK_SECONDARY, marker="o", linestyle="", label="Each minute"
        )
    )
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return fig
