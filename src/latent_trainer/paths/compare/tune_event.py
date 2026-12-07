"""
Tune the path methods on the event model: one rule for all five strategies.

The paper's :mod:`~latent_trainer.paths.compare.tune` maximises one path
metric per method on the flat model. Here every method is tuned on held-out
moments (never the reported ones) with the same plausibility-aware
objective::

    objective = mean P(win) gain - penalty * mean(max(0, kNN_end - kNN_start))

where ``kNN`` is the mean distance to the 5 nearest reference winners: a path
may buy gain only while staying as close to real championship states as it
started. Failed runs count as no gain. Gradient ascent stops at what the
reference winners reach (``target: "winners"``, see
:func:`~latent_trainer.paths.event_data.gradient_ascent_for`); the flow's
guidance scale is tuned.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd

from latent_trainer.analysis.eda import style
from latent_trainer.paths.compare.results import MethodSpec
from latent_trainer.paths.moment_paths import select_moments

optuna.logging.set_verbosity(optuna.logging.WARNING)

EVENT_TUNED_METHODS = (
    "linear_centroid,linear_nearest,optimal_transport,gradient_ascent,neural_flow"
)
MOMENT_KEY: tuple[str, ...] = ("game", "player", "start_s")


def drop_tuning_moments(
    moments: pd.DataFrame, tuning_path: Path
) -> tuple[pd.DataFrame, int]:
    """
    Leave out the moments ``tune-event`` tuned the strategies on.

    Parameters
    ----------
    moments : pd.DataFrame
        Selected moments (``select_moments``), with the ``MOMENT_KEY`` columns.
    tuning_path : Path
        ``tuning_moments.parquet``; nothing is left out when it is missing.

    Returns
    -------
    tuple[pd.DataFrame, int]
        The moments without the tuning ones (``sample_idx`` kept, index
        reset) and how many were left out.
    """
    if not tuning_path.exists():
        return moments, 0
    key = list(MOMENT_KEY)
    marked = moments.merge(
        pd.read_parquet(tuning_path)[key].assign(tuning=True), on=key, how="left"
    )
    is_tuning = marked["tuning"].notna().to_numpy()
    return moments[~is_tuning].reset_index(drop=True), int(is_tuning.sum())


def tuning_moments(
    moments: pd.DataFrame,
    model_seed: int,
    n_tuning: int,
    seed: int,
    reported_n: int,
    reported_seed: int,
    anchor: str = "end",
) -> pd.DataFrame:
    """
    Draw tuning moments from the eligible pool, never the reported ones.

    Parameters
    ----------
    moments : pd.DataFrame
        All moments (``moments`` command).
    model_seed : int
        Seed of the served model.
    n_tuning : int
        Moments to draw for tuning.
    seed : int
        Seed of the tuning draw.
    reported_n : int
        Size of the reported sample (``compare-moments --n_samples``).
    reported_seed : int
        Seed of the reported sample (``compare-moments --seed``).
    anchor : str
        Anchor of the paths, by default "end".

    Returns
    -------
    pd.DataFrame
        Tuning moments with fresh ``sample_idx``; none of them is in the
        reported sample.
    """
    key = list(MOMENT_KEY)
    eligible = select_moments(moments, model_seed, 0, 0, anchor=anchor)
    reported = select_moments(moments, model_seed, reported_n, reported_seed, anchor)
    rest = eligible.merge(reported[key], on=key, how="left", indicator=True)
    rest = rest[rest["_merge"] == "left_only"].drop(columns="_merge")
    rng = np.random.default_rng(seed)
    picked = rest.iloc[np.sort(rng.choice(len(rest), min(n_tuning, len(rest)), False))]
    picked = picked.sort_values(["game", "start_s"]).reset_index(drop=True)
    picked["sample_idx"] = np.arange(len(picked))
    return picked


def path_objective(runs: pd.DataFrame, penalty: float) -> dict[str, float]:
    """
    Score one method's runs: gain, drift away from winners, and the objective.

    Parameters
    ----------
    runs : pd.DataFrame
        One row per run: ``error``, ``p_win_gain``, ``dist_to_knn_win_start``,
        ``dist_to_knn_win_end``.
    penalty : float
        Weight of the drift.

    Returns
    -------
    dict[str, float]
        ``gain`` (failed runs count 0), ``drift`` (mean increase of the
        distance to the nearest winners, 0 when it shrinks), ``error_share``
        and ``objective = gain - penalty * drift``.
    """
    ok = runs["error"].isna()
    gain = runs["p_win_gain"].where(ok, 0.0).fillna(0.0)
    drift = (runs["dist_to_knn_win_end"] - runs["dist_to_knn_win_start"]).clip(lower=0)
    drift = drift.where(ok, 0.0).fillna(0.0)
    out = {
        "gain": float(gain.mean()),
        "drift": float(drift.mean()),
        "error_share": float(1.0 - ok.mean()),
    }
    out["objective"] = out["gain"] - penalty * out["drift"]
    return out


def suggest_event_params(trial: optuna.Trial, spec: MethodSpec) -> dict:
    """
    Sample one method's settings for the event model.

    Parameters
    ----------
    trial : optuna.Trial
        Active trial.
    spec : MethodSpec
        Method to tune.

    Returns
    -------
    dict
        Strategy keyword arguments for this trial.
    """
    match spec.strategy:
        case "linear":
            return {
                "method": spec.params["method"],
                "k_neighbours": trial.suggest_int("k_neighbours", 3, 15),
                "k_opponents": trial.suggest_int("k_opponents", 10, 200),
            }
        case "optimal_transport":
            return {
                "reg": trial.suggest_float("reg", 0.01, 0.5, log=True),
                "step_size": trial.suggest_float("step_size", 0.05, 0.5),
                "k_opponents": trial.suggest_int("k_opponents", 10, 200),
            }
        case "gradient_ascent":
            return {
                "target": "winners",
                "steps": trial.suggest_int("steps", 100, 2000, log=True),
                "lr": trial.suggest_float("lr", 1e-3, 0.1, log=True),
                "momentum": trial.suggest_float("momentum", 0.0, 0.95),
                "density_weight": trial.suggest_float("density_weight", 0.0, 1.0),
            }
        case "neural_flow":
            return {"guidance_scale": trial.suggest_float("guidance_scale", 0.0, 2.0)}
        case "coordinate_ascent":
            return {
                "target": "winners",
                "step": trial.suggest_float("step", 0.02, 0.5, log=True),
                "max_steps": trial.suggest_int("max_steps", 20, 300, log=True),
                "max_dims": trial.suggest_int("max_dims", 1, 14),
                "density_weight": trial.suggest_float("density_weight", 0.0, 1.0),
            }
        case "staircase":
            raise ValueError(
                f"{spec.name} follows {spec.params['base']}'s path; nothing to tune"
            )
        case _:
            return dict(spec.params)


def with_params(spec: MethodSpec, params: dict) -> MethodSpec:
    """
    Return a copy of a spec with new strategy settings.

    Parameters
    ----------
    spec : MethodSpec
        Method.
    params : dict
        Its new settings.

    Returns
    -------
    MethodSpec
        The copy.
    """
    return MethodSpec(
        name=spec.name,
        display_name=spec.display_name,
        strategy=spec.strategy,
        params=params,
        requires_flow_checkpoint=spec.requires_flow_checkpoint,
    )


def tune_event_method(
    spec: MethodSpec,
    evaluate: Callable[[MethodSpec], pd.DataFrame],
    n_trials: int,
    penalty: float,
    seed: int,
) -> tuple[dict, pd.DataFrame]:
    """
    Search one method's settings with Optuna on the tuning moments.

    Parameters
    ----------
    spec : MethodSpec
        Method to tune.
    evaluate : Callable[[MethodSpec], pd.DataFrame]
        Runs a spec on the tuning moments and returns its runs table.
    n_trials : int
        Optuna trials.
    penalty : float
        Weight of the drift in the objective.
    seed : int
        Seed of the sampler.

    Returns
    -------
    tuple[dict, pd.DataFrame]
        The best trial's full settings, and one row per trial (settings,
        ``gain``, ``drift``, ``error_share``, ``objective``).
    """
    rows = []

    def objective(trial: optuna.Trial) -> float:
        params = suggest_event_params(trial, spec)
        scores = path_objective(evaluate(with_params(spec, params)), penalty)
        # The linear strategies' own "method" setting must not hide the name:
        rows.append(
            {**params, "trial": trial.number, "method_name": spec.name, **scores}
        )
        trial.set_user_attr("params", params)
        return scores["objective"]

    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed)
    )
    study.optimize(objective, n_trials=n_trials)
    return dict(study.best_trial.user_attrs["params"]), pd.DataFrame(rows)


def plot_tradeoff(trials: pd.DataFrame, methods: Sequence[str]) -> plt.Figure:
    """
    Draw each trial's gain against its drift away from real winners.

    Parameters
    ----------
    trials : pd.DataFrame
        Trial rows of every method.
    methods : Sequence[str]
        Methods to draw (one panel each).

    Returns
    -------
    plt.Figure
        One panel per method; the best trial (highest objective) is ringed.
    """
    width, _ = style.figure_size("double")
    n = max(len(methods), 1)
    fig, axes = plt.subplots(1, n, figsize=(width, width / n + 0.6), squeeze=False)
    for ax, method in zip(axes[0], methods):
        part = trials[trials["method_name"] == method]
        if part.empty:
            ax.set_visible(False)
            continue
        ax.scatter(part["drift"], part["gain"], s=12, color=style.NEUTRAL_COLOR)
        best = part.loc[part["objective"].idxmax()]
        ax.scatter(
            [best["drift"]],
            [best["gain"]],
            s=60,
            facecolors="none",
            edgecolors=style.INK,
            linewidths=1.0,
        )
        ax.set_title(method.replace("_", " "))
        ax.set_xlabel("Drift from winners")
    axes[0, 0].set_ylabel("Mean P(win) gain")
    fig.tight_layout()
    return fig
