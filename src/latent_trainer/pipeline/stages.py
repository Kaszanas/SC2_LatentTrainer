"""Stages of the reproduction pipeline, in run order, with the commands of each."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from latent_trainer.models.ablations import ABLATIONS

FROZEN_CONFIG = Path(__file__).parent / "frozen" / "event_v1_best_config.json"
# Chosen from validation and committed before the held-out run:
HYPOTHESES = Path(__file__).parent / "frozen" / "path_geometry_hypotheses.json"
STAIRCASE_HYPOTHESES = HYPOTHESES.with_name("staircase_order_hypotheses.json")
# Fixed a priori from the paper spec, before any output of these metrics:
REALISM_HYPOTHESES = HYPOTHESES.with_name("realism_hypotheses.json")
FREE_PROBE_HYPOTHESES = HYPOTHESES.with_name("free_probe_hypotheses.json")
AMATEUR_SOURCE = "H:/sc2ggset/sc2ggset_merged.json"
AMATEUR_SHARDS = "cached_dataset_events_sc2ggset_merged_n100000_s42_part*.pt"
BASELINE_ROW = "A1"
# Moments drawn on the amateur games (all of them are too many for Parts A-C):
OOD_DRAW = 4000
GROUPS = ("data", "train", "architecture", "served", "seeds", "tables", "held_out")
# Groups of 'all'; test and ood run only when named:
ALL_GROUPS = GROUPS[:-1]
OTHER_SEEDS = 4
# GPU share a row needs at least. Peak of one training step on the 16
# longest training games (2026-12-05): A1, A3 and J 4.4 GiB, A4 11.1 GiB.
# Rows needing more VRAM per seed: A4's attention, T0's whole games.
ROW_GPU_SHARE = {"A4": 0.5, "T0": 0.5}

TRAIN = "latent_trainer"
FEATURES = "latent_trainer.features"
EDA = "latent_trainer.analysis.eda"
EVALUATION = "latent_trainer.evaluation"
PATHS = "latent_trainer.paths.main"


class Pending(Exception):
    """An input of a stage has not been produced yet."""


def _quote(arg: str) -> str:
    """
    Quote an argument that contains a space.

    Parameters
    ----------
    arg : str
        One command-line argument.
    """
    return f'"{arg}"' if " " in arg else arg


@dataclass(frozen=True)
class Run:
    """
    One command line: ``python -m <module> <args>``.

    Parameters
    ----------
    module : str
        Module run with ``python -m``.
    args : tuple[str, ...]
        Its arguments.
    """

    module: str
    args: tuple[str, ...]

    def text(self) -> str:
        """Return the command as typed by hand."""
        words = [self.module, *map(_quote, self.args)]
        return "uv run --extra cuda python -m " + " ".join(words)

    def execute(self) -> None:
        """Run the command with this interpreter; raise if it fails."""
        subprocess.run([sys.executable, "-m", self.module, *self.args], check=True)


@dataclass(frozen=True)
class Copy:
    """
    Copy one file (the frozen training config).

    Parameters
    ----------
    src : Path
        Source file.
    dst : Path
        Destination file.
    """

    src: Path
    dst: Path

    def text(self) -> str:
        """Return a description of the copy."""
        return f"copy {self.src} -> {self.dst}"

    def execute(self) -> None:
        """Copy the file, creating the folder."""
        self.dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self.src, self.dst)


@dataclass(frozen=True)
class Call:
    """
    A Python step of the pipeline itself (collecting the tables).

    Parameters
    ----------
    description : str
        What the step does.
    function : Callable[[], object]
        The function called.
    """

    description: str
    function: Callable[[], object]

    def text(self) -> str:
        """Return the description."""
        return self.description

    def execute(self) -> None:
        """Call the function."""
        self.function()


Step = Run | Copy | Call


@dataclass(frozen=True)
class Context:
    """
    Paths and settings every stage builds its commands from.

    Parameters
    ----------
    output : Path
        Output root (``output/``).
    data : Path
        Data folder holding the caches and ``splits.json``.
    cache : Path
        Events cache the models train on; must sit in ``data``.
    experiment : str
        Baseline experiment name.
    frozen_config : Path | None
        Training config copied to ``hpo/<experiment>/best_config.json``
        when that file is missing; None needs a finished search.
    max_epochs : int | None
        Epoch cap for training (smoke runs); None trains as configured.
    gpus_per_trial : float
        GPU share of one ablation training run.
    rows : tuple[str, ...]
        Ablation rows to train and compare.
    manifest : Path | None
        Split manifest; None is ``data/splits.json`` (smoke caches built with
        ``--n_samples`` have their own).
    """

    output: Path
    data: Path
    cache: Path
    experiment: str = "event_v1"
    frozen_config: Path | None = FROZEN_CONFIG
    max_epochs: int | None = None
    gpus_per_trial: float = 0.25
    rows: tuple[str, ...] = tuple(ABLATIONS)
    manifest: Path | None = None

    @property
    def splits(self) -> Path:
        """Split manifest."""
        return self.manifest or self.data / "splits.json"

    def results(self, experiment: str | None = None) -> Path:
        """
        ``final_results.json`` of an experiment (default: the baseline).

        Parameters
        ----------
        experiment : str | None
            Experiment name.
        """
        name = experiment or self.experiment
        return self.output / "hpo" / name / "final_results.json"

    def eval_dir(self, experiment: str) -> Path:
        """
        ``output/eval/<experiment>``.

        Parameters
        ----------
        experiment : str
            Experiment name.
        """
        return self.output / "eval" / experiment

    def read_json(self, path: Path, producer: str) -> dict:
        """
        Read an output of an earlier stage.

        Parameters
        ----------
        path : Path
            File an earlier stage writes.
        producer : str
            The stage or command that writes it.

        Returns
        -------
        dict
            The file's content.

        Raises
        ------
        Pending
            If the file does not exist yet.
        """
        if not path.exists():
            raise Pending(f"{path} (from {producer})")
        return json.loads(path.read_text(encoding="utf-8"))

    def served_experiment(self) -> str:
        """
        Return the experiment the feedback chain runs on.

        The architecture comparison's ``selection.json`` names the served row;
        without it (the comparison skipped) the baseline is served.
        """
        selection = self.output / "eval" / "architectures_val" / "selection.json"
        if not selection.exists():
            return self.experiment
        row = json.loads(selection.read_text(encoding="utf-8"))["served"]
        return self.experiment if row == BASELINE_ROW else f"{self.experiment}_{row}"

    def seeds(self, experiment: str) -> tuple[int, list[int]]:
        """
        Return the served seed and every final seed of an experiment.

        Parameters
        ----------
        experiment : str
            Experiment name.
        """
        info = self.read_json(self.results(experiment), "train_final")
        return int(info["served"]["seed"]), sorted(int(r["seed"]) for r in info["runs"])

    def flow(self, experiment: str, seed: int) -> Path:
        """
        Return the flow checkpoint trained on one seed's latents.

        Parameters
        ----------
        experiment : str
            Experiment name.
        seed : int
            Model seed.
        """
        folder = self.output / "checkpoints" / f"{experiment}_flow" / f"s{seed}"
        info = self.read_json(folder / "run_info.json", "train-flow-event")
        return Path(info["checkpoint"])

    def tuned(self, experiment: str) -> Path:
        """
        Return the method settings tuned on validation moments.

        Parameters
        ----------
        experiment : str
            Experiment name.
        """
        path = self.eval_dir(experiment) / "tune_val" / "best_configs.json"
        if not path.exists():
            raise Pending(f"{path} (from tune-event)")
        return path


@dataclass(frozen=True)
class Stage:
    """
    One resumable unit of the pipeline.

    Parameters
    ----------
    name : str
        Unique name; its done-marker is ``output/pipeline/<name>.json``.
    group : str
        One of ``GROUPS``.
    build : Callable[[Context], list[Step]]
        Returns the stage's steps; called when the stage starts, so it can
        read what earlier stages wrote (raises ``Pending`` otherwise).
    present : Callable[[Context], bool] | None
        True when the stage's result exists already (the data caches); such a
        stage is not run.
    """

    name: str
    group: str
    build: Callable[[Context], list[Step]]
    present: Callable[[Context], bool] | None = None


def _io(ctx: Context) -> tuple[str, ...]:
    """
    Return the cache and manifest options.

    Parameters
    ----------
    ctx : Context
        Paths and settings.
    """
    return ("--cache", str(ctx.cache), "--splits", str(ctx.splits))


def _epochs(ctx: Context) -> tuple[str, ...]:
    """
    Return the epoch cap option, if any.

    Parameters
    ----------
    ctx : Context
        Paths and settings.
    """
    return () if ctx.max_epochs is None else ("--max_epochs", str(ctx.max_epochs))


def _events_cache(ctx: Context) -> list[Step]:
    """
    Build the professional games' events cache (and the manifest).

    Parameters
    ----------
    ctx : Context
        Paths and settings.
    """
    args: tuple[str, ...] = ("--transform", "events", "--n_workers", "24")
    args += ("--splits_path", str(ctx.splits))
    if not ctx.splits.exists():
        args += ("--create_splits",)
    return [Run(FEATURES, args)]


def _amateur_shards(ctx: Context) -> list[Step]:
    """
    Build the amateur shards on the training cache's vocabulary.

    Parameters
    ----------
    ctx : Context
        Paths and settings.
    """
    args: tuple[str, ...] = ("--transform", "events", "--test_only")
    args += ("--single_json_dataset_path", AMATEUR_SOURCE)
    args += ("--n_samples", "100000", "--seed", "42", "--n_workers", "24")
    return [Run(FEATURES, (*args, "--reference_cache", str(ctx.cache)))]


def _eda(ctx: Context) -> list[Step]:
    """
    Build the replay metadata the test report reads.

    Parameters
    ----------
    ctx : Context
        Paths and settings.
    """
    return [Run(EDA, ("--build-metadata", *_io(ctx)))]


def _train_final(ctx: Context) -> list[Step]:
    """
    Train the final seeds, from the frozen config if no search ran.

    Parameters
    ----------
    ctx : Context
        Paths and settings.
    """
    steps: list[Step] = []
    best = ctx.output / "hpo" / ctx.experiment / "best_config.json"
    if not best.exists():
        if ctx.frozen_config is None:
            raise Pending(f"{best} (from --sweep and --confirm, or --frozen_config)")
        steps.append(Copy(ctx.frozen_config, best))
    args: tuple[str, ...] = (
        "--pipeline",
        "event_guided_vae",
        "--experiment_name",
        ctx.experiment,
    )
    args += ("--final", "--dataset_filename", ctx.cache.name)
    args += ("--gpus_per_trial", str(ctx.gpus_per_trial), *_epochs(ctx))
    return [*steps, Run(TRAIN, args)]


def probes(ctx: Context, experiment: str) -> list[Step]:
    """
    Return the validation steps every compared model gets.

    Predictions (crosscheck), calibration, win-probability curves of every
    seed, moments, exported latents and the atlas: the inputs of the
    architecture comparison's expressiveness columns and of the feedback chain.

    Parameters
    ----------
    ctx : Context
        Paths and settings.
    experiment : str
        Experiment name.
    """
    results = ("--results", str(ctx.results(experiment)))
    return [
        Run(EVALUATION, ("crosscheck", *results, *_io(ctx))),
        Run(EVALUATION, ("calibrate", *results, "--splits", str(ctx.splits))),
        Run(EVALUATION, ("wpa", *results, *_io(ctx), "--all_seeds")),
        Run(EVALUATION, ("wpa-report", *results)),
        Run(EVALUATION, ("moments", *results)),
        Run(PATHS, ("export-latents", *results, "--cache", str(ctx.cache))),
        Run(PATHS, ("atlas", *results)),
    ]


def _ablation(row: str) -> Callable[[Context], list[Step]]:
    """
    Return the builder that trains one ablation row.

    Parameters
    ----------
    row : str
        Ablation row.
    """

    def build(ctx: Context) -> list[Step]:
        args: tuple[str, ...] = (
            "--pipeline",
            "event_guided_vae",
            "--experiment_name",
            ctx.experiment,
        )
        args += ("--final", "--ablation", row, "--dataset_filename", ctx.cache.name)
        share = max(ctx.gpus_per_trial, ROW_GPU_SHARE.get(row, 0.0))
        args += ("--gpus_per_trial", str(share), *_epochs(ctx))
        return [Run(TRAIN, args)]

    return build


def _row_probes(row: str) -> Callable[[Context], list[Step]]:
    """
    Return the builder of one row's validation probes.

    Parameters
    ----------
    row : str
        Ablation row.
    """
    return lambda ctx: probes(ctx, f"{ctx.experiment}_{row}")


def _compare_architectures(ctx: Context) -> list[Step]:
    """
    Compare the rows with the baseline; select the served model.

    Parameters
    ----------
    ctx : Context
        Paths and settings.
    """
    args: tuple[str, ...] = ("compare-architectures", "--baseline", ctx.experiment)
    return [Run(EVALUATION, (*args, "--rows", ",".join(ctx.rows), *_io(ctx)))]


def _tail_cut(ctx: Context) -> list[Step]:
    """
    Score the baseline and the no-cut row (T0) on whole games.

    Parameters
    ----------
    ctx : Context
        Paths and settings.
    """
    if "T0" not in ctx.rows:
        return []
    args: tuple[str, ...] = ("tail-cut", "--baseline", ctx.experiment)
    return [Run(EVALUATION, (*args, *_io(ctx)))]


def _served(ctx: Context) -> tuple[str, tuple[str, ...]]:
    """
    Return the served experiment and its ``--results`` option.

    Parameters
    ----------
    ctx : Context
        Paths and settings.
    """
    experiment = ctx.served_experiment()
    return experiment, ("--results", str(ctx.results(experiment)))


def _selected_probes(ctx: Context) -> list[Step]:
    """
    Probe the selected variant, if it is not the baseline.

    Parameters
    ----------
    ctx : Context
        Paths and settings.
    """
    experiment = ctx.served_experiment()
    return [] if experiment == ctx.experiment else probes(ctx, experiment)


def _tail_check(ctx: Context) -> list[Step]:
    """
    Measure how readable the game's tail is.

    Parameters
    ----------
    ctx : Context
        Paths and settings.
    """
    return [Run(EVALUATION, ("tail-check", "--cache", str(ctx.cache)))]


def _free_probe(ctx: Context) -> list[Step]:
    """
    Probe whether the outcome is still readable from the free dims.

    Parameters
    ----------
    ctx : Context
        Paths and settings.
    """
    _, results = _served(ctx)
    return [Run(EVALUATION, ("free-probe", *results, *_io(ctx)))]


def _test_free_probe(ctx: Context) -> list[Step]:
    """
    Test the frozen free-dim probe hypothesis on the test games.

    Parameters
    ----------
    ctx : Context
        Paths and settings.

    Raises
    ------
    Pending
        If the frozen hypotheses are missing.
    """
    _, results = _served(ctx)
    if not FREE_PROBE_HYPOTHESES.exists():
        raise Pending(f"{FREE_PROBE_HYPOTHESES} (freeze before the test run)")
    args = ("free-probe", *results, *_io(ctx), "--split", "test")
    args += ("--hypotheses", str(FREE_PROBE_HYPOTHESES))
    return [Run(EVALUATION, args)]


def _interpret(split: str) -> Callable[[Context], list[Step]]:
    """
    Return the builder of the attribution checks on a split.

    Parameters
    ----------
    split : str
        ``val``, ``test`` or ``ood``.
    """

    def build(ctx: Context) -> list[Step]:
        _, results = _served(ctx)
        args: tuple[str, ...] = ("interpret", *results, *_io(ctx), "--split", split)
        report = ("interpret-report", *results, "--split", split)
        return [Run(EVALUATION, args), Run(EVALUATION, report)]

    return build


def _flow(ctx: Context) -> list[Step]:
    """
    Train the flow on the served seed's latents.

    Parameters
    ----------
    ctx : Context
        Paths and settings.
    """
    _, results = _served(ctx)
    return [Run(PATHS, ("train-flow-event", *results))]


def _tune(ctx: Context) -> list[Step]:
    """
    Tune every strategy on held-aside validation moments.

    Parameters
    ----------
    ctx : Context
        Paths and settings.
    """
    experiment, results = _served(ctx)
    served, _ = ctx.seeds(experiment)
    flow = ("--flow_checkpoint", str(ctx.flow(experiment, served)))
    return [Run(PATHS, ("tune-event", *results, "--cache", str(ctx.cache), *flow))]


def _path_settings(ctx: Context, experiment: str, seed: int) -> tuple[str, ...]:
    """
    Return the tuned config and the seed's flow options.

    Parameters
    ----------
    ctx : Context
        Paths and settings.
    experiment : str
        Experiment name.
    seed : int
        Model seed.
    """
    flow = ("--flow_checkpoint", str(ctx.flow(experiment, seed)))
    return ("--config", str(ctx.tuned(experiment)), *flow)


def strategy_runs(
    ctx: Context, split: str, seed: int | None = None, extra: str = ""
) -> list[Step]:
    """
    Return the strategy comparisons of one split and model seed.

    The paper's strategies at 5 and 10 min and at the 400 drawn moments;
    ``extra`` adds the run Parts A-C share: ``all`` (every moment) or
    ``d<N>`` (a draw of N moments).

    Parameters
    ----------
    ctx : Context
        Paths and settings.
    split : str
        ``val``, ``test`` or ``ood``.
    seed : int | None
        Model seed; None is the served seed.
    extra : str
        Extra moment run: ``all``, ``d<N>``, or empty for none.
    """
    experiment, results = _served(ctx)
    served, _ = ctx.seeds(experiment)
    seed = served if seed is None else seed
    common = (*results, *_io(ctx), "--split", split)
    common += (*_path_settings(ctx, experiment, seed), "--model_seed", str(seed))
    steps: list[Step] = [
        Run(PATHS, ("compare-event", *common, "--anchor_min", str(minute)))
        for minute in (5, 10)
    ]
    steps.append(Run(PATHS, ("compare-moments", *common)))
    if extra:
        n_samples = "0" if extra == "all" else extra.removeprefix("d")
        out = ctx.eval_dir(experiment) / f"paths_{split}" / f"moments_end_{extra}"
        args: tuple[str, ...] = ("--n_samples", n_samples, "--output_dir", str(out))
        steps.append(Run(PATHS, ("compare-moments", *common, *args)))
    return steps


def _parts(split: str, tag: str) -> Callable[[Context], list[Step]]:
    """
    Return the builder of Parts A, C and B on a split.

    Parameters
    ----------
    split : str
        ``val``, ``test`` or ``ood``.
    tag : str
        Moment set: ``all`` (every moment) or ``d<N>`` (a draw of N).
    """

    def build(ctx: Context) -> list[Step]:
        _, results = _served(ctx)
        n_samples = "0" if tag == "all" else tag.removeprefix("d")
        common = (*results, *_io(ctx), "--split", split)
        drawn = ("--n_samples", n_samples, "--tag", tag)
        return [
            Run(EVALUATION, ("moment-causes", *common, *drawn)),
            Run(PATHS, ("moment-neighbours", *common, *drawn)),
            Run(EVALUATION, ("moment-pricing", *common, "--tag", tag)),
        ]

    return build


def _advice_name(split: str, tag: str, channels: str) -> str:
    """
    Return the folder name advice-outcome writes.

    Parameters
    ----------
    split : str
        ``val``, ``test`` or ``ood``.
    tag : str
        Moment set: ``all`` (every moment) or ``d<N>`` (a draw of N).
    channels : str
        Advice channels (``all`` or ``controllable``).
    """
    name = f"advice_outcome_{split}" + ("" if channels == "all" else f"_{channels}")
    return name + ("_allmoments" if tag == "all" else "")


def _advice(split: str, tag: str, channel_sets: tuple[str, ...]) -> Callable:
    """
    Return the builder of the real-outcome advice test on a split.

    Parameters
    ----------
    split : str
        ``val``, ``test`` or ``ood``.
    tag : str
        Moment set: ``all`` (every moment) or ``d<N>`` (a draw of N).
    channel_sets : tuple[str, ...]
        Advice channel sets, one run each.
    """

    def build(ctx: Context) -> list[Step]:
        _, results = _served(ctx)
        moments = "all" if tag == "all" else "drawn"
        common = (*results, *_io(ctx), "--split", split, "--moments", moments)
        common += ("--strategy_run", f"moments_end_{tag}")
        if moments == "drawn":
            common += ("--tag", tag)
        return [
            Run(EVALUATION, ("advice-outcome", *common, "--channels", channels))
            for channels in channel_sets
        ]

    return build


def _staircase_order(split: str, tag: str) -> Callable[[Context], list[Step]]:
    """
    Return the builder of the staircase first-step check on a split.

    On validation the check is exploratory; on a held-out split it tests the
    frozen staircase hypotheses.

    Parameters
    ----------
    split : str
        ``val``, ``test`` or ``ood``.
    tag : str
        Moment set of the advice run: ``all`` or ``d<N>``.
    """

    def build(ctx: Context) -> list[Step]:
        _, results = _served(ctx)
        args = ("staircase-order", *results, *_io(ctx), "--split", split)
        args += ("--advice_run", _advice_name(split, tag, "controllable"))
        if split != "val":
            if not STAIRCASE_HYPOTHESES.exists():
                raise Pending(f"{STAIRCASE_HYPOTHESES} (freeze on validation)")
            args += ("--hypotheses", str(STAIRCASE_HYPOTHESES))
        return [Run(EVALUATION, args)]

    return build


def _free_swap(ctx: Context) -> list[Step]:
    """
    Swap winners' free dims into the path ends and score the advice again.

    Parameters
    ----------
    ctx : Context
        Paths and settings.
    """
    _, results = _served(ctx)
    advice_run = _advice_name("val", "all", "controllable")
    return [Run(EVALUATION, ("free-swap", *results, "--advice_run", advice_run))]


def _advice_content(ctx: Context) -> list[Step]:
    """
    Describe what the validation advice says (Part D).

    Parameters
    ----------
    ctx : Context
        Paths and settings.
    """
    _, results = _served(ctx)
    advice_run = _advice_name("val", "all", "controllable")
    return [Run(EVALUATION, ("advice-content", *results, "--advice_run", advice_run))]


def _feedback(split: str, tag: str) -> Callable[[Context], list[Step]]:
    """
    Return the builder of the feedback report on a split.

    Parameters
    ----------
    split : str
        ``val``, ``test`` or ``ood``.
    tag : str
        Moment set: ``all`` (every moment) or ``d<N>`` (a draw of N).
    """

    def build(ctx: Context) -> list[Step]:
        _, results = _served(ctx)
        args: tuple[str, ...] = (
            "feedback-report",
            *results,
            "--split",
            split,
            "--tag",
            tag,
        )
        args += ("--strategy_run", f"moments_end_{tag}")
        args += ("--advice_run", _advice_name(split, tag, "controllable"))
        return [Run(EVALUATION, args)]

    return build


def _other_seed(rank: int, part: str) -> Callable[[Context], list[Step]]:
    """
    Return the builder of one non-served seed's flow or strategy runs.

    Parameters
    ----------
    rank : int
        Position among the non-served seeds, from 1.
    part : str
        ``flow`` (export and flow) or ``paths`` (the strategy runs).
    """

    def build(ctx: Context) -> list[Step]:
        experiment, results = _served(ctx)
        served, seeds = ctx.seeds(experiment)
        others = [seed for seed in seeds if seed != served]
        if rank > len(others):
            return []
        seed = str(others[rank - 1])
        if part == "flow":
            export = ("export-latents", *results, "--cache", str(ctx.cache))
            return [
                Run(PATHS, (*export, "--seed", seed)),
                Run(PATHS, ("train-flow-event", *results, "--seed", seed)),
            ]
        return strategy_runs(ctx, "val", int(seed))

    return build


def _five_seeds(ctx: Context) -> list[Step]:
    """
    Combine the strategy runs over the seeds.

    Parameters
    ----------
    ctx : Context
        Paths and settings.
    """
    _, results = _served(ctx)
    return [
        Run(PATHS, ("strategies-5seed", *results, "--run", run))
        for run in ("5min", "10min", "moments_end")
    ]


def _path_geometry(split: str, tag: str) -> Callable[[Context], list[Step]]:
    """
    Return the builder of the path geometry of a split's strategy runs.

    On validation every seed's runs are read and the outcome link is
    exploratory; on a held-out split the served seed's runs are read and the
    frozen hypotheses are tested.

    Parameters
    ----------
    split : str
        ``val``, ``test`` or ``ood``.
    tag : str
        Moment set of the outcome run: ``all`` or ``d<N>``.
    """

    def build(ctx: Context) -> list[Step]:
        _, results = _served(ctx)
        outcome = f"moments_end_{tag}"
        args: tuple[str, ...] = (
            "path-geometry",
            *results,
            "--cache",
            str(ctx.cache),
            "--split",
            split,
        )
        args += ("--runs", f"5min,10min,moments_end,{outcome}")
        args += ("--outcome_run", outcome)
        args += ("--advice_run", _advice_name(split, tag, "controllable"))
        if split == "val":
            args += ("--seed_runs", "5min,10min,moments_end")
        else:
            if not HYPOTHESES.exists():
                raise Pending(f"{HYPOTHESES} (freeze the hypotheses on validation)")
            args += ("--hypotheses", str(HYPOTHESES))
        return [Run(PATHS, args)]

    return build


def _readability_served(split: str) -> Callable[[Context], list[Step]]:
    """
    Return the builder of the served model's curve over game time.

    Parameters
    ----------
    split : str
        ``test`` or ``ood``.
    """

    def build(ctx: Context) -> list[Step]:
        _, results = _served(ctx)
        return [Run(EVALUATION, ("readability-served", *results, "--split", split))]

    return build


def _path_realism(split: str, tag: str) -> Callable[[Context], list[Step]]:
    """
    Return the builder of the realism check of a split's moment paths.

    On validation it is descriptive; on a held-out split it tests the frozen
    realism hypotheses.

    Parameters
    ----------
    split : str
        ``val``, ``test`` or ``ood``.
    tag : str
        Moment set of the strategy run: ``all`` or ``d<N>``.
    """

    def build(ctx: Context) -> list[Step]:
        _, results = _served(ctx)
        args = ("path-realism", *results, *_io(ctx), "--split", split)
        args += ("--run", f"moments_end_{tag}")
        if split != "val":
            if not REALISM_HYPOTHESES.exists():
                raise Pending(f"{REALISM_HYPOTHESES} (freeze before the held-out run)")
            args += ("--hypotheses", str(REALISM_HYPOTHESES))
        return [Run(PATHS, args)]

    return build


def _held_out_predictions(split: str) -> Callable[[Context], list[Step]]:
    """
    Return the builder of a held-out split's first steps.

    Parameters
    ----------
    split : str
        ``val``, ``test`` or ``ood``.
    """

    def build(ctx: Context) -> list[Step]:
        _, results = _served(ctx)
        common = (*results, "--split", split)
        steps: list[Step] = [
            Run(EVALUATION, ("test", *common, *_io(ctx))),
            Run(EVALUATION, ("calibrate", *common, "--splits", str(ctx.splits))),
            Run(EVALUATION, ("wpa", *common, *_io(ctx), "--all_seeds")),
            Run(EVALUATION, ("moments", *common)),
        ]
        export = ("export-latents", *results, "--cache", str(ctx.cache))
        steps.append(Run(PATHS, (*export, "--split", split)))
        return steps

    return build


def _tables(ctx: Context) -> list[Step]:
    """
    Collect the paper tables.

    Parameters
    ----------
    ctx : Context
        Paths and settings.
    """
    from latent_trainer.pipeline.tables import collect_tables

    experiment = ctx.served_experiment()
    out = ctx.output / "paper"
    return [
        Call(
            f"collect the paper tables of {experiment} into {out}",
            lambda: collect_tables(ctx.output, experiment, out),
        )
    ]


def _caches_present(ctx: Context) -> bool:
    """
    Tell whether the events cache and the manifest exist.

    Parameters
    ----------
    ctx : Context
        Paths and settings.
    """
    return ctx.cache.exists() and ctx.splits.exists()


def _shards_present(ctx: Context) -> bool:
    """
    Tell whether the amateur shards exist.

    Parameters
    ----------
    ctx : Context
        Paths and settings.
    """
    return any(ctx.data.glob(AMATEUR_SHARDS))


def _held_out(split: str, tag: str) -> list[Stage]:
    """
    Return the stages of one held-out split.

    Parameters
    ----------
    split : str
        ``val``, ``test`` or ``ood``.
    tag : str
        Moment set: ``all`` (every moment) or ``d<N>`` (a draw of N).
    """
    group = "held_out"
    stages = [
        Stage(f"{split}_predictions", group, _held_out_predictions(split)),
        Stage(f"{split}_readability_served", group, _readability_served(split)),
        Stage(
            f"{split}_strategies",
            group,
            lambda ctx: strategy_runs(ctx, split, extra=tag),
        ),
        Stage(f"{split}_parts", group, _parts(split, tag)),
        Stage(f"{split}_advice", group, _advice(split, tag, ("controllable",))),
        Stage(f"{split}_feedback", group, _feedback(split, tag)),
        Stage(f"{split}_path_geometry", group, _path_geometry(split, tag)),
        Stage(f"{split}_staircase_order", group, _staircase_order(split, tag)),
        Stage(f"{split}_path_realism", group, _path_realism(split, tag)),
    ]
    if split == "test":
        stages.insert(1, Stage("test_interpret", group, _interpret("test")))
        stages.append(Stage("test_free_probe", group, _test_free_probe))
    return stages


def all_stages(rows: tuple[str, ...] = tuple(ABLATIONS)) -> list[Stage]:
    """
    Return every stage in run order.

    Parameters
    ----------
    rows : tuple[str, ...]
        Ablation rows.

    Returns
    -------
    list[Stage]
        Data, training, the architecture comparison, the served model's
        validation chain, the other seeds, the tables and (opt-in) test + ood.
    """
    stages = [
        Stage("events_cache", "data", _events_cache, _caches_present),
        Stage("amateur_shards", "data", _amateur_shards, _shards_present),
        Stage("eda_metadata", "data", _eda),
        Stage("train_final", "train", _train_final),
        Stage("probes", "train", lambda ctx: probes(ctx, ctx.experiment)),
    ]
    stages += [Stage(f"ablation_{row}", "architecture", _ablation(row)) for row in rows]
    stages += [Stage(f"probes_{row}", "architecture", _row_probes(row)) for row in rows]
    stages += [
        Stage("compare_architectures", "architecture", _compare_architectures),
        Stage("tail_cut", "architecture", _tail_cut),
        Stage("selected_probes", "served", _selected_probes),
        Stage("tail_check", "served", _tail_check),
        Stage("interpret_val", "served", _interpret("val")),
        Stage("free_probe", "served", _free_probe),
        Stage("flow", "served", _flow),
        Stage("tune", "served", _tune),
        Stage(
            "strategies", "served", lambda ctx: strategy_runs(ctx, "val", extra="all")
        ),
        Stage("parts", "served", _parts("val", "all")),
        Stage("advice", "served", _advice("val", "all", ("controllable", "all"))),
        Stage("staircase_order", "served", _staircase_order("val", "all")),
        Stage("free_swap", "served", _free_swap),
        Stage("advice_content", "served", _advice_content),
        Stage("path_realism", "served", _path_realism("val", "all")),
        Stage("feedback", "served", _feedback("val", "all")),
    ]
    for rank in range(1, OTHER_SEEDS + 1):
        stages += [
            Stage(f"seed_{rank}_flow", "seeds", _other_seed(rank, "flow")),
            Stage(f"seed_{rank}_paths", "seeds", _other_seed(rank, "paths")),
        ]
    stages += [
        Stage("strategies_5seed", "seeds", _five_seeds),
        Stage("path_geometry", "seeds", _path_geometry("val", "all")),
        Stage("tables", "tables", _tables),
        *_held_out("test", "all"),
        *_held_out("ood", f"d{OOD_DRAW}"),
        Stage("held_out_tables", "held_out", _tables),
    ]
    return stages
