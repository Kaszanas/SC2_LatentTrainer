"""Reproduction pipeline: stage order, resume, late-bound inputs, archive, tables."""

import json

import click
import pytest
from click.testing import CliRunner

from latent_trainer.pipeline.runner import (
    archive,
    archive_moves,
    run_stages,
    select_stages,
)
from latent_trainer.pipeline.stages import (
    Call,
    Context,
    Pending,
    Run,
    Stage,
    all_stages,
    strategy_runs,
)
from latent_trainer.pipeline.tables import PAPER_TABLES, collect_tables

SEEDS = [42, 43, 44, 45, 46]


def _ctx(tmp_path, **kwargs):
    data = tmp_path / "data"
    data.mkdir(exist_ok=True)
    return Context(
        output=tmp_path / "out", data=data, cache=data / "events.pt", **kwargs
    )


def _trained(ctx, experiment="event_v1"):
    """Write what training, the flows and tuning leave behind."""
    results = ctx.results(experiment)
    results.parent.mkdir(parents=True, exist_ok=True)
    runs = [{"seed": s, "checkpoint": f"s{s}.ckpt"} for s in SEEDS]
    results.write_text(json.dumps({"served": runs[3], "runs": runs}))
    for seed in SEEDS:
        folder = ctx.output / "checkpoints" / f"{experiment}_flow" / f"s{seed}"
        folder.mkdir(parents=True)
        info = {"checkpoint": str(folder / f"flow_{seed}.ckpt"), "seed": seed}
        (folder / "run_info.json").write_text(json.dumps(info))
    tuned = ctx.eval_dir(experiment) / "tune_val" / "best_configs.json"
    tuned.parent.mkdir(parents=True)
    tuned.write_text("{}")


def _names(stages):
    return [stage.name for stage in stages]


def test_stages_run_in_dependency_order():
    """Each stage comes after the stages whose outputs it reads."""
    names = _names(all_stages())
    assert len(names) == len(set(names))
    order = [
        "train_final",
        "probes",
        "ablation_A0",
        "probes_A0",
        "compare_architectures",
        "selected_probes",
        "flow",
        "tune",
        "strategies",
        "parts",
        "advice",
        "staircase_order",
        "feedback",
        "seed_1_flow",
        "seed_1_paths",
        "strategies_5seed",
        "path_geometry",
        "tables",
        "test_predictions",
        "ood_feedback",
    ]
    assert [names.index(name) for name in order] == sorted(
        names.index(name) for name in order
    )


def test_test_and_ood_run_only_when_named():
    """'all' never touches the held-out splits."""
    stages = all_stages()
    chosen = _names(select_stages(stages, "all"))
    assert not any(name.startswith(("test_", "ood_", "held_out")) for name in chosen)
    held_out = _names(select_stages(stages, "held_out"))
    assert held_out[0] == "test_predictions" and held_out[-1] == "held_out_tables"
    assert _names(select_stages(stages, "tune,flow")) == ["flow", "tune"]
    with pytest.raises(click.BadParameter, match="nope"):
        select_stages(stages, "nope")


def test_finished_stages_are_skipped_and_redo_reruns(tmp_path):
    """A done-marker skips the stage; --redo runs it again."""
    calls = []
    stage = Stage("one", "data", lambda ctx: [Call("count", lambda: calls.append(1))])
    ctx, markers = _ctx(tmp_path), tmp_path / "markers"
    run_stages([stage], ctx, markers, echo=lambda _: None)
    marker = json.loads((markers / "one.json").read_text())
    assert marker["commands"] == ["count"] and "seconds" in marker
    run_stages([stage], ctx, markers, echo=lambda _: None)
    assert calls == [1]
    run_stages([stage], ctx, markers, redo=["one"], echo=lambda _: None)
    assert calls == [1, 1]


def test_a_failing_command_stops_without_a_marker(tmp_path):
    """The next run resumes at the stage that failed."""
    later = []
    stages = [
        Stage("fails", "data", lambda ctx: [Run("no_such_module_xyz", ())]),
        Stage("later", "data", lambda ctx: [Call("later", lambda: later.append(1))]),
    ]
    markers = tmp_path / "markers"
    with pytest.raises(click.ClickException, match="fails failed"):
        run_stages(stages, _ctx(tmp_path), markers, echo=lambda _: None)
    assert not (markers / "fails.json").exists() and later == []


def test_missing_inputs_print_as_pending_in_a_dry_run(tmp_path):
    """A dry run lists what is not produced yet; a real run refuses."""

    def needs(ctx):
        raise Pending("flow.ckpt (from train-flow-event)")

    lines = []
    stage = Stage("needs", "served", needs)
    run_stages([stage], _ctx(tmp_path), tmp_path / "m", dry_run=True, echo=lines.append)
    assert lines == ["[needs] <pending: flow.ckpt (from train-flow-event)>"]
    with pytest.raises(click.ClickException, match="needs flow.ckpt"):
        run_stages([stage], _ctx(tmp_path), tmp_path / "m", echo=lambda _: None)


def test_training_starts_from_the_frozen_config(tmp_path):
    """Without a search, the frozen config is copied before the final stage."""
    frozen = tmp_path / "frozen.json"
    frozen.write_text("{}")
    stage = next(s for s in all_stages() if s.name == "train_final")
    steps = stage.build(_ctx(tmp_path, frozen_config=frozen, max_epochs=1))
    assert steps[0].text().endswith("best_config.json")
    assert "--final" in steps[1].args and "events.pt" in steps[1].args
    assert steps[1].args[-2:] == ("--max_epochs", "1")
    with pytest.raises(Pending, match="sweep"):
        stage.build(_ctx(tmp_path, frozen_config=None))


def test_advice_reads_the_moments_its_parts_wrote(tmp_path):
    """A drawn set names its Part A run; 'all' needs none (no draw marker)."""
    ctx = _ctx(tmp_path)
    _trained(ctx)
    stages = {stage.name: stage for stage in all_stages()}
    for name, tag in (("advice", None), ("test_advice", None), ("ood_advice", "d4000")):
        for step in stages[name].build(ctx):
            assert ("--tag" in step.args) == (tag is not None)
            if tag:
                assert step.args[step.args.index("--tag") + 1] == tag
    parts = stages["ood_parts"].build(ctx)[0].args
    assert parts[parts.index("--tag") + 1] == "d4000"


def test_every_training_stage_passes_a_gpu_share(tmp_path):
    """The final seeds and every row get the run's share; A4 at least 0.5."""
    ctx = _ctx(tmp_path, frozen_config=None)
    best = ctx.output / "hpo" / "event_v1" / "best_config.json"
    best.parent.mkdir(parents=True)
    best.write_text("{}")
    shares = {}
    for stage in all_stages():
        if stage.name == "train_final" or stage.name.startswith("ablation_"):
            args = stage.build(ctx)[-1].args
            shares[stage.name] = args[args.index("--gpus_per_trial") + 1]
    assert shares["train_final"] == "0.25" and shares["ablation_A0"] == "0.25"
    assert shares["ablation_A4"] == "0.5" and shares["ablation_T0"] == "0.5"
    assert len(shares) == 10


def test_strategy_runs_use_each_seeds_flow_and_the_tuned_settings(tmp_path):
    """Every model seed runs with its own flow on the validation-tuned config."""
    ctx = _ctx(tmp_path)
    with pytest.raises(Pending, match="final_results"):
        strategy_runs(ctx, "val")
    _trained(ctx)
    steps = strategy_runs(ctx, "val", 42, extra="all")
    assert len(steps) == 4
    for step in steps:
        args = step.args
        assert args[args.index("--model_seed") + 1] == "42"
        assert args[args.index("--flow_checkpoint") + 1].endswith("flow_42.ckpt")
        assert args[args.index("--config") + 1].endswith("best_configs.json")
    assert steps[-1].args[steps[-1].args.index("--n_samples") + 1] == "0"
    assert steps[-1].args[-1].endswith("moments_end_all")


def test_the_other_seeds_are_the_non_served_ones(tmp_path):
    """Seed stages cover every final seed but the served one, in order."""
    ctx = _ctx(tmp_path)
    _trained(ctx)
    stages = {stage.name: stage for stage in all_stages()}
    exported = [
        stages[f"seed_{rank}_flow"].build(ctx)[0].args[-1] for rank in range(1, 5)
    ]
    assert exported == ["42", "43", "44", "46"]


def test_the_selected_architecture_serves_the_feedback_chain(tmp_path):
    """A variant that wins the comparison becomes the experiment of the chain."""
    ctx = _ctx(tmp_path)
    assert ctx.served_experiment() == "event_v1"
    selection = ctx.output / "eval" / "architectures_val" / "selection.json"
    selection.parent.mkdir(parents=True)
    selection.write_text(json.dumps({"served": "A1"}))
    assert ctx.served_experiment() == "event_v1"
    selection.write_text(json.dumps({"served": "A0"}))
    assert ctx.served_experiment() == "event_v1_A0"
    probes = next(s for s in all_stages() if s.name == "selected_probes").build(ctx)
    assert all("event_v1_A0" in " ".join(step.args) for step in probes)


def test_archive_moves_nothing_until_applied(tmp_path):
    """Archiving lists the outputs and databases; data/ stays."""
    (tmp_path / "output").mkdir()
    (tmp_path / "mlflow.db").write_text("")
    (tmp_path / "data").mkdir()
    moves = archive_moves(tmp_path, "2026-12-05")
    assert [source.name for source, _ in moves] == ["output", "mlflow.db"]
    assert (tmp_path / "output").exists()
    archive(moves)
    assert (tmp_path / "archive" / "2026-12-05" / "output").is_dir()
    assert not (tmp_path / "output").exists() and (tmp_path / "data").exists()
    with pytest.raises(click.ClickException, match="exists"):
        archive_moves(tmp_path, "2026-12-05")


def test_tables_are_collected_with_an_index(tmp_path):
    """Existing tables are copied; missing ones are listed in the index."""
    source = tmp_path / "eval" / "exp" / "moments_val" / "tables" / "summary.csv"
    source.parent.mkdir(parents=True)
    source.write_text("a\n1\n")
    missing = collect_tables(tmp_path, "exp", tmp_path / "paper")
    assert len(missing) == len(PAPER_TABLES) - 1
    copied = list((tmp_path / "paper").glob("*_moments_val_tables_summary.csv"))
    assert len(copied) == 1 and copied[0].read_text() == "a\n1\n"
    assert "missing" in (tmp_path / "paper" / "index.md").read_text()


def test_the_dry_run_lists_every_stage(tmp_path, monkeypatch):
    """The CLI dry run prints commands and pending inputs, and runs nothing."""
    import latent_trainer.pipeline.__main__ as pipeline_cli

    ctx = _ctx(tmp_path)
    monkeypatch.setattr(pipeline_cli, "OUTPUT_DIR", ctx.output)
    monkeypatch.setattr(pipeline_cli, "DATA_DIR", ctx.data)
    args = ["run", "--dry_run", "--cache", str(ctx.cache)]
    found = CliRunner().invoke(pipeline_cli.cli, args)
    assert found.exit_code == 0, found.output
    assert "[train_final] 2 command(s)" in found.output
    assert "[tune] <pending:" in found.output
    assert "test_predictions" not in found.output
    assert not (ctx.output / "pipeline").exists()
    outside = tmp_path / "elsewhere.pt"
    found = CliRunner().invoke(pipeline_cli.cli, ["run", "--cache", str(outside)])
    assert found.exit_code != 0 and "must be in" in found.output


def _click_command(step):
    """Return the click command a Run step invokes, and its arguments."""
    from latent_trainer.analysis.eda.__main__ import main as eda
    from latent_trainer.evaluation.__main__ import cli as evaluation
    from latent_trainer.features.main import main as features
    from latent_trainer.paths.cli import cli as paths
    from latent_trainer.train import main as train

    single = {
        "latent_trainer": train,
        "latent_trainer.features": features,
        "latent_trainer.analysis.eda": eda,
    }
    if step.module in single:
        return single[step.module], list(step.args)
    group = {"latent_trainer.evaluation": evaluation}.get(step.module, paths)
    return group.commands[step.args[0]], list(step.args[1:])


def test_path_geometry_tests_frozen_hypotheses_only_on_held_out(tmp_path, monkeypatch):
    """Validation reads every seed; test waits for, then tests, the frozen list."""
    import latent_trainer.pipeline.stages as stages_module

    ctx = _ctx(tmp_path)
    _trained(ctx)
    stages = {stage.name: stage for stage in all_stages()}
    val = stages["path_geometry"].build(ctx)[0].args
    assert "--seed_runs" in val and "--hypotheses" not in val
    assert val[val.index("--advice_run") + 1] == (
        "advice_outcome_val_controllable_allmoments"
    )
    frozen = tmp_path / "hypotheses.json"
    monkeypatch.setattr(stages_module, "HYPOTHESES", frozen)
    with pytest.raises(Pending, match="hypotheses"):
        stages["test_path_geometry"].build(ctx)
    frozen.write_text("{}")
    test = stages["test_path_geometry"].build(ctx)[0].args
    assert test[test.index("--hypotheses") + 1] == str(frozen)
    assert "--seed_runs" not in test
    ood = stages["ood_path_geometry"].build(ctx)[0].args
    assert ood[ood.index("--outcome_run") + 1] == "moments_end_d4000"
    assert ood[ood.index("--advice_run") + 1] == "advice_outcome_ood_controllable"


def test_realism_and_test_probe_wait_for_their_frozen_files(tmp_path, monkeypatch):
    """Validation realism is descriptive; held-out runs need the frozen files."""
    import latent_trainer.pipeline.stages as stages_module

    ctx = _ctx(tmp_path)
    _trained(ctx)
    stages = {stage.name: stage for stage in all_stages()}
    val = stages["path_realism"].build(ctx)[0].args
    assert "--hypotheses" not in val
    assert val[val.index("--run") + 1] == "moments_end_all"
    realism = tmp_path / "realism.json"
    probe = tmp_path / "probe.json"
    monkeypatch.setattr(stages_module, "REALISM_HYPOTHESES", realism)
    monkeypatch.setattr(stages_module, "FREE_PROBE_HYPOTHESES", probe)
    for name in ("test_path_realism", "ood_path_realism", "test_free_probe"):
        with pytest.raises(Pending, match="freeze"):
            stages[name].build(ctx)
    realism.write_text("{}")
    probe.write_text("{}")
    ood = stages["ood_path_realism"].build(ctx)[0].args
    assert ood[ood.index("--run") + 1] == "moments_end_d4000"
    assert ood[ood.index("--hypotheses") + 1] == str(realism)
    test = stages["test_free_probe"].build(ctx)[0].args
    assert test[test.index("--split") + 1] == "test"
    assert test[test.index("--hypotheses") + 1] == str(probe)
    assert "ood_free_probe" not in stages


def test_every_generated_command_parses(tmp_path, monkeypatch):
    """Each stage's commands name existing options of the real CLIs."""
    import latent_trainer.pipeline.stages as stages_module

    frozen = tmp_path / "hypotheses.json"
    frozen.write_text("{}")
    monkeypatch.setattr(stages_module, "HYPOTHESES", frozen)
    ctx = _ctx(tmp_path)
    ctx.cache.write_text("")
    ctx.splits.write_text("{}")
    for experiment in ["event_v1", *(f"event_v1_{row}" for row in ctx.rows)]:
        _trained(ctx, experiment)
    for flow in (ctx.output / "checkpoints").glob("*/s*/run_info.json"):
        (flow.parent / f"flow_{flow.parent.name[1:]}.ckpt").write_text("")
    checked = 0
    for stage in all_stages(ctx.rows):
        for step in stage.build(ctx):
            if not isinstance(step, Run):
                continue
            command, args = _click_command(step)
            try:
                command.make_context(step.module, args)
            except click.UsageError as error:
                pytest.fail(f"{stage.name}: {step.text()}\n{error}")
            checked += 1
    assert checked > 100
