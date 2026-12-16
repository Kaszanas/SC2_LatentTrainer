"""Five-seed strategy table: seed folders, flow pairing, paired samples, maths."""

import json

import click
import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from latent_trainer.paths.compare.seeds import (
    check_flow_seed,
    check_paired,
    check_same_settings,
    combine_seeds,
    seed_metrics,
    seed_run_dir,
)

SEEDS = (42, 43, 45)
SERVED = 45


def test_the_served_seed_keeps_todays_folder(tmp_path):
    """The served seed writes where runs went before; others get a suffix."""
    out = tmp_path / "paths_val" / "5min"
    assert seed_run_dir(out, SERVED, SERVED) == out
    assert seed_run_dir(out, 42, SERVED) == tmp_path / "paths_val" / "5min_s42"


def _flow(tmp_path, experiment="event_v1", seed=45):
    folder = tmp_path / f"flow_{experiment}_{seed}"
    folder.mkdir()
    results = f"E:\\out\\hpo\\{experiment}\\final_results.json"
    (folder / "run_info.json").write_text(
        json.dumps({"results": results, "seed": seed})
    )
    return folder / "flow.ckpt"


def test_a_flow_is_used_only_with_the_model_it_was_trained_on(tmp_path):
    """A flow trained on another seed or experiment is refused."""
    results = tmp_path / "hpo" / "event_v1" / "final_results.json"
    check_flow_seed(_flow(tmp_path), results, 45)
    with pytest.raises(click.ClickException, match="--seed 42"):
        check_flow_seed(_flow(tmp_path, seed=43), results, 42)
    with pytest.raises(click.ClickException, match="event_v1_A0"):
        check_flow_seed(_flow(tmp_path, experiment="event_v1_A0"), results, 45)
    with pytest.raises(click.ClickException, match="missing"):
        check_flow_seed(tmp_path / "elsewhere" / "flow.ckpt", results, 45)


def _runs(gains, errors=(), features=None):
    n = len(gains)
    return pd.DataFrame(
        {
            "method_name": ["linear_centroid"] * n,
            "p_win_gain": gains,
            "dist_to_knn_win_start": [1.0] * n,
            "dist_to_knn_win_end": [0.5] * n,
            "p_win_rescored_end": [0.6] * n,
            "n_features_changed": features or [4] * n,
            "error": [("failed" if i in errors else np.nan) for i in range(n)],
        }
    )


def test_seed_metrics_leave_out_failed_runs():
    """Failed runs count as errors and are left out of the metrics."""
    runs = _runs([0.2, -0.1, 0.5, 9.0], errors={3}, features=[2, 4, 9, 100])
    row = seed_metrics(runs).iloc[0]
    assert row["gain"] == pytest.approx(0.2)
    assert row["positive"] == pytest.approx(2 / 3)
    assert row["knn_change"] == pytest.approx(-0.5)
    assert row["features_changed"] == 4
    assert row["error_rate"] == pytest.approx(0.25)
    assert row["n_runs"] == 4


def test_seeds_combine_to_mean_and_sample_std():
    """The table is the mean and sample std over the seeds."""
    per_seed = pd.concat(
        [
            seed_metrics(_runs([gain, gain])).assign(model_seed=seed)
            for seed, gain in zip(SEEDS, (0.1, 0.2, 0.3), strict=True)
        ]
    )
    row = combine_seeds(per_seed).iloc[0]
    assert row["n_seeds"] == 3
    assert row["gain_mean"] == pytest.approx(0.2)
    assert row["gain_std"] == pytest.approx(0.1)
    one = combine_seeds(per_seed.iloc[:1]).iloc[0]
    assert one["gain_std"] == 0.0


def test_seeds_must_run_on_the_same_samples():
    """Seeds that analysed other games or moments are refused."""
    anchors = pd.DataFrame({"replay_index": [3, 5], "loser": [0, 1], "bank_size": 9})
    check_paired({42: anchors, 45: anchors.assign(bank_size=10)})
    with pytest.raises(click.ClickException, match="other samples"):
        check_paired({42: anchors, 45: anchors.assign(loser=[1, 1])})
    moments = pd.DataFrame({"game": [1, 2], "player": [0, 1], "start_s": [60.0, 90.0]})
    check_paired({42: moments, 43: moments.iloc[::-1]})
    with pytest.raises(click.ClickException, match="1 missing"):
        check_paired({42: moments, 43: moments.iloc[:1]})


def test_seeds_must_share_every_setting_but_the_model():
    """Seeds that differ in a setting other than the model are refused."""
    base = {"config": "best.json", "seed": 42, "methods": ["a"], "flow_checkpoint": "x"}
    # Served runs written before --model_seed record none:
    infos = {45: dict(base), 42: base | {"model_seed": 42, "flow_checkpoint": "y"}}
    check_same_settings(infos, SERVED)
    with pytest.raises(click.ClickException, match="config"):
        check_same_settings(infos | {42: infos[42] | {"config": None}}, SERVED)
    with pytest.raises(click.ClickException, match="flow_checkpoint"):
        check_same_settings(infos | {42: infos[42] | {"flow_checkpoint": None}}, SERVED)
    with pytest.raises(click.ClickException, match="records model seed 43"):
        check_same_settings(infos | {42: infos[42] | {"model_seed": 43}}, SERVED)


def _results(tmp_path):
    results = tmp_path / "hpo" / "exp" / "final_results.json"
    results.parent.mkdir(parents=True)
    runs = [{"seed": s, "checkpoint": f"s{s}.ckpt"} for s in SEEDS]
    results.write_text(json.dumps({"served": runs[-1], "runs": runs}))
    return results


def _write_run(folder, seed, gain):
    folder.mkdir(parents=True)
    _runs([gain, gain + 0.1]).to_csv(folder / "runs.csv", index=False)
    pd.DataFrame({"replay_index": [3, 5], "loser": [0, 1]}).to_csv(
        folder / "samples.csv", index=False
    )
    info = {"config": "best.json", "seed": 42, "model_seed": seed}
    (folder / "run_info.json").write_text(json.dumps(info))


def test_strategies_5seed_writes_the_table(tmp_path, monkeypatch):
    """The command writes the table and names any missing seed's run."""
    import latent_trainer.paths.compare.cli as compare_cli

    monkeypatch.setattr(compare_cli, "OUTPUT_DIR", tmp_path)
    results = _results(tmp_path)
    paths = tmp_path / "eval" / "exp" / "paths_val"
    for seed, gain in zip(SEEDS, (0.1, 0.2, 0.3), strict=True):
        _write_run(seed_run_dir(paths / "5min", seed, SERVED), seed, gain)
    command = compare_cli.cmd_strategies_5seed

    found = CliRunner().invoke(command, ["--results", str(results), "--run", "5min"])
    assert found.exit_code == 0, found.output
    table = pd.read_csv(paths / "5min_5seed" / "strategies_5seed.csv")
    assert table["gain_mean"].iloc[0] == pytest.approx(0.25)
    assert table["n_seeds"].iloc[0] == 3
    assert len(pd.read_csv(paths / "5min_5seed" / "per_seed.csv")) == 3

    found = CliRunner().invoke(command, ["--results", str(results), "--run", "10min"])
    assert found.exit_code != 0
    assert "seed 42" in found.output and "10min_s42" in found.output


def test_other_model_seeds_need_their_own_latents(tmp_path, monkeypatch):
    """A non-served seed reads its own exported latents and must exist."""
    import latent_trainer.paths.compare.cli as compare_cli

    monkeypatch.setattr(compare_cli, "OUTPUT_DIR", tmp_path)
    results = _results(tmp_path)
    args = ["--results", str(results), "--cache", str(results)]
    args += ["--splits", str(results)]
    command = compare_cli.cmd_compare_moments
    found = CliRunner().invoke(command, [*args, "--model_seed", "42"])
    assert "export-latents --seed 42" in found.output, found.output
    found = CliRunner().invoke(command, [*args, "--model_seed", "7"])
    assert "no final model with seed 7" in found.output, found.output
