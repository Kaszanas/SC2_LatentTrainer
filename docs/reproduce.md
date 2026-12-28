# Reproducing the results

Every number in the paper is rebuilt from the replay data by one resumable
command. This page lists what you need, the command, what each stage does,
and which file each paper table comes from.

## 1. Environment

```bash
uv sync --extra cuda
```

All commands below start with `uv run --extra cuda`. A plain `uv run` installs
the CPU build of PyTorch, and the torchvision import then fails.

## 2. Data

| What | Where | Used for |
|---|---|---|
| SC2EGSet (professional games), single JSON | `H:/sc2egset_merged/sc2egset_merged.json` | training, validation, test |
| SC2GGSet (ranked amateur games), single JSON | `H:/sc2ggset/sc2ggset_merged.json` | out-of-distribution evaluation |

The pipeline reuses these files in `data/` when they exist:

- `splits.json`: which replay is in train, validation or test. It is created
  once and never overwritten, so every result uses the same split.
- `cached_dataset_events.pt`: the event streams of the professional games.
- `cached_dataset_events_sc2ggset_merged_n100000_s42_part00.pt` to `part09.pt`:
  100,000 amateur games drawn with seed 42, in 10 shards.

## 3. The one command

```bash
# Optional: keep the previous outputs (moves output/, mlflow.db, optuna_study.db
# to archive/<date>/; nothing is deleted, data/ stays):
uv run --extra cuda python -m latent_trainer.pipeline archive          # lists only
uv run --extra cuda python -m latent_trainer.pipeline archive --apply

# See every stage and command without running anything:
uv run --extra cuda python -m latent_trainer.pipeline run --dry_run

# Run everything except the held-out evaluations:
uv run --extra cuda python -m latent_trainer.pipeline run

# Last, and once: the test split and the amateur games:
uv run --extra cuda python -m latent_trainer.pipeline run --stages held_out
```

- **Resuming.** Each finished stage writes `output/pipeline/<stage>.json`,
  with its commands, the git commit, and its start, end and duration. Rerunning
  the command skips finished stages, so after a failure, fix the cause and
  rerun.
- **One stage or group.** `--stages flow,tune` runs only those stages;
  `--stages served` runs a whole group.
- **Running a stage again.** `--redo <stage>` reruns a finished stage.
- **Printed commands.** The runner prints each command before running it, so
  any stage can also be run by hand (section 6).
- **Test and amateur games run once.** They run only when named
  (`--stages held_out`), never under `all`. Their output folders are written
  once: a second run refuses unless `--force` is passed by hand.

## 4. Stages

The models are trained from the frozen configuration
`src/latent_trainer/pipeline/frozen/event_v1_best_config.json`. That is the
result of the hyperparameter search, so the search is not repeated (section 7).

| Group | Stage | What it does |
|---|---|---|
| data | `events_cache`, `amateur_shards` | Build the caches; skipped when they exist |
| data | `eda_metadata` | Replay metadata (players, events) for the test report |
| train | `train_final` | Train the model with 5 seeds; the seed with the median validation objective is served |
| train | `probes` | Validation predictions, calibration, win-probability curves of every seed, moments, exported latents, latent atlas |
| architecture | `ablation_<row>` | Train each variant: 5 seeds (A0, A2, A3, A4, J) or 3 seeds (D, T15, Tc, T0) |
| architecture | `probes_<row>` | The same validation steps for each variant |
| architecture | `compare_architectures` | Compare the variants and apply the selection rule fixed in advance |
| architecture | `tail_cut` | Score the baseline and T0 (no tail cut, never served) on whole games: the cut tail alone, AUC per share of the game |
| served | `selected_probes` | Runs only if a variant replaced the baseline |
| served | `tail_check`, `interpret_val` | Readability of the game's tail; attribution checks |
| served | `free_probe` | Post-hoc probes: is the outcome still readable from the free dims (posterior mean vs one sample, linear vs MLP), every seed |
| served | `flow`, `tune` | Train the flow on the served model's latents; tune every strategy on held-aside validation moments |
| served | `strategies` | Strategies at 5 min, 10 min, 400 drawn moments, and every moment: linear (centroid, k-NN), OT, gradient ascent, flow, coordinate ascent, and a staircase of each of the first five; 60 points per path |
| served | `parts`, `advice`, `feedback` | Causes (A), neighbours (C), pricing (B), the real-outcome advice test, the feedback report |
| served | `staircase_order` | Each staircase step as advice on its own, scored against real outcomes over 2 and 1 min |
| served | `free_swap` | Path ends with the free dims of nearby train winners (or losers): how much the advice changes, and whether it then predicts real wins better |
| seeds | `seed_<k>_flow`, `seed_<k>_paths` | The same strategies with each of the other 4 seeds, each with its own flow |
| seeds | `strategies_5seed` | Mean ± std over the 5 seeds |
| seeds | `path_geometry` | Shape, focus and personalisation of every path, and their link with real outcomes |
| tables | `tables` | Collect the paper tables into `output/paper/` |
| held_out | `test_*`, `ood_*`, `held_out_tables` | The same evaluation on the test split and on the amateur games, with every setting fixed on validation; `*_path_geometry` and `*_staircase_order` test the frozen hypotheses |

**Frozen hypotheses.** The claims tested on held-out data are fixed on
validation and committed before the held-out run:

- `src/latent_trainer/pipeline/frozen/path_geometry_hypotheses.json`: a more
  focused latent move goes with advice that predicts real wins more strongly
  (gradient ascent and coordinate ascent);
- `src/latent_trainer/pipeline/frozen/staircase_order_hypotheses.json`: the
  flow staircase's first step predicts real wins better than its last step
  (2-minute window). Chosen after the rule fixed in advance mostly failed on
  validation.

Each file is tested one-sided with a game bootstrap, Holm-adjusted within the
file. The held-out commands refuse a file that is not committed or differs from
its commit, and record the commit in their `run_info.json`.

Runtimes come from the done-markers of the clean run (`seconds` in
`output/pipeline/<stage>.json`).

## 5. Where each paper table comes from

`output/paper/index.md` lists every table, its file in `output/paper/`, and
the evaluation folder it was copied from. Items not produced yet are marked
missing. The list is defined in `src/latent_trainer/pipeline/tables.py`.

## 6. Running a stage by hand

`run --dry_run` prints every command with the real paths, and
`output/pipeline/<stage>.json` records those that ran. For example, the
start of the served model's validation chain:

```bash
uv run --extra cuda python -m latent_trainer.evaluation crosscheck --results output/hpo/event_v1/final_results.json
uv run --extra cuda python -m latent_trainer.evaluation calibrate --results output/hpo/event_v1/final_results.json
uv run --extra cuda python -m latent_trainer.evaluation wpa --results output/hpo/event_v1/final_results.json --all_seeds
uv run --extra cuda python -m latent_trainer.evaluation moments --results output/hpo/event_v1/final_results.json
uv run --extra cuda python -m latent_trainer.paths.main export-latents --results output/hpo/event_v1/final_results.json
uv run --extra cuda python -m latent_trainer.paths.main train-flow-event --results output/hpo/event_v1/final_results.json
```

## 7. Not part of the pipeline

**Hyperparameter search.** It produced the frozen configuration. To repeat it
(several days on one GPU):

```bash
uv run --extra cuda python -m latent_trainer --pipeline event_guided_vae --experiment_name event_v1 --sweep --n_trials 60
uv run --extra cuda python -m latent_trainer --pipeline event_guided_vae --experiment_name event_v1 --confirm
```

`--confirm` writes `output/hpo/event_v1/best_config.json`. The pipeline then
trains from it instead of the frozen one.

**Flat baseline (appendix).** Trained and tested on its own. Its
configuration is read from the MLflow run of the earlier flat sweep, so it
needs that run in `mlflow.db`; after `archive`, copy the archived database
back first.

```bash
uv run --extra cuda python -m latent_trainer.features --transform granular --n_workers 24
uv run --extra cuda python -m latent_trainer --pipeline guided_vae --experiment_name flat_v1 --final --source_experiment guided_vae_granular_sweep --source_run guided_vae_k18_dim703_fixedstd --dataset_filename cached_dataset_granular.pt --max_input_dim 703
uv run --extra cuda python -m latent_trainer.evaluation test-flat --results output/hpo/flat_v1/final_results.json
uv run --extra cuda python -m latent_trainer.evaluation compare --results output/hpo/event_v1/final_results.json --baseline output/hpo/flat_v1/final_results.json
uv run --extra cuda python -m latent_trainer.evaluation free-probe --results output/hpo/flat_v1/final_results.json
```

## 8. Smoke run

To check the whole chain quickly on the 500-game cache (built with
`--n_samples 500`, which writes its own manifest `data/splits_n500.json`) with
ten epochs (fewer leave the win curves flat, so no moments are found), use a separate output root and MLflow database:

```bash
LATENT_TRAINER_OUTPUT=/tmp/smoke LATENT_TRAINER_MLFLOW_URI=sqlite:////tmp/smoke_mlflow.db \
  uv run --extra cuda python -m latent_trainer.pipeline run --stages train,served,seeds,tables \
  --cache data/cached_dataset_events_500.pt --splits data/splits_n500.json --max_epochs 10
```
