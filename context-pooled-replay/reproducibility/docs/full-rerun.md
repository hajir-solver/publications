# Reproduce the benchmark from training

Use this procedure to regenerate individual episodes, checkpoint diagnostics or
planner timings. To work from the archived observations, follow the shorter
[README](../README.md) procedure.

The full run requires several hours of CPU time and space for millions of
episode records. Allow about 20 GB of free disk space as a precaution.
No GPU or external data are required. Use Bash on Linux, macOS or WSL.
Run the blocks in order in one shell. Stop if a command fails.

## 1. Create a separate study directory

Start in the extracted package root. Create a dedicated Python 3.12 environment
for the original study's pinned packages. The installation requires access to
those packages. The helper checks the archived input hashes and refuses to
write into the package or an existing directory.

```bash
python3.12 -m venv .venv-study
source .venv-study/bin/activate
PACKAGE="$PWD"
WORK="$(dirname "$PACKAGE")/context-pooling-rerun"
python tools/prepare_rerun.py "$WORK"
python -m pip install -e "${WORK}[dev]"
```

The new directory starts without results. The simulator, learners, analyses,
tests and configurations are copied unchanged. The helper omits the historical
host-load monitor, whose launcher was specific to the original machine.
In the copy, `final-coverage` checks the full grid and reminds you to check
the machine load yourself.

## 2. Check the environment and study plan

On resuming in a new shell, run `source .venv-study/bin/activate` from the
package root and set `PACKAGE` and `WORK` again as above. Continue here.
Keep the study code fixed and run all remaining commands in the new
directory. The scripts use `results/rebuttal` relative to that directory.

```bash
cd "$WORK"
unset PYTHONOPTIMIZE
export PYTHONPATH="$WORK/src" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export MPLCONFIGDIR="$WORK/.cache/matplotlib" MPLBACKEND=Agg
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
R=results/rebuttal
suite=configs/rebuttal_full.yaml
python scripts/check_setup.py
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q
python scripts/run_rebuttal.py --config "$suite" --output "$R" --manifest-only
```

Expect 865 jobs and 173,000,000 interactions. The manifest contains the
entire design even when a later command selects a subset. The historical
160-job core is already included in the 500 Tier E evaluations.

For an optional short test, use a separate directory and the dedicated smoke
seeds. These 72 jobs use only 12 episodes each. Keep their output outside
`$R/raw`.

```bash
python scripts/run_rebuttal.py --config configs/rebuttal_smoke.yaml --output smoke --workers 2
python scripts/analyze_rebuttal.py --manifest smoke/manifest_rebuttal_smoke.json \
  --raw-directory smoke/raw --output-directory smoke/analysis \
  --endpoints 12 --late-window 12 --bootstrap-samples 100
```

## 3. Train and freeze the calibration choices

| Phase | Seeds | Jobs |
|---|---|---:|
| Tier E calibration | 101–105 | 125 |
| Tier E evaluation | 201–220 | 500 |
| Tier L evaluation | 201–220 | 240 |

Each job runs 10,000 episodes of 20 stages. The calibration step selects
one coefficient per method by minimizing mean cumulative pseudo-regret,
breaking exact ties in favor of the larger coefficient. It saves the six
choices before evaluation. Tier L uses coefficient 0.1 at resolutions 2,
8 and 14 with the two mismatch allowances and two reference methods.

```bash
(
  set -euo pipefail
  python scripts/run_rebuttal.py --config "$suite" --output "$R" --workers 4 \
    --study exact --split calibration
  python scripts/freeze_calibration.py
  python scripts/run_rebuttal.py --config "$suite" --output "$R" --workers 4 \
    --study exact --split evaluation
  python scripts/run_rebuttal.py --config "$suite" --output "$R" --workers 4 \
    --study approximate --split evaluation
  python scripts/campaign_support.py final-coverage
)
```

After an interruption, rerun this block in the same directory. The runner
validates completed jobs and skips them. It rejects incompatible results.
Use a new directory if you change the experiment. You can reduce the worker
count to 1, 2 or 3 on a smaller machine.

## 4. Analyze the new records

Check that `$R/coverage_summary.json` reports `complete_planned_grid` and
865 completed jobs. The following commands use the newly generated histories.

```bash
(
  set -euo pipefail
  python scripts/analyze_rebuttal.py --manifest "$R/manifest_rebuttal_full.json" \
    --raw-directory "$R/raw" --output-directory "$R/analysis_full" --plots
  python scripts/summarize_rebuttal_diagnostics.py --raw-directory "$R/raw" \
    --output-directory "$R/diagnostics_full" --plots
  python scripts/audit_rebuttal_environment.py --output "$R/environment_audit.json"
  python scripts/supplementary_analysis.py
  python scripts/build_report_tables.py
  python scripts/plot_report_figures.py
)
```

Expect 2,595 endpoint rows in `$R/analysis_full/seed_metrics.csv`, three
per job. The supplementary analysis checks that each of the 40 physical
and statewise reference trajectories repeats across all three resolutions.
Each method therefore has 20 independent evaluation seeds.
`plot_report_figures.py` uses the full-grid analyses and comparison tables
to draw the study plots in `$R/report_tables`. It needs neither separate
core results nor timing data. Step 6 generates the paper figures.

## 5. Measure planner runtimes

Wait until training, analysis and unrelated intensive tasks have stopped.
Run all ten timing jobs serially on the same machine. Each snapshot uses one
warmup and seven measured repetitions per planner.

```bash
(
  set -euo pipefail
  mkdir -p "$R/runtime"
  python - <<'PY'
from pathlib import Path
from context_replay.rebuttal import source_fingerprint

stamp = Path("results/rebuttal/runtime/source_sha256.txt")
fingerprint = source_fingerprint()
if stamp.exists() and stamp.read_text().strip() != fingerprint:
    raise SystemExit("The source changed. Use a new timing directory.")
stamp.write_text(fingerprint + "\n")
PY
  for seed in 201 202 203 204 205; do
    for coefficient in 1 0.1; do
      out="$R/runtime/seed${seed}_c${coefficient}.json"
      if [[ ! -e "$out" ]]; then
        python scripts/run_rebuttal_runtime.py --episodes 10000 \
          --checkpoints 100 1000 10000 --seed "$seed" --bonus-scales "$coefficient" \
          --repeats 7 --warmups 1 --output "$out"
      fi
      python scripts/campaign_support.py validate-timing \
        --file "$out" --seed "$seed" --coefficient "$coefficient"
    done
  done
  python scripts/campaign_support.py summarize-timing
)
```

The block reuses and validates completed units. If an interrupted unit left a
partial `.json` or `.snapshots.jsonl`, move that unit's files to a backup
directory before rerunning the block. A failed equivalence check warrants
investigation. Expect 30 passed snapshots in `$R/runtime/timing_coverage.json`.
Timings cover planning and action queries and vary with hardware and load.

## 6. Generate the paper tables and figures

The output directory is a sibling of the new study. Choose a fresh name
for each build. All inputs below come from this training run.

```bash
(
  set -euo pipefail
  paper="${WORK}-paper"
  mkdir "$paper"
  python "$PACKAGE/build_exhibits.py" "$WORK" "$paper"
  python "$PACKAGE/check/verify_summaries.py" --export-figure "$paper/benchmark_results.csv" "$WORK"
  python "$PACKAGE/figure1/plot_benchmark.py" --input "$paper/benchmark_results.csv" \
    --output "$paper/figures/benchmark_results.pdf"
)
```

Compare the numerical entries under `context-pooling-rerun-paper/tables` and
the plots under `context-pooling-rerun-paper/figures` with the release
outputs. Floating-point roundoff, timing, plot fonts and metadata
may vary. The original completion records and checksums describe the archived
campaign and are preserved separately.
