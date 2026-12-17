# Context-Pooled Replay for Structured Reinforcement Learning

This package reproduces Table 1, Figure 1, Tables S.1–S.5 and Figures S.1–S.5
of the extended paper. It includes the experiment code, the results of 865
training jobs at three evaluation points, and all ten timing files.

| Goal | Start here |
|---|---|
| Rebuild the paper from saved results | Run the commands below. |
| Trace a number or figure to its inputs | See the [guide to the results](docs/results.md). |
| Run the simulator, tests or a fresh experiment | Follow the [training and timing guide](docs/full-rerun.md). It includes a short test run. |

## Rebuild the paper's results

Use Python 3.12 on Linux, macOS or Windows with WSL. Open a terminal in the
extracted directory containing this README. Installation requires access
to the Python packages. The analysis runs locally on a CPU with no external
dataset.

```bash
python3.12 reproduce.py --check-files
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py rebuilt
```

The first command verifies the distribution against `SHA256SUMS`. The
last command checks the archived study, recomputes statistics from the
seed records, solves the known benchmark independently and builds the paper
outputs. It uses a temporary working copy and writes to a new directory.
Choose another name if `rebuilt` already exists.

| Directory | Contents |
|---|---|
| `rebuilt/tables/` | Six LaTeX fragments. Start with `main_rows.tex` for Table 1. |
| `rebuilt/figures/` | `benchmark_results.pdf` for Figure 1 and `s1.pdf` through `s5.pdf` for the appendix. |
| `rebuilt/analysis/` | Recomputed seed and group results, calibration choices, paired differences, Figure 1 data, timing summaries and analysis metadata. |
| `rebuilt/checks/` | `benchmark.csv` with exact reference outcomes and `diagnostics.csv` with the Tier E context-replay diagnostics. |

As a quick numerical check, the first row of Table 1 should give a selected
coefficient of **0.03**, cumulative pseudo-regret of **298 ± 3**, and late
pseudo-regret of **0.0042 ± 0.0001** per episode. To check the data and
benchmark without writing results, run `python reproduce.py --verify-only`.

## What is included

- `context_pooling_experiments/` preserves the original study, including its
  code, tests, configurations, records and internal checksums. The published
  experiment uses [rebuttal_full.yaml](context_pooling_experiments/configs/rebuttal_full.yaml).
  The earlier configurations and campaign reports are retained for provenance.
- `check/` contains the analysis, benchmark and diagnostic checks.
  `build_exhibits.py` prepares the tables and appendix figures.
  `figure1/` contains the plotting code, data and the exact
  [published Figure 1](figure1/as_published.pdf) with outlined labels.
- `tools/prepare_rerun.py` creates a separate directory for training.
  Use the [training guide](docs/full-rerun.md) for the original study's
  software versions and the manual machine-load check before timing.

The archive retains learning curves and per-job diagnostic summaries. Full
episode histories, individual diagnostic rows and execution logs are omitted.
A fresh run is needed to inspect individual trajectories. The quick rebuild
uses the recorded timings, so it does not benchmark your machine.
