# Guide to the results

All input paths in the table are relative to
[`context_pooling_experiments/results/rebuttal/`](../context_pooling_experiments/results/rebuttal/).
The [rebuild command](../README.md) writes the outputs under the directory
you choose. The main table fragment contains the numerical rows. The paper
supplies the header and typography.

| Paper item | Quantity | Principal input | Output |
|---|---|---|---|
| Table 1 | Tier E, separately calibrated methods | `analysis_full/seed_metrics.csv`, `analysis_full/selected_scales.csv` | `tables/main_rows.tex` |
| Figure 1 | Tier E cumulative regret and Tier L late regret | `analysis_full/group_metrics.csv`, `environment_audit.json` | `figures/benchmark_results.pdf` |
| Table S.1 | Mean calibration scores and selected coefficients | `analysis_full/seed_metrics.csv`, `analysis_calibration/selected_scales.csv` | `tables/s1.tex` |
| Table S.2 | Calibrated and unscaled results, paired excess regret | `analysis_full/seed_metrics.csv`, `analysis_full/paired_differences.csv` | `tables/s2.tex` |
| Table S.3 | Grid geometry and late regret gains | `environment_audit.json`, `analysis_full/seed_metrics.csv`, `analysis_full/paired_differences.csv` | `tables/s3.tex` |
| Table S.4 | Return, failure probability, squared power and live steps | `analysis_full/seed_metrics.csv` | `tables/s4.tex` |
| Table S.5 | Planning times, evaluated rows and memory estimates | `runtime/timing_summary.csv`, `runtime/timing_seed_medians.csv` | `tables/s5.tex` |
| Figure S.1 | Calibrated learning curves | `diagnostics_full/learningcurves_by_seed.csv`, `analysis_full/selected_scales.csv` | `figures/s1.pdf` |
| Figure S.2 | Sensitivity of late regret to the coefficient | `analysis_full/group_metrics.csv` | `figures/s2.pdf` |
| Figure S.3 | Clipping, action changes and continuation spans | `supplementary/diagnostic_seed_summary.csv` | `figures/s3.pdf` |
| Figure S.4 | Cumulative regret reductions against physical pooling | `analysis_full/paired_differences.csv` | `figures/s4.pdf` |
| Figure S.5 | Planning times across snapshots | `runtime/timing_summary.csv` | `figures/s5.pdf` |

## Read the estimates

**Tier E.** The exact-context study uses 125 calibration jobs with seeds
101–105. For each method, the coefficient minimizes mean cumulative
pseudo-regret after 10,000 episodes. The larger coefficient wins an exact
tie. The 500 evaluation jobs use seeds 201–220. The 160 jobs in the earlier
core study already appear in the full design. UCBVI-CH has its own coefficient
grid and bonus normalization.

**Tier L.** The 240 approximate-context jobs use the same 20 evaluation
seeds per condition, coefficient 0.1 and resolutions 2, 8 and 14. The
`original` label denotes the diameter allowance 1.15/m and `cell_center`
denotes the center allowance 0.575/m. The physical and statewise references
repeat the same seeds across the grids. Each matched comparison thus has
20 independent seeds. Positive gains in Table S.3 and Figure S.4 mean
that context pooling incurs less regret than physical pooling. Table S.3
uses late regret per episode and Figure S.4 uses cumulative regret.

**Units and intervals.** Cumulative pseudo-regret sums the exact policy
value gaps. Late regret averages those gaps over episodes 9,001–10,000 at the
final endpoint. Table 1 and Figure S.1 show one standard error across seeds.
The 95% intervals are pointwise percentile intervals from 5,000 bootstrap
draws with generator seed 0. Paired contrasts resample seed differences.
The intervals condition on the selected coefficients and initial-state schedule.

## Trace the checks

1. **Inputs and estimates.** The study's internal `SHA256SUMS` covers 135
   files. The analysis verifies the experiment source fingerprint and checks
   all 2,595 endpoint records against `manifest_rebuttal_full.json`. The
   endpoints are 1,000, 5,000 and 10,000 episodes. The verifier compares the
   six regenerated analysis CSVs, three study comparison tables and three
   timing summaries to the archived versions. Numeric comparisons allow
   absolute or relative error of 1e-12. All six selections are also checked
   against the separate calibration record.
2. **Curves and diagnostics.** Each of the 865 jobs contributes 100 curve
   points from episode 1 to 10,000 in steps of 101. The verifier checks
   the schedule, job identities, running means and final endpoints. Detailed
   diagnostics for the 740 disturbance-estimator jobs use a different
   schedule of 101 checkpoints at episode 1 and every multiple of 100.
   This samples 25 of the 96 physical starts. The 125 UCBVI-CH jobs retain
   late ceiling counters. The verifier recomputes 384 diagnostic summaries
   and 288 denominator records using per-job data.
3. **Benchmark.** An independent NumPy implementation solves the finite
   horizon problem by backward induction, checks the partition geometry
   over 600 physical configurations and compares reference outcomes to
   `environment_audit.json`. For the last 1,000 Tier E starts the reward
   optimum has mean return 6.2205 and failure probability 97.68%.
4. **Timing.** Ten files in `runtime/` cover five seeds, two coefficients
   and three checkpoints. Each of the 30 snapshots compares three planners
   with one warmup and seven measured repetitions each. The analysis first
   takes the median within a snapshot, then summarizes across seeds.
5. **Figures.** The verifier reconstructs all 28 estimates, interval
   endpoints, seed counts and context counts for Figure 1 and compares
   them with [the supplied CSV](../figure1/benchmark_results.csv).
   The regenerated PDF has editable text. The paper uses outlined labels.
   Font availability and PDF encoding can affect file hashes. The plotting
   code tries Liberation Sans, Arial and DejaVu Sans in that order.

## Which records are authoritative?

Use the top-level `SHA256SUMS` to check this distribution. The study's
`SOURCE_REVISION` identifies the starting revision. The executable Python
source fingerprint is recorded in `manifest_rebuttal_full.json` and
`environment_provenance.json`. The earlier `paper_*.yaml` files, pilot
outputs and historical acceptance records document the development of the
experiment. Their plots and reporting tables use the original study layout.

The compact archive retains numerical summaries and the original timing
measurements. The reference-seed check compares the retained endpoints
across resolutions. Comparing individual episodes requires the fresh
histories generated by the [full training procedure](full-rerun.md).
