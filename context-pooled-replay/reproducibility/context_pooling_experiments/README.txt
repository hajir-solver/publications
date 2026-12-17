CONTEXT-POOLED REPLAY — COMPACT EXPERIMENT PACKAGE

PURPOSE AND QUICK START

This package contains the completed additional experiments for
"Context-Pooled Replay for Structured Reinforcement Learning". It supports
review of the findings, reanalysis from seed-level results, and full
computational reproduction. No external dataset or original paper archive is
needed to execute the synthetic simulator. Extracting this ZIP runs nothing.

1. Read RESULTS_REPORT.txt.
2. Inspect results/rebuttal/report_tables/ and its figures.
3. See REPRODUCE.txt for optional reanalysis or full experiment reruns.

PROTOCOL

K=10,000 episodes, H=20 stages, C=20 maximum mission stake, D=3 disturbance
symbols. Known mechanics, rewards, initial-state schedules and true laws are
fixed. A: 160 core runs. B: 125 calibration runs. C: 340 further exact-context
evaluations. D: 240 approximate-context evaluations. Total: 865 distinct jobs.
The core is included in that total, not an extra 160 jobs.

Six exact-context methods: context replay; context without replay; physical
pooling; statewise replay; state-action without replay; UCBVI-CH. Internal
coefficients are {0.03,0.1,0.25,1}; UCBVI uses {0.0001,0.001,0.01,0.1,1} and
a different bonus normalization. Calibration seeds 101–105 select each method
by mean cumulative regret; exact ties choose the larger coefficient. Evaluation
seeds are 201–220. Evaluation outcomes do not select coefficients. Four choices
are lower grid boundaries; this package includes no later tuning extension.

Tier L: m={2,8,14}, statistical coefficient 0.1, original mismatch allowance
1.15/m and tighter certified reference-law radius 0.575/m. Only the allowance
changes; see docs/rebuttal_tolerance.md. Physical/statewise reference trajectories
repeat across m. These copies remain 20 seeds, never 60 independent replications.

Timing: seeds 201–205, coefficients 1 and 0.1, checkpoints 100/1,000/10,000.
Ten training runs, 30 snapshots; one warmup and seven measured repeats per
method. Use within-snapshot medians, then five independent seed medians. Timing
covers checkpoint planner construction/planning/action queries, not end-to-end
learning time. Memory figures are partial payload/cache estimates, not peak RSS.

EVIDENCE MAP (PATHS RELATIVE TO results/rebuttal/)

report_tables/exact_comparison.csv
  Coefficient-1/0.1 and separately calibrated method comparisons.
report_tables/tier_l_comparison.csv
  Approximate contexts, original/tighter allowances and reference estimators.
report_tables/main_paired_contrasts.csv
  Matched-seed differences and uncertainty.
analysis_full/seed_metrics.csv
  All 865 jobs at episode endpoints 1,000/5,000/10,000. Input for summary reanalysis.
analysis_full/group_metrics.csv; selected_scales.csv;
  selected_evaluation_metrics.csv; selected_evaluation_seed_metrics.csv
  Group summaries, coefficient selections and held-out comparisons.
analysis_calibration/
  Calibration-only outcomes and recorded selection snapshot.
diagnostics_full/learningcurves_by_seed.csv; learningcurves.csv
  Sampled learning curves, at most 100 points per run; not full histories.
diagnostics_full/diagnostics_by_job.csv
  Per-run diagnostic summaries and eligibility counts.
supplementary/
  Diagnostic uncertainty, denominators and repeated-reference checks.
runtime/seed*_c*.json
  ALL ten raw timing records, repeats and equivalence checks.
runtime/timing_seed_medians.csv; timing_summary.csv; timing_paired_ratios.csv
  Timing summaries and uncertainty. Figures are alongside these tables.
environment_audit.json
  Exhaustive mismatch audit and oracle/constant-action outcomes.
manifest_rebuttal_full.json; coverage_summary.json; final_acceptance.json
  Planned jobs and historical full-campaign completion records.

Additional statistical notes appear in report_tables/TABLE_NOTES.txt,
analysis_full/analysis_metadata.json, diagnostics_full/reporting_notes.md and
supplementary/statistical_notes.txt. PNG/PDF figures accompany the main tables.

OMISSIONS AND LIMITS

Excluded: raw learning episode JSONs; detailed checkpoint diagnostic tables;
duplicate core analyses; explicit paired-seed difference tables; timing journals;
execution/orchestration logs; interim reports; rebuttal drafts; caches and venvs.
The retained seed metrics suffice to reconstruct group means, calibration choices,
selected comparisons and paired intervals. Individual episode histories and
row-level diagnostics require regenerating the full campaign or obtaining its
complete archive. The original raw-data audit checked all 865 jobs before packaging.

Historical metadata includes hashes/paths for omitted files. It documents the
original full run, not contents of this ZIP. PACKAGE_MANIFEST.json and SHA256SUMS
describe the delivered subset. Historical reporting/acceptance flags are not
claims that missing raw histories were revalidated from this compact bundle.

Regret is in raw reward units: stage rewards [0,1], episode returns [0,20]. Late
regret averages episodes 9001–10000. Seeds, not episodes or replay branches, are
independent units. Analysis intervals are pointwise 95% percentile bootstraps
over 20 whole seeds (5,000 draws); contrasts resample matched differences.
Selected-coefficient intervals condition on the calibration choice and omit
selection uncertainty/multiplicity correction. Diagnostic curve bands use one
standard error; consult each figure's notes.

Scope: fixed synthetic benchmark; grid-conditional tuning; Tier-L at fixed
c=0.1; reduced coefficients lack the theorem's stated confidence guarantee.
Near-optimal reward is not a safety claim. Lazy beats ambient replanning here,
while vectorized component replanning is faster than lazy.

SOURCE AND EDITORIAL PROVENANCE

All 24 src/ files, configurations, tests, retained CSVs and timing records are
unchanged. Source SHA-256:
aa35b261e4fc3225278f6d21a760a7dae2d84b93959de78cb2295db2bf7e43d0

New compact instructions and a reanalysis helper sit outside the frozen src/.
RESULTS_REPORT.txt is adapted to this subset; its numerical results are unchanged.
The memory wording is corrected: the lazy cache estimate includes its owned
Q-array payload. Machine-specific paths are removed from environment provenance.
No experiments or additional tuning were run to prepare this package.
