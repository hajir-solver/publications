# Rebuttal diagnostic reporting

These tables summarize recorded completed jobs only. No planned-grid completeness
check or coefficient selection is performed. Missing grid cells are not inferred.
Budgets below 10,000 episodes are integration-only and are not scientific evidence.

## Denominators

- Each recorded diagnostic checkpoint contains exactly H=20
  trajectory rows. The checkpoint schedule is sampled; it is not all training steps.
- Clipping-change eligibility requires every action pool to have been seen.
  Null clipping-change observations are excluded, not converted to false.
- Chosen-action bonus coverage uses seen chosen actions with a non-null coverage
  observation. Separate eligible and observed denominators are reported.
- Value-optimism and local-residual measurements include unseen and absorbing rows.
- The original clipping fraction is recomputed from the full stored episode
  sequence: all actual decisions h<=H/2, including unseen and absorbing states.
  The late statistic uses the last min(1000, K) episodes. Curve points use the
  last min(1000, k) episodes at each displayed k. Missing counters make that
  seed/window fraction null; observed counters remain explicitly counted.
- Numeric metric names ending in `_n` count non-null observations. In Tier L,
  chosen law error includes sampling and pooling error; the separately recorded
  `sampling_l1` and `pooling_l1` retain their distinct meanings.

## Curves and uncertainty

Curves contain at most 100 evenly spaced points, including the first
and last episodes. The entire stored trajectory supplies cumulative regret and
clipping windows before downsampling. Means and standard errors are across whole
seeds, never across individual transitions or replayed actions. One-seed standard
errors are null. Source hashes, advertised budgets, and model settings are never
merged. Available seed counts are recorded for every metric; these are not paired
method comparisons or confidence bounds on simultaneous optimism.

A shared numerical alpha is a nominal multiplier only: UCBVI-CH and the disturbance-pooling planner use different confidence normalizations.

UCBVI jobs without trajectory-row diagnostics are labeled `not_recorded`; missing
diagnostics are not represented as observed zero error. Plot bands show one SE,
not 95% confidence intervals. Plotting is descriptive and does not tune coefficients.
