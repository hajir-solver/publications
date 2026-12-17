# Certified Tier-L tolerance and diagnostic conventions

The original tolerance is `1.15 / m`. A valid tighter reference-law tolerance is
`0.575 / m`, with the same smooth environment, replay map, states, and contexts.
Changing this supplied tolerance changes only the approximate-context bonus.
Keep the original value as a separately labeled experimental condition.

## Proof

Write the feature vector as `phi` in the unit square, and set

\[
\rho_1=0.25\phi_1+0.75\phi_2,\quad
\rho_2=0.75\phi_1+0.25\phi_2,\quad
a=0.8\sigma((\rho_1-0.5)/0.5),\quad
b=0.35\sigma((\rho_2-0.65)/0.5).
\]

Both scores are 1-Lipschitz in feature sup-norm. Since the sigmoid derivative
is at most `1/4`, the derivatives of `a` and `b` with respect to their scores are
bounded by `0.4` and `0.175`. The categorical law is

\[
\mu(a,b)=((1-b)(1-a),(1-b)a,b).
\]

Changing one scalar at a time and using the triangle inequality gives

\[
\|\mu(a,b)-\mu(a',b')\|_1
\le 2(1-b)|a-a'|+2|b-b'|
\le 2|a-a'|+2|b-b'|.
\]

Consequently the smooth law is `1.15`-Lipschitz in feature sup-norm. Every member
of a quantization cell is at distance at most `1/(2m)` from that cell's center,
including cells containing the feature endpoint 1. Choose the reference law to
be the smooth law evaluated at this center. Then

\[
\|\mu(\cdot\mid s)-\nu_{\psi(s)}\|_1
\le \frac{1.15}{2m}=\frac{0.575}{m}.
\]

The reference center need not occur as a physical state: the theorem requires
existence of a probability vector, not a representative state. The failure
context has the reference law `(1, 0, 0)` and radius zero. The comparison between
two states in a common pool still permits twice this radius, namely `1.15/m`.
Thus the planner's mismatch bonus remains `(H-h)*epsilon`; do not halve it again.

The center law is a proof device. Do not replace the true Tier-L statewise laws
by center laws, which would change the environment into an exact-context model.

`audit_tier_l_tolerances()` exhaustively checks the 600 distinct physical states
for each resolution and returns both actual reference radii and actual pairwise
diameters. Mission stakes repeat the same features and laws, so additional stake
values do not enlarge either quantity. These finite-grid maxima are diagnostics;
the certified analytic tolerance is the value used in the designated experiment.

## Read-only outcome and row diagnostics

`evaluate_control_policy()` clones the learner using `LazyEpisodePolicy` and
evaluates exact failure probability by the end of transition H, expected sum of
squared power, and expected number of live decisions. Power includes the action
that causes failure and excludes every action in the absorbing state. These
physical metrics differ from reward and are not additional learning objectives.

`TrajectoryDiagnostics` owns a separate `LazyRecursivePlanner`, sharing only
immutable episode inputs. The directional error is `(true-empirical)` applied to
the current optimistic continuation vector. A positive error exceeding the
bonus is a local optimism failure. The actual replay-value span includes every
disturbance symbol, even one with zero empirical count. A terminal-stage span
fraction is recorded as zero.

Unseen-pool empirical errors and bonuses are undefined and returned as `None`.
The diagnostic comparing clipped and unclipped greedy actions is eligible only
when every action pool in that row has been observed. It compares scores at the
same continuation values; it is not a return evaluation of an unclipped policy.
`law_l1_error_to_state` includes both sampling error and pooling mismatch in
Tier L and must not be labeled pure sampling error.

Aggregate diagnostics across independent seeds. Replayed actions and trajectory
steps are dependent observations. Diagnostic recursion and exact evaluation are
excluded from learner refresh counts and learner timing.
