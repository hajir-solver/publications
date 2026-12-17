"""Reproduce the pre-implementation design gates in the benchmark note.

This script does not implement the learning algorithm. It constructs the pinned
finite MDP, solves the true and one-average-law models by backward induction,
and checks the numerical quantities quoted in the document.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Pinned environment parameters.
NW = 25
L = 24
W_MAX = 12.0
H = 20
G0 = 0.035
G1 = 0.045
B0 = 0.10
ETA = np.array([1.0, 0.45, 0.05], dtype=float)
LAMBDA_POWER = 1.2
KAPPA = 0.4
# The array order is also the deterministic tie-breaking order.
ACTIONS = np.array([0.5, 0.25, 1.0], dtype=float)

X_GRID = np.linspace(0.0, 1.0, NW)
R_GRID = np.linspace(0.0, 1.0, L)
X, R = np.meshgrid(X_GRID, R_GRID, indexing="ij")  # (width, radial)
PHI1 = R
PHI2 = np.clip(0.5 + 0.4 * np.cos(2.0 * np.pi * R) + 0.8 * (X - 0.5), 0.0, 1.0)
RHO1 = 0.25 * PHI1 + 0.75 * PHI2
RHO2 = 0.75 * PHI1 + 0.25 * PHI2


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def context_partition(m: int = 4) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    q1 = np.minimum(m - 1, np.floor(m * PHI1).astype(int))
    q2 = np.minimum(m - 1, np.floor(m * PHI2).astype(int))
    pairs = np.stack([q1, q2], axis=-1).reshape(-1, 2)
    occupied, inverse = np.unique(pairs, axis=0, return_inverse=True)
    context = inverse.reshape(NW, L)
    centers = (occupied + 0.5) / m
    return context, occupied, centers


def alignment_laws(tier: str, m: int = 4) -> tuple[np.ndarray, np.ndarray | None]:
    context, _, centers = context_partition(m)
    if tier.upper() == "E":
        rho1_c = 0.25 * centers[:, 0] + 0.75 * centers[:, 1]
        rho2_c = 0.75 * centers[:, 0] + 0.25 * centers[:, 1]
        lambda2 = 0.50 * sigmoid((rho2_c - 0.50) / 0.05)
        lambda1 = 0.80 * sigmoid((rho1_c - 0.50) / 0.07)
        context_laws = np.stack(
            [(1.0 - lambda2) * (1.0 - lambda1),
             (1.0 - lambda2) * lambda1,
             lambda2],
            axis=-1,
        )
        return context_laws[context], context_laws
    if tier.upper() == "L":
        lambda2 = 0.35 * sigmoid((RHO2 - 0.65) / 0.50)
        lambda1 = 0.80 * sigmoid((RHO1 - 0.50) / 0.50)
        laws = np.stack(
            [(1.0 - lambda2) * (1.0 - lambda1),
             (1.0 - lambda2) * lambda1,
             lambda2],
            axis=-1,
        )
        return laws, None
    raise ValueError("tier must be 'E' or 'L'")


def transition_table() -> tuple[np.ndarray, np.ndarray]:
    gamma = G0 * (1.0 + 0.18 * np.sin(2.0 * np.pi * R)) + G1 * X * (
        1.0 + 0.12 * np.cos(2.0 * np.pi * R)
    )
    authority = B0 * (0.3 + 0.7 * X) * (
        1.0 + 0.12 * np.sin(2.0 * np.pi * R + 0.8)
    )
    next_width = np.empty((len(ACTIONS), 3, NW, L), dtype=np.int16)
    raw = np.empty((len(ACTIONS), 3, NW, L), dtype=float)
    for action_index, power in enumerate(ACTIONS):
        for disturbance, efficiency in enumerate(ETA):
            x_plus = X + gamma - power * authority * efficiency
            raw[action_index, disturbance] = x_plus
            failure = x_plus >= 1.0
            grid_coordinate = np.clip(x_plus, 0.0, 1.0) * (NW - 1)
            # Nearest-grid projection with exact half-grid ties sent downward.
            projected = np.floor(grid_coordinate + 0.5 - 1e-12).astype(np.int16)
            projected[failure] = -1
            next_width[action_index, disturbance] = projected
    return next_width, raw


def reward_table(c_max: int) -> np.ndarray:
    midpoint_stake = (np.arange(c_max + 1, dtype=float) + 0.5) / (c_max + 1)
    rewards = []
    for power in ACTIONS:
        physical = (1.0 - KAPPA) * (
            1.0 - (X**2 + LAMBDA_POWER * power**2) / (1.0 + LAMBDA_POWER)
        )
        rewards.append(physical[..., None] + KAPPA * midpoint_stake)
    out = np.asarray(rewards)
    if out.min() < -1e-12 or out.max() > 1.0 + 1e-12:
        raise RuntimeError("reward escaped [0,1]")
    return out


@dataclass
class Solution:
    value: np.ndarray
    policy: np.ndarray


def solve_optimal(c_max: int, laws: np.ndarray) -> Solution:
    next_width, _ = transition_table()
    rewards = reward_table(c_max)
    values = np.zeros((H + 2, NW, L, c_max + 1), dtype=float)
    policy = np.zeros((H + 1, NW, L, c_max + 1), dtype=np.int8)
    radial_index = np.broadcast_to(np.arange(L)[None, :], (NW, L))

    for stage in range(H, 0, -1):
        q_values = []
        for action_index in range(len(ACTIONS)):
            q = rewards[action_index].copy()
            for disturbance in range(3):
                width_index = next_width[action_index, disturbance]
                safe_index = np.clip(width_index, 0, NW - 1)
                continuation = values[stage + 1, safe_index, radial_index, :]
                continuation = np.where((width_index < 0)[..., None], 0.0, continuation)
                q += laws[..., disturbance, None] * continuation
            q_values.append(q)
        stacked = np.stack(q_values, axis=0)
        policy[stage] = np.argmax(stacked, axis=0)  # first index enforces tie order
        values[stage] = np.max(stacked, axis=0)
    return Solution(values, policy)


def evaluate_policy(c_max: int, policy: np.ndarray, true_laws: np.ndarray) -> np.ndarray:
    next_width, _ = transition_table()
    rewards = reward_table(c_max)
    values = np.zeros((H + 2, NW, L, c_max + 1), dtype=float)
    radial_index = np.broadcast_to(np.arange(L)[None, :], (NW, L))

    for stage in range(H, 0, -1):
        q_values = []
        for action_index in range(len(ACTIONS)):
            q = rewards[action_index].copy()
            for disturbance in range(3):
                width_index = next_width[action_index, disturbance]
                safe_index = np.clip(width_index, 0, NW - 1)
                continuation = values[stage + 1, safe_index, radial_index, :]
                continuation = np.where((width_index < 0)[..., None], 0.0, continuation)
                q += true_laws[..., disturbance, None] * continuation
            q_values.append(q)
        stacked = np.stack(q_values, axis=0)
        values[stage] = np.take_along_axis(
            stacked, policy[stage][None, ...], axis=0
        )[0]
    return values


def design_metrics(c_max: int, tier: str) -> dict[str, object]:
    laws, context_laws = alignment_laws(tier)
    true_solution = solve_optimal(c_max, laws)
    average_law = laws.mean(axis=(0, 1))
    average_laws = np.broadcast_to(average_law, laws.shape)
    comparator = solve_optimal(c_max, average_laws)
    comparator_true_value = evaluate_policy(c_max, comparator.policy, laws)

    disagreement = np.mean(true_solution.policy[1:] != comparator.policy[1:]) * 100.0
    action_usage = [
        np.mean(true_solution.policy[1:] == action_index) * 100.0
        for action_index in range(len(ACTIONS))
    ]
    stake_sensitive = np.mean(
        np.stack(
            [
                np.ptp(true_solution.policy[stage], axis=2) > 0
                for stage in range(1, H + 1)
            ]
        )
    ) * 100.0

    initial_widths = [int(round(width_cm / 0.5)) for width_cm in (5.5, 6.5, 8.0, 9.0)]
    losses = np.asarray(
        [
            true_solution.value[1, w, i, omega]
            - comparator_true_value[1, w, i, omega]
            for w in initial_widths
            for i in range(L)
            for omega in range(c_max + 1)
        ]
    )
    stake_gaps = np.asarray(
        [
            true_solution.value[1, w, i, c_max] - true_solution.value[1, w, i, 0]
            for w in initial_widths
            for i in range(L)
        ]
    )
    return {
        "disagreement": disagreement,
        "action_usage": action_usage,
        "stake_sensitive": stake_sensitive,
        "mean_loss": float(losses.mean()),
        "max_loss": float(losses.max()),
        "stake_gap": tuple(
            float(x)
            for x in (stake_gaps.min(), stake_gaps.mean(), stake_gaps.max())
        ),
        "context_laws": context_laws,
    }


def empirical_lipschitz_ratio() -> float:
    laws, _ = alignment_laws("L")
    features = np.stack([PHI1.ravel(), PHI2.ravel()], axis=1)
    law_vectors = laws.reshape(-1, 3)
    maximum = 0.0
    for index in range(len(features) - 1):
        distance = np.max(np.abs(features[index + 1 :] - features[index]), axis=1)
        mask = distance > 1e-14
        if not np.any(mask):
            continue
        law_distance = np.sum(np.abs(law_vectors[index + 1 :] - law_vectors[index]), axis=1)
        maximum = max(maximum, float(np.max(law_distance[mask] / distance[mask])))
    return maximum


def assert_close(name: str, actual: float, expected: float, tolerance: float) -> None:
    if abs(actual - expected) > tolerance:
        raise AssertionError(f"{name}: got {actual}, expected {expected} +/- {tolerance}")


def print_metrics(c_max: int, tier: str) -> dict[str, object]:
    metrics = design_metrics(c_max, tier)
    low_usage = metrics["action_usage"][1]
    medium_usage = metrics["action_usage"][0]
    full_usage = metrics["action_usage"][2]
    print(f"Tier {tier}, C={c_max}")
    print(f"  action disagreement: {metrics['disagreement']:.6f}%")
    print(f"  mean / max comparator loss: {metrics['mean_loss']:.6f} / {metrics['max_loss']:.6f}")
    print(
        "  low / medium / full usage: "
        f"{low_usage:.6f}% / {medium_usage:.6f}% / {full_usage:.6f}%"
    )
    print(f"  stake-sensitive stage-(w,i) slices: {metrics['stake_sensitive']:.6f}%")
    print("  stake gap min / mean / max: " + " / ".join(f"{v:.6f}" for v in metrics["stake_gap"]))
    return metrics


def main() -> None:
    _, occupied, _ = context_partition(4)
    if len(occupied) != 16:
        raise AssertionError(f"expected 16 occupied exact-tier cells, got {len(occupied)}")

    exact_4 = print_metrics(4, "E")
    print_metrics(20, "E")
    exact_100 = print_metrics(100, "E")
    smooth_20 = print_metrics(20, "L")

    # Binding values quoted in the LaTeX note.
    assert_close("E/C4 disagreement", exact_4["disagreement"], 17.8066666667, 1e-8)
    assert_close("E/C100 disagreement", exact_100["disagreement"], 17.7952970297, 1e-8)
    assert_close("E/C4 mean loss", exact_4["mean_loss"], 0.5105331971, 1e-9)
    assert_close("E/C100 mean loss", exact_100["mean_loss"], 0.5229184719, 1e-9)
    assert_close("L/C20 disagreement", smooth_20["disagreement"], 8.1293650794, 1e-8)
    assert_close("L/C20 max loss", smooth_20["max_loss"], 0.7104019373, 1e-9)

    ratio = empirical_lipschitz_ratio()
    print(f"Empirical smooth-law Lipschitz ratio: {ratio:.9f}")
    if ratio > 1.15 + 1e-12:
        raise AssertionError("empirical ratio exceeds the declared Lipschitz constant")

    next_width, raw = transition_table()
    width_index = int(round(11.0 / 0.5))
    radial_index = 3
    print("Replay table from W=11 cm, i=3:")
    for action_index, power in enumerate(ACTIONS[[1, 0, 2]]):
        original_index = [1, 0, 2][action_index]
        entries = []
        for disturbance in range(3):
            raw_width = raw[original_index, disturbance, width_index, radial_index] * W_MAX
            projected = next_width[original_index, disturbance, width_index, radial_index]
            projected_text = "fail" if projected < 0 else f"{0.5 * projected:.1f}"
            entries.append(f"{raw_width:.3f} ({projected_text})")
        print(f"  u={power:g}: " + ", ".join(entries))

    print("All design-gate checks passed.")


if __name__ == "__main__":
    main()
