"""Check the benchmark equations and solve the finite-horizon problem independently.

The calculation uses NumPy and the retained environment audit. It does not import
the simulator, train a policy, or sample any transitions. See Appendices S.5–S.7.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

STUDY = Path(__file__).resolve().parents[1] / "context_pooling_experiments"
HORIZON, EPISODES, LATE = 20, 10_000, 1_000
POWER = np.array([0.5, 0.25, 1.0])  # Order resolves ties.
OUTCOMES = ("mean_return", "failure_probability", "expected_squared_power", "expected_live_steps")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def mechanics():
    """Return rewards, replay successors and features in flattened (w, i, stake) order."""
    width, geometry, stake = np.indices((25, 24, 21)).reshape(3, -1)
    x, theta = width / 24, geometry * (2 * np.pi / 23)
    growth = 0.035 * (1 + 0.18 * np.sin(theta)) + 0.045 * x * (1 + 0.12 * np.cos(theta))
    gain = 0.1 * (0.3 + 0.7 * x) * (1 + 0.12 * np.sin(theta + 0.8))
    effectiveness = np.array([1.0, 0.45, 0.05])
    # Axes are action, disturbance and live state. Test failure before rounding.
    raw = x + growth - POWER[:, None, None] * effectiveness[None, :, None] * gain
    rounded = np.ceil(24 * np.clip(raw, 0, 1) - 0.5).astype(int)
    successor = np.where(raw >= 1, len(width), (rounded * 24 + geometry) * 21 + stake)
    reward = 0.6 * (1 - (x**2 + 1.2 * POWER[:, None] ** 2) / 2.2) + 0.4 * (stake + 0.5) / 21
    require(0 <= reward.min() <= reward.max() <= 1, "Reward outside the unit interval")
    features = np.array(
        [
            geometry / 23,
            np.clip(0.5 + 0.4 * np.cos(theta) + 0.8 * (x - 0.5), 0, 1),
        ]
    )
    live_at_top = np.count_nonzero((raw < 1) & (rounded == 24))
    print(f"Live states: {len(width):,}. Live outcomes rounding to width 24: {live_at_top:,}.")
    return reward, successor, features


def cells(features, m):
    return np.minimum(m - 1, np.floor(m * features)).astype(int)


def law(features, tier):
    """Evaluate alignment probabilities at cell centers (E) or actual features (L)."""

    def sigmoid(x):
        return 1 / (1 + np.exp(-x))

    a, b = np.array([[0.25, 0.75], [0.75, 0.25]]) @ features
    if tier == "E":
        first = 0.8 * sigmoid((a - 0.50) / 0.07)
        second = 0.5 * sigmoid((b - 0.50) / 0.05)
    elif tier == "L":
        first = 0.8 * sigmoid((a - 0.50) / 0.50)
        second = 0.35 * sigmoid((b - 0.65) / 0.50)
    else:
        raise ValueError(f"Unknown tier {tier}")
    probabilities = np.array([(1 - first) * (1 - second), first * (1 - second), second])
    np.testing.assert_allclose(probabilities.sum(axis=0), 1, rtol=0, atol=1e-14)
    require(np.all(probabilities >= 0), f"Negative probability in Tier {tier}")
    return probabilities


def check_partitions(features, smooth, records):
    """Check every live cell and the failure cell against the saved environment audit."""
    require([t["resolution"] for t in records] == [2, 8, 14], "Unexpected Tier L grid")
    # Stake has no effect on the law. Use one state per physical configuration.
    physical = features[:, ::21]
    probabilities = smooth[:, ::21].T
    for record in records:
        m = record["resolution"]
        labels = cells(physical, m).T
        centers = (labels + 0.5) / m
        center_laws = law(centers.T, "L").T
        occupied = np.unique(labels, axis=0)
        *live, failure = record["contexts"]
        require(
            failure["failure_context"] and failure["reference_law"] == [1, 0, 0],
            f"Invalid failure cell at m={m}",
        )
        require(len(occupied) + 1 == record["contexts_per_stage"], f"Pool count at m={m}")
        radii, diameters = [], []
        for cell, info in zip(occupied, live, strict=True):
            mask = (labels == cell).all(axis=1)
            members = probabilities[mask]
            require(
                cell.tolist() == info["cell"] and len(members) == info["physical_state_count"],
                f"Unexpected membership for cell {cell} at m={m}",
            )
            center = center_laws[mask][0]
            radius = np.abs(members - center).sum(axis=1).max()
            # For three symbols, half the L1 distance is the largest coordinate difference.
            diameter = 2 * np.ptp(members, axis=0).max()
            np.testing.assert_allclose(
                [radius, diameter, *center],
                [info["reference_max_l1_radius"], info["max_l1_diameter"], *info["reference_law"]],
                rtol=0,
                atol=1e-13,
                err_msg=f"Cell {cell} at m={m}",
            )
            radii.append(radius)
            diameters.append(diameter)
        require(
            max(radii) <= 0.575 / m and max(diameters) <= 1.15 / m,
            f"Analytic allowance exceeded at m={m}",
        )
        print(
            f"Tier L, m={m}: {len(occupied) + 1} pools including failure, "
            f"maximum radius {max(radii):.4f}, maximum diameter {max(diameters):.4f}."
        )


def solve(reward, successor, probabilities, policy):
    """Backward induction for the reward-optimal controller and constant-power policies."""
    n = reward.shape[1]
    values = np.zeros((n + 1, len(OUTCOMES)))
    values[n, 1] = 1  # Terminal failure indicator also counts failure on the last transition.
    for _ in range(HORIZON):
        scores = reward + (values[successor, 0] * probabilities).sum(axis=1)
        if policy == "oracle":
            action = scores.argmax(axis=0)
        else:
            power = float(policy.removeprefix("constant_power_"))
            action = np.full(n, np.flatnonzero(POWER == power)[0])
        chosen = successor[action, :, np.arange(n)]
        values[:n] = np.einsum("ij,ijk->ik", probabilities.T, values[chosen])
        values[:n, 0] += reward[action, np.arange(n)]
        values[:n, 2] += POWER[action] ** 2
        values[:n, 3] += 1
    return values, action


def check_stakes(values, action, starts):
    low, high = 21 * starts, 21 * starts + 20
    difference = values[high, 0] - values[low, 0]
    changes = np.count_nonzero(action[low] != action[high])
    require(changes == 20, "Unexpected count of stake-dependent Tier E actions")
    np.testing.assert_allclose(
        [difference.min(), difference.max()], [1.756, 7.612], rtol=0, atol=0.0005
    )
    pair = 21 * (13 * 24 + 6) + np.array([0, 20])
    np.testing.assert_allclose(values[pair, 0], [4.010, 8.203], rtol=0, atol=0.0005)
    require(POWER[action[pair]].tolist() == [0.25, 1], "Tier E stake example at (13, 6)")
    print(
        f"Tier E: {changes} of {len(starts)} starts change first action across endpoint stakes. "
        f"Value differences range from {difference.min():.3f} to {difference.max():.3f}."
    )


def check_benchmark():
    audit = json.loads((STUDY / "results/rebuttal/environment_audit.json").read_text("utf-8"))
    reward, successor, features = mechanics()
    exact = law((cells(features, 4) + 0.5) / 4, "E")
    smooth = law(features, "L")
    require(np.unique(exact, axis=1).shape[1] == 16, "Tier E requires 16 distinct live laws")
    check_partitions(features, smooth, audit["tier_l_tolerances"])

    starts = np.array([24 * w + i for w in (11, 13, 16, 18) for i in range(24)])
    cycle = np.random.default_rng(0).permutation(starts)
    stakes = (21 * np.random.default_rng(0).random(EPISODES)).astype(int)
    ids = 21 * np.resize(cycle, EPISODES) + stakes
    require(
        np.unique(ids).size == audit["distinct_initial_states"] == 2006,
        "Unexpected number of distinct initial states",
    )

    rows = []
    for tier, probabilities in (("E", exact), ("L", smooth)):
        for policy in ("oracle", "constant_power_0.5", "constant_power_0.25", "constant_power_1"):
            values, action = solve(reward, successor, probabilities, policy)
            full = values[ids].mean(axis=0)
            late = values[ids[-LATE:]].mean(axis=0)
            reference = next(
                row
                for row in audit["reference_outcomes"]
                if (row["tier"], row["policy"]) == (tier, policy)
            )
            np.testing.assert_allclose(
                full,
                [reference[k] for k in OUTCOMES],
                rtol=0,
                atol=1e-10,
                err_msg=f"{tier}, {policy}",
            )
            for window, vector in (("full", full), ("last_1000", late)):
                rows.append(
                    dict(
                        tier=tier,
                        policy=policy,
                        window=window,
                        **dict(zip(OUTCOMES, vector, strict=True)),
                    )
                )
            if policy == "oracle":
                print(
                    f"Tier {tier} reward optimum, last 1,000 starts: "
                    f"return {late[0]:.4f}, failure probability {late[1]:.2%}."
                )
                if tier == "E":
                    np.testing.assert_allclose(late[:2], [6.2205, 0.9768], rtol=0, atol=0.00005)
                    check_stakes(values, action, starts)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write exact outcomes to a new CSV file.")
    args = parser.parse_args()
    rows = check_benchmark()
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        with args.output.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
