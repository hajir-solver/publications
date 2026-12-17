from __future__ import annotations

import copy
import csv
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from context_replay.aggregation import aggregate_smoke, plot_smoke
from context_replay.config import HORIZON
from context_replay.experiment import (
    MANDATORY_ARMS,
    ExperimentConfig,
    OutputMode,
    late_early_stage_all_actions_clipped_fraction,
    load_experiment_config,
    run_experiment,
    write_json_atomic,
)
from context_replay.laws import Tier


@pytest.fixture(scope="module")
def smoke_result() -> dict[str, object]:
    config = ExperimentConfig(
        name="test_smoke",
        tier=Tier.EXACT,
        episodes=2,
        seed=1,
        confidence_p=0.05,
        c_max=4,
        resolution=4,
        arms=MANDATORY_ARMS,
        output_mode=OutputMode.DETAILED,
    )
    raw = {
        "experiment": {
            "name": "test_smoke",
            "tier": "E",
            "episodes": 2,
            "horizon": HORIZON,
            "seed": 1,
            "confidence_p": 0.05,
            "workers": 1,
            "output_mode": "detailed",
        },
        "environment": {
            "width_points": 25,
            "radial_bins": 24,
            "mission_stake_C": 4,
            "context_resolution_m": 4,
        },
        "arms": [arm.value for arm in MANDATORY_ARMS],
    }
    return run_experiment(config, raw)


@pytest.fixture(scope="module")
def compact_smoke_result(smoke_result: dict[str, object]) -> dict[str, object]:
    raw = copy.deepcopy(smoke_result["config"])
    raw["experiment"]["output_mode"] = "compact"
    config = ExperimentConfig(
        name="test_smoke",
        tier=Tier.EXACT,
        episodes=2,
        seed=1,
        confidence_p=0.05,
        c_max=4,
        resolution=4,
        arms=MANDATORY_ARMS,
        output_mode=OutputMode.COMPACT,
    )
    return run_experiment(config, raw)


def test_committed_smoke_configuration_has_pinned_four_arm_scope() -> None:
    root = Path(__file__).resolve().parents[1]
    config, raw = load_experiment_config(root / "configs" / "smoke.yaml")
    assert config.tier is Tier.EXACT
    assert config.c_max == 4
    assert config.episodes == 10
    assert config.arms == MANDATORY_ARMS
    assert raw["experiment"]["horizon"] == HORIZON


def test_configuration_rejects_non_pinned_horizon(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    with (root / "configs" / "smoke.yaml").open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    raw["experiment"]["horizon"] = HORIZON - 1
    path = tmp_path / "invalid.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="horizon"):
        load_experiment_config(path)


def test_runner_uses_common_streams_and_updates_only_physical_visits(
    smoke_result: dict[str, object],
) -> None:
    arms = smoke_result["arms"]
    assert isinstance(arms, list)
    assert [arm["arm"] for arm in arms] == [arm.value for arm in MANDATORY_ARMS]
    reference_initials = [episode["initial_state"] for episode in arms[0]["episodes"]]
    reference_uniforms = [episode["uniforms"] for episode in arms[0]["episodes"]]

    for arm in arms:
        assert arm["summary"]["physical_visits"] == 2 * HORIZON
        assert [episode["initial_state"] for episode in arm["episodes"]] == reference_initials
        assert [episode["uniforms"] for episode in arm["episodes"]] == reference_uniforms
        for episode in arm["episodes"]:
            assert episode["episode"] in (1, 2)
            assert len(episode["states"]) == HORIZON
            assert len(episode["actions"]) == HORIZON
            assert len(episode["disturbances"]) == HORIZON
            assert len(episode["rewards"]) == HORIZON
            assert episode["pseudo_regret"] >= -1e-12
            assert episode["learner_work"]["refreshed_rows"] > 0
            assert episode["evaluation_work"]["value_rows"] > 0
            assert episode["early_stage_physical_decisions"] == HORIZON // 2
            assert (
                episode["early_stage_physical_decisions"]
                < episode["evaluation_work"]["value_rows"]
            )


def test_runner_is_scientifically_reproducible(smoke_result: dict[str, object]) -> None:
    resolved = smoke_result["resolved"]
    assert isinstance(resolved, dict)
    config = ExperimentConfig(
        name=resolved["name"],
        tier=Tier(resolved["tier"]),
        episodes=resolved["episodes"],
        seed=resolved["seed"],
        confidence_p=resolved["confidence_p"],
        c_max=resolved["c_max"],
        resolution=resolved["resolution"],
        arms=MANDATORY_ARMS,
        output_mode=OutputMode.DETAILED,
    )
    repeated = run_experiment(config, smoke_result["config"])
    for first_arm, second_arm in zip(smoke_result["arms"], repeated["arms"], strict=True):
        for first, second in zip(first_arm["episodes"], second_arm["episodes"], strict=True):
            for field in (
                "initial_state",
                "optimal_value",
                "policy_value",
                "pseudo_regret",
                "cumulative_pseudo_regret",
                "states",
                "actions",
                "disturbances",
                "uniforms",
                "rewards",
                "selected_zero_count_rows",
                "learner_work",
                "evaluation_work",
            ):
                assert first[field] == second[field]


def test_scale_one_runner_is_exactly_backward_compatible(
    smoke_result: dict[str, object],
) -> None:
    resolved = smoke_result["resolved"]
    explicit = ExperimentConfig(
        name=resolved["name"],
        tier=Tier(resolved["tier"]),
        episodes=resolved["episodes"],
        seed=resolved["seed"],
        confidence_p=resolved["confidence_p"],
        c_max=resolved["c_max"],
        resolution=resolved["resolution"],
        arms=MANDATORY_ARMS,
        output_mode=OutputMode.DETAILED,
        statistical_bonus_scale=1.0,
    )
    repeated = run_experiment(explicit, smoke_result["config"])
    for default_arm, explicit_arm in zip(
        smoke_result["arms"],
        repeated["arms"],
        strict=True,
    ):
        assert default_arm["summary"]["final_cumulative_pseudo_regret"] == (
            explicit_arm["summary"]["final_cumulative_pseudo_regret"]
        )
        for default_episode, explicit_episode in zip(
            default_arm["episodes"],
            explicit_arm["episodes"],
            strict=True,
        ):
            for field in (
                "pseudo_regret",
                "states",
                "actions",
                "disturbances",
                "trajectory_digest",
                "learner_work",
            ):
                assert default_episode[field] == explicit_episode[field]


def test_clipping_metric_uses_only_final_1000_episode_early_stage_decisions() -> None:
    episodes = [
        {
            "early_stage_all_actions_clipped": HORIZON // 2,
            "early_stage_physical_decisions": HORIZON // 2,
        },
        *[
            {
                "early_stage_all_actions_clipped": 0,
                "early_stage_physical_decisions": HORIZON // 2,
            }
            for _ in range(1000)
        ],
    ]
    assert late_early_stage_all_actions_clipped_fraction(episodes) == 0.0


def test_compact_and_detailed_outputs_preserve_scientific_behavior(
    smoke_result: dict[str, object],
    compact_smoke_result: dict[str, object],
) -> None:
    assert smoke_result["output_mode"] == "detailed"
    assert compact_smoke_result["output_mode"] == "compact"
    for detailed_arm, compact_arm in zip(
        smoke_result["arms"],
        compact_smoke_result["arms"],
        strict=True,
    ):
        assert detailed_arm["arm"] == compact_arm["arm"]
        for key in (
            "physical_visits",
            "final_cumulative_pseudo_regret",
            "final_nonzero_pools",
            "action_counts",
            "disturbance_counts",
            "final_visit_counts_digest",
            "final_category_counts_digest",
            "stage_visit_totals",
        ):
            assert detailed_arm["summary"][key] == compact_arm["summary"][key]
        for detailed, compact in zip(
            detailed_arm["episodes"],
            compact_arm["episodes"],
            strict=True,
        ):
            for key in (
                "episode",
                "initial_state_id",
                "initial_state",
                "optimal_value",
                "policy_value",
                "pseudo_regret",
                "cumulative_pseudo_regret",
                "failure_entered",
                "suppressed_stages",
                "first_suppression_stage",
                "total_power",
                "mean_live_width_cm",
                "realized_return",
                "zero_count_actions",
                "zero_count_action_fraction",
                "action_counts",
                "disturbance_counts",
                "trajectory_digest",
                "evaluation_work",
            ):
                assert detailed[key] == compact[key]
            for key in (
                "refreshed_rows",
                "cache_hits",
                "recursive_requests",
                "rows_by_stage",
                "replay_branch_evaluations",
            ):
                assert detailed["learner_work"][key] == compact["learner_work"][key]
            assert "states" in detailed
            assert "actions" in detailed
            assert "disturbances" in detailed
            assert "states" not in compact
            assert "actions" not in compact
            assert "disturbances" not in compact
            assert "uniforms" not in compact
            assert "rewards" not in compact
            assert "row_keys" not in compact["learner_work"]


def test_atomic_raw_write_and_metadata(
    smoke_result: dict[str, object],
    tmp_path: Path,
) -> None:
    destination = tmp_path / "raw" / "result.json"
    write_json_atomic(smoke_result, destination)
    with destination.open(encoding="utf-8") as handle:
        loaded = json.load(handle)
    assert loaded["status"] == "completed"
    assert loaded["metadata"]["validation"]["status"] == "passed"
    assert loaded["metadata"]["git"]["commit"]
    for field in ("python", "numpy", "pandas", "matplotlib", "pyyaml"):
        assert loaded["metadata"]["software"][field]
    assert not list(destination.parent.glob("*.tmp"))


def test_compact_serialization_is_substantially_smaller(
    smoke_result: dict[str, object],
    compact_smoke_result: dict[str, object],
    tmp_path: Path,
) -> None:
    detailed = tmp_path / "detailed.json"
    compact = tmp_path / "compact.json"
    write_json_atomic(smoke_result, detailed)
    write_json_atomic(compact_smoke_result, compact)
    assert compact.stat().st_size <= 0.3 * detailed.stat().st_size


def test_atomic_write_failure_leaves_no_partial_result(
    smoke_result: dict[str, object],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    destination = tmp_path / "failed.json"

    def fail_replace(source: Path, target: Path) -> None:
        raise OSError(f"injected failure for {source} -> {target}")

    monkeypatch.setattr("context_replay.experiment.os.replace", fail_replace)
    with pytest.raises(OSError, match="injected"):
        write_json_atomic(smoke_result, destination)
    assert not destination.exists()
    assert not list(tmp_path.glob("*.tmp"))


def test_smoke_aggregation_and_plotting_are_separate(
    smoke_result: dict[str, object],
    tmp_path: Path,
) -> None:
    raw_path = tmp_path / "raw.json"
    processed_path = tmp_path / "processed.csv"
    figure_path = tmp_path / "figure.png"
    write_json_atomic(smoke_result, raw_path)
    rows = aggregate_smoke(raw_path, processed_path)
    assert len(rows) == len(MANDATORY_ARMS) * 2
    with processed_path.open(newline="", encoding="utf-8") as handle:
        stored = list(csv.DictReader(handle))
    assert len(stored) == len(rows)
    plot_smoke(processed_path, figure_path)
    assert figure_path.stat().st_size > 0


def test_compact_aggregation_matches_detailed_scientific_columns(
    smoke_result: dict[str, object],
    compact_smoke_result: dict[str, object],
    tmp_path: Path,
) -> None:
    detailed_raw = tmp_path / "detailed.json"
    compact_raw = tmp_path / "compact.json"
    write_json_atomic(smoke_result, detailed_raw)
    write_json_atomic(compact_smoke_result, compact_raw)
    detailed_rows = aggregate_smoke(detailed_raw, tmp_path / "detailed.csv")
    compact_rows = aggregate_smoke(compact_raw, tmp_path / "compact.csv")
    for detailed, compact in zip(detailed_rows, compact_rows, strict=True):
        for key in detailed.keys() - {"runtime_seconds"}:
            assert detailed[key] == compact[key]


def test_result_contains_finite_exact_regret_and_peak_memory(
    smoke_result: dict[str, object],
) -> None:
    metadata = smoke_result["metadata"]
    assert metadata["runtime_seconds"] > 0.0
    assert metadata["peak_rss_bytes"] > 0
    regrets = [
        episode["pseudo_regret"]
        for arm in smoke_result["arms"]
        for episode in arm["episodes"]
    ]
    assert np.all(np.isfinite(regrets))
