from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from context_replay.config import (
    ACTION_VALUES,
    EXACT_CONTEXT_RESOLUTION,
    HORIZON,
    INITIAL_WIDTHS_CM,
    N_RADIAL,
    N_WIDTHS,
    SMOOTH_CONTEXT_RESOLUTIONS,
    STAKE_RESOLUTIONS,
    W_MAX_CM,
)
from context_replay.contexts import build_context_map, quantize_feature
from context_replay.dynamics import (
    is_suppressed,
    project_width,
    reward,
    transition,
    unquantized_successor,
)
from context_replay.encodings import (
    FAILURE,
    Action,
    Disturbance,
    FailureState,
    LiveState,
    decode_state,
    encode_state,
    state_count,
)
from context_replay.features import alignment_scores, feature_map, normalized_stake, width_cm
from context_replay.laws import (
    Tier,
    context_tolerance,
    disturbance_law,
    exact_context_laws,
    sample_disturbance,
)
from context_replay.schedules import (
    disturbance_uniforms,
    initial_physical_cycle,
    initial_states,
    stake_uniforms,
)


@pytest.mark.parametrize("c_max", STAKE_RESOLUTIONS)
def test_state_encoding_is_exhaustive_and_invertible(c_max: int) -> None:
    expected = N_WIDTHS * N_RADIAL * (c_max + 1) + 1
    assert state_count(c_max) == expected
    states = [decode_state(state_id, c_max) for state_id in range(expected)]
    assert len(set(states)) == expected
    assert states[-1] is FAILURE
    assert [encode_state(state, c_max) for state in states] == list(range(expected))


def test_action_and_disturbance_encodings_are_pinned() -> None:
    assert [action.power for action in Action] == [0.5, 0.25, 1.0]
    assert np.array_equal(ACTION_VALUES, [0.5, 0.25, 1.0])
    assert [int(disturbance) for disturbance in Disturbance] == [0, 1, 2]
    assert [disturbance.effectiveness for disturbance in Disturbance] == [1.0, 0.45, 0.05]


def test_feature_map_bounds_and_stake_invariance_exhaustively() -> None:
    for width, radial in itertools.product(range(N_WIDTHS), range(N_RADIAL)):
        reference = feature_map(LiveState(width, radial, 0), 4)
        assert all(0.0 <= value <= 1.0 for value in reference)
        assert feature_map(LiveState(width, radial, 4), 4) == reference
        assert feature_map(LiveState(width, radial, 100), 100) == reference
    assert normalized_stake(0, 4) == pytest.approx(0.1)
    assert normalized_stake(4, 4) == pytest.approx(0.9)


@pytest.mark.parametrize("resolution", SMOOTH_CONTEXT_RESOLUTIONS)
def test_context_maps_are_surjective_lexicographic_and_stake_invariant(
    resolution: int,
) -> None:
    mapping = build_context_map(resolution)
    assert np.array_equal(mapping.occupied_cells, np.unique(mapping.occupied_cells, axis=0))
    assert set(mapping.physical_labels.ravel()) == set(range(mapping.failure_label))
    assert mapping.label(FAILURE, 4) == mapping.failure_label
    for width, radial in itertools.product(range(N_WIDTHS), range(N_RADIAL)):
        assert mapping.label(LiveState(width, radial, 0), 4) == mapping.label(
            LiveState(width, radial, 100), 100
        )
    assert quantize_feature(0.0, resolution) == 0
    assert quantize_feature(1.0, resolution) == resolution - 1


def test_exact_context_count() -> None:
    mapping = build_context_map(EXACT_CONTEXT_RESOLUTION)
    assert mapping.failure_label == 16
    assert mapping.context_count == 17


@pytest.mark.parametrize("c_max", STAKE_RESOLUTIONS)
@pytest.mark.parametrize("tier", list(Tier))
def test_laws_are_probabilities_and_ignore_stake(c_max: int, tier: Tier) -> None:
    mapping = build_context_map(4)
    for width, radial in itertools.product(range(N_WIDTHS), range(N_RADIAL)):
        low = disturbance_law(LiveState(width, radial, 0), c_max, tier, mapping)
        high = disturbance_law(LiveState(width, radial, c_max), c_max, tier, mapping)
        assert np.array_equal(low, high)
        assert np.all(low >= 0.0)
        assert low.sum() == pytest.approx(1.0, abs=1e-15)
    assert np.array_equal(disturbance_law(FAILURE, c_max, tier), [1.0, 0.0, 0.0])


def test_tier_e_is_exactly_constant_within_context() -> None:
    mapping = build_context_map(4)
    laws = exact_context_laws(mapping)
    for width, radial in itertools.product(range(N_WIDTHS), range(N_RADIAL)):
        state = LiveState(width, radial, 0)
        assert np.array_equal(
            disturbance_law(state, 4, Tier.EXACT, mapping),
            laws[mapping.label(state, 4)],
        )
    assert context_tolerance(Tier.EXACT, 4) == 0.0
    with pytest.raises(ValueError):
        context_tolerance(Tier.EXACT, 3)


def test_tier_l_pairwise_lipschitz_bound_exhaustively() -> None:
    states = [
        LiveState(width, radial, 0)
        for width in range(N_WIDTHS)
        for radial in range(N_RADIAL)
    ]
    features = np.array([feature_map(state, 0) for state in states])
    laws = np.array([disturbance_law(state, 0, Tier.SMOOTH) for state in states])
    maximum = 0.0
    for index in range(len(states) - 1):
        distances = np.max(np.abs(features[index + 1 :] - features[index]), axis=1)
        law_distances = np.sum(np.abs(laws[index + 1 :] - laws[index]), axis=1)
        mask = distances > 1e-14
        if np.any(mask):
            maximum = max(maximum, float(np.max(law_distances[mask] / distances[mask])))
    assert maximum == pytest.approx(0.896416373, abs=5e-10)
    assert maximum <= 1.15
    for resolution in SMOOTH_CONTEXT_RESOLUTIONS:
        assert context_tolerance(Tier.SMOOTH, resolution) == 1.15 / resolution


def test_replay_map_invariants_exhaustively() -> None:
    c_max = 4
    for width, radial, stake, action, disturbance in itertools.product(
        range(N_WIDTHS),
        range(N_RADIAL),
        range(c_max + 1),
        Action,
        Disturbance,
    ):
        state = LiveState(width, radial, stake)
        raw = unquantized_successor(state, action, disturbance, c_max)
        successor = transition(state, action, disturbance, c_max)
        if raw >= 1.0:
            assert successor is FAILURE
        else:
            assert isinstance(successor, LiveState)
            assert successor.radial == radial
            assert successor.stake == stake
            assert successor.width == project_width(raw)
    for action, disturbance in itertools.product(Action, Disturbance):
        assert transition(FAILURE, action, disturbance, c_max) is FAILURE


def test_replay_is_stake_invariant_for_all_supported_resolutions() -> None:
    for c_max, width, radial, action, disturbance in itertools.product(
        STAKE_RESOLUTIONS,
        range(N_WIDTHS),
        range(N_RADIAL),
        Action,
        Disturbance,
    ):
        low = transition(LiveState(width, radial, 0), action, disturbance, c_max)
        high = transition(LiveState(width, radial, c_max), action, disturbance, c_max)
        if isinstance(low, FailureState):
            assert high is FAILURE
        else:
            assert isinstance(high, LiveState)
            assert (low.width, low.radial) == (high.width, high.radial)


def test_projection_sends_exact_half_grid_ties_downward() -> None:
    for lower in range(N_WIDTHS - 1):
        half_grid = (lower + 0.5) / (N_WIDTHS - 1)
        assert project_width(half_grid) == lower


def test_pinned_replay_example() -> None:
    state = LiveState(22, 3, 0)
    expected_raw_cm = np.array(
        [
            [11.378, 11.726, 11.979],
            [11.694, 11.868, 11.995],
            [10.745, 11.441, 11.948],
        ]
    )
    expected_widths = np.array([[23, 23, 24], [23, 24, 24], [21, 23, 24]])
    for action, disturbance in itertools.product(Action, Disturbance):
        raw_cm = unquantized_successor(state, action, disturbance, 4) * W_MAX_CM
        assert raw_cm == pytest.approx(expected_raw_cm[int(action), int(disturbance)], abs=5e-4)
        successor = transition(state, action, disturbance, 4)
        assert isinstance(successor, LiveState)
        assert successor.width == expected_widths[int(action), int(disturbance)]


@pytest.mark.parametrize("c_max", STAKE_RESOLUTIONS)
def test_reward_range_formula_and_failure(c_max: int) -> None:
    for width, radial, stake, action in itertools.product(
        range(N_WIDTHS), range(N_RADIAL), range(c_max + 1), Action
    ):
        state = LiveState(width, radial, stake)
        actual = reward(state, action, c_max)
        x = width / (N_WIDTHS - 1)
        expected = 0.6 * (1.0 - (x**2 + 1.2 * action.power**2) / 2.2) + 0.4 * (
            stake + 0.5
        ) / (c_max + 1)
        assert 0.0 <= actual <= 1.0
        assert actual == pytest.approx(expected, abs=1e-15)
    assert all(reward(FAILURE, action, c_max) == 0.0 for action in Action)


def test_suppression_is_a_strict_nonterminal_label() -> None:
    assert is_suppressed(LiveState(3, 0, 0))
    assert not is_suppressed(LiveState(4, 0, 0))
    assert width_cm(4) == 2.0
    assert not is_suppressed(FAILURE)


def test_initial_physical_schedule_is_a_seed_zero_permutation_and_cycles() -> None:
    cycle = initial_physical_cycle()
    expected_widths = {round(width / W_MAX_CM * 24) for width in INITIAL_WIDTHS_CM}
    assert cycle.shape == (96, 2)
    assert len({tuple(pair) for pair in cycle}) == 96
    assert set(cycle[:, 0]) == expected_widths
    for width in expected_widths:
        assert set(cycle[cycle[:, 0] == width, 1]) == set(range(N_RADIAL))
    states = initial_states(193, 4)
    assert [(state.width, state.radial) for state in states[:96]] == [tuple(pair) for pair in cycle]
    assert (states[0].width, states[0].radial) == (states[96].width, states[96].radial)


def test_stake_schedule_is_shared_across_resolutions() -> None:
    uniforms = stake_uniforms(1000)
    assert np.all((uniforms > 0.0) & (uniforms < 1.0))
    assert np.array_equal(uniforms[:250], stake_uniforms(250))
    for c_max in STAKE_RESOLUTIONS:
        states = initial_states(1000, c_max)
        expected = np.minimum(c_max, np.floor((c_max + 1) * uniforms)).astype(int)
        assert np.array_equal([state.stake for state in states], expected)


def test_disturbance_streams_are_reproducible_shared_and_prefix_stable() -> None:
    long = disturbance_uniforms(1, 100)
    assert long.shape == (100, HORIZON)
    assert np.array_equal(long, disturbance_uniforms(1, 100))
    assert np.array_equal(long[:25], disturbance_uniforms(1, 25))
    assert not np.array_equal(long, disturbance_uniforms(2, 100))
    law_a = np.array([0.2, 0.3, 0.5])
    law_b = np.array([0.7, 0.2, 0.1])
    assert sample_disturbance(law_a, 0.6) is Disturbance.SEVERELY_MISALIGNED
    assert sample_disturbance(law_b, 0.6) is Disturbance.ALIGNED


def test_reference_feature_and_score_formula() -> None:
    state = LiveState(12, 7, 0)
    phi1, phi2 = feature_map(state, 0)
    r = 7 / 23
    x = 12 / 24
    expected_phi2 = min(1.0, max(0.0, 0.5 + 0.4 * math.cos(2 * math.pi * r) + 0.8 * (x - 0.5)))
    assert phi1 == r
    assert phi2 == expected_phi2
    assert alignment_scores(phi1, phi2) == (
        0.25 * phi1 + 0.75 * phi2,
        0.75 * phi1 + 0.25 * phi2,
    )
