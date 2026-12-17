from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from context_replay.publication_outputs import (
    ARM_LABELS,
    _bonus_table,
    _main_table,
    _tier_l_table,
    _work_table,
)


def test_publication_labels_match_the_submitted_figure() -> None:
    assert ARM_LABELS == {
        "nonlinear_context_replay": "Nonlinear context + replay",
        "context_no_replay": "Nonlinear context, no replay",
        "physical_table_replay": "Physical-state pooling + replay",
        "statewise_replay": "Statewise + replay",
    }


def test_main_table_adds_pool_counts() -> None:
    final = pd.DataFrame(
        {
            "arm": list(ARM_LABELS),
            "mean": [1.0, 2.0, 4.0, 5.0],
            "standard_error": [0.1] * 4,
        }
    )
    table = _main_table(final, final)
    assert table["pools_per_stage"].tolist() == [17, 51, 601, 12601]
    assert table["label"].tolist() == list(ARM_LABELS.values())


def test_bonus_table_marks_default_and_calibrated_values() -> None:
    bonus = pd.DataFrame(
        {
            "arm": ["nonlinear_context_replay"] * 3,
            "statistical_bonus_scale": [1.0, 0.25, 0.1],
            "mean_final_1000_pseudo_regret": [1.0, 0.2, 0.1],
            "standard_error": [0.0, 0.0, 0.0],
            "mean_late_early_stage_all_actions_clipped_fraction": [0.5, 0.1, 0.0],
        }
    )
    statuses = _bonus_table(bonus)["status"].tolist()
    assert statuses == [
        "theory-certified default",
        "diagnostic",
        "calibrated experimental value",
    ]


def test_tier_l_table_reports_occupied_contexts_including_failure() -> None:
    source = pd.DataFrame(
        {
            "resolution": [2, 8, 14],
            "arm": ["nonlinear_context_replay"] * 3,
            "mean": [1.0, 0.8, 0.6],
            "standard_error": [0.1] * 3,
        }
    )
    table = _tier_l_table(source)
    assert table["occupied_contexts_per_stage"].tolist() == [5, 49, 139]


def test_work_table_uses_only_learner_rows(tmp_path: Path) -> None:
    path = tmp_path / "work.json"
    path.write_text(
        json.dumps(
            {
                "status": "completed",
                "resolved": {"arms": ["nonlinear_context_replay"]},
                "arms": [
                    {
                        "episodes": [
                            {"learner_work": {"refreshed_rows": 10}},
                            {"learner_work": {"refreshed_rows": 14}},
                        ]
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    table = _work_table(path)
    assert np.isclose(table["mean_refreshed_rows_per_episode"].item(), 12.0)
    assert table["full_fresh_rows"].item() == 252020
