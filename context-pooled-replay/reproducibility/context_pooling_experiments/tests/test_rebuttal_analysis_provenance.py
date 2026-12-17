"""The official analysis entry point rejects mixed source versions."""
import importlib.util
import json
from pathlib import Path

import pytest


def validator():
    path = Path(__file__).resolve().parents[1] / "scripts" / "analyze_rebuttal.py"
    spec = importlib.util.spec_from_file_location("rebuttal_analysis_cli", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.validate_source_fingerprints


def test_matching_source_passes_and_changed_source_is_rejected(tmp_path):
    manifest = tmp_path / "manifest.json"
    raw = tmp_path / "raw.json"
    manifest.write_text(json.dumps({"source_sha256": "a" * 64}))
    raw.write_text(json.dumps({"metadata": {"source_sha256": "a" * 64}}))
    validator()(manifest, [raw])
    raw.write_text(json.dumps({"metadata": {"source_sha256": "b" * 64}}))
    with pytest.raises(ValueError, match="differs"):
        validator()(manifest, [raw])


def test_missing_manifest_or_result_provenance_is_rejected(tmp_path):
    manifest = tmp_path / "manifest.json"
    raw = tmp_path / "raw.json"
    manifest.write_text("{}")
    raw.write_text("{}")
    with pytest.raises(ValueError, match="requires"):
        validator()(manifest, [raw])
    manifest.write_text(json.dumps({"source_sha256": "a" * 64}))
    with pytest.raises(ValueError, match="differs"):
        validator()(manifest, [raw])
