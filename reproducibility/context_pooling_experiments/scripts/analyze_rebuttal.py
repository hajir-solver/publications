"""Analyze the prospective rebuttal grid without tuning on evaluation results."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from context_replay.rebuttal_analysis import analyze_results, load_manifest  # noqa: E402


def validate_source_fingerprints(manifest_path: Path, raw_paths: list[Path]) -> None:
    """Reject mixed/stale source versions before calibration or aggregation."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = manifest.get("source_sha256") if isinstance(manifest, dict) else None
    if not isinstance(expected, str) or len(expected) != 64:
        raise ValueError("analysis requires the runner manifest's source_sha256")
    for path in raw_paths:
        result = json.loads(path.read_text(encoding="utf-8"))
        actual = result.get("metadata", {}).get("source_sha256")
        if actual != expected:
            raise ValueError(f"source fingerprint differs from manifest: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--raw-directory", required=True, type=Path)
    parser.add_argument("--output-directory", required=True, type=Path)
    parser.add_argument("--endpoints", nargs="*", type=int, default=[1000, 5000, 10000])
    parser.add_argument("--late-window", type=int, default=1000)
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--bootstrap-seed", type=int, default=0)
    parser.add_argument("--exploratory", action="store_true",
                        help="allow unfinished grids; never select from incomplete calibration")
    parser.add_argument("--plots", action="store_true")
    args = parser.parse_args()
    jobs = load_manifest(args.manifest)
    # Manifest and runner progress files are not raw per-job results.
    paths = sorted(
        path for path in args.raw_directory.rglob("*.json")
        if path.resolve() != args.manifest.resolve()
        and path.name not in {"resolved_manifest.json", "progress.json", "run_summary.json"}
    )
    validate_source_fingerprints(args.manifest, paths)
    outputs = analyze_results(
        paths, args.output_directory, expected_jobs=jobs,
        endpoints=tuple(args.endpoints), late_window=args.late_window,
        bootstrap_samples=args.bootstrap_samples, bootstrap_seed=args.bootstrap_seed,
        exploratory=args.exploratory, plots=args.plots,
    )
    for name, path in outputs.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
