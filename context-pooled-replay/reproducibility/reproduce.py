"""Rebuild the article's results from the retained study without retraining."""

import argparse
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

# Keep the extracted source tree clean, including when called from another directory.
sys.dont_write_bytecode = True
from check import verify_summaries as summaries  # noqa: E402

ROOT = Path(__file__).resolve().parent
PROTECTED = ("check", "context_pooling_experiments", "docs", "figure1", "tools")


def run(script, *args):
    """Use this interpreter for every child process, including in a virtual environment."""
    sys.stdout.flush()
    subprocess.run([sys.executable, ROOT / script, *args], cwd=ROOT, check=True)


def reproduce(work: Path, destination: Path | None):
    # Use a private Matplotlib cache and one numerical thread per process.
    os.environ.update(
        MPLBACKEND="Agg",
        MPLCONFIGDIR=str(work / "mpl"),
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONOPTIMIZE="0",
        PYTHONUTF8="1",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
    )
    study = summaries.verify(summaries.STUDY, summaries.FIGURE_CSV, work)
    output = work / "article"
    checks = output / "checks"
    run("check/check_benchmark.py", "--output", checks / "benchmark.csv")
    run("check/check_diagnostics.py", "--output", checks / "diagnostics.csv")
    if destination is None:
        print("All numerical checks passed. No outputs were retained.")
        return

    # Render from the regenerated analysis, including the data for Figure 1.
    analysis = output / "analysis"
    (work / "analysis").rename(analysis)
    figure_data = analysis / "benchmark_results.csv"
    (work / figure_data.name).rename(figure_data)
    for name in summaries.TIMING:
        shutil.copyfile(
            study / "results/rebuttal/runtime" / f"{name}.csv", analysis / f"{name}.csv"
        )
    run("build_exhibits.py", study, output)
    run(
        "figure1/plot_benchmark.py",
        "--input",
        figure_data,
        "--output",
        output / "figures/benchmark_results.pdf",
    )

    for directory, main, ext in (
        ("tables", "main_rows", "tex"),
        ("figures", "benchmark_results", "pdf"),
    ):
        for stem in (main, "s1", "s2", "s3", "s4", "s5"):
            path = output / directory / f"{stem}.{ext}"
            if not path.is_file() or not path.stat().st_size:
                raise RuntimeError(f"Missing or empty output {path.name}")
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Destination already exists: {destination}")
    output.rename(destination)
    print(f"Rebuilt six tables and six figures. Results saved in {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "destination",
        nargs="?",
        type=Path,
        help="new directory for figures, tables, analysis and checks",
    )
    mode.add_argument(
        "--check-files",
        action="store_true",
        help="check the release SHA-256 manifest with standard Python only",
    )
    mode.add_argument(
        "--verify-only",
        action="store_true",
        help="check the analysis, diagnostics and benchmark without saving outputs",
    )
    args = parser.parse_args()
    try:
        if args.check_files:
            n = summaries.verify_files(ROOT)
            print(f"All {n} files listed in SHA256SUMS match.")
            return
        if sys.version_info[:2] != (3, 12):
            print("The published environment uses Python 3.12.", file=sys.stderr)

        missing = [
            p
            for p in ("numpy", "pandas", "matplotlib", "yaml")
            if importlib.util.find_spec(p) is None
        ]
        if missing:
            parser.error(
                f"missing {', '.join(missing)}. Run python -m pip install -r requirements.txt"
            )
        out = None
        if args.destination is not None:
            path = args.destination.expanduser()
            out = path.resolve()
            if out.exists() or path.is_symlink():
                parser.error(f"choose a new destination. {path} already exists")
            if any(out.is_relative_to(ROOT / name) for name in PROTECTED):
                parser.error("choose a destination outside the source and data folders")
            out.parent.mkdir(parents=True, exist_ok=True)
        # Stage beside the destination to publish completed output in a single rename.
        with tempfile.TemporaryDirectory(
            prefix=".rebuild-", dir=out.parent if out else None
        ) as temp:
            reproduce(Path(temp).resolve(), out)
    except (
        OSError,
        ValueError,
        KeyError,
        RuntimeError,
        subprocess.CalledProcessError,
    ) as exc:
        parser.exit(1, f"Reproduction failed. {exc}\n")


if __name__ == "__main__":
    main()
