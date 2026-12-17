"""Copy the archived study inputs to a new directory without any results."""

import argparse
import hashlib
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]
STUDY = PACKAGE / "context_pooling_experiments"
INPUTS = {
    "src",
    "scripts",
    "configs",
    "tests",
    "docs",
    "pyproject.toml",
    "SOURCE_REVISION",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="new directory outside the package")
    args = parser.parse_args()
    target = args.directory.expanduser().resolve()
    if target.is_relative_to(PACKAGE) or target.exists():
        parser.error("choose a new directory outside the extracted package")

    files = {}
    for line in (STUDY / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        path = Path(name)
        if not path.parts or path.is_absolute() or ".." in path.parts:
            parser.error(f"invalid manifest entry {name}")
        if path.parts[0] in INPUTS:
            data = (STUDY / path).read_bytes()
            if hashlib.sha256(data).hexdigest() != expected:
                parser.error(f"checksum mismatch for {name}")
            files[path] = data
    if {path.parts[0] for path in files} != INPUTS:
        parser.error("incomplete study input manifest")

    # The archived host-load gate requires an unbundled, machine-specific launcher.
    # Keep strict coverage checks while excluding the unsupported gate in this copy.
    del files[Path("scripts/quiet_timing_gate.py")]
    support = Path("scripts/campaign_support.py")
    gate = (
        b"            from quiet_timing_gate import wait_for_quiet\n"
        b"            wait_for_quiet(OUTPUT)"
    )
    if files[support].count(gate) != 1:
        parser.error("unexpected campaign support script")
    files[support] = files[support].replace(
        gate,
        b'            print("Coverage passed. Check host load manually before timing.")',
    )

    target.mkdir(parents=True, exist_ok=False)
    for path, data in files.items():
        destination = target / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
    print(f"Prepared {len(files)} files in {target}")
    print("The host-load check is manual. See docs/full-rerun.md in the package.")


if __name__ == "__main__":
    main()
