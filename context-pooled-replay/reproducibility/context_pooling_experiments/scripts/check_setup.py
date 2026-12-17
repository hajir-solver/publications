"""Check the local Python environment and reproduce the benchmark design gates."""

from __future__ import annotations

import platform
import subprocess
import sys
from pathlib import Path

import matplotlib
import numpy
import pandas
import yaml


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    print("Repository:", root)
    print("Python:", sys.version.replace("\n", " "))
    print("Machine:", platform.machine())
    print("macOS:", platform.mac_ver()[0] or "not detected")
    print("NumPy:", numpy.__version__)
    print("pandas:", pandas.__version__)
    print("matplotlib:", matplotlib.__version__)
    print("PyYAML:", yaml.__version__)
    print("\nRunning the pinned benchmark design-gate validator...\n")
    validator = root / "docs" / "benchmark" / "validate_design_gates.py"
    subprocess.run([sys.executable, str(validator)], cwd=validator.parent, check=True)
    print("\nSETUP CHECK PASSED")


if __name__ == "__main__":
    main()
