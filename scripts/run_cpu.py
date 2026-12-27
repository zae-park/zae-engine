"""Run with python -I scripts/run_cpu.py from the repository root."""

import os
import sys
from importlib.util import find_spec
from pathlib import Path

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "2"
os.environ["MPLBACKEND"] = "Agg"

import pytest

# Distributed tests start processes that import this file again.
if __name__ == "__main__":
    package = Path(find_spec("zae_engine").origin).parent.resolve()
    if not sys.flags.isolated or package == Path("zae_engine").resolve():
        sys.exit("Install the wheel and run python -I scripts/run_cpu.py")
    print(f"Testing {package}")
    sys.exit(
        pytest.main([
            "tests", "-q", "-rs", "--import-mode=importlib", "--tb=short",
            "--ignore=tests/models/foundations/test_bert.py",
            "-k", "not test_image_from_url",
            f"--cov={package}", "--cov-report=term", "--cov-report=xml",
            "--cov-fail-under=75",
        ])
    )
