# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["numpy==2.4.3", "matplotlib==3.10.9"]
# ///
"""Rebuild the analysis and paper from the saved validation records on CPU."""
from pathlib import Path
import subprocess
import sys

here = Path(__file__).resolve().parent
for script in ("build_figures.py", "code_errors.py", "account_compute.py"):
    subprocess.run([sys.executable, script], cwd=here, check=True)
subprocess.run(["tectonic", "main.tex", "--keep-logs"], cwd=here, check=True)
