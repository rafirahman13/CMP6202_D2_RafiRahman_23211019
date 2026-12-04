"""Common notebook setup: make the project root importable and pick the run mode.

Set the environment variable CMP6202_FAST=1 to use the quick smoke-run outputs.
"""

import os
import sys
import warnings
from pathlib import Path

ROOT = Path.cwd()
while not (ROOT / "config.py").exists() and ROOT != ROOT.parent:
    ROOT = ROOT.parent  # walk up from notebooks/ to the project root
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
# tqdm falls back to plain progress bars when ipywidgets is missing; the notice adds nothing
warnings.filterwarnings("ignore", message="IProgress not found.*")
FAST = os.environ.get("CMP6202_FAST", "0") == "1"
