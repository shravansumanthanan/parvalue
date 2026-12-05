"""FastAPI entry point for Vercel."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from parvalue.api import app  # noqa: E402,F401
