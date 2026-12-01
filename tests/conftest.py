"""Ensure the repository root is on sys.path when invoked via the `pytest` CLI."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
