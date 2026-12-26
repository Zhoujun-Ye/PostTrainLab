"""Load numbered topics without requiring an installed package."""

import importlib
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.dont_write_bytecode = True  # Leave the imported curriculum directories untouched.


def load_topic(stem):
    target = os.environ.get("POSTTRAINLAB_TARGET", "reference")
    if target not in ("reference", "exercises"):
        raise ValueError("POSTTRAINLAB_TARGET must be reference or exercises")
    return importlib.import_module(f"{target}.{stem}")
