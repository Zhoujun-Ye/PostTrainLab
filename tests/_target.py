import os
from importlib import import_module


def load(topic):
    target = os.environ.get("POSTTRAINLAB_TARGET", "exercises")
    if target not in {"exercises", "reference", "personal"}:
        raise ValueError("POSTTRAINLAB_TARGET must be exercises, reference, or personal.")
    return import_module(f"{target}.{topic}")
