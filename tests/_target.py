import os
from importlib import import_module


def load(topic):
    target = os.environ.get("POSTTRAINLAB_TARGET", "exercises")
    if target not in {"exercises", "reference"}:
        raise ValueError("POSTTRAINLAB_TARGET must be exercises or reference.")
    return import_module(f"{target}.{topic}")
