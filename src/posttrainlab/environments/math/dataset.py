"""Read server-local GSM8K splits and the external SVAMP evaluation set."""

import json
from pathlib import Path

from posttrainlab.core.data import read_examples

DEFAULT_DATA = Path("data/processed/gsm8k-integer-v1")
SVAMP = Path("data/raw/svamp/SVAMP.json")
SPLITS = ("train", "validation", "gsm8k_test", "svamp")


def split_path(split: str, data: Path) -> Path:
    return SVAMP if split == "svamp" else data / f"{split}.jsonl"


def load_items(split: str, data: Path = DEFAULT_DATA) -> list[dict]:
    """Return items with id, question, integer target and a group label for breakdowns."""
    if split != "svamp":
        return [
            {"id": ex.id, "question": ex.prompt, "target": ex.ground_truth, "group": ex.metadata.get("template", "")}
            for ex in read_examples(split_path(split, data))
        ]
    items = []
    for row in json.loads(SVAMP.read_text(encoding="utf-8")):
        if not float(row["Answer"]).is_integer():
            raise ValueError(f"SVAMP item {row['ID']} has a non-integer answer.")
        body = row["Body"].strip()
        if body and body[-1] not in ".?!":
            body += "."
        items.append({
            "id": row["ID"],
            "question": f"{body} {row['Question'].strip()}",
            "target": int(row["Answer"]),
            "group": row["Type"].replace("Divison", "Division"),
        })
    return items
