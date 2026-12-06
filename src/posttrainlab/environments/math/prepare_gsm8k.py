"""Prepare integer-answer GSM8K from the original server-local main JSONL files."""
import argparse
import hashlib
import json
import random
import re
from decimal import Decimal
from pathlib import Path

from posttrainlab.core.data import RLExample, write_examples
from posttrainlab.environments.math.dataset import DEFAULT_DATA


def parse_gold(solution: str) -> int | None:
    """Only parse the official answer delimiter; never use a number from the rationale."""
    last = solution.rstrip().split("\n")[-1]
    match = re.fullmatch(r"####\s+([+-]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?)\s*", last)
    if not match:
        raise ValueError("Malformed GSM8K gold declaration.")
    value = Decimal(match[1].replace(",", ""))
    return int(value) if value == value.to_integral_value() else None


def read_source(path, source):
    rows, skipped = [], 0
    with path.open(encoding="utf-8") as stream:
        for i, line in enumerate(stream, start=1):
            row = json.loads(line)
            question = row["question"].strip()
            if not question:
                raise ValueError(f"Empty question at {path}:{i}")
            try:
                target = parse_gold(row["answer"])
            except ValueError as error:
                raise ValueError(f"{path}:{i}: {error}") from error
            if target is None:
                skipped += 1
                continue
            rows.append(RLExample(f"gsm8k-{source}-{i}", question, target))
    return rows, skipped


def partition(train, test, seed, validation_size):
    """Preserve official test items; remove repeated train questions before splitting."""
    def key(row):
        return " ".join(row.prompt.casefold().split())

    seen = {key(row) for row in test}
    unique = []
    for row in train:
        question = key(row)
        if question not in seen:
            unique.append(row)
            seen.add(question)
    if not test or not 0 < validation_size < len(unique):
        raise ValueError("Expected nonempty train, validation and official test splits.")
    random.Random(seed).shuffle(unique)
    return {"train": unique[validation_size:], "validation": unique[:validation_size], "gsm8k_test": test}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(raw, output, seed, validation_size):
    paths = {s: raw / f"{s}.jsonl" for s in ("train", "test")}
    train, excluded_train = read_source(paths["train"], "train")
    test, excluded_test = read_source(paths["test"], "test")
    splits = partition(train, test, seed, validation_size)
    output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "source": "openai/grade-school-math (main, not socratic)", "seed": seed,
        "source_sha256": {s: sha256(path) for s, path in paths.items()},
        "preparer_sha256": sha256(Path(__file__)),
        "non_integer_excluded": {"train": excluded_train, "test": excluded_test},
        "duplicate_train_questions_removed": len(train) - len(splits["train"]) - validation_size,
        "splits": {},
    }
    for split, rows in splits.items():
        path = output / f"{split}.jsonl"
        write_examples(path, rows)
        manifest["splits"][split] = {"count": len(rows), "sha256": sha256(path)}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/raw/gsm8k"))
    parser.add_argument("--output", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-size", type=int, default=500)
    args = parser.parse_args()
    prepare(args.raw, args.output, args.seed, args.validation_size)
