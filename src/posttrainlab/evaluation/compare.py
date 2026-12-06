"""Compare two independently labelled JSONL files on exactly matched responses."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

from posttrainlab.evaluation.metrics import mcnemar_exact, pass_at_k


def index(rows):
    result = {}
    for row in rows:
        key = (row["split"], row["mode"], row["id"], row["sample"])
        if type(row.get("correct")) is not bool:
            raise ValueError("Each response needs an independent boolean 'correct' label.")
        if key in result:
            raise ValueError(f"Duplicate response key: {key}")
        result[key] = row
    if not result:
        raise ValueError("Empty evaluation.")
    return result


def compare(before, after):
    a, b = index(before), index(after)
    if a.keys() != b.keys():
        raise ValueError("Splits, question IDs, modes and sample indices must match.")
    groups = defaultdict(lambda: defaultdict(list))
    for key, row in a.items():
        other = b[key]
        if (row["question"], row["target"]) != (other["question"], other["target"]):
            raise ValueError(f"Question or reference changed: {key}")
        split, mode, item, _ = key
        groups[split, mode][item].append((row["correct"], other["correct"]))
    lines = []
    for (split, mode), items in sorted(groups.items()):
        if mode == "greedy":
            if any(len(v) != 1 for v in items.values()):
                raise ValueError("Expected one greedy response per question.")
            pairs = [v[0] for v in items.values()]
            lost = sum(x and not y for x, y in pairs)
            gained = sum(y and not x for x, y in pairs)
            n = len(pairs)
            lines.append(f"{split} greedy n={n}: {sum(x for x, y in pairs)/n:.1%} -> "
                         f"{sum(y for x, y in pairs)/n:.1%}; gained={gained} lost={lost} "
                         f"McNemar p={mcnemar_exact(lost, gained):.3g}")
        elif mode == "sample":
            for k in (1, 2, 4, 8):
                if min(map(len, items.values())) >= k:
                    rates = [sum(pass_at_k(len(v), sum(pair[i] for pair in v), k)
                                 for v in items.values()) / len(items) for i in (0, 1)]
                    lines.append(f"{split} pass@{k} n={len(items)}: {rates[0]:.1%} -> {rates[1]:.1%}")
        else:
            raise ValueError(f"Unknown decoding mode: {mode}")
    return "\n".join(lines)


def load(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before")
    parser.add_argument("after")
    args = parser.parse_args()
    print(compare(load(args.before), load(args.after)))
