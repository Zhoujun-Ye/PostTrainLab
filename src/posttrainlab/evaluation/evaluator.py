"""Generate unscored GSM8K and SVAMP responses from one checkpoint.

Run on the GPU server from the project root, for example:
    .venv/bin/python -m posttrainlab.evaluation.evaluator --out outputs/eval-base-validation \
        --splits validation --samples 4
"""
import argparse
import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter

import torch
import transformers

from posttrainlab.core.policy import DEFAULT_MODEL_DIR, load_policy
from posttrainlab.core.rollout import rollout_batch
from posttrainlab.environments.math.dataset import DEFAULT_DATA, SPLITS, load_items, split_path
from posttrainlab.environments.math.verifier import format_question


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def evaluate_split(model, tokenizer, split, args):
    items = load_items(split, Path(args.data))[: args.limit]
    prompts = [format_question(item["question"]) for item in items]
    records = []
    passes = ([("greedy", 1)] if not args.no_greedy else []) + ([("sample", args.samples)] if args.samples else [])
    for mode, copies in passes:
        if mode == "sample":
            torch.manual_seed(args.seed)  # each split's sampled pass is reproducible on its own
        jobs = [(i, s) for i in range(len(items)) for s in range(copies)]
        started = perf_counter()
        for start in range(0, len(jobs), args.batch_size):
            chunk = jobs[start:start + args.batch_size]
            batch = rollout_batch(model, tokenizer, [prompts[i] for i, _ in chunk],
                                  max_new_tokens=args.max_new_tokens, greedy=mode == "greedy", precision=args.precision)
            lengths = batch.response_mask.sum(dim=1).tolist()
            for (i, sample), text, ended, tokens in zip(chunk, batch.response_texts, batch.ended.tolist(), lengths,
                                                        strict=True):
                item = items[i]
                records.append({
                    "split": split, "mode": mode, "sample": sample, "id": item["id"], "group": item["group"],
                    "question": item["question"], "target": item["target"], "text": text, "ended": ended, "tokens": tokens,
                })
        print(f"{split}/{mode}: {len(jobs)} responses in {perf_counter() - started:.0f}s", flush=True)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", default=str(DEFAULT_MODEL_DIR), help="Directory holding model.safetensors.")
    parser.add_argument("--out", required=True, help="New output directory, e.g. outputs/eval-<name>-<time>.")
    parser.add_argument("--data", default=str(DEFAULT_DATA), help="Processed dataset directory.")
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=["validation"])
    parser.add_argument("--samples", type=int, default=0, help="Additional sampled responses per item at T=1.")
    parser.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--no-greedy", action="store_true")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None, help="Use only the first N items of each split.")
    args = parser.parse_args()
    if args.samples < 0 or args.batch_size < 1 or args.max_new_tokens < 1 or (args.no_greedy and not args.samples):
        parser.error("Nothing to evaluate, or a non-positive size.")

    out = Path(args.out)
    if (out / "manifest.json").exists():
        parser.error(f"{out} already holds an evaluation.")
    out.mkdir(parents=True, exist_ok=True)  # may already hold the launcher's log.txt
    model, tokenizer = load_policy(args.checkpoint)
    model.eval()
    package = Path(__file__).resolve().parents[1]
    manifest = {
        **vars(args),
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "checkpoint_sha256": sha256(Path(args.checkpoint) / "model.safetensors"),
        "decoding": {"greedy": not args.no_greedy, "samples_per_item": args.samples},
        "enable_thinking": False,
        "scoring": "none",
        "prompt_suffix": format_question("").strip(),
        "data_sha256": {split: sha256(split_path(split, Path(args.data))) for split in args.splits},
        "code_sha256": {p: sha256(package / p) for p in (
            "evaluation/evaluator.py", "core/data.py", "core/rollout.py", "core/policy.py",
            "environments/math/dataset.py", "environments/math/verifier.py",
        )},
        "dtype": str(model.dtype), "torch": torch.__version__, "transformers": transformers.__version__,
        "python": platform.python_version(), "gpu": torch.cuda.get_device_name(model.device),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    records = []
    for split in args.splits:
        records += evaluate_split(model, tokenizer, split, args)
    with (out / "items.jsonl").open("w", encoding="utf-8") as handle:
        for row in records:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Wrote {len(records)} unscored responses to {out / 'items.jsonl'}.")


if __name__ == "__main__":
    main()
