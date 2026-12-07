"""Train a single-GPU REINFORCE baseline on the server-local GSM8K train split."""

import argparse
import json
import math
import random
from dataclasses import replace
from pathlib import Path

import torch
import transformers

from posttrainlab.algorithms.reinforce.loss import reinforce_loss
from posttrainlab.core.data import read_examples
from posttrainlab.core.policy import DEFAULT_MODEL_DIR, load_policy, response_log_prob
from posttrainlab.core.rollout import rollout_batch
from posttrainlab.environments.math.dataset import DEFAULT_DATA
from posttrainlab.environments.math.verifier import format_question, score
from posttrainlab.research.plan import fingerprint, slug


def train_step(model, tokenizer, optimizer, examples, *, scorer, baseline, micro_batch_size,
               max_new_tokens, precision):
    """Sample under one policy and take exactly one full-batch optimizer step."""
    if not examples or micro_batch_size < 1:
        raise ValueError("The batch and micro-batch size must be nonempty.")

    # Disable dropout consistently during sampling and differentiable rescoring.
    model.eval()
    optimizer.zero_grad(set_to_none=True)
    batch_size = len(examples)
    loss_sum = reward_sum = generated_tokens = unfinished = empty = nonzero_advantages = 0
    for start in range(0, batch_size, micro_batch_size):
        rows = examples[start:start + micro_batch_size]
        rollout = rollout_batch(
            model, tokenizer, [row.prompt for row in rows],
            max_new_tokens=max_new_tokens, greedy=False, precision=precision,
        )
        results = rollout.ended.tolist()
        rewards = [scorer(row, text, ended=ended) for row, text, ended in
                   zip(rows, rollout.response_texts, results, strict=True)]
        log_probs = response_log_prob(
            model, rollout.sequences, rollout.prompt_width,
            attention_mask=rollout.attention_mask, response_mask=rollout.response_mask, precision=precision,
        )
        loss = reinforce_loss(log_probs, log_probs.new_tensor(rewards), baseline)
        # Weight uneven micro-batches by their sample count, not equally.
        (loss * (len(rows) / batch_size)).backward()
        loss_sum += loss.detach().item() * len(rows)
        reward_sum += sum(rewards)
        generated_tokens += rollout.response_mask.sum().item()
        unfinished += len(rows) - sum(results)
        empty += sum(not text.strip() for text in rollout.response_texts)
        nonzero_advantages += sum(reward != baseline for reward in rewards)

    grad_norm = torch.nn.utils.get_total_norm(
        (p.grad for p in model.parameters() if p.grad is not None), error_if_nonfinite=True,
    ).item()
    optimizer.step()
    return {
        "loss": loss_sum / batch_size,
        "mean_reward": reward_sum / batch_size,
        "baseline": baseline,
        "grad_norm": grad_norm,
        "nonzero_advantage_rate": nonzero_advantages / batch_size,
        "samples": batch_size,
        "rollout_tokens": generated_tokens,
        "train_tokens": generated_tokens,
        "unfinished_rate": unfinished / batch_size,
        "empty_rate": empty / batch_size,
    }


def run(args, *, output_root=Path("outputs")):
    slug(args.run_id, "run ID")
    out = output_root / args.run_id
    if out.exists():
        raise FileExistsError(f"Run already exists: {out}")
    data = Path(args.data) / "train.jsonl"
    rows = [replace(row, prompt=format_question(row.prompt)) for row in read_examples(data)]
    if len(rows) < args.batch_size:
        raise ValueError(f"Need at least {args.batch_size} training prompts; found {len(rows)} in {data}.")

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    model_path = Path(args.model_dir).expanduser().resolve()
    model, tokenizer = load_policy(model_path)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    package = Path(__file__).resolve().parents[2]
    split_manifest = data.with_name("manifest.json")
    manifest = {
        **vars(args),
        "data_input": {"path": str(data.resolve()), "sha256": fingerprint(data)},
        "data_manifest_sha256": fingerprint(split_manifest) if split_manifest.is_file() else None,
        "model_input": {"path": str(model_path), "sha256": {
            p.name: fingerprint(p) for p in sorted((*model_path.glob("*.safetensors"), *model_path.glob("*.json"),
                                                   *model_path.glob("*.jinja")))
        }},
        "code_sha256": {p: fingerprint(package / p) for p in (
            "algorithms/reinforce/loss.py", "algorithms/reinforce/trainer.py", "core/policy.py",
            "core/rollout.py", "core/data.py", "environments/math/verifier.py",
        )},
        "decoding": {"mode": "sample", "temperature": 1.0, "top_k": 0, "top_p": 1.0, "enable_thinking": False},
        "torch": torch.__version__,
        "transformers": transformers.__version__,
    }
    out.mkdir(parents=True, exist_ok=False)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    baseline = 0.0
    with (out / "metrics.jsonl").open("w", encoding="utf-8", buffering=1) as log:
        for step in range(1, args.steps + 1):
            batch = rng.sample(rows, args.batch_size)
            metrics = train_step(
                model, tokenizer, optimizer, batch, scorer=score, baseline=baseline,
                micro_batch_size=args.micro_batch_size, max_new_tokens=args.max_new_tokens, precision=args.precision,
            )
            # Only completed earlier batches may affect an answer's baseline.
            if args.baseline == "ema":
                baseline = args.baseline_decay * baseline + (1 - args.baseline_decay) * metrics["mean_reward"]
            entry = json.dumps({"step": step, **metrics, "prompt_ids": [row.id for row in batch]}, allow_nan=False)
            log.write(entry + "\n")
            print(entry, flush=True)

    model.save_pretrained(out / "policy")
    tokenizer.save_pretrained(out / "policy")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    parser.add_argument("--data", default=str(DEFAULT_DATA))
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--micro-batch-size", type=int, default=2)
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--baseline", choices=("none", "ema"), default="ema")
    parser.add_argument("--baseline-decay", type=float, default=0.9)
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.micro_batch_size, args.max_new_tokens) < 1:
        parser.error("Steps, batch sizes and max-new-tokens must be positive.")
    if not math.isfinite(args.lr) or args.lr <= 0 or not 0 <= args.baseline_decay < 1:
        parser.error("Learning rate must be finite and positive; baseline decay must be in [0, 1).")
    try:
        run(args)
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
