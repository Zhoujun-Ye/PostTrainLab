"""Validate a study plan or fingerprint its inputs before a server run."""

import argparse
import hashlib
import json
import re
from pathlib import Path

SPLITS = ("train", "dev", "holdout")
BUDGETS = ("rollout_tokens", "train_tokens", "eval_tokens")


def slug(value, name):
    if not isinstance(value, str) or not re.fullmatch(r"[a-z0-9]+(?:[-_][a-z0-9]+)*", value):
        raise ValueError(f"{name} must be a lowercase identifier (letters, digits, '-' or '_').")


def integer(value, name, minimum):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}.")


def keys(value, expected, name):
    if not isinstance(value, dict) or set(value) != set(expected):
        raise ValueError(f"{name} must contain exactly: {', '.join(expected)}.")


def nonempty(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string.")


def validate(spec):
    keys(spec, ("study", "model", "data", "budget", "seeds", "rounds", "baseline", "arms"), "study plan")
    slug(spec["study"], "study")
    integer(spec["rounds"], "rounds", 1)
    seeds = spec["seeds"]
    if not isinstance(seeds, list) or not seeds:
        raise ValueError("seeds must be a nonempty list.")
    for seed in seeds:
        integer(seed, "seed", 0)
    if len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be unique.")

    keys(spec["model"], ("id", "path"), "model")
    for field, value in spec["model"].items():
        nonempty(value, f"model.{field}")
    keys(spec["data"], SPLITS, "data")
    for split, path in spec["data"].items():
        nonempty(path, f"data.{split}")
    if len(set(spec["data"].values())) != len(SPLITS):
        raise ValueError("Data roles must refer to different files.")

    keys(spec["budget"], BUDGETS, "budget")
    for phase, cap in spec["budget"].items():
        integer(cap, f"budget.{phase}", 1)
    arms = spec["arms"]
    slug(spec["baseline"], "baseline")
    if not isinstance(arms, dict) or len(arms) < 2 or spec["baseline"] not in arms:
        raise ValueError("Declare a baseline and at least one other arm.")
    for arm, method in arms.items():
        slug(arm, "arm")
        nonempty(method, f"arms.{arm}")


def schedule(spec):
    return [
        {"arm": arm, "seed": seed, "round": round_number,
         "path": f"arms/{arm}/seed-{seed}/round-{round_number}"}
        for arm in spec["arms"] for seed in spec["seeds"]
        for round_number in range(1, spec["rounds"] + 1)
    ]


def fingerprint(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def init_study(root, spec_path, run_id):
    """Fingerprint present inputs and write one manifest, without launching anything."""
    slug(run_id, "run ID")
    raw = spec_path.read_bytes()
    spec = json.loads(raw)
    validate(spec)
    output = root / "outputs" / run_id
    if output.exists():
        raise FileExistsError(f"Run already exists: {output}")

    data = {}
    for role, name in spec["data"].items():
        path = (root / name).resolve(strict=True)
        if not path.is_file():
            raise ValueError(f"Data input is not a regular file: {path}")
        data[role] = {"path": str(path), "sha256": fingerprint(path)}
    if len({entry["sha256"] for entry in data.values()}) != len(SPLITS):
        raise ValueError("Data roles contain identical bytes. Check the split files.")

    model = (root / spec["model"]["path"]).resolve(strict=True)
    weights = sorted(model.glob("*.safetensors"))
    if not (model / "config.json").is_file() or not weights:
        raise ValueError(f"Expected an HF checkpoint with config.json and safetensors in {model}.")
    model_files = sorted({*weights, *model.glob("*.json"), *model.glob("*.jinja"),
                          *model.glob("*.txt"), *model.glob("*.model")})
    code = sorted((root / "src" / "posttrainlab").rglob("*.py"))
    if not code:
        raise ValueError("Run init from the PostTrainLab project root.")
    manifest = {
        "schema_version": 1,
        "status": "planned",
        "run_id": run_id,
        "spec": spec,
        "spec_sha256": hashlib.sha256(raw).hexdigest(),
        "data_inputs": data,
        "checkpoint": {"path": str(model), "sha256": {p.name: fingerprint(p) for p in model_files}},
        "package_sha256": {p.relative_to(root).as_posix(): fingerprint(p) for p in code},
        "schedule": schedule(spec),
    }
    output.mkdir(parents=True, exist_ok=False)
    path = output / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("check", help="Validate the spec only; do not read input artifacts.").add_argument("spec", type=Path)
    init = subparsers.add_parser("init", help="Fingerprint inputs and write a new manifest; never run training.")
    init.add_argument("spec", type=Path)
    init.add_argument("--run-id", required=True)
    args = parser.parse_args()
    try:
        if args.command == "check":
            spec = json.loads(args.spec.read_bytes())
            validate(spec)
            print(f"{spec['study']}: {len(schedule(spec))} planned arm/seed/round records; no inputs checked.")
        else:
            print(init_study(Path.cwd(), args.spec, args.run_id))
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
