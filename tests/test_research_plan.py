import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from posttrainlab.research.plan import init_study, schedule, validate


class ResearchPlanTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.plan = {
            "study": "test-study",
            "model": {"id": "fixture", "path": "model"},
            "data": {"train": "train.txt", "dev": "dev.txt", "holdout": "holdout.txt"},
            "budget": {"rollout_tokens": 50, "train_tokens": 30, "eval_tokens": 10},
            "seeds": [11, 23],
            "rounds": 2,
            "baseline": "uniform",
            "arms": {"uniform": "uniform choice", "adaptive": "current policy"},
        }

    def write_spec(self):
        path = self.root / "spec.json"
        path.write_text(json.dumps(self.plan), encoding="utf-8")
        return path

    def test_schedule_pairs_each_arm_with_the_same_seeds_and_rounds(self):
        validate(self.plan)
        rows = schedule(self.plan)
        self.assertEqual(len(rows), 8)
        self.assertEqual(len({row["path"] for row in rows}), 8)
        for arm in self.plan["arms"]:
            self.assertEqual({(row["seed"], row["round"]) for row in rows if row["arm"] == arm},
                             {(11, 1), (11, 2), (23, 1), (23, 2)})

    def test_invalid_fields_are_rejected(self):
        for field, value in [("seeds", [11, 11]), ("rounds", True), ("baseline", "missing"),
                             ("arms", {"uniform": "control", "../escape": "treatment"}),
                             ("budget", {"rollout_tokens": 50, "eval_tokens": 10})]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate({**self.plan, field: value})

    def test_initialization_records_inputs_without_overwrite(self):
        for role, path in self.plan["data"].items():
            (self.root / path).write_text(role, encoding="utf-8")
        model = self.root / "model"
        model.mkdir()
        (model / "config.json").write_text("{}", encoding="utf-8")
        (model / "model.safetensors").write_bytes(b"weight fixture")
        package = self.root / "src" / "posttrainlab"
        package.mkdir(parents=True)
        (package / "__init__.py").write_text("", encoding="utf-8")
        spec = self.write_spec()

        path = init_study(self.root, spec, "pilot")
        manifest = json.loads(path.read_bytes())
        self.assertEqual(manifest["status"], "planned")
        self.assertEqual(manifest["data_inputs"]["holdout"]["sha256"], hashlib.sha256(b"holdout").hexdigest())
        self.assertIn("model.safetensors", manifest["checkpoint"]["sha256"])
        self.assertIn("src/posttrainlab/__init__.py", manifest["package_sha256"])
        self.assertEqual(list(path.parent.iterdir()), [path])
        with self.assertRaises(FileExistsError):
            init_study(self.root, spec, "pilot")

    def test_missing_or_reused_input_does_not_create_run(self):
        spec = self.write_spec()
        with self.assertRaises(FileNotFoundError):
            init_study(self.root, spec, "missing")
        for path in self.plan["data"].values():
            (self.root / path).write_text("same", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "identical bytes"):
            init_study(self.root, spec, "duplicate")
        with self.assertRaises(ValueError):
            init_study(self.root, spec, "../escape")
        self.assertFalse((self.root / "outputs").exists())
