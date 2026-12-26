"""Static checks only: never import a learner solution or run a reference."""
import ast
from pathlib import Path
import re
import unittest


ROOT = Path(__file__).resolve().parents[1]

CANONICAL_CHAPTERS = (
    "part1-foundations/ch01_fundamentals.md",
    "part1-foundations/ch02_bellman.md",
    "part1-foundations/ch03_policy_gradient_baselines.md",
    "part1-foundations/ch04_value_td_actor_critic.md",
    "part1-foundations/ch05_nstep_gae.md",
    "part2-post-training/ch06_sft_midtraining.md",
    "part2-post-training/ch07_ppo.md",
    "part2-post-training/ch08_dpo.md",
    "part2-post-training/ch09_grpo.md",
    "part2-post-training/ch10_dapo_drgrpo.md",
    "part2-post-training/ch11_gspo.md",
    "part2-post-training/ch12_cispo.md",
    "part2-post-training/ch13_opd.md",
    "part2-post-training/ch14_mopd.md",
    "part2-post-training/ch15_data_curriculum.md",
    "part2-post-training/ch16_rewards_verifiers.md",
    "part2-post-training/ch17_rl_systems_infra.md",
    "part3-agentic-rl/ch18_agentic_pomdp.md",
    "part3-agentic-rl/ch19_agentic_environments.md",
    "part3-agentic-rl/ch20_agentic_selfplay_worldmodels.md",
    "part3-agentic-rl/ch21_agentic_coldstart.md",
    "part3-agentic-rl/ch22_agentic_mt_grpo.md",
    "part3-agentic-rl/ch23_agentic_tree_gigpo.md",
    "part3-agentic-rl/ch24_agentic_vapo_vineppo.md",
    "part3-agentic-rl/ch25_agentic_replay_hybrid.md",
    "part3-agentic-rl/ch26_agentic_context_scaling.md",
    "part4-rsi/ch27_rsi_rl_foundations.md",
    "part4-rsi/ch28_rsi_search_distill_evolution.md",
    "part4-rsi/ch29_rsi_grounding_limits.md",
    "appendix/appendix_a_theoretical_synthesis.md",
)


def functions(path):
    module = ast.parse(path.read_text(), filename=str(path))
    return {node.name: node for node in module.body if isinstance(node, ast.FunctionDef)}


def signature(fn):
    # Stubs have type hints even where worked answers omit them.
    for node in ast.walk(fn.args):
        if isinstance(node, ast.arg):
            node.annotation = None
    return ast.dump(fn.args)


class ContractTests(unittest.TestCase):
    def test_topic_inventory_and_readme_order(self):
        topics = sorted(p.name for p in (ROOT / "exercises").glob("[0-9]*.py"))
        self.assertEqual(topics, sorted(p.name for p in (ROOT / "reference").glob("[0-9]*.py")))
        self.assertEqual(topics, sorted(p.name[5:] for p in (ROOT / "tests").glob("test_[0-9]*.py")))
        self.assertEqual(len(topics), 38)
        self.assertTrue((ROOT / "docs/README.md").is_file())
        for filename, lang in (("README.md", "zh"), ("README_EN.md", "en")):
            with self.subTest(readme=filename):
                readme = (ROOT / filename).read_text()
                links = re.findall(r"\[(\d+)\. [^\]]+\]\(exercises/([^)]+)\)", readme)
                self.assertEqual(links, [(str(i), name) for i, name in enumerate(topics, 1)])
                self.assertNotIn("book/", readme)
                chapters = re.findall(r"\]\((docs/(?:zh|en)/(?:part\d+|appendix)[^)]*)\)", readme)
                self.assertEqual(chapters, [f"docs/{lang}/{path}" for path in CANONICAL_CHAPTERS])

            guide = ROOT / "docs" / lang / "README.md"
            with self.subTest(guide=guide):
                self.assertTrue(guide.is_file())
                chapters = re.findall(r"\]\(((?:part\d+|appendix)[^)]*)\)", guide.read_text())
                self.assertEqual(tuple(chapters), CANONICAL_CHAPTERS)
                for rel in CANONICAL_CHAPTERS:
                    chapter_path = ROOT / "docs" / lang / rel
                    self.assertTrue(chapter_path.is_file(), chapter_path)
                    self.assertGreater(len(chapter_path.read_text().strip()), 0, chapter_path)

        for demo in (
            "examples/README.md",
            "examples/01_baseline_variance.py",
            "examples/02_rlvr_compare.py",
            "examples/03_agentic_mask_effect.py",
            "examples/04_search_distill_loop.py",
        ):
            self.assertTrue((ROOT / demo).is_file(), demo)

        for i, name in enumerate(topics, 1):
            self.assertTrue(name.startswith(f"{i:02d}_"), name)
            text = (ROOT / "exercises" / name).read_text()
            self.assertTrue(ast.get_docstring(ast.parse(text)).startswith(f"{i}."), name)
            for number in re.findall(r"TODO (\d+)", text):
                self.assertEqual(int(number), i, name)
            test = ROOT / "tests" / ("test_" + name)
            targets = {
                node.args[0].value for node in ast.walk(ast.parse(test.read_text()))
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == "load" and isinstance(node.args[0], ast.Constant)
            }
            self.assertEqual(targets, {name[:-3]})

    def test_public_signatures_and_step_instructions(self):
        for path in (ROOT / "reference").glob("[0-9]*.py"):
            stubs = functions(ROOT / "exercises" / path.name)
            for name, ref in functions(path).items():
                if name.startswith("_"):
                    continue
                with self.subTest(topic=path.name, function=name):
                    self.assertIn(name, stubs)
                    stub = stubs[name]
                    self.assertEqual(signature(stub), signature(ref))
                    doc = ast.get_docstring(stub)
                    self.assertTrue(doc)
                    if not name.endswith("_step"):
                        continue
                    self.assertEqual(doc, ast.get_docstring(ref))
                    params = {n.arg for n in ast.walk(stub.args) if isinstance(n, ast.arg)}
                    if "epochs" in params:
                        self.assertIn("[epochs]", doc)
                    else:
                        self.assertNotRegex(doc, r"(?i)\b(epochs?|update count)\b")
