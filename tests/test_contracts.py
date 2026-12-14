"""Static checks only: never import a learner solution or run a reference."""
import ast
from pathlib import Path
import re
import unittest


ROOT = Path(__file__).resolve().parents[1]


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
        links = re.findall(r"\[(\d+)\. [^\]]+\]\(exercises/([^)]+)\)", (ROOT / "README.md").read_text())
        self.assertEqual(links, [(str(i), name) for i, name in enumerate(topics, 1)])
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
