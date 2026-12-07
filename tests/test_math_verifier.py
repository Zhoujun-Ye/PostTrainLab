import unittest
from types import SimpleNamespace

from posttrainlab.environments.math.verifier import score


class RewardTests(unittest.TestCase):
    def test_exact_integer_answer(self):
        example = SimpleNamespace(ground_truth=1200)
        for text in (r"\boxed{1200}", r"$\boxed{+1,200.0}$", r"$$\boxed{1200}$$", "Working\n" + r"\boxed{1200}"):
            with self.subTest(text=text):
                self.assertEqual(score(example, text, ended=True), 1)
                self.assertEqual(score(example, text, ended=False), 0)

    def test_terminal_standalone_display_math(self):
        example = SimpleNamespace(ground_truth=42)
        answer = r"\boxed{42}"
        for text in (f"$$\n{answer}\n$$", f"Working\r\n  $$\r\n\r\n  {answer}\r\n  $$\r\n",
                     f"$$\n6 * 7 = 42\n$$\n\n$$\n{answer}\n$$"):
            with self.subTest(text=text):
                self.assertEqual(score(example, text, ended=True), 1)
                self.assertEqual(score(example, text, ended=False), 0)

    def test_display_math_does_not_loosen_answer_guards(self):
        example = SimpleNamespace(ground_truth=42)
        for text in (
            "$$\n" + r"\boxed{13}" + "\n$$",
            "$$\n6 * 7 = " + r"\boxed{42}" + "\n$$",
            "$$\n" + r"\boxed{42}" + "\n$$\nActually, 13.",
            "$$\n" + r"\boxed{42}" + "\n$$\n$$",
            r"\boxed{13}" + "\n$$\n" + r"\boxed{42}" + "\n$$",
            r"\boxed{42}" + "\n$$\n" + r"\boxed{42}" + "\n$$",
        ):
            with self.subTest(text=text):
                self.assertEqual(score(example, text, ended=True), 0)

    def test_no_guessing_from_free_text(self):
        example = SimpleNamespace(ground_truth=42)
        for text in ("2 + 2 = 42.", "Answer: 13.\nAnswer: 42.", r"\boxed{.42}", r"\boxed{42.5}",
                     r"\boxed{4,2}", r"\boxed{13}" + "\n" + r"\boxed{42}",
                     r"\boxed{42}" + "\nActually, 13."):
            with self.subTest(text=text):
                self.assertEqual(score(example, text, ended=True), 0)
