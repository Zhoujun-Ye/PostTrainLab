"""Prompt and exact final-answer reward for integer-answer GSM8K."""

import re
from decimal import Decimal

BOXED_INT = re.compile(r"\\boxed\{\s*([+-]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.0+)?)\s*\}")


def format_question(question: str) -> str:
    return question + "\n\nSolve the problem. On the last line, write only the final integer as \\boxed{number}."


def score(example, text: str, *, ended: bool) -> int:
    """Reward one unambiguous, correct boxed answer; do not grade reasoning steps."""
    if not ended or text.count(r"\boxed") != 1:
        return 0
    last_line = text.rstrip().split("\n")[-1].strip()
    for delimiter in ("$$", "$"):
        if last_line.startswith(delimiter) and last_line.endswith(delimiter):
            last_line = last_line[len(delimiter):-len(delimiter)].strip()
            break
    match = BOXED_INT.fullmatch(last_line)
    return int(match is not None and Decimal(match[1].replace(",", "")) == example.ground_truth)
