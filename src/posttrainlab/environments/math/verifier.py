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
    lines = text.rstrip().splitlines()
    answer = lines[-1].strip()
    if answer == "$$":
        boundaries = [i for i, line in enumerate(lines) if line.strip() == "$$"]
        if len(boundaries) % 2:
            return 0
        answer = "\n".join(lines[boundaries[-2] + 1:-1]).strip()
    else:
        for delimiter in ("$$", "$"):
            if answer.startswith(delimiter) and answer.endswith(delimiter):
                answer = answer[len(delimiter):-len(delimiter)].strip()
                break
    match = BOXED_INT.fullmatch(answer)
    return int(match is not None and Decimal(match[1].replace(",", "")) == example.ground_truth)
