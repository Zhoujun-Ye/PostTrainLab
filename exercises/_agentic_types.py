"""Provided interfaces for the in-memory rollout exercise."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol


class Environment(Protocol):
    def reset(self) -> int: ...

    def step(self, action: int) -> tuple[int, float, bool, bool]: ...


Policy = Callable[[tuple[int, ...]], int]


@dataclass(frozen=True)
class Turn:
    action: int
    observation: int
    reward: float


@dataclass(frozen=True)
class Rollout:
    initial_observation: int
    turns: tuple[Turn, ...]
    terminated: bool
    truncated: bool
