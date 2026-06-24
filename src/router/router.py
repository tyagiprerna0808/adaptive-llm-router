"""The router: featurize a request, let the bandit pick an arm, and learn from observed quality."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from router.arms import ModelArm, default_arms, reward
from router.bandit import LinUCB
from router.features import DIM, featurize


@dataclass(frozen=True)
class RouteDecision:
    arm: ModelArm
    index: int
    scores: list[float]


@dataclass
class AdaptiveRouter:
    arms: list[ModelArm] = field(default_factory=default_arms)
    alpha: float = 0.5
    cost_weight: float = 0.3
    bandit: LinUCB = field(init=False)

    def __post_init__(self) -> None:
        self.bandit = LinUCB(len(self.arms), DIM, self.alpha)
        self._max_cost = max(a.cost_per_1k for a in self.arms)

    def route(self, prompt: str) -> RouteDecision:
        scores = self.bandit.scores(featurize(prompt))
        index = int(np.argmax(scores))
        return RouteDecision(self.arms[index], index, scores.tolist())

    def record(self, prompt: str, index: int, quality: float) -> float:
        """Feed back observed quality (0..1) for the chosen arm; returns the reward applied."""
        r = reward(quality, self.arms[index], self.cost_weight, self._max_cost)
        self.bandit.update(index, featurize(prompt), r)
        return r
