"""Adaptive LLM router: a contextual bandit trading cost against quality, learning per request."""

from router.arms import ModelArm, default_arms, reward
from router.bandit import LinUCB
from router.features import DIM, featurize
from router.router import AdaptiveRouter, RouteDecision

__all__ = [
    "AdaptiveRouter",
    "RouteDecision",
    "LinUCB",
    "ModelArm",
    "default_arms",
    "reward",
    "featurize",
    "DIM",
]
