"""Model arms and the reward that defines "cheapest model that's still good enough"."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelArm:
    name: str
    cost_per_1k: float  # USD per 1k output tokens
    quality_prior: float  # 0..1, a starting belief before the bandit learns


def default_arms() -> list[ModelArm]:
    """A cheap/mid/premium roster spanning a typical price-quality frontier."""
    return [
        ModelArm("haiku", cost_per_1k=0.005, quality_prior=0.6),
        ModelArm("sonnet", cost_per_1k=0.015, quality_prior=0.8),
        ModelArm("opus", cost_per_1k=0.075, quality_prior=0.95),
    ]


def reward(quality: float, arm: ModelArm, cost_weight: float, max_cost: float) -> float:
    """Observed quality penalized by normalized cost. Higher cost_weight => thriftier routing."""
    normalized_cost = arm.cost_per_1k / max_cost if max_cost else 0.0
    return quality - cost_weight * normalized_cost
