"""Simulate a workload so you can watch the router learn the price-quality frontier offline.

Hard prompts (code) genuinely need the premium model; easy prompts don't. The simulator feeds
realistic quality signals and reports the learned routing mix and average reward over time.
"""

from __future__ import annotations

import argparse
import random

from router.router import AdaptiveRouter

_EASY = ["What is the capital of France?", "Define osmosis.", "Summarize this sentence."]
_HARD = ["def f(x):\n  return x*x  # refactor and add tests", "import os; fix this race condition"]


def _simulated_quality(arm_name: str, hard: bool) -> float:
    """Premium models earn their cost only on hard prompts; cheap ones suffice for easy ones."""
    table = {"haiku": 0.55, "sonnet": 0.8, "opus": 0.97} if hard else \
            {"haiku": 0.9, "sonnet": 0.92, "opus": 0.93}
    return table[arm_name] + random.uniform(-0.02, 0.02)


def main() -> None:
    ap = argparse.ArgumentParser(description="Adaptive LLM router simulation.")
    ap.add_argument("--rounds", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    random.seed(args.seed)

    router = AdaptiveRouter()
    chosen: dict[str, int] = {}
    total = 0.0
    for _ in range(args.rounds):
        hard = random.random() < 0.4
        prompt = random.choice(_HARD if hard else _EASY)
        decision = router.route(prompt)
        quality = _simulated_quality(decision.arm.name, hard)
        total += router.record(prompt, decision.index, quality)
        chosen[decision.arm.name] = chosen.get(decision.arm.name, 0) + 1

    print(f"rounds={args.rounds}  avg_reward={total / args.rounds:.3f}")
    print("learned routing mix:")
    for arm in router.arms:
        print(f"  {arm.name:8} {chosen.get(arm.name, 0):4d}  (${arm.cost_per_1k}/1k)")


if __name__ == "__main__":
    main()
