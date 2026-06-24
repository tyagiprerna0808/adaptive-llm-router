from router.arms import default_arms
from router.router import AdaptiveRouter


def _train(router, prompt, quality_by_name, rounds=40):
    index = {a.name: i for i, a in enumerate(router.arms)}
    for _ in range(rounds):
        for name, quality in quality_by_name.items():
            router.record(prompt, index[name], quality)


def test_routes_hard_prompt_to_premium_when_cost_ignored():
    router = AdaptiveRouter(cost_weight=0.0, alpha=0.0)
    prompt = "def f(x):\n  return x*x  # refactor and add tests"
    _train(router, prompt, {"haiku": 0.55, "sonnet": 0.8, "opus": 0.97})
    assert router.route(prompt).arm.name == "opus"


def test_routes_easy_prompt_to_cheap_when_cost_matters():
    router = AdaptiveRouter(cost_weight=1.0, alpha=0.0)
    prompt = "What is the capital of France?"
    # Quality is similar across arms; the cost penalty should make the cheap arm win.
    _train(router, prompt, {"haiku": 0.9, "sonnet": 0.92, "opus": 0.93})
    assert router.route(prompt).arm.name == "haiku"


def test_route_decision_is_well_formed():
    router = AdaptiveRouter()
    decision = router.route("hello")
    assert decision.arm in default_arms() or decision.arm.name in {"haiku", "sonnet", "opus"}
    assert len(decision.scores) == len(router.arms)
