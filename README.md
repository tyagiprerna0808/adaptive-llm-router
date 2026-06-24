# adaptive-llm-router

A router that learns, online, to send each request to the **cheapest model that's still good
enough**. Instead of a static rules table or a one-off classifier, it frames routing as a
**contextual bandit** (LinUCB): every request is a context, every model is an arm, and the reward
is observed quality penalized by cost. It keeps exploring enough to stay correct as traffic shifts.

## Why it matters

Over-provisioned model calls are where teams quietly burn money — sending every request to the
biggest model "to be safe." A static classifier goes stale the moment your traffic mix changes.
A bandit treats routing as what it is: a decision under uncertainty that should improve with
feedback. This is AI engineering as a *systems and cost* problem, not just a prompting one.

## Design

| Piece | Approach |
|---|---|
| Context | 5-d feature vector per request (length, code-ness, question, verbosity) |
| Policy | LinUCB — ridge regression per arm + an upper-confidence exploration bonus |
| Arms | Cheap / mid / premium models on a price-quality frontier |
| Reward | `quality - cost_weight × normalized_cost` — turn the dial to set thriftiness |
| Learning | `record(quality)` updates only the chosen arm; no retraining job |

```
request ─► featurize ─► LinUCB.scores ─► argmax (explore+exploit) ─► call model
                              ▲                                          │
                              └──────────── update(reward) ◄── observed quality
```

## Quickstart

```bash
uv sync --extra dev
uv run llmrouter --rounds 400        # offline simulation — watch it learn the routing mix
```

Typical output: hard (code) prompts converge to the premium arm, easy prompts to the cheap arm,
average reward rising as the bandit learns.

```python
from router import AdaptiveRouter

router = AdaptiveRouter(cost_weight=0.3)
decision = router.route("Refactor this function and add tests: ...")
answer_quality = 0.96                      # from an eval, judge model, or user signal
router.record("Refactor this function ...", decision.index, answer_quality)
print(decision.arm.name)                   # e.g. "opus"
```

To actually call the selected model, map arm names to model ids and use `router.llm.make_llm`
(provider-agnostic: Anthropic / OpenAI / Ollama).

## Develop

```bash
uv run pytest      # pure-NumPy bandit math — deterministic, no network, no LLM
uv run ruff check .
```

MIT licensed.
