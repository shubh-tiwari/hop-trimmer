# hop-trimmer

**Cut multi-hop agent latency, protect prefix-cache hits, and keep agent memory sharp.**

Multi-hop agents get slow and expensive because:

- every lookup is its own LLM round-trip;
- small prompt changes, like a timestamp in the system prompt, silently break the prefix cache;
- big tool results get re-read on every hop.

hop-trimmer wraps your agent loop to fix all three.

| | Baseline | hop-trimmer |
|---|---|---|
| LLM hops | 6 | **3** |
| Wall time | 23.6 s | **12.5 s** (−47%) |
| Cache hit rate | 0% | **62%** |
| Input cost | 79.6k | **7.7k** (−90%) |
| Facts reaching the answer | 5/5 | 5/5 |

<sub>From `hop-trimmer bench`: a simulated prefix cache that applies the documented caching rules to the
real requests. The latency and price model is an assumption you can tune in the scenario file.
Add `--ablation` to see each lever on its own.</sub>

## How it works

```mermaid
flowchart LR
    Q([question]) --> L[cache-safe layout<br/>frozen head, append-only tail]
    L --> G{prefix guard}
    G --> API[(LLM)]
    API -->|tool calls| D[run all in parallel<br/>DAG, timeouts]
    D --> A[big results → summary + handle]
    A --> B{hop budget left?}
    B -->|yes| L
    B -->|no: answer now| API
    API --> T[per-hop cache + latency trace]
```

- **Cache-safe layout:** tools are sorted and serialized the same way every time. The system
  prompt stays frozen, and time, ids and mode go *after* the history. One breakpoint caches
  the head, and the tail is cached automatically.
- **Prefix guard:** names the exact field that broke the cache, e.g.
  `system[0]: 'Current time: 10:01' → '10:02'`.
- **Parallel DAG:** independent tool calls run at once, and dependents start when their inputs
  are ready. All results go back in one message.
- **Hop budget:** on the last hop the model is told to answer now.
- **Payload handles:** a ~3,600-token result becomes a ~150-token summary, plus a
  `read_artifact` tool for details.
- **Entity graph:** known ids (`bkg_9f2`) are answered without a search hop.

## Quickstart

```bash
uv add "hop-trimmer[anthropic]"
```

```python
import anthropic
from hop_trimmer import ArtifactStore, HopBudget, PromptLayout, Trace, TrimmedAgent

layout = PromptLayout(
    model="claude-opus-5-5",
    system=[SYSTEM_PROMPT],                          # frozen: no dates or ids
    tools=[SEARCH_FLIGHTS, SEARCH_HOTELS],
    pinned=["Never book non-refundable fares over ₹5,000."],
)
agent = TrimmedAgent(
    anthropic.AsyncAnthropic(), layout,
    tools={"search_flights": search_flights, "search_hotels": search_hotels},
    budget=HopBudget(max_hops=5), store=ArtifactStore(), trace=Trace("traces/live.jsonl"),
)
result = await agent.run("Plan a Goa weekend", context="Today is Saturday 6 Dec")
```

The core pieces work without the agent loop and with any provider: `PromptLayout`,
`PrefixGuard`, `run_dag`, `ArtifactStore`, `EntityGraph` and `Trace`.

## CLI

```bash
hop-trimmer bench [--ablation]          # baseline vs trimmed on a sample scenario
hop-trimmer trace traces/trimmed.jsonl  # per-hop tokens, cache reads/writes, TTFT
hop-trimmer audit prompts/system.md     # find cache-busting patterns in a prompt
```

## Limitations

- **The benchmark is simulated.** Measure real runs with `Trace` before quoting numbers.
- **Parallelism helps only when calls are independent.** The model still decides what to call.
- **The bundled agent loop targets the Claude Messages API.**

```bash
uv sync --all-extras && uv run pytest -q
```
