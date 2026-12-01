# hop-trimmer

**Cut multi-hop agent latency, protect prefix-cache hits, and keep agent memory sharp.**

Multi-hop agents get slow and expensive for three boring reasons:

1. **One lookup per round-trip.** Every sub-question becomes another sequential LLM call.
2. **Silent cache busting.** A timestamp in the system prompt, unsorted tool JSON or an
   edited message invalidates the prefix cache, so every hop pays full price and full latency.
3. **Context bloat.** Verbose tool payloads crowd the window, so every later hop re-reads them.

hop-trimmer wraps your agent loop with:

- **Deterministic, cache-safe prompt layout.** A frozen head and an append-only tail.
- **A prefix guard.** It names the exact field that broke the cache.
- **Parallel DAG tool execution** with a hop budget.
- **Payload handles and an entity graph**, which keep context small without losing facts.
- **Per-hop telemetry** that shows regressions immediately.

```
$ hop-trimmer bench --ablation
Scenario: Goa weekend planner (claude-opus-5-5; simulated cache, latency and price model)

run                 hops       wall s  TTFT s  prompt tok  hit rate  prefix breaks     input cost  facts
------------------  ----  -----------  ------  ----------  --------  -------------  -------------  -----
baseline               6         23.6    6.52      63,654        0%              5         79,568    5/5
stable prefix only     6  20.9 (-11%)    3.86      63,600       77%              0  20,490 (-74%)    5/5
parallel DAG only      3  14.0 (-40%)    3.25      31,646        0%              2  39,558 (-50%)    5/5
offloading only        6   21.6 (-8%)    4.58      31,350        0%              5  39,188 (-51%)    5/5
trimmed                3  12.5 (-47%)    1.75      15,319       62%              0   7,713 (-90%)    5/5
```

The levers compound:

- **Parallel DAG** cuts latency.
- **Stable prefix** cuts cost.
- **Offloading** shrinks every later hop.

Every fact the final answer needs still reaches it (5/5). The numbers come from a
**deterministic simulator** that applies the documented prompt-caching rules to the actual
rendered requests. Its latency and price model is an assumption you can tune; see [Benchmark](#benchmark).

---

## How it works

```mermaid
flowchart LR
    U([User question]) --> L

    subgraph HT [hop-trimmer]
        L[PromptLayout<br/>frozen head + append-only tail] --> G{PrefixGuard<br/>did the prefix change?}
        G -->|request| API[(LLM API<br/>prefix cache)]
        API -->|tool_use blocks| D[DAG runner<br/>parallel, bounded, timeouts]
        D -->|big payloads| A[ArtifactStore<br/>summary + handle]
        D -->|ids seen| E[EntityGraph]
        A --> R[one user message<br/>with all tool_results]
        R --> B{HopBudget<br/>hops left?}
        B -->|yes| L
        API -->|usage + TTFT| T[Trace<br/>per-hop telemetry]
        G -.->|divergence| T
    end

    B -->|last hop: answer now| API
    API -->|end_turn| Ans([Answer])
```

### 1. Cache-safe prompt layout

Prompt caching is a **prefix match** in the order `tools → system → messages`. One changed
byte invalidates every cache entry after it. hop-trimmer builds the head the same way on
every hop:

- tools sorted by name, as canonical JSON;
- frozen system blocks;
- pinned invariants;
- one breakpoint at the end of the head.

Everything else is **appended** after it.

```mermaid
flowchart LR
    subgraph HEAD ["HEAD: byte-identical every hop"]
        direction LR
        T1[tools<br/>sorted, canonical JSON] --> S1[system blocks<br/>frozen] --> P1[pinned invariants]
    end
    P1 --> BP1{{breakpoint 1}}
    BP1 --> M1

    subgraph TAIL ["TAIL: append-only"]
        direction LR
        M1[user question] --> C1[dynamic context<br/>role: system] --> H1[assistant: tool_use x N] --> R1[user: tool_result x N] --> H2[assistant ...]
    end
    H2 --> BP2{{auto breakpoint<br/>moves to the end}}

    X1[timestamps, UUIDs, user ids,<br/>per-request flags] -. never here .-> HEAD
    X1 -. goes here .-> C1
```

- **Dynamic context** (time, mode, user state) goes in `layout.context_message()`. On models
  that support it, that's a mid-conversation `{"role": "system"}` message after the history,
  never in the head.
- **`thinking` and `effort` are pinned per route**, because changing them invalidates caches.
- **Long hops get extra breakpoints.** A breakpoint looks back at most 20 positions for the
  previous cache entry. When one hop appends more than that, `render()` adds intermediate
  breakpoints every 15 positions, within the 4-breakpoint limit. A run of parallel `tool_use`
  or `tool_result` blocks counts as a single position.
- **`layout.audit()` / `hop-trimmer audit`** flags timestamps, UUIDs, per-request wording,
  duplicate tools, and heads shorter than the model's minimum cacheable size.

### 2. Fewer hops: parallel DAG execution

A naive agent asks for one thing per round-trip. hop-trimmer runs every independent call at
once. Each step starts **the moment its own dependencies finish**, not when a whole wave does.

```mermaid
sequenceDiagram
    autonumber
    participant M as Model
    participant H as Harness
    participant T as Tools

    rect rgb(255, 235, 235)
    Note over M,T: Baseline: 6 LLM hops, cache busted every hop
    M->>H: search_flights
    H->>T: flights (0.9s)
    T-->>M: full payload, 2.8k tokens
    M->>H: search_hotels
    H->>T: hotels (1.3s)
    T-->>M: full payload, 3.6k tokens
    M->>H: get_weather, then check_events, then build_itinerary
    Note over M: every hop re-reads everything at full price
    M-->>H: answer
    end

    rect rgb(232, 245, 233)
    Note over M,T: hop-trimmer: 3 LLM hops, prefix cached
    M->>H: flights + hotels + weather + events (one turn)
    par fan-out
        H->>T: search_flights
    and
        H->>T: search_hotels
    and
        H->>T: get_weather
    and
        H->>T: check_events
    end
    T-->>M: one message, 4 tool_results (summaries + handles), 1.3s total
    M->>H: build_itinerary
    T-->>M: tool_result
    M-->>H: answer (prefix served from cache)
    end
```

```mermaid
flowchart LR
    subgraph W1 ["level 1: runs concurrently"]
        F[flights]
        HO[hotels]
        WE[weather]
        EV[events]
    end
    F & HO & WE & EV --> IT[build_itinerary]
    IT --> OUT([result])
    X[failed step] -. dependents are skipped,<br/>siblings keep running .-> IT
```

Use it directly:

```python
from hop_trimmer import ToolStep, run_dag

steps = [
    ToolStep("flights", "search_flights", {"to": "GOI"}),
    ToolStep("hotels", "search_hotels", {"city": "Goa"}),
    ToolStep("plan", "build_itinerary",
             args=lambda deps: {"flight": deps["flights"][0], "hotel": deps["hotels"][0]},
             depends_on=["flights", "hotels"]),
]
result = await run_dag(steps, executor=my_tool_executor, max_concurrency=6, default_timeout=20)
result["plan"], result.wall_ms, result.sequential_ms
```

Or let the model fan out. `run_tool_uses()` executes **all** `tool_use` blocks of a turn
concurrently. It returns them as **one** user message of `tool_result` blocks, in the original
order. Failures become `is_error: true` results rather than being dropped. Splitting results
across messages teaches the model to stop making parallel calls.

**Hop budget:** `HopBudget(max_hops=6)`. On the last hop, a note is appended after the tool
results telling the model to answer now. A note in that position is cache-safe and never
deleted. Going past the cap stops the run with `stop_reason="hop_budget"`.

### 3. Small context, same facts

```mermaid
sequenceDiagram
    participant T as Tool
    participant S as ArtifactStore
    participant M as Model

    T->>S: search_hotels → 30 hotels, ~3,600 tokens
    S->>S: store full payload as artifact://a1b2c3d4e5
    S-->>M: summary (~150 tokens): count, fields,<br/>first 3 items, price min/max, handle
    Note over M: later hops re-read 150 tokens, not 3,600
    M->>S: read_artifact(handle, path="results.7")
    S-->>M: exactly that record
```

```mermaid
flowchart LR
    Q["What's the status of bkg_9f2?"] --> G{EntityGraph<br/>knows bkg_9f2?}
    G -->|yes| D[return the record + linked<br/>trip_77a, htl_012<br/>0 search hops]
    G -->|no| S[search tool] --> O[observe results<br/>index ids + links] --> D2[answer]
```

- `ArtifactStore(max_inline_tokens=400)` offloads anything bigger and registers a
  `read_artifact` tool. **The tool set never changes mid-run**, because that would invalidate
  every cache entry. The summary keeps the fields that usually matter (`id`, `name`, `price`, …)
  and numeric ranges, so the answer still has its facts.
- `EntityGraph` indexes every record with an `*_id` key as tools return them.
  `lookup_or_search()` answers from the graph when the question names a known id.

### 4. Know when something regresses

```mermaid
flowchart LR
    R[rendered request] --> SC[strip cache_control markers]
    SC --> CMP{previous request<br/>still a prefix?}
    CMP -->|yes| OK[✔ cache-safe]
    CMP -->|no| DV["✖ divergence: e.g. system[0]<br/>'Current time: 10:01' → '10:02'"]
    U[response usage] --> N[normalize<br/>Anthropic or OpenAI-style fields]
    N --> HR[HopRecord<br/>input / cache read / cache write /<br/>TTFT / tool ms / prefix hash]
    DV --> HR
    HR --> W{cache reads collapsed<br/>while writing most of the prompt?}
    W -->|yes| WARN[⚠ prefix rewritten upstream]
    HR --> J[(traces/*.jsonl)] --> CLI[hop-trimmer trace]
```

`PrefixGuard` diffs each request against the previous one. In an append-only loop, the
previous request must reappear unchanged as a prefix of the next. The first divergence is the
cache breaker, named down to the field:

```
hop 2: prefix changed at system[0]: '{"text":"Current time: 2026-12-01T10:01:…' -> '…10:02:…'
```

---

## Quickstart: Claude agent loop

```bash
uv add "hop-trimmer[anthropic]"
```

```python
import anthropic
from hop_trimmer import ArtifactStore, EntityGraph, HopBudget, PromptLayout, Trace, TrimmedAgent

layout = PromptLayout(
    model="claude-opus-5-5",
    system=[open("prompts/travel_agent.md").read()],   # frozen: no dates, ids or flags
    tools=[SEARCH_FLIGHTS, SEARCH_HOTELS, GET_WEATHER],  # sorted + canonicalized for you
    pinned=["Never book non-refundable fares over ₹5,000."],
    output_config={"effort": "high"},                    # pinned per route
)
agent = TrimmedAgent(
    anthropic.AsyncAnthropic(),
    layout,
    tools={"search_flights": search_flights, "search_hotels": search_hotels, "get_weather": get_weather},
    budget=HopBudget(max_hops=5),
    store=ArtifactStore(),          # adds read_artifact
    graph=EntityGraph(),
    trace=Trace("traces/live.jsonl"),
)
result = await agent.run("Plan a Goa weekend for two", context="Today is Saturday 6 Dec")
print(result.text, result.hops, result.warnings)
```

Each hop **streams** the response (so TTFT is measured), records `cache_read_input_tokens` /
`cache_creation_input_tokens` / `input_tokens`, and runs the prefix guard. **Server-side refusal
fallbacks are on by default** (`fallbacks="default"`): if the model declines, the API re-runs the
request on a fallback model in the same call. Caches are model-scoped, so that turn won't read
the cache. Pass `fallbacks=None` to turn it off.

## CLI

```bash
hop-trimmer bench [scenario.yaml] [--ablation]   # baseline vs trimmed (and each lever alone)
hop-trimmer trace traces/trimmed.jsonl           # per-hop table: input / cache read / write / TTFT / tools
hop-trimmer audit prompts/system.md --model claude-opus-5-5   # cache-busting patterns in a system prompt
```

## Benchmark

`hop-trimmer bench` runs the same scenario (`src/hop_trimmer/scenarios/travel_hops.yaml`) through:

- **baseline:** a timestamp in the system prompt, one tool per hop, full payloads inline;
- **each lever alone** (`--ablation`);
- **all levers together.**

The requests are real `PromptLayout` renders. The **cache** is simulated with the documented
rules:

- a prefix match over tools → system → messages;
- reads only at earlier breakpoints, within a 20-position lookback;
- writes up to the last breakpoint;
- a model-specific minimum cacheable length.

**Latency and price** come from the scenario's `sim:` block: base TTFT, ms per uncached or
cached token, ms per output token, and the write/read price multipliers. These are
**assumptions**; set them from your own traces. Write your own scenario YAML to model your
agent's tools.

## Limitations

- **The benchmark is a simulation.** It's faithful to the caching rules, but latency is a
  linear model. Measure real runs with `TrimmedAgent` + `Trace` before quoting numbers.
- **Parallelism needs independence.** The DAG only helps when lookups really are independent.
  The model still decides what to call; hop-trimmer makes fan-out cheap and safe, and doesn't
  plan for it.
- **Offloading is a trade-off.** If the summary drops a field the answer needs, the model
  spends a `read_artifact` call to get it. Tune `keep_fields` and `max_inline_tokens`.
- **Token counts are estimates (~4 chars/token)** for budgets and warnings. Billing truth is the
  API's `usage`.
- **The loop is Claude-only.** The core (layout, guard, DAG, memory, telemetry) is
  provider-agnostic, and `normalize_usage` also reads OpenAI-style usage, but the bundled loop
  is for the Claude Messages API.

## Dev

```bash
uv sync --all-extras
uv run pytest -q
```
