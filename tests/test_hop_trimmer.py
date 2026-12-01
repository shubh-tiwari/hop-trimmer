import asyncio
import json
import time
from types import SimpleNamespace as NS

import pytest

from hop_trimmer.dag import DagError, HopBudget, HopBudgetExceeded, ToolStep, run_dag, run_tool_uses, validate
from hop_trimmer.memory import READ_ARTIFACT_TOOL, ArtifactStore, EntityGraph
from hop_trimmer.prefix import PrefixGuard, PromptLayout, positions, strip_cache_control
from hop_trimmer.telemetry import HopRecord, Trace, Usage, normalize_usage

TOOL_A = {"name": "b_tool", "description": "B", "input_schema": {"type": "object", "properties": {"q": {"type": "string"}}}}
TOOL_B = {"input_schema": {"properties": {"x": {"type": "string"}}, "type": "object"}, "name": "a_tool", "description": "A"}


def run(coro):
    return asyncio.run(coro)


# ------------------------------------------------------------------ prefix layout


def test_head_is_deterministic_and_sorted():
    l1 = PromptLayout(system=["rules"], tools=[TOOL_A, TOOL_B])
    l2 = PromptLayout(system=["rules"], tools=[TOOL_B, TOOL_A])
    h = l1.head()
    assert [t["name"] for t in h["tools"]] == ["a_tool", "b_tool"]
    assert l1.prefix_hash() == l2.prefix_hash()
    assert h["system"][-1]["cache_control"] == {"type": "ephemeral"}


def test_pins_effort_and_ttl_are_part_of_the_head():
    a = PromptLayout(system=["s"], pinned=["Never book non-refundable"], output_config={"effort": "high"}, ttl="1h")
    h = a.head()
    assert "Never book non-refundable" in h["system"][-1]["text"]
    assert h["system"][-1]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert a.prefix_hash() != PromptLayout(system=["s"], pinned=["Never book non-refundable"]).prefix_hash()


def test_render_uses_auto_tail_cache_and_never_mutates_input():
    layout = PromptLayout(system=["s"])
    msgs = [{"role": "user", "content": "hi"}]
    req = layout.render(msgs)
    assert req["cache_control"] == {"type": "ephemeral"}
    assert req["messages"][0]["content"] == [{"type": "text", "text": "hi"}]
    assert msgs == [{"role": "user", "content": "hi"}]


def test_positions_collapse_parallel_runs():
    msgs = [{"role": "assistant", "content": [{"type": "text", "text": "x"}] +
             [{"type": "tool_use", "id": str(i), "name": "t", "input": {}} for i in range(30)]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": str(i), "content": "r"} for i in range(30)]}]
    assert len(positions(msgs)) == 3


def test_intermediate_breakpoints_for_long_hops():
    layout = PromptLayout(system=["s"])
    msgs = [{"role": "user", "content": "go"}] + [
        {"role": "assistant" if i % 2 else "user", "content": [{"type": "text", "text": f"m{i}"}]} for i in range(1, 50)]
    req = layout.render(msgs, previous_positions=1)
    marked = sum("cache_control" in b for m in req["messages"] for b in m["content"])
    assert marked == 2  # system + automatic tail + 2 intermediates = the 4-breakpoint maximum
    assert layout.render(msgs, previous_positions=40)["messages"] == strip_cache_control(req["messages"])


def test_audit_finds_silent_invalidators():
    layout = PromptLayout(system=["Current time: 2026-12-01T10:00:00Z. Request id 3f2b8c1e-1a2b-4c3d-8e9f-0a1b2c3d4e5f"])
    issues = " ".join(layout.audit())
    assert "ISO timestamp" in issues and "UUID" in issues and "only caches prefixes of 512+" in issues
    big = PromptLayout(system=["You are a helpful agent. " * 400])
    assert big.audit() == []


def test_context_message_goes_after_history():
    assert PromptLayout(model="claude-opus-5-5").context_message("now: 10:01")["role"] == "system"
    assert PromptLayout(model="claude-sonnet-5").context_message("x")["role"] == "user"


def test_prefix_guard_finds_first_divergence():
    g = PrefixGuard()
    layout = PromptLayout(system=["s"], tools=[TOOL_A])
    m1 = [{"role": "user", "content": "q"}]
    assert g.check(layout.render(m1)) is None
    m2 = m1 + [{"role": "assistant", "content": "a"}, {"role": "user", "content": "q2"}]
    assert g.check(layout.render(m2)) is None  # append-only: fine, moving markers ignored
    m3 = [{"role": "user", "content": "q EDITED"}] + m2[1:]
    d = g.check(layout.render(m3))
    assert d.where == "messages[0]"
    g.check(layout.render(m3))
    layout.system = ["s v2"]
    assert g.check(layout.render(m3)).where == "system[0]"


# ------------------------------------------------------------------ DAG


def test_validate_levels_and_errors():
    steps = [ToolStep("a", "t"), ToolStep("b", "t"), ToolStep("c", "t", depends_on=["a", "b"])]
    assert validate(steps) == [["a", "b"], ["c"]]
    with pytest.raises(DagError, match="unknown"):
        validate([ToolStep("a", "t", depends_on=["zzz"])])
    with pytest.raises(DagError, match="cycle"):
        validate([ToolStep("a", "t", depends_on=["b"]), ToolStep("b", "t", depends_on=["a"])])
    with pytest.raises(DagError, match="duplicate"):
        validate([ToolStep("a", "t"), ToolStep("a", "t")])


def test_independent_steps_run_concurrently_and_dependents_get_results():
    async def ex(tool, args):
        await asyncio.sleep(0.1)
        return {"tool": tool, **args}

    steps = [ToolStep("flights", "search_flights", {"to": "GOI"}),
             ToolStep("hotels", "search_hotels", {"city": "Goa"}),
             ToolStep("plan", "build", lambda deps: {"got": sorted(deps)}, depends_on=["flights", "hotels"])]
    res = run(run_dag(steps, ex))
    assert res.ok and res["plan"]["got"] == ["flights", "hotels"]
    assert res.wall_ms < 280 and res.sequential_ms >= 290 and res.levels == 2


def test_concurrency_limit():
    live, peak = 0, 0

    async def ex(tool, args):
        nonlocal live, peak
        live += 1
        peak = max(peak, live)
        await asyncio.sleep(0.02)
        live -= 1

    run(run_dag([ToolStep(str(i), "t") for i in range(10)], ex, max_concurrency=3))
    assert peak == 3


def test_failures_timeouts_and_skips():
    async def ex(tool, args):
        if tool == "boom":
            raise RuntimeError("api down")
        if tool == "slow":
            await asyncio.sleep(1)
        return "ok"

    steps = [ToolStep("a", "boom"), ToolStep("b", "slow", timeout=0.05), ToolStep("c", "fine"),
             ToolStep("d", "fine", depends_on=["a"])]
    res = run(run_dag(steps, ex))
    assert res.steps["a"].error == "RuntimeError: api down"
    assert "timed out" in res.steps["b"].error
    assert res.steps["c"].ok and res.steps["d"].skipped


def test_run_tool_uses_returns_one_message_in_order():
    content = [NS(type="text", text="calling"),
               NS(type="tool_use", id="t1", name="slow", input={}),
               NS(type="tool_use", id="t2", name="fast", input={}),
               NS(type="tool_use", id="t3", name="bad", input={})]

    async def ex(name, args):
        if name == "bad":
            raise ValueError("nope")
        await asyncio.sleep(0.05 if name == "slow" else 0)
        return {"from": name}

    msg, dag = run(run_tool_uses(content, ex))
    assert msg["role"] == "user" and [b["tool_use_id"] for b in msg["content"]] == ["t1", "t2", "t3"]
    assert json.loads(msg["content"][0]["content"]) == {"from": "slow"}
    assert msg["content"][2]["is_error"] is True


def test_hop_budget():
    b = HopBudget(2)
    b.spend()
    assert b.wrap_up_note() is not None
    b.spend()
    with pytest.raises(HopBudgetExceeded):
        b.spend()


# ------------------------------------------------------------------ memory


def big_payload(n=50):
    return {"results": [{"id": f"htl_{i:03d}", "name": f"Hotel {i}", "price": 2000 + i * 37, "notes": "x " * 60} for i in range(n)]}


def test_offload_small_payloads_pass_through():
    store = ArtifactStore()
    assert store.offload("t", {"temp": 31}) == {"temp": 31}
    assert not store.artifacts


def test_offload_summary_and_read_back():
    store = ArtifactStore()
    summary = store.offload("search_hotels", big_payload())
    assert isinstance(summary, str) and "artifact://" in summary and "50 items under 'results'" in summary
    assert "price: min 2000, max 3813" in summary
    assert len(summary) < len(json.dumps(big_payload())) / 10
    handle = summary.split("artifact://")[1][:10]
    assert run(store.tool({"handle": f"artifact://{handle}", "path": "results.3"}))["id"] == "htl_003"
    assert len(store.read(handle, "results", offset=10, limit=5)) == 5
    with pytest.raises(KeyError):
        store.read("artifact://0000000000")


def test_read_artifact_tool_schema_is_strict_friendly():
    assert READ_ARTIFACT_TOOL["input_schema"]["additionalProperties"] is False


def test_entity_graph_resolves_known_ids_without_search():
    g = EntityGraph()
    g.observe({"booking": {"id": "bkg_9f2", "trip_id": "trip_77a", "hotel_id": "htl_012", "status": "confirmed"}})
    g.observe({"id": "trip_77a", "city": "Goa", "dates": "Dec 5-7"})
    hits = g.resolve("what's the status of bkg_9f2?")
    assert set(hits) == {"bkg_9f2", "trip_77a"}
    calls = []

    async def search(q):
        calls.append(q)
        return [{"id": "trip_new", "city": "Pune"}]

    src, _ = run(g.lookup_or_search("details for trip_77a", search))
    assert src == "graph" and not calls
    src, _ = run(g.lookup_or_search("trips to Pune", search))
    assert src == "search" and "trip_new" in g.records


# ------------------------------------------------------------------ telemetry


def test_normalize_usage_both_shapes():
    a = normalize_usage(NS(input_tokens=50, cache_read_input_tokens=900, cache_creation_input_tokens=100, output_tokens=20))
    assert (a.prompt_tokens, a.hit_rate) == (1050, 900 / 1050)
    o = normalize_usage({"prompt_tokens": 1000, "prompt_tokens_details": {"cached_tokens": 800}, "completion_tokens": 5})
    assert (o.input_tokens, o.cache_read) == (200, 800)


def test_trace_flags_collapsed_cache_and_roundtrips(tmp_path):
    t = Trace(tmp_path / "t.jsonl")
    assert t.add(HopRecord("r", 1, Usage(100, 0, 5000, 10), prefix_hash="aaa")) == []
    w = t.add(HopRecord("r", 2, Usage(100, 0, 5600, 10), prefix_hash="bbb"))
    assert any("head changed" in x for x in w) and any("collapsed" in x for x in w)
    loaded = Trace.load(tmp_path / "t.jsonl")
    assert loaded.summary()["r"]["hops"] == 2 and loaded.summary()["r"]["prefix_breaks"] == 1


# ------------------------------------------------------------------ bench


def test_bench_ablation_is_consistent(tmp_path):
    from hop_trimmer.bench import compare

    reports, _ = compare(None, tmp_path)
    s = {r.label: (r, r.trace.summary()[r.label]) for r in reports}
    base, trim = s["baseline"], s["trimmed"]
    assert trim[1]["hops"] < base[1]["hops"] and trim[0].wall_ms < base[0].wall_ms
    assert base[1]["prefix_breaks"] > 0 and trim[1]["prefix_breaks"] == 0
    assert trim[1]["hit_rate"] > 0.5 and base[1]["hit_rate"] == 0
    assert s["stable prefix only"][1]["hit_rate"] > 0.5
    assert s["parallel DAG only"][1]["hops"] == trim[1]["hops"]
    assert all(r.facts_found == r.facts_total for r, _ in s.values())
    assert (tmp_path / "trimmed.jsonl").exists()


# ------------------------------------------------------------------ Claude loop (fake streaming client)


class FakeStream:
    def __init__(self, message):
        self.message = message

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    def __aiter__(self):
        async def gen():
            yield NS(type="message_start")
            yield NS(type="content_block_delta")
        return gen()

    async def get_final_message(self):
        return self.message


class FakeClient:
    def __init__(self, script):
        self.script, self.calls = list(script), []
        self.beta = NS(messages=NS(stream=self._stream))

    def _stream(self, **kwargs):
        self.calls.append(kwargs)
        return FakeStream(self.script.pop(0))


def tool_use(id_, name, inp):
    return NS(type="tool_use", id=id_, name=name, input=inp, model_dump=lambda **k: {"type": "tool_use", "id": id_, "name": name, "input": inp})


def text(t):
    return NS(type="text", text=t, model_dump=lambda **k: {"type": "text", "text": t})


def usage(i, r, w, o):
    return NS(input_tokens=i, cache_read_input_tokens=r, cache_creation_input_tokens=w, output_tokens=o)


def test_trimmed_agent_loop_end_to_end():
    from hop_trimmer.loop import FALLBACK_BETA, TrimmedAgent

    script = [
        NS(stop_reason="tool_use", usage=usage(20, 0, 4000, 50),
           content=[text("Looking up both."), tool_use("t1", "search_hotels", {"city": "Goa"}),
                    tool_use("t2", "get_weather", {"city": "Goa"})]),
        NS(stop_reason="end_turn", usage=usage(30, 4000, 600, 200), content=[text("Book htl_000 at ₹2000.")]),
    ]
    client = FakeClient(script)

    async def hotels(args):
        await asyncio.sleep(0.05)
        return big_payload()

    async def weather(args):
        await asyncio.sleep(0.05)
        return {"forecast": "sunny"}

    tools = [{"name": "search_hotels", "description": "h", "input_schema": {"type": "object"}},
             {"name": "get_weather", "description": "w", "input_schema": {"type": "object"}}]
    layout = PromptLayout(system=["You plan trips. " * 300], tools=tools)
    agent = TrimmedAgent(client, layout, {"search_hotels": hotels, "get_weather": weather},
                         budget=HopBudget(4), store=ArtifactStore(), graph=EntityGraph())
    t0 = time.perf_counter()
    res = run(agent.run("Plan Goa", context="Today is Saturday"))
    assert time.perf_counter() - t0 < 0.09  # both tools ran in parallel
    assert res.text == "Book htl_000 at ₹2000." and res.hops == 2 and res.stop_reason == "end_turn"

    first, second = client.calls
    assert first["betas"] == [FALLBACK_BETA] and first["fallbacks"] == "default"
    assert [t["name"] for t in first["tools"]] == ["get_weather", "read_artifact", "search_hotels"]
    assert first["tools"] == second["tools"] and first["system"] == second["system"]
    assert first["messages"][1]["role"] == "system"  # dynamic context after the user turn, not in the head
    results = second["messages"][-1]
    assert results["role"] == "user" and [b["tool_use_id"] for b in results["content"]] == ["t1", "t2"]
    assert "artifact://" in results["content"][0]["content"]  # 50 hotels offloaded behind a handle
    assert "htl_003" in agent.graph.records
    assert [h.prefix_break for h in agent.trace.hops] == [None, None]
    assert agent.trace.summary()[agent.trace.hops[0].run]["hit_rate"] > 0.4


def test_budget_wrap_up_and_exhaustion():
    from hop_trimmer.loop import TrimmedAgent

    loop_forever = [NS(stop_reason="tool_use", usage=usage(10, 0, 0, 5), content=[tool_use(f"t{i}", "ping", {})])
                    for i in range(5)]
    client = FakeClient(loop_forever)

    async def ping(args):
        return "pong"

    layout = PromptLayout(system=["s"], tools=[{"name": "ping", "description": "p", "input_schema": {"type": "object"}}])
    agent = TrimmedAgent(client, layout, {"ping": ping}, budget=HopBudget(2), fallbacks=None)
    res = run(agent.run("go"))
    assert res.stop_reason == "hop_budget" and len(client.calls) == 2
    assert "betas" not in client.calls[0]
    assert "last turn" in client.calls[1]["messages"][-1]["content"][-1]["text"]


def test_missing_tool_implementation_is_rejected():
    from hop_trimmer.loop import TrimmedAgent

    layout = PromptLayout(tools=[{"name": "x", "description": "", "input_schema": {"type": "object"}}])
    with pytest.raises(ValueError, match="no implementation"):
        TrimmedAgent(FakeClient([]), layout, {})
