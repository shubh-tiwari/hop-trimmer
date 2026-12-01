"""Baseline vs trimmed on the same scenario, through a deterministic prefix-cache simulator.

The simulator applies the documented caching rules to the *actual rendered requests*:
prefix match over tools -> system -> messages, reads only at earlier breakpoint positions
within a 20-position lookback, writes up to the last breakpoint, a model-specific minimum
cacheable length. Latency and price come from the scenario's `sim:` block, which are
assumptions: tune them to your own measurements. Real runs record the same HopRecord shape
via TrimmedAgent, so `hop-trimmer trace` reads both.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any

import yaml

from .dag import ToolStep, run_tool_uses, validate
from .memory import ArtifactStore
from .prefix import LOOKBACK, MIN_CACHEABLE, PrefixGuard, PromptLayout, canonical, estimate_tokens, positions, strip_cache_control
from .telemetry import HopRecord, Trace, Usage

DEFAULT_SCENARIO = "travel_hops.yaml"


def load_scenario(path: str | None) -> dict:
    if path is None:
        return yaml.safe_load(resources.files("hop_trimmer.scenarios").joinpath(DEFAULT_SCENARIO).read_text())
    return yaml.safe_load(Path(path).read_text())


# --------------------------------------------------------------------------- cache simulator


@dataclass
class SimProvider:
    model: str
    sim: dict
    cache: set[str] = field(default_factory=set)

    @staticmethod
    def segments(req: dict) -> list[tuple[dict, bool]]:
        """Rendered order with breakpoint flags: tools, system blocks, message blocks."""
        segs: list[tuple[dict, bool]] = [({"tool": t}, False) for t in req.get("tools", [])]
        segs += [({"system": b}, "cache_control" in b) for b in req.get("system", [])]
        for m in req.get("messages", []):
            content = m["content"] if isinstance(m["content"], list) else [{"type": "text", "text": m["content"]}]
            segs += [({"role": m["role"], "block": b}, "cache_control" in b) for b in content]
        if req.get("cache_control") and segs:  # automatic caching marks the last block
            segs[-1] = (segs[-1][0], True)
        return segs

    def call(self, req: dict, output_tokens: int) -> tuple[Usage, float]:
        segs = self.segments(req)
        hashes, cum, h, total = [], [], hashlib.sha256(canonical({"model": req["model"]}).encode()), 0
        for seg, _ in segs:
            h = h.copy()
            h.update(canonical(strip_cache_control(seg)).encode())
            hashes.append(h.hexdigest())
            total += estimate_tokens(strip_cache_control(seg))
            cum.append(total)
        bps = [i for i, (_, bp) in enumerate(segs) if bp]
        read = 0
        for b in bps:
            for j in range(b, max(b - LOOKBACK, 0) - 1, -1):
                if hashes[j] in self.cache:
                    read = max(read, cum[j])
                    break
        write = 0
        minimum = MIN_CACHEABLE.get(self.model, 1024)
        cacheable = [b for b in bps if cum[b] >= minimum]
        if cacheable and cum[cacheable[-1]] > read:
            write = cum[cacheable[-1]] - read
        self.cache.update(hashes[b] for b in cacheable)
        usage = Usage(total - read - write, read, write, output_tokens)
        s = self.sim
        ttft = s["base_ttft_ms"] + (total - read) * s["ms_per_uncached_token"] + read * s["ms_per_cached_token"]
        return usage, ttft

    def cost(self, u: Usage) -> float:
        s = self.sim
        return u.input_tokens * s["price_input"] + u.cache_write * s["price_cache_write"] + u.cache_read * s["price_cache_read"]


# --------------------------------------------------------------------------- synthetic world


def _rand(seed: str, lo: int, hi: int) -> int:
    return lo + int(hashlib.sha256(seed.encode()).hexdigest(), 16) % (hi - lo + 1)


def payload(tool: dict) -> dict:
    name, n, per = tool["name"], tool["items"], tool["item_tokens"]
    prefix = name.split("_")[-1][:3]
    items = []
    for i in range(n):
        filler = " ".join(f"detail{_rand(f'{name}{i}{k}', 100, 999)}" for k in range(max(1, per // 3)))
        items.append({"id": f"{prefix}_{i:03d}", "name": f"{name.replace('_', ' ')} option {i}",
                      "price": _rand(f"{name}{i}", 1500, 15000), "notes": filler})
    return {"results": items}


def fact(tool: dict) -> str:
    """The detail the final answer needs from this tool (here: its cheapest price)."""
    return str(min(it["price"] for it in payload(tool)["results"]))


def tool_schema(tool: dict) -> dict:
    return {"name": tool["name"], "description": f"{tool['name'].replace('_', ' ')}. " + "Returns JSON results. " * 20,
            "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}


def system_text(scn: dict) -> str:
    words = scn["system_tokens"] * 4 // 9
    return "You are a travel-planning agent. Follow the house rules. " + " ".join(
        f"rule{_rand(str(i), 1000, 9999)}" for i in range(words))


# --------------------------------------------------------------------------- the two agents


@dataclass
class RunReport:
    label: str
    trace: Trace
    wall_ms: float = 0.0
    cost: float = 0.0
    facts_found: int = 0
    facts_total: int = 0


async def _executor_for(scn: dict):
    latency = {t["name"]: t["latency_ms"] for t in scn["tools"]}

    async def ex(name: str, args: dict) -> Any:
        return payload(next(t for t in scn["tools"] if t["name"] == name))
    return ex, latency


def _assistant(text_tokens: int, uses: list[tuple[str, str]]) -> dict:
    blocks: list[dict] = [{"type": "text", "text": "Plan: " + "step " * max(1, text_tokens - 2)}]
    blocks += [{"type": "tool_use", "id": f"toolu_{tid}", "name": name, "input": {"query": "Goa weekend"}} for tid, name in uses]
    return {"role": "assistant", "content": blocks}


VARIANTS = {
    # label: (stable prefix, parallel DAG, offload payloads)
    "baseline": (False, False, False),
    "stable prefix only": (True, False, False),
    "parallel DAG only": (False, True, False),
    "offloading only": (False, False, True),
    "trimmed": (True, True, True),
}


async def run_agent(scn: dict, label: str, trace_path: Path | None) -> RunReport:
    sim = SimProvider(scn["model"], scn["sim"])
    tools = scn["tools"]
    ex, latency = await _executor_for(scn)
    stable, parallel, offload = VARIANTS[label]
    store = ArtifactStore() if offload else None
    base_tools = [tool_schema(t) for t in tools]
    layout = PromptLayout(scn["model"], [system_text(scn)], base_tools, auto_cache_tail=True)
    if parallel:
        levels = validate([ToolStep(t["name"], t["name"], depends_on=t.get("depends_on", [])) for t in tools])
        plan = [list(level) for level in levels]
    else:
        plan = [[t["name"]] for t in tools]  # one lookup per LLM round-trip, in listed order
    trace = Trace(trace_path)
    report = RunReport(label, trace)
    guard = PrefixGuard()
    messages: list[dict] = [{"role": "user", "content": [{"type": "text", "text": scn["question"]}]}]
    prev_positions = None

    for hop, names in enumerate(plan + [None], start=1):
        if stable:
            req = layout.render(messages, prev_positions)
            prefix_hash = layout.prefix_hash()
        else:
            # The common anti-pattern: a timestamp in the system prompt, tools in registry order.
            sys_text = f"Current time: 2026-12-01T10:{hop:02d}:00Z\n" + system_text(scn)
            req = {"model": scn["model"], "max_tokens": 64000, "tools": base_tools,
                   "system": [{"type": "text", "text": sys_text, "cache_control": {"type": "ephemeral"}}],
                   "messages": json.loads(json.dumps(messages)), "cache_control": {"type": "ephemeral"}}
            prefix_hash = hashlib.sha256(sys_text.encode()).hexdigest()[:16]
        divergence = guard.check(req)
        out_tokens = scn["final_answer_tokens"] if names is None else scn["output_tokens_per_hop"]
        usage, ttft = sim.call(req, out_tokens)
        gen_ms = out_tokens * scn["sim"]["ms_per_output_token"]
        rec = HopRecord(label, hop, usage, round(ttft, 1), round(gen_ms, 1), prefix_hash=prefix_hash,
                        prefix_break=str(divergence) if divergence else None,
                        stop_reason="end_turn" if names is None else "tool_use")
        report.cost += sim.cost(usage)
        report.wall_ms += ttft + gen_ms
        if names is None:
            trace.add(rec)
            break
        prev_positions = len(positions(req["messages"]))
        assistant = _assistant(scn["output_tokens_per_hop"], [(f"{hop}{i}", n) for i, n in enumerate(names)])
        messages.append(assistant)
        result_msg, dag = await run_tool_uses(assistant["content"], ex,
                                              transform=(lambda name, v: store.offload(name, v)) if store else None)
        messages.append(result_msg)
        rec.tool_calls = len(names)
        rec.tool_ms = max(latency[n] for n in names)  # parallel within a hop
        report.wall_ms += rec.tool_ms
        trace.add(rec)

    context = canonical(messages)
    report.facts_total = len(tools)
    report.facts_found = sum(fact(t) in context for t in tools)
    return report


def compare(scenario: str | None = None, out: str | Path | None = "traces",
            labels: list[str] | None = None) -> tuple[list[RunReport], dict]:
    scn = load_scenario(scenario)
    out_dir = Path(out) if out else None
    reports = []
    for label in labels or list(VARIANTS):
        path = out_dir / f"{label.replace(' ', '_')}.jsonl" if out_dir else None
        if path:
            out_dir.mkdir(parents=True, exist_ok=True)
            path.unlink(missing_ok=True)
        reports.append(asyncio.run(run_agent(scn, label, path)))
    return reports, scn
