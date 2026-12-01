"""A trimmed agent loop on the Claude Messages API (needs the `anthropic` extra).

Per hop: render a cache-safe request -> guard it against prefix breaks -> stream (TTFT) ->
run every tool_use block concurrently -> return all results in ONE user message ->
offload big payloads behind handles -> record telemetry. The tool set is fixed for the
whole run (changing tools invalidates every cache entry), so read_artifact is registered
up front when an ArtifactStore is used.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from .dag import HopBudget, HopBudgetExceeded, run_tool_uses
from .memory import READ_ARTIFACT_TOOL, ArtifactStore, EntityGraph
from .prefix import PrefixGuard, PromptLayout, positions
from .telemetry import HopRecord, Trace, normalize_usage

Tool = Callable[[dict], Awaitable[Any]]
FALLBACK_BETA = "server-side-fallback-2026-07-01"


@dataclass
class AgentResult:
    text: str
    stop_reason: str
    hops: int
    messages: list[dict]
    warnings: list[str] = field(default_factory=list)
    stop_details: Any = None


def _dump(block: Any) -> dict:
    return block if isinstance(block, dict) else block.model_dump(exclude_none=True)


class TrimmedAgent:
    def __init__(
        self,
        client: Any,                              # anthropic.AsyncAnthropic()
        layout: PromptLayout,
        tools: dict[str, Tool],
        budget: HopBudget | None = None,
        store: ArtifactStore | None = None,
        graph: EntityGraph | None = None,
        trace: Trace | None = None,
        max_concurrency: int = 8,
        tool_timeout: float = 30.0,
        fallbacks: str | list | None = "default",  # server-side refusal fallback; None to disable
    ):
        self.client = client
        self.layout = layout
        self.tools = dict(tools)
        self.budget = budget or HopBudget()
        self.store = store
        self.graph = graph
        self.trace = trace or Trace()
        self.max_concurrency = max_concurrency
        self.tool_timeout = tool_timeout
        self.fallbacks = fallbacks
        self.guard = PrefixGuard()
        if store is not None:
            if all(t["name"] != "read_artifact" for t in layout.tools):
                layout.tools.append(READ_ARTIFACT_TOOL)
            self.tools["read_artifact"] = store.tool
        missing = {t["name"] for t in layout.tools} - set(self.tools)
        if missing:
            raise ValueError(f"no implementation for tool(s): {sorted(missing)}")
        self.issues = layout.audit()

    async def _exec(self, name: str, args: dict) -> Any:
        result = await self.tools[name](args)
        if self.graph is not None:
            self.graph.observe(result)
        return result

    def _transform(self, name: str, value: Any) -> Any:
        if self.store is None or name == "read_artifact":
            return value
        return self.store.offload(name, value)

    async def _call(self, req: dict) -> tuple[Any, float | None, float]:
        kwargs = dict(req)
        if self.fallbacks is not None:
            kwargs["betas"] = [FALLBACK_BETA]
            kwargs["fallbacks"] = self.fallbacks
        t0 = time.perf_counter()
        ttft = None
        async with self.client.beta.messages.stream(**kwargs) as stream:
            async for _event in stream:
                if ttft is None:
                    ttft = (time.perf_counter() - t0) * 1000
            message = await stream.get_final_message()
        return message, ttft, (time.perf_counter() - t0) * 1000

    async def run(self, user_text: str, context: str | None = None, messages: list[dict] | None = None) -> AgentResult:
        run_id = uuid.uuid4().hex[:8]
        messages = list(messages or []) + [{"role": "user", "content": [{"type": "text", "text": user_text}]}]
        if context:
            messages.append(self.layout.context_message(context))
        warnings = list(self.issues)
        prev_positions = None
        while True:
            try:
                self.budget.spend()
            except HopBudgetExceeded as e:
                return AgentResult("", "hop_budget", self.budget.used, messages, warnings + [str(e)])
            req = self.layout.render(messages, prev_positions)
            divergence = self.guard.check(req)
            message, ttft, latency = await self._call(req)
            prev_positions = len(positions(req["messages"]))
            messages.append({"role": "assistant", "content": [_dump(b) for b in message.content]})
            rec = HopRecord(run_id, self.budget.used, normalize_usage(message.usage), ttft, latency,
                            prefix_hash=self.layout.prefix_hash(), prefix_break=str(divergence) if divergence else None,
                            stop_reason=message.stop_reason)

            if message.stop_reason == "tool_use":
                result_msg, dag = await run_tool_uses(message.content, self._exec, self.max_concurrency,
                                                      self.tool_timeout, self._transform)
                note = self.budget.wrap_up_note()
                if note:  # appended after the tool_results: cache-safe, never deleted
                    result_msg["content"].append({"type": "text", "text": note})
                messages.append(result_msg)
                rec.tool_calls, rec.tool_ms = len(dag.steps), dag.wall_ms
                warnings += self.trace.add(rec)
                continue
            warnings += self.trace.add(rec)
            if message.stop_reason == "pause_turn":
                continue
            text = "".join(b.text for b in message.content if getattr(b, "type", None) == "text")
            return AgentResult(text, message.stop_reason, self.budget.used, messages, warnings,
                               getattr(message, "stop_details", None))
