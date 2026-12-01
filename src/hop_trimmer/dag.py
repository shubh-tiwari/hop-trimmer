"""Dependency-aware parallel tool execution, hop budgets, and parallel tool_use handling.

A step starts the moment its own dependencies finish (not when a whole "wave" finishes),
bounded by a semaphore and a per-step timeout. Independent lookups that a naive agent would
do one hop at a time collapse into a single fan-out.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

Executor = Callable[[str, dict], Awaitable[Any]]


class DagError(ValueError):
    pass


class HopBudgetExceeded(RuntimeError):
    pass


@dataclass
class ToolStep:
    id: str
    tool: str
    args: dict | Callable[[dict[str, Any]], dict] = field(default_factory=dict)  # callable gets deps' results
    depends_on: list[str] = field(default_factory=list)
    timeout: float | None = None


@dataclass
class StepResult:
    id: str
    ok: bool
    value: Any = None
    error: str | None = None
    started: float = 0.0
    ended: float = 0.0
    skipped: bool = False

    @property
    def ms(self) -> float:
        return (self.ended - self.started) * 1000


@dataclass
class DagResult:
    steps: dict[str, StepResult]
    wall_ms: float
    levels: int                      # depth of the dependency graph = LLM hops if done naively per level
    sequential_ms: float             # what the same steps cost one after another

    def __getitem__(self, key: str) -> Any:
        return self.steps[key].value

    @property
    def ok(self) -> bool:
        return all(s.ok for s in self.steps.values())

    @property
    def values(self) -> dict[str, Any]:
        return {k: s.value for k, s in self.steps.items() if s.ok}


def validate(steps: list[ToolStep]) -> list[list[str]]:
    """Check ids and edges; return topological levels (each level could run in parallel)."""
    ids = [s.id for s in steps]
    if len(ids) != len(set(ids)):
        raise DagError(f"duplicate step ids: {sorted({i for i in ids if ids.count(i) > 1})}")
    known = set(ids)
    for s in steps:
        missing = [d for d in s.depends_on if d not in known]
        if missing:
            raise DagError(f"step {s.id!r} depends on unknown step(s) {missing}")
    remaining = {s.id: set(s.depends_on) for s in steps}
    levels: list[list[str]] = []
    while remaining:
        ready = sorted(i for i, deps in remaining.items() if not deps)
        if not ready:
            raise DagError(f"dependency cycle among {sorted(remaining)}")
        levels.append(ready)
        for i in ready:
            del remaining[i]
        for deps in remaining.values():
            deps.difference_update(ready)
    return levels


async def run_dag(
    steps: list[ToolStep],
    executor: Executor,
    max_concurrency: int = 8,
    default_timeout: float | None = 30.0,
    fail_fast: bool = False,
) -> DagResult:
    levels = validate(steps)
    by_id = {s.id: s for s in steps}
    done: dict[str, asyncio.Event] = {s.id: asyncio.Event() for s in steps}
    results: dict[str, StepResult] = {}
    sem = asyncio.Semaphore(max_concurrency)
    t0 = time.perf_counter()

    async def run(step: ToolStep) -> None:
        try:
            for dep in step.depends_on:
                await done[dep].wait()
            failed = [d for d in step.depends_on if not results[d].ok]
            if failed:
                now = time.perf_counter()
                results[step.id] = StepResult(step.id, False, error=f"skipped: dependency {failed[0]!r} failed",
                                              started=now, ended=now, skipped=True)
                return
            deps = {d: results[d].value for d in step.depends_on}
            args = step.args(deps) if callable(step.args) else step.args
            async with sem:
                started = time.perf_counter()
                try:
                    timeout = step.timeout if step.timeout is not None else default_timeout
                    value = await asyncio.wait_for(executor(step.tool, args), timeout)
                    results[step.id] = StepResult(step.id, True, value, started=started, ended=time.perf_counter())
                except asyncio.TimeoutError:
                    results[step.id] = StepResult(step.id, False, error=f"timed out after {timeout}s",
                                                  started=started, ended=time.perf_counter())
                except Exception as e:  # a failing tool must not take down its siblings
                    results[step.id] = StepResult(step.id, False, error=f"{type(e).__name__}: {e}",
                                                  started=started, ended=time.perf_counter())
            if fail_fast and not results[step.id].ok:
                raise DagError(f"step {step.id!r} failed: {results[step.id].error}")
        finally:
            done[step.id].set()

    await asyncio.gather(*(run(by_id[i]) for level in levels for i in level))
    wall = (time.perf_counter() - t0) * 1000
    return DagResult(results, wall, len(levels), sum(r.ms for r in results.values()))


# --------------------------------------------------------------------------- hop budget


@dataclass
class HopBudget:
    """Caps LLM round-trips per run. `remaining == 1` is the moment to tell the model to answer now."""

    max_hops: int = 6
    used: int = 0

    @property
    def remaining(self) -> int:
        return self.max_hops - self.used

    def spend(self) -> None:
        if self.used >= self.max_hops:
            raise HopBudgetExceeded(f"hop budget of {self.max_hops} exhausted")
        self.used += 1

    def wrap_up_note(self) -> str | None:
        if self.remaining == 1:
            return ("Hop budget: this is your last turn. Do not call more tools; answer now with what you have, "
                    "and say what is missing if anything is.")
        return None


# --------------------------------------------------------------------------- parallel tool_use blocks


def _get(block: Any, key: str) -> Any:
    return block.get(key) if isinstance(block, dict) else getattr(block, key, None)


def _as_content(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)


async def run_tool_uses(
    content: list[Any],
    executor: Executor,
    max_concurrency: int = 8,
    timeout: float | None = 30.0,
    transform: Callable[[str, Any], Any] | None = None,
) -> tuple[dict, DagResult]:
    """Execute every tool_use block from one assistant turn concurrently and return ONE user
    message holding all tool_result blocks, in the original order. (Splitting results across
    messages teaches the model to stop making parallel calls.) Failures become is_error results."""
    uses = [b for b in content if _get(b, "type") == "tool_use"]
    steps = [ToolStep(_get(b, "id"), _get(b, "name"), _get(b, "input") or {}, timeout=timeout) for b in uses]
    dag = await run_dag(steps, executor, max_concurrency=max_concurrency, default_timeout=timeout)
    blocks = []
    for s in steps:
        r = dag.steps[s.id]
        if r.ok:
            value = transform(s.tool, r.value) if transform else r.value
            blocks.append({"type": "tool_result", "tool_use_id": s.id, "content": _as_content(value)})
        else:
            blocks.append({"type": "tool_result", "tool_use_id": s.id, "content": r.error or "failed", "is_error": True})
    return {"role": "user", "content": blocks}, dag
