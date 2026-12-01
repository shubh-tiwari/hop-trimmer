"""Per-hop token, cache and latency records, and the checks that catch regressions."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


def _g(obj: Any, key: str, default: Any = 0) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


@dataclass
class Usage:
    input_tokens: int = 0          # uncached remainder, billed at full price
    cache_read: int = 0            # served from cache
    cache_write: int = 0           # written to cache this request
    output_tokens: int = 0

    @property
    def prompt_tokens(self) -> int:
        return self.input_tokens + self.cache_read + self.cache_write

    @property
    def hit_rate(self) -> float:
        return self.cache_read / self.prompt_tokens if self.prompt_tokens else 0.0


def normalize_usage(usage: Any) -> Usage:
    """Anthropic usage (input_tokens / cache_read_input_tokens / cache_creation_input_tokens), or an
    OpenAI-style dict (prompt_tokens / prompt_tokens_details.cached_tokens), as one shape."""
    if _g(usage, "prompt_tokens", None) is not None and _g(usage, "cache_read_input_tokens", None) is None:
        cached = _g(_g(usage, "prompt_tokens_details", None), "cached_tokens", 0) or 0
        prompt = _g(usage, "prompt_tokens", 0) or 0
        return Usage(prompt - cached, cached, 0, _g(usage, "completion_tokens", 0) or 0)
    return Usage(
        _g(usage, "input_tokens", 0) or 0,
        _g(usage, "cache_read_input_tokens", 0) or 0,
        _g(usage, "cache_creation_input_tokens", 0) or 0,
        _g(usage, "output_tokens", 0) or 0,
    )


@dataclass
class HopRecord:
    run: str
    hop: int
    usage: Usage
    ttft_ms: float | None = None
    latency_ms: float | None = None
    tool_calls: int = 0
    tool_ms: float = 0.0
    prefix_hash: str = ""
    prefix_break: str | None = None     # PrefixGuard divergence, if any
    stop_reason: str | None = None
    notes: list[str] = field(default_factory=list)


class Trace:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else None
        self.hops: list[HopRecord] = []

    def add(self, rec: HopRecord) -> list[str]:
        """Record a hop; return warnings about it."""
        warnings = []
        prev = next((h for h in reversed(self.hops) if h.run == rec.run), None)
        u = rec.usage
        if rec.prefix_break:
            warnings.append(f"hop {rec.hop}: {rec.prefix_break}")
        if prev and prev.prefix_hash and rec.prefix_hash and prev.prefix_hash != rec.prefix_hash:
            warnings.append(f"hop {rec.hop}: cacheable head changed ({prev.prefix_hash} -> {rec.prefix_hash})")
        if prev and u.prompt_tokens > 2000 and u.cache_read < 0.5 * prev.usage.prompt_tokens and u.cache_write > 0.5 * u.prompt_tokens:
            warnings.append(f"hop {rec.hop}: cache reads collapsed ({prev.usage.cache_read} -> {u.cache_read}) while "
                            f"writing {u.cache_write} tokens: the prefix was rewritten upstream of the breakpoint")
        rec.notes += warnings
        self.hops.append(rec)
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a") as f:
                d = asdict(rec)
                f.write(json.dumps(d) + "\n")
        return warnings

    @classmethod
    def load(cls, path: str | Path) -> Trace:
        t = cls()
        for line in Path(path).read_text().splitlines():
            d = json.loads(line)
            d["usage"] = Usage(**d["usage"])
            t.hops.append(HopRecord(**d))
        return t

    def summary(self) -> dict[str, dict]:
        out: dict[str, dict] = {}
        for h in self.hops:
            s = out.setdefault(h.run, {"hops": 0, "prompt_tokens": 0, "cache_read": 0, "cache_write": 0,
                                        "input_tokens": 0, "output_tokens": 0, "ttft_ms": 0.0, "latency_ms": 0.0,
                                        "tool_calls": 0, "prefix_breaks": 0})
            s["hops"] += 1
            s["prompt_tokens"] += h.usage.prompt_tokens
            s["cache_read"] += h.usage.cache_read
            s["cache_write"] += h.usage.cache_write
            s["input_tokens"] += h.usage.input_tokens
            s["output_tokens"] += h.usage.output_tokens
            s["ttft_ms"] += h.ttft_ms or 0
            s["latency_ms"] += (h.latency_ms or 0) + h.tool_ms
            s["tool_calls"] += h.tool_calls
            s["prefix_breaks"] += 1 if (h.prefix_break or any("head changed" in n for n in h.notes)) else 0
        for s in out.values():
            s["hit_rate"] = s["cache_read"] / s["prompt_tokens"] if s["prompt_tokens"] else 0.0
        return out
