"""Cache-safe prompt layout and a guard that catches prefix breaks between hops.

Prompt caching is a prefix match: render order is tools -> system -> messages, and a single
byte change at position N invalidates every cache entry after N. So:

  head  = tools (sorted, canonical JSON) + frozen system blocks + pinned invariants  -> breakpoint
  tail  = messages, append-only; dynamic context goes here, never into the head
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any

# Minimum cacheable prefix (tokens). Shorter prefixes silently don't cache.
MIN_CACHEABLE = {
    "claude-opus-5-5": 512, "claude-opus-5": 512, "claude-fable-5-2": 512, "claude-fable-5-1": 512,
    "claude-fable-5": 512, "claude-sonnet-5-5": 512, "claude-haiku-5-5": 512,
    "claude-opus-4-8": 1024, "claude-sonnet-5": 1024, "claude-sonnet-4-6": 1024,
    "claude-opus-4-7": 2048,
    "claude-opus-4-6": 4096, "claude-haiku-4-5": 4096,
}
# Models that accept {"role": "system"} messages mid-conversation (cache-safe dynamic context).
MID_CONVERSATION_SYSTEM = {
    "claude-opus-5-5", "claude-opus-5", "claude-opus-4-8", "claude-fable-5", "claude-fable-5-1",
    "claude-fable-5-2", "claude-sonnet-5-5", "claude-haiku-5-5",
}
MAX_BREAKPOINTS = 4
LOOKBACK = 20          # a breakpoint walks back at most 20 positions to find the previous entry
LOOKBACK_STEP = 15     # so place intermediate breakpoints at most every 15 positions

# Silent invalidators: values that change per request and must never sit in the head.
VOLATILE = [
    (re.compile(r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}"), "an ISO timestamp"),
    (re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\s*(?:am|pm|AM|PM|UTC|IST)?\b"), "a clock time"),
    (re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.I), "a UUID"),
    (re.compile(r"\b1[6-9]\d{8}\b"), "a unix timestamp"),
    (re.compile(r"(?i)\b(?:today is|current (?:date|time)|as of now|request[ _-]?id)\b"), "per-request wording"),
]


def canonical(obj: Any) -> str:
    """Byte-stable serialization: sorted keys, fixed separators."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def estimate_tokens(obj: Any) -> int:
    """~4 chars/token. Good enough for budgets and warnings; use count_tokens for billing truth."""
    text = obj if isinstance(obj, str) else canonical(obj)
    return max(1, len(text) // 4)


def strip_cache_control(obj: Any) -> Any:
    """Moving cache_control markers are not invalidators; remove them before comparing payloads."""
    if isinstance(obj, dict):
        return {k: strip_cache_control(v) for k, v in obj.items() if k != "cache_control"}
    if isinstance(obj, list):
        return [strip_cache_control(v) for v in obj]
    return obj


def _blocks(content: Any) -> list[dict]:
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    return [b if isinstance(b, dict) else (b.model_dump(exclude_none=True) if hasattr(b, "model_dump") else dict(b)) for b in content]


def positions(messages: list[dict]) -> list[tuple[int, int]]:
    """Lookback positions as (message index, block index). A run of consecutive tool_use
    blocks counts as one position, and so does a run of tool_result blocks."""
    out: list[tuple[int, int]] = []
    for mi, m in enumerate(messages):
        prev_type = None
        for bi, b in enumerate(_blocks(m.get("content", ""))):
            t = b.get("type")
            if t in ("tool_use", "tool_result") and t == prev_type:
                out[-1] = (mi, bi)  # extend the run: it stays one position, ending here
            else:
                out.append((mi, bi))
            prev_type = t
    return out


@dataclass
class PromptLayout:
    """Everything that must stay byte-identical across hops lives here."""

    model: str = "claude-opus-5-5"
    system: list[str] = field(default_factory=list)
    tools: list[dict] = field(default_factory=list)
    pinned: list[str] = field(default_factory=list)   # invariants that survive compaction/offloading
    thinking: dict | None = None                      # pin per route: changing it invalidates caches
    output_config: dict | None = None                 # e.g. {"effort": "high"}; same rule
    ttl: str | None = None                            # None = 5 minutes, or "1h"
    auto_cache_tail: bool = True                      # top-level automatic caching for the growing tail
    max_tokens: int = 64000

    # ------------------------------------------------------------------ head

    def _marker(self) -> dict:
        return {"type": "ephemeral", **({"ttl": self.ttl} if self.ttl else {})}

    def head(self) -> dict:
        tools = [json.loads(canonical(t)) for t in sorted(self.tools, key=lambda t: t["name"])]
        blocks = [{"type": "text", "text": s} for s in self.system]
        if self.pinned:
            blocks.append({"type": "text", "text": "Invariants (always hold):\n" + "\n".join(f"- {p}" for p in self.pinned)})
        if blocks:
            blocks[-1]["cache_control"] = self._marker()  # caches tools + system together
        head: dict[str, Any] = {"model": self.model, "max_tokens": self.max_tokens, "system": blocks}
        if tools:
            head["tools"] = tools
        if self.thinking is not None:
            head["thinking"] = self.thinking
        if self.output_config is not None:
            head["output_config"] = self.output_config
        return head

    def prefix_hash(self) -> str:
        """Identity of the cacheable head. If it changes between hops, every cache entry is lost."""
        h = strip_cache_control(self.head())
        h.pop("max_tokens", None)  # not part of the rendered prompt
        return hashlib.sha256(canonical(h).encode()).hexdigest()[:16]

    def head_tokens(self) -> int:
        return estimate_tokens({k: v for k, v in strip_cache_control(self.head()).items() if k in ("tools", "system")})

    # ------------------------------------------------------------------ request

    def render(self, messages: list[dict], previous_positions: int | None = None) -> dict:
        """Full request kwargs. `previous_positions` = len(positions()) of the previous request,
        used to add intermediate breakpoints when one hop appends more than the lookback window."""
        req = self.head()
        msgs = copy.deepcopy([{**m, "content": _blocks(m["content"])} for m in messages])
        used = 1 if req["system"] else 0
        if self.auto_cache_tail:
            req["cache_control"] = self._marker()
            used += 1
        pos = positions(msgs) if previous_positions is not None else []
        if previous_positions is not None and len(pos) - previous_positions > LOOKBACK:
            at = previous_positions + LOOKBACK_STEP
            while at < len(pos) - 1 and used < MAX_BREAKPOINTS:
                mi, bi = pos[at - 1]
                msgs[mi]["content"][bi]["cache_control"] = self._marker()
                used += 1
                at += LOOKBACK_STEP
        req["messages"] = msgs
        return req

    def context_message(self, text: str) -> dict:
        """Dynamic context (time, mode, user state) goes AFTER the cached history, never in the head."""
        if self.model in MID_CONVERSATION_SYSTEM:
            return {"role": "system", "content": text}
        return {"role": "user", "content": [{"type": "text", "text": f"<context>\n{text}\n</context>"}]}

    # ------------------------------------------------------------------ audit

    def audit(self) -> list[str]:
        """Static checks for things that silently kill cache hits."""
        issues = []
        texts = [("system", s) for s in self.system] + [("pinned", p) for p in self.pinned]
        texts += [(f"tool {t.get('name')}", canonical(t)) for t in self.tools]
        for where, text in texts:
            for rx, what in VOLATILE:
                if m := rx.search(text):
                    issues.append(f"{where} contains {what} ({m.group(0)!r}): it changes per request and busts "
                                  "the cache for everything after it. Move it to layout.context_message().")
        names = [t.get("name") for t in self.tools]
        if len(names) != len(set(names)):
            issues.append("duplicate tool names: tool order would be ambiguous")
        need = MIN_CACHEABLE.get(self.model)
        have = self.head_tokens()
        if need and have < need:
            issues.append(f"head is ~{have} tokens; {self.model} only caches prefixes of {need}+ tokens, so the "
                          "system breakpoint won't cache (the growing tail still can).")
        return issues


@dataclass
class Divergence:
    where: str
    before: str
    after: str

    def __str__(self) -> str:
        return f"prefix changed at {self.where}: {self.before!r} -> {self.after!r}"


class PrefixGuard:
    """Diffs each request against the previous one. In an append-only loop the previous request
    must reappear unchanged as a prefix of the next; the first divergence is the cache breaker."""

    def __init__(self) -> None:
        self.previous: dict | None = None

    @staticmethod
    def _short(v: Any) -> str:
        s = v if isinstance(v, str) else canonical(v)
        return s if len(s) <= 80 else s[:77] + "…"

    def check(self, request: dict) -> Divergence | None:
        cur = strip_cache_control(request)
        prev, self.previous = self.previous, cur
        if prev is None:
            return None
        for key in ("model", "tools", "thinking", "output_config"):
            if prev.get(key) != cur.get(key):
                return Divergence(key, self._short(prev.get(key)), self._short(cur.get(key)))
        ps, cs = prev.get("system") or [], cur.get("system") or []
        for i in range(max(len(ps), len(cs))):
            a, b = (ps[i] if i < len(ps) else None), (cs[i] if i < len(cs) else None)
            if a != b:
                return Divergence(f"system[{i}]", self._short(a), self._short(b))
        pm, cm = prev.get("messages") or [], cur.get("messages") or []
        for i, a in enumerate(pm):
            b = cm[i] if i < len(cm) else None
            if a != b:
                return Divergence(f"messages[{i}]", self._short(a), self._short(b))
        return None
