"""Keep the context window small without losing facts.

ArtifactStore: verbose tool payloads live outside the context; the model sees a compact
summary plus a handle, and can read exact slices back with the `read_artifact` tool.

EntityGraph: records ids (trip_id, booking_id, ...) as tools return them. When a question
names a known id, resolve it directly from the graph instead of spending a search hop.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from .prefix import estimate_tokens

HANDLE_RE = re.compile(r"artifact://([0-9a-f]{10})")

READ_ARTIFACT_TOOL = {
    "name": "read_artifact",
    "description": "Read part of a large tool result that was stored outside the conversation. Pass the handle "
                   "from the summary. Use `path` (e.g. 'results.3.price' or 'items') to select a field, and "
                   "`offset`/`limit` to page through lists or text.",
    "input_schema": {
        "type": "object",
        "properties": {
            "handle": {"type": "string", "description": "artifact://… handle from a summary"},
            "path": {"type": "string", "description": "dot path into JSON, e.g. 'results.0' or 'meta.total'"},
            "offset": {"type": "integer", "minimum": 0},
            "limit": {"type": "integer", "minimum": 1, "maximum": 200},
        },
        "required": ["handle"],
        "additionalProperties": False,
    },
}


def _try_json(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value


def _main_list(data: Any) -> tuple[str | None, list | None]:
    if isinstance(data, list):
        return None, data
    if isinstance(data, dict):
        for k, v in data.items():
            if isinstance(v, list) and v and isinstance(v[0], dict):
                return k, v
    return None, None


@dataclass
class ArtifactStore:
    max_inline_tokens: int = 400          # payloads larger than this are offloaded
    preview_items: int = 3
    keep_fields: list[str] = field(default_factory=lambda: ["id", "name", "title", "price", "total", "status"])
    artifacts: dict[str, Any] = field(default_factory=dict)

    def offload(self, tool: str, payload: Any) -> Any:
        """Return the payload unchanged if small, else a compact summary with a handle."""
        if estimate_tokens(payload if isinstance(payload, str) else json.dumps(payload, default=str)) <= self.max_inline_tokens:
            return payload
        data = _try_json(payload)
        raw = data if isinstance(data, str) else json.dumps(data, sort_keys=True, default=str)
        handle = hashlib.sha256(f"{tool}:{raw}".encode()).hexdigest()[:10]
        self.artifacts[handle] = data
        return self.summarize(handle, tool, data)

    def summarize(self, handle: str, tool: str, data: Any) -> str:
        head = f"[{tool} result stored as artifact://{handle}; ~{estimate_tokens(data if isinstance(data, str) else json.dumps(data, default=str))} tokens]"
        key, items = _main_list(data)
        if items is not None:
            fields = [f for f in self.keep_fields if any(f in it for it in items[:20])]
            preview = [{f: it.get(f) for f in fields} for it in items[: self.preview_items]]
            other = sorted({k for it in items[:20] for k in it} - set(fields))
            lines = [head, f"{len(items)} items" + (f" under '{key}'" if key else "") + f"; fields: {', '.join(fields + other)}",
                     "first items: " + json.dumps(preview, ensure_ascii=False, default=str)]
            nums = [f for f in fields if all(isinstance(it.get(f), (int, float)) for it in items if f in it)]
            for f in nums:
                vals = [it[f] for it in items if isinstance(it.get(f), (int, float))]
                if vals:
                    lines.append(f"{f}: min {min(vals)}, max {max(vals)}")
            lines.append(f"Use read_artifact(handle='artifact://{handle}', path='{key + '.' if key else ''}<index>') for details.")
            return "\n".join(lines)
        if isinstance(data, dict):
            return f"{head}\nkeys: {', '.join(sorted(data))}\nUse read_artifact with a path to read a field."
        text = str(data)
        return f"{head}\n{text[:300]}…\n…{text[-200:]}\nUse read_artifact with offset/limit (characters) to read more."

    def read(self, handle: str, path: str | None = None, offset: int = 0, limit: int = 20) -> Any:
        m = HANDLE_RE.search(handle) or re.fullmatch(r"([0-9a-f]{10})", handle)
        if not m or m.group(1) not in self.artifacts:
            raise KeyError(f"unknown artifact {handle!r}")
        data = self.artifacts[m.group(1)]
        for part in (path or "").split("."):
            if not part:
                continue
            if isinstance(data, list):
                data = data[int(part)]
            elif isinstance(data, dict):
                data = data[part]
            else:
                raise KeyError(f"can't index {type(data).__name__} with {part!r}")
        if isinstance(data, list):
            return data[offset: offset + limit]
        if isinstance(data, str):
            return data[offset: offset + limit * 100]
        return data

    async def tool(self, args: dict) -> Any:
        """Executor-compatible implementation of READ_ARTIFACT_TOOL."""
        return self.read(args["handle"], args.get("path"), args.get("offset", 0), args.get("limit", 20))


# --------------------------------------------------------------------------- entity graph


ID_KEY_RE = re.compile(r"(?:^|_)id$")


@dataclass
class EntityGraph:
    """Ids seen in tool results, the records they came from, and which ids appear together."""

    id_pattern: re.Pattern = field(default_factory=lambda: re.compile(r"\b[a-z]{2,10}_[A-Za-z0-9]{3,}\b"))
    records: dict[str, dict] = field(default_factory=dict)
    edges: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))

    def observe(self, payload: Any) -> int:
        """Index every dict that has an id-like key. Returns how many records were indexed."""
        n = 0
        for rec in self._dicts(_try_json(payload)):
            ids = [str(v) for k, v in rec.items() if ID_KEY_RE.search(k) and isinstance(v, (str, int))]
            if not ids:
                continue
            own = str(rec.get("id", ids[0]))
            self.records[own] = rec
            n += 1
            for other in ids:
                if other != own:
                    self.edges[own].add(other)
                    self.edges[other].add(own)
        return n

    def _dicts(self, data: Any):
        if isinstance(data, dict):
            yield data
            for v in data.values():
                yield from self._dicts(v)
        elif isinstance(data, list):
            for v in data:
                yield from self._dicts(v)

    def mentioned(self, text: str) -> list[str]:
        return [m for m in dict.fromkeys(self.id_pattern.findall(text)) if m in self.records or m in self.edges]

    def neighbors(self, entity: str, depth: int = 1) -> set[str]:
        seen, frontier = {entity}, {entity}
        for _ in range(depth):
            frontier = {n for f in frontier for n in self.edges.get(f, ())} - seen
            seen |= frontier
        return seen - {entity}

    def resolve(self, text: str, depth: int = 1) -> dict[str, dict]:
        """Records for every known id in `text`, plus their linked records."""
        out: dict[str, dict] = {}
        for e in self.mentioned(text):
            for i in {e} | self.neighbors(e, depth):
                if i in self.records:
                    out[i] = self.records[i]
        return out

    async def lookup_or_search(self, query: str, search, depth: int = 1) -> tuple[str, Any]:
        """Graph first; fall back to `search(query)` (an async function) only if nothing resolves."""
        hits = self.resolve(query, depth)
        if hits:
            return "graph", hits
        result = await search(query)
        self.observe(result)
        return "search", result
