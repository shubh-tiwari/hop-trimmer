from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _table(rows: list[list[str]]) -> str:
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    lines = []
    for n, r in enumerate(rows):
        lines.append("  ".join(c.ljust(w) if i == 0 else c.rjust(w) for i, (c, w) in enumerate(zip(r, widths))))
        if n == 0:
            lines.append("  ".join("-" * w for w in widths))
    return "\n".join(lines)


def cmd_bench(a) -> int:
    from .bench import VARIANTS, compare

    labels = list(VARIANTS) if a.ablation else ["baseline", "trimmed"]
    reports, scn = compare(a.scenario, a.out, labels)
    base = reports[0]
    sb = base.trace.summary()[base.label]

    def pct(x: float, y: float) -> str:
        return f"{(y - x) / x * 100:+.0f}%" if x else "-"

    rows = [["run", "hops", "wall s", "TTFT s", "prompt tok", "hit rate", "prefix breaks", "input cost", "facts"]]
    for r in reports:
        s = r.trace.summary()[r.label]
        rows.append([
            r.label, str(s["hops"]),
            f"{r.wall_ms / 1000:.1f} ({pct(base.wall_ms, r.wall_ms)})" if r is not base else f"{r.wall_ms / 1000:.1f}",
            f"{s['ttft_ms'] / 1000:.2f}", f"{s['prompt_tokens']:,}", f"{s['hit_rate']:.0%}", str(s["prefix_breaks"]),
            f"{r.cost:,.0f} ({pct(base.cost, r.cost)})" if r is not base else f"{r.cost:,.0f}",
            f"{r.facts_found}/{r.facts_total}",
        ])
    print(f"Scenario: {scn['name']} ({scn['model']}; simulated cache, latency and price model)\n")
    print(_table(rows))
    print("\ninput cost = input + 1.25 x cache writes + 0.05 x cache reads, in base-price tokens")
    if a.out:
        print(f"Traces in {a.out}/  (hop-trimmer trace {a.out}/trimmed.jsonl)")
    return 0


def cmd_trace(a) -> int:
    from .telemetry import Trace

    for path in a.files:
        t = Trace.load(path)
        print(f"{path}")
        rows = [["hop", "input", "cache read", "cache write", "output", "TTFT ms", "tools", "tool ms", "note"]]
        for h in t.hops:
            note = (h.prefix_break or (h.notes[0] if h.notes else ""))
            rows.append([str(h.hop), f"{h.usage.input_tokens:,}", f"{h.usage.cache_read:,}", f"{h.usage.cache_write:,}",
                         f"{h.usage.output_tokens:,}", f"{h.ttft_ms or 0:,.0f}", str(h.tool_calls), f"{h.tool_ms:,.0f}",
                         note[:70]])
        print(_table(rows))
        for run, s in t.summary().items():
            print(f"\n{run}: {s['hops']} hops, hit rate {s['hit_rate']:.0%}, {s['prefix_breaks']} prefix break(s)\n")
    return 0


def cmd_audit(a) -> int:
    from .prefix import PromptLayout

    layout = PromptLayout(model=a.model, system=[Path(f).read_text() for f in a.system])
    issues = layout.audit()
    print(f"head ≈ {layout.head_tokens():,} tokens, prefix hash {layout.prefix_hash()}")
    for i in issues:
        print(f"  ✖ {i}")
    if not issues:
        print("  ✔ no cache-busting patterns found")
    return 1 if issues else 0


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser("hop-trimmer", description="Cut multi-hop latency and protect prefix-cache hits")
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("bench", help="compare a naive agent with a trimmed one on a scenario (simulated)")
    b.add_argument("scenario", nargs="?", help="scenario YAML (default: bundled travel_hops.yaml)")
    b.add_argument("--out", default="traces", help="where to write JSONL traces ('' to skip)")
    b.add_argument("--ablation", action="store_true", help="also run each lever on its own")
    b.set_defaults(fn=cmd_bench)

    t = sub.add_parser("trace", help="per-hop table + summary for JSONL traces")
    t.add_argument("files", nargs="+")
    t.set_defaults(fn=cmd_trace)

    au = sub.add_parser("audit", help="check system prompt files for cache-busting patterns")
    au.add_argument("system", nargs="+", help="system prompt text file(s), in order")
    au.add_argument("--model", default="claude-opus-5-5")
    au.set_defaults(fn=cmd_audit)

    a = ap.parse_args(argv)
    sys.exit(a.fn(a))


if __name__ == "__main__":
    main()
