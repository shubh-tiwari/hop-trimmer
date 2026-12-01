"""hop-trimmer: cut multi-hop agent latency, protect prefix-cache hits, keep agent memory sharp."""

from .dag import DagError, DagResult, HopBudget, HopBudgetExceeded, ToolStep, run_dag, run_tool_uses, validate
from .loop import AgentResult, TrimmedAgent
from .memory import READ_ARTIFACT_TOOL, ArtifactStore, EntityGraph
from .prefix import PrefixGuard, PromptLayout, canonical, estimate_tokens, positions
from .telemetry import HopRecord, Trace, Usage, normalize_usage

__all__ = [
    "AgentResult", "ArtifactStore", "DagError", "DagResult", "EntityGraph", "HopBudget", "HopBudgetExceeded",
    "HopRecord", "PrefixGuard", "PromptLayout", "READ_ARTIFACT_TOOL", "ToolStep", "Trace", "TrimmedAgent", "Usage",
    "canonical", "estimate_tokens", "normalize_usage", "positions", "run_dag", "run_tool_uses", "validate",
]
