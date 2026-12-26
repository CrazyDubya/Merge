"""Executor: sandboxed tool runner with evidence bundles.

Every tool call produces an EvidenceBundle (inputs, outputs, timestamps,
tool identity, cost, errors, traces) — even on failure.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mad.models import (
    TOOL_COSTS,
    EvidenceBundle,
    Plan,
    PlanStep,
    Result,
    ResultStatus,
    Stakes,
    _hash_dict,
    _now,
)


class ToolError(Exception):
    pass


class ToolNotRegistered(ToolError):
    pass


class ToolNotPermitted(ToolError):
    pass


@dataclass
class ToolResult:
    success: bool = True
    output: Any = None
    error: str = ""
    cost: float = 0.0


# ---------------------------------------------------------------------------
# Built-in tools
# ---------------------------------------------------------------------------

def noop_tool(params: dict[str, Any]) -> ToolResult:
    """No-op tool for testing. Always succeeds."""
    return ToolResult(success=True, output={"message": "noop executed"},
                      cost=TOOL_COSTS["noop"])


def read_file_tool(params: dict[str, Any]) -> ToolResult:
    """Read-only filesystem tool. Reads file contents."""
    path_str = params.get("path", "")
    if not path_str:
        return ToolResult(success=False, error="No path provided", cost=0.1)
    path = Path(path_str)
    if not path.exists():
        return ToolResult(success=False, error=f"File not found: {path}", cost=0.1)
    if not path.is_file():
        return ToolResult(success=False, error=f"Not a file: {path}", cost=0.1)
    try:
        content = path.read_text(errors="replace")
        return ToolResult(success=True, output={"content": content, "path": str(path)},
                          cost=TOOL_COSTS["read_file"])
    except Exception as e:
        return ToolResult(success=False, error=str(e), cost=0.1)


def list_dir_tool(params: dict[str, Any]) -> ToolResult:
    """Read-only filesystem tool. Lists directory contents."""
    path_str = params.get("path", ".")
    path = Path(path_str)
    if not path.exists():
        return ToolResult(success=False, error=f"Directory not found: {path}", cost=0.1)
    if not path.is_dir():
        return ToolResult(success=False, error=f"Not a directory: {path}", cost=0.1)
    try:
        entries = sorted(str(e.name) for e in path.iterdir())
        return ToolResult(success=True, output={"entries": entries, "path": str(path)},
                          cost=TOOL_COSTS["list_dir"])
    except Exception as e:
        return ToolResult(success=False, error=str(e), cost=0.1)


def write_file_tool(params: dict[str, Any]) -> ToolResult:
    """Write content to a file. Requires CONTROLLED_WRITE or higher autonomy."""
    path_str = params.get("path", "")
    content = params.get("content", "")
    if not path_str:
        return ToolResult(success=False, error="No path provided", cost=0.1)
    path = Path(path_str)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
        return ToolResult(
            success=True,
            output={"path": str(path), "bytes_written": len(content)},
            cost=TOOL_COSTS["write_file"],
        )
    except Exception as e:
        return ToolResult(success=False, error=str(e), cost=0.1)


# ---------------------------------------------------------------------------
# Tool Registry
# ---------------------------------------------------------------------------

BUILTIN_TOOLS: dict[str, Callable[[dict[str, Any]], ToolResult]] = {
    "noop": noop_tool,
    "read_file": read_file_tool,
    "list_dir": list_dir_tool,
    "write_file": write_file_tool,
}


class Executor:
    """Sandboxed tool executor that produces evidence bundles for every call."""

    def __init__(self, stakes: Stakes, max_evidence: int = 10000) -> None:
        self.stakes = stakes
        self._tools: dict[str, Callable[[dict[str, Any]], ToolResult]] = dict(BUILTIN_TOOLS)
        # Recent evidence only; the ledger holds the full history
        self._evidence: deque[EvidenceBundle] = deque(maxlen=max_evidence)

    def register_tool(self, name: str, fn: Callable[[dict[str, Any]], ToolResult]) -> None:
        self._tools[name] = fn

    @property
    def evidence_log(self) -> list[EvidenceBundle]:
        return list(self._evidence)

    def execute_plan(
        self, plan: Plan, abort_on_error: bool = True,
    ) -> tuple[Result, list[EvidenceBundle]]:
        """Execute a plan's steps and charge their cost, even if it aborts.

        Returns (Result, list of EvidenceBundle produced during this execution).
        """
        if not plan.steps:
            raise ValueError("plan must have at least one step")
        result = Result()
        bundles: list[EvidenceBundle] = []

        for step in plan.steps:
            bundle = self._execute_step(step, spent=result.costs)
            self._evidence.append(bundle)
            bundles.append(bundle)
            result.evidence_refs.append(bundle.bundle_id)
            result.costs += bundle.cost

            if bundle.errors:
                result.errors.extend(bundle.errors)
                result.status = ResultStatus.PARTIAL
                if abort_on_error:
                    result.status = ResultStatus.ABORTED
                    break
            else:
                result.artifacts.append(bundle.outputs)
                if step.tool != "noop":
                    result.side_effects.append(f"tool:{step.tool}")

        self.stakes.deduct(result.costs)
        return result, bundles

    def _execute_step(self, step: PlanStep, spent: float) -> EvidenceBundle:
        """Execute a single step. Always returns evidence, whatever the tool does."""
        start_ts = _now()
        bundle = EvidenceBundle(
            tool_id=step.tool,
            inputs={"action": step.action, "params": step.params, "description": step.description},
            operator=self.stakes.to_dict().get("autonomy_level", 1),
            sandbox=True,
        )

        refusal = self._refusal_reason(step, spent)
        if refusal:
            bundle.errors.append(refusal)
        else:
            self._run_tool(step, bundle)

        bundle.timestamps = {"start": start_ts, "end": _now()}
        bundle.hashes = {
            "input": _hash_dict(bundle.inputs),
            "output": _hash_dict(bundle.outputs),
        }
        return bundle

    def _refusal_reason(self, step: PlanStep, spent: float) -> str:
        """Why a step must not run, or an empty string if it may."""
        if step.tool not in self._tools:
            return f"Tool not registered: {step.tool}"
        if not self.stakes.can_afford(spent + TOOL_COSTS.get(step.tool, 0.0)):
            return f"Budget exceeded: cannot afford {step.tool}"
        return ""

    def _run_tool(self, step: PlanStep, bundle: EvidenceBundle) -> None:
        """Call the tool and record its outcome, including any failure, in bundle."""
        try:
            result = self._tools[step.tool](step.params)
            if not isinstance(result, ToolResult):
                raise TypeError(f"expected ToolResult, got {type(result).__name__}")
            if result.cost < 0:
                raise ValueError(f"negative cost {result.cost}")
        except Exception as e:
            bundle.errors.append(f"Tool execution error: {e}")
            bundle.cost = 0.1
            return
        bundle.outputs = result.output if result.output else {}
        bundle.cost = result.cost
        if not result.success:
            bundle.errors.append(result.error or "Tool reported failure")
