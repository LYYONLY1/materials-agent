"""Stable route records for comparing a corrected case with an earlier run."""

import json
from hashlib import sha256
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field


class RouteFeedback(BaseModel):
    expected_action: Literal["lookup", "calculate", "research_calculate", "continue_structure",
                             "cancel_task", "no_action"]
    correction: str = Field(min_length=1, max_length=1200, pattern=r"\S")


def fingerprint(value) -> str:
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def router_fingerprint() -> str:
    directory = Path(__file__).parent
    return fingerprint({
        name: (directory / name).read_text(encoding="utf-8")
        for name in ("intent.py", "planner.py", "harness.py", "workflow.py")
    })


def route_record(state: dict) -> dict:
    trace = state.get("trace", [])
    step = next((step for step in trace if step["step"] == "plan"), {})
    plan = {"action": step.get("action"), "parameters": step.get("parameters", {})}
    if "source_candidates" in state:
        plan["source_sha256"] = sorted(source["sha256"] for source in state["source_candidates"])
    return {
        "plan": plan,
        "plan_sha256": fingerprint(plan),
        "revision_of": state.get("revision_of"),
        "router_sha256": state.get("router_sha256"),
        "tool_contract_sha256": state.get("tool_contract_sha256"),
        "prompt_versions": sorted({step["metrics"]["prompt_version"] for step in trace
                                   if step.get("metrics", {}).get("prompt_version")}),
    }
