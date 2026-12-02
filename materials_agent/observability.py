"""Trace views derived from persisted workflow steps and task events."""

from typing import Annotated

from pydantic import BaseModel, Field, FiniteFloat

Rate = Annotated[FiniteFloat, Field(ge=0)]
STAGE_TOOLS = {
    "retrieve": "search_knowledge",
    "lookup": "resolve_reference",
    "plan": "plan_materials_request",
    "draft": "report_grounded_answer",
    "verify": "verify_evidence",
    "queue": "submit_task",
}


class ModelRates(BaseModel):
    input_per_million: Rate
    output_per_million: Rate


class TraceRates(BaseModel):
    currency: str = Field(default="USD", pattern=r"^[A-Z]{3}$")
    worker_slot_hour: Rate | None = None
    models: dict[str, ModelRates] = Field(default_factory=dict)


def sum_if_known(values: list) -> float | None:
    return sum(values) if all(value is not None for value in values) else None


def task_trace(task: dict, artifacts: list[dict]) -> dict:
    queued_at = None
    unstarted_queue_ms = 0
    attempts = []
    for event in task["events"]:
        kind, at, details = event["event"], event["at"], event["details"]
        if kind == "queued":
            queued_at = at
        elif kind == "started":
            attempts.append({
                "tool_id": f"{task['id']}:attempt:{event['attempt']}",
                "tool": "calculate_" + task["parameters"]["backend"],
                "number": event["attempt"], "started_at": at,
                "queue_wait_ms": round(max(0, at - queued_at) * 1000, 2) if queued_at is not None else None,
                "worker_slot_ms": None, "calculator_ms": None, "outcome": "running",
            })
            queued_at = None
        elif kind in {"succeeded", "failed", "retry_scheduled", "cancelled"}:
            if attempts and attempts[-1]["number"] == event["attempt"] and attempts[-1]["outcome"] == "running":
                attempt = attempts[-1]
                measured = details.get("elapsed_ms")
                attempt.update(
                    ended_at=at, outcome=kind, category=details.get("category") or details.get("outcome"),
                    worker_slot_ms=measured if measured is not None else round(max(0, at - attempt["started_at"]) * 1000, 2),
                    worker_time_source="worker_timer" if measured is not None else "event_timestamps",
                    calculator_ms=(0 if details.get("cached_from") or task["parameters"]["backend"] == "mock"
                                   else details.get("calculator_elapsed_ms")),
                    cached_from=details.get("cached_from"),
                )
            if kind == "retry_scheduled":
                queued_at = at
            elif kind == "cancelled" and queued_at is not None:
                unstarted_queue_ms = round(max(0, at - queued_at) * 1000, 2)
    parameters = task["parameters"]
    return {
        "task_id": task["id"], "run_id": task["run_id"], "conversation_id": parameters.get("conversation_id"),
        "research_plan_id": parameters.get("research_plan_id"), "source_task_id": parameters.get("source_task_id"),
        "status": task["status"], "attempts": attempts,
        "unstarted_queue_ms": unstarted_queue_ms,
        "artifacts": [{"artifact_id": item["sha256"], **item} for item in artifacts],
        "cached_from": (task.get("reproduction") or {}).get("cached_from"),
    }


def estimate(model_calls: list[dict], slot_ms: float | None, rates: TraceRates) -> dict:
    def model_cost(call):
        model = rates.models.get(call.get("model"))
        counts = (call.get("prompt_tokens"), call.get("completion_tokens"))
        if model is None or None in counts:
            return None
        return (counts[0] * model.input_per_million + counts[1] * model.output_per_million) / 1_000_000

    model = sum_if_known([model_cost(call) for call in model_calls])
    worker = 0 if slot_ms == 0 else None
    if slot_ms is not None and rates.worker_slot_hour is not None:
        worker = slot_ms * rates.worker_slot_hour / 3_600_000
    return {"currency": rates.currency, "model": model, "worker_slot": worker,
            "total": model + worker if model is not None and worker is not None else None,
            "basis": "configured_rates_over_reported_tokens_and_worker_slot_time"}


def trace_view(run_id: str, conversation_id: str | None, trace: list[dict],
               task: dict | None, rates: TraceRates) -> dict:
    tools = []
    model_calls = []
    for index, step in enumerate(trace, start=1):
        name = step["step"]
        entry = {"tool_id": f"{run_id}:{index}", "step": name, "tool": STAGE_TOOLS.get(name),
                 "elapsed_ms": step.get("elapsed_ms"), "task_id": step.get("task_id")}
        retrieval = step.get("elapsed_ms") if name == "retrieve" else step.get("retrieval_elapsed_ms")
        if retrieval is not None:
            entry["retrieval_ms"] = retrieval
            entry["evidence_ids"] = step.get("evidence_ids", step.get("citations", []))
        metrics = step.get("metrics", {})
        if metrics:
            entry["mode"] = metrics.get("mode")
        if metrics.get("failure_category"):
            entry["failure_category"] = metrics["failure_category"]
        if "output_token_limit" in metrics:
            entry["model_call"] = {"tool_id": entry["tool_id"], **{
                key: metrics.get(key) for key in ("model", "model_elapsed_ms", "prompt_tokens", "completion_tokens",
                                                  "total_tokens", "output_token_limit", "mode", "prompt_version",
                                                  "protocol", "reported_model")
            }}
            model_calls.append(entry["model_call"])
        tools.append(entry)
    attempts = task["attempts"] if task else []
    queued_ms = sum_if_known([attempt["queue_wait_ms"] for attempt in attempts])
    if task and queued_ms is not None:
        queued_ms = round(queued_ms + task["unstarted_queue_ms"], 2)
    slot_ms = sum_if_known([attempt["worker_slot_ms"] for attempt in attempts])
    calculator_ms = sum_if_known([attempt["calculator_ms"] for attempt in attempts])
    if task and task["status"] in {"queued", "running"}:
        slot_ms = calculator_ms = None
    if task and task["status"] == "queued":
        queued_ms = None
    metered = {
        "retrieval_ms": round(sum(tool.get("retrieval_ms", 0) for tool in tools), 2),
        "model_ms": sum_if_known([call["model_elapsed_ms"] for call in model_calls]),
        "queue_wait_ms": queued_ms,
        "worker_slot_ms": slot_ms,
        "calculator_ms": calculator_ms,
        "provider_tokens": {field: sum_if_known([call[field] for call in model_calls])
                            for field in ("prompt_tokens", "completion_tokens", "total_tokens")},
        "cache_hits": int(bool(task and task.get("cached_from"))),
    }
    return {"conversation_id": conversation_id, "run_id": run_id, "tools": tools, "task": task,
            "metered": metered, "estimated_cost": estimate(model_calls, slot_ms, rates)}
