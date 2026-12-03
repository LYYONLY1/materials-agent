import re
from collections.abc import Callable
from hashlib import sha256
from time import perf_counter
from typing import Literal, TypedDict

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from pydantic import BaseModel, Field, StrictBool

from .catalog import search_reference
from .evidence_quantities import compare_evidence
from .harness import MAX_RETRIEVALS, Profile, excerpts, review, route
from .intent import ELEMENT_ALIASES, EnergyUnit, batch_sample, control_intent, requested_energy_unit
from .material_metadata import material_metadata
from .planner import Calculation, Decision, Material, OfflinePlanner, Planner, PlannerFailure
from .potentials import Potential, potential_settings
from .retrieval import INDEX, KnowledgeIndex
from .structures import EMT_ELEMENTS, geometry_metadata, parse_structure, require_periodic_cubic
from .tasks import TaskStore

Scenario = Literal["normal", "timeout_once", "always_timeout"]
Backend = Literal["mock", "ase"]
ABSTENTION = "现有资料不足以回答这个问题。可以尝试查询硅、铝、铁或工作台的计算和重试规则。"


def requested_temperatures(message: str) -> list[float]:
    return sorted({
        float(value) for value in re.findall(r"(?<![\d.\-])(\d+(?:\.\d+)?)\s*(?:K(?![a-zA-Z])|开尔文)", message)
    })


def evidence_filters(message: str) -> dict:
    temperatures = requested_temperatures(message)
    return {"temperature_k": temperatures[0]} if len(temperatures) == 1 else {}


def mentioned_elements(message: str) -> list[str]:
    material_text = message.replace("金属", "")
    return [
        symbol for symbol, name in {**EMT_ELEMENTS, "Si": "硅", "Fe": "铁"}.items()
        if name in material_text or re.search(rf"\b(?:{symbol.casefold()}|{ELEMENT_ALIASES[symbol]})\b", message)
    ]


class Parameters(BaseModel):
    material: Material | None = None
    calculation: Calculation | None = None
    approved: StrictBool | None = None
    source_task_id: str | None = Field(None, pattern=r"^[a-f0-9]{32}$")


class WorkflowState(TypedDict, total=False):
    run_id: str
    message: str
    scenario: Scenario
    backend: Backend
    profile: Profile
    require_approval: bool
    approved: bool
    evidence: list[dict]
    used_evidence: list[str]
    draft: dict | None
    decision: dict
    trace: list[dict]
    result: dict
    conversation_id: str | None
    source_task_id: str | None
    source_candidates: list[dict]
    source: dict
    source_calculation: Literal["energy", "eos"]
    revision_of: str
    router_sha256: str
    tool_contract_sha256: str
    decision_override: dict
    potential: Potential
    potential_settings: dict
    cancel_targets: list[str]
    energy_unit: EnergyUnit | None


def source_snapshot(task: dict, stage: Literal["initial", "final"], *, cubic: bool = False,
                    sample: int | None = None) -> dict | None:
    result = task.get("result") or {}
    try:
        initial = stage == "initial" or sample is not None
        xyz = result["initial_structure_xyz" if initial else "structure_xyz"]
        cell = result.get("cell_angstrom")
        if initial:
            cell = result.get("initial_cell_angstrom", cell)
        if not isinstance(xyz, str):
            return None
        atoms = parse_structure(xyz, cell)
        if sample is not None:
            from .calculator import structure_xyz

            point = result["eos"]["points"][sample - 1]
            if point.get("energy_ev") is None:
                return None
            atoms.set_cell(atoms.cell * (point["volume_scale"] ** (1 / 3)), scale_atoms=True)
            xyz = structure_xyz(atoms)
        if cubic:
            require_periodic_cubic(atoms)
    except (KeyError, IndexError, TypeError, ValueError):
        return None
    digest = sha256(xyz.encode("utf-8")).hexdigest()
    selected_stage = f"sample-{sample}" if sample else stage
    return {
        "task_id": task["id"], "formula": atoms.get_chemical_formula(),
        "atom_count": len(atoms), "cell": float(atoms.cell.lengths()[0]), **geometry_metadata(atoms),
        "stage": selected_stage, "created_at": task["created_at"], "xyz": xyz,
        "sha256": digest, "structure_id": f"{task['id']}:{selected_stage}:{digest}",
        "converged": result.get("converged"),
    }

def source_summary(source: dict) -> dict:
    return {key: value for key, value in source.items() if key != "xyz"}


def cited_sentences(answer: str, citations: list[str], evidence: list[dict]) -> list[dict]:
    linked = [hit for hit in evidence if hit["id"] in citations]
    return [{"text": sentence, "citations": [hit["id"] for hit in linked if sentence in hit["text"]]}
            for sentence in re.split(r"(?<=[。！？])\s*|(?<=[.!?])\s+|\n", answer) if sentence.strip()]


def plan_request(state: WorkflowState, planner: Planner, store: TaskStore) -> dict:
    started = perf_counter()
    message = state["message"].casefold()
    explicit = state.get("source_task_id")
    task_reference = re.search(r"(?<![\da-f])[\da-f]{32}(?![\da-f])", message)
    intent = control_intent(message)
    unit = requested_energy_unit(message)
    sample = batch_sample(message)
    if intent == "cancel_task":
        target = task_reference.group() if task_reference else explicit
        targets = [target] if target else (
            store.active_in_conversation(state["conversation_id"]) if state.get("conversation_id") else []
        )
        return {"cancel_targets": targets, "trace": [{"step": "plan", "action": "cancel_task",
                 "parameters": {"task_ids": targets}, "metrics": {"mode": "rule"}, "elapsed_ms": elapsed(started)}]}
    if intent == "no_action":
        return {"result": {"kind": "no_action"}, "trace": [{"step": "plan", "action": "no_action",
                 "metrics": {"mode": "rule"}, "elapsed_ms": elapsed(started)}]}
    if intent == "lookup":
        decision, _ = OfflinePlanner().decide(message)
        decision = decision.model_copy(update={"action": "lookup", "calculation": None})
        return {"decision": decision.model_dump(), "trace": [{"step": "plan", "action": "lookup",
                 "parameters": decision.model_dump(exclude={"action"}), "metrics": {"mode": "rule"},
                 "elapsed_ms": elapsed(started)}]}
    eos_request = re.search(r"体积扫描|状态方程|平衡晶格常数|体模量|equation of state|volume scan|bulk modulus", message)
    energy_request = re.search(r"算.{0,12}能量|单点能量|每原子能量|single.point energy|\b(?:compute|calculate|evaluate)\b.{0,60}\benergy\b", message)
    if explicit and not (energy_request or eos_request):
        return {
            "result": {"kind": "source_unavailable", "reason": "请选择单点能量或体积扫描，或取消引用结构后再提交。"},
            "trace": [{"step": "plan", "action": "no_action", "elapsed_ms": elapsed(started),
                       "metrics": {"mode": "rule"}}],
        }
    elements = mentioned_elements(message)
    source_reference = sample or task_reference or re.search(
        r"刚才|上一次|上次|当前结构|初始结构|最终结构|优化后|用它|它的|\bit\b|last relaxation|current structure|initial structure|final structure", message,
    )
    follow_up = (eos_request or energy_request) and source_reference
    if not explicit and follow_up and task_reference:
        explicit = task_reference.group()
    if energy_request and elements and state.get("conversation_id") and not source_reference:
        pinned_id = store.current_source(state["conversation_id"])
        if pinned_id and (task := store.get(pinned_id)):
            pinned = source_snapshot(task, "final")
            if pinned and all(symbol in re.findall(r"[A-Z][a-z]?", pinned["formula"]) for symbol in elements):
                explicit = pinned_id
    if explicit or follow_up:
        calculation = "eos" if eos_request else "energy"
        stage = "initial" if re.search(r"初始结构|优化前|initial structure", message) else "final"
        use_current = re.search(r"当前结构|用它|它的|\bit\b|current structure", message)
        current = store.current_source(state["conversation_id"]) if use_current and state.get("conversation_id") else None
        if sample or explicit:
            selected = explicit or (store.latest_volume_scan(state["conversation_id"]) if state.get("conversation_id") else None)
            task = store.get(selected) if selected else None
            tasks = [task] if task and task["status"] == "succeeded" else []
        else:
            tasks = store.completed_relaxations(state["conversation_id"]) if state.get("conversation_id") else []
            if current and (selected := store.get(current)):
                tasks = [selected, *(task for task in tasks if task["id"] != current)]
        candidates = [source for task in tasks if (source := source_snapshot(
            task, stage, cubic=calculation == "eos", sample=sample,
        ))]
        if not explicit:
            if elements:
                candidates = [source for source in candidates if all(
                    symbol in re.findall(r"[A-Z][a-z]?", source["formula"]) for symbol in elements
                )]
            pinned = [source for source in candidates if source["task_id"] == current]
            if pinned:
                candidates = pinned
        return {
            "source_candidates": candidates,
            "source_calculation": calculation,
            "energy_unit": unit if calculation == "energy" else None,
            "trace": [{"step": "plan", "elapsed_ms": elapsed(started), "action": "continue_structure",
                       "parameters": {"calculation": calculation},
                       "metrics": {"mode": "rule"}}],
        }
    if "decision_override" in state:
        decision = Decision.model_validate(state["decision_override"])
        metrics = {"mode": "rule"}
    else:
        decision, metrics = route(planner, state["message"], verified=state.get("profile") == "verified")
    return {
        "decision": decision.model_dump(),
        "energy_unit": unit if decision.calculation == "energy" else None,
        "trace": [{
            "step": "plan", "elapsed_ms": elapsed(started),
            "action": decision.action, "parameters": decision.model_dump(exclude={"action"}),
            "metrics": metrics,
        }],
    }


def build_workflow(
    planner: Planner,
    checkpoints: BaseCheckpointSaver,
    submit: Callable[[str, str, str, Scenario, Backend], str],
    knowledge: KnowledgeIndex = INDEX,
    *,
    store: TaskStore,
):
    def clarify(state: WorkflowState) -> dict:
        if "cancel_targets" in state or "result" in state:
            return {}
        if "source_candidates" in state:
            candidates = state["source_candidates"]
            if not candidates:
                return {"result": {"kind": "source_unavailable", "reason": "没有找到可复算的结构，请从实验结果页选择。"}}
            if len(candidates) == 1:
                return {"source": candidates[0]}
            supplied = Parameters.model_validate(interrupt({
                "missing": ["source_task_id"], "source_options": [source_summary(item) for item in candidates],
            }))
            source = next(item for item in candidates if item["task_id"] == supplied.source_task_id)
            return {"source": source, "trace": [*state["trace"], {
                "step": "clarify", "parameters": {"source_task_id": source["task_id"]},
            }]}
        decision = Decision.model_validate(state["decision"])
        missing = []
        if decision.action != "lookup" and decision.material is None:
            missing.append("material")
        if decision.action != "lookup" and decision.calculation is None:
            missing.append("calculation")
        if not missing:
            return {}
        supplied = Parameters.model_validate(interrupt({"missing": missing}))
        values = supplied.model_dump(exclude_none=True)
        return {
            "decision": {**state["decision"], **values},
            "trace": [*state["trace"], {"step": "clarify", "parameters": values}],
        }

    def retrieve(state: WorkflowState) -> dict:
        started = perf_counter()
        attempt = 1 + sum(item["step"] == "retrieve" for item in state["trace"])
        material = state["decision"]["material"]
        query = state["message"]
        if state["decision"]["action"] == "research_calculate":
            calculation = {"energy": "能量计算", "relaxation": "几何优化"}[
                state["decision"]["calculation"]
            ]
            query = f"{material} 元素 晶体结构 {calculation}"
        mode = "hybrid" if attempt == 1 else "bm25"
        temperatures = requested_temperatures(query)
        if state["decision"]["action"] == "lookup" and len(temperatures) == 2:
            conditions = material_metadata(query)
            filters = {key: conditions[key] for key in ("formula", "method", "property") if key in conditions}
            elements = mentioned_elements(query.casefold())
            if len(elements) == 1 and "formula" not in filters:
                filters["element"] = elements[0]
            evidence = [
                hit for temperature in temperatures
                for hit in knowledge.search(query, material, mode=mode, filters={**filters, "temperature_k": temperature})
                if all((hit.get("material_fields") or {}).get(key) for key in ("value", "unit"))
            ]
            return {"evidence": evidence, "trace": [*state["trace"], {
                "step": "retrieve", "strategy": "temperature_comparison", "attempt": attempt,
                "elapsed_ms": elapsed(started), "evidence_ids": [hit["id"] for hit in evidence],
            }]}
        filters = evidence_filters(query)
        evidence = knowledge.search(query, material, mode=mode, **({"filters": filters} if filters else {}))
        if attempt > 1:
            used = set(state.get("used_evidence", []))
            evidence = [item for item in evidence if item["id"] not in used]
        return {
            "evidence": evidence,
            "trace": [*state["trace"], {
                "step": "retrieve", "material": material, "elapsed_ms": elapsed(started),
                "evidence_ids": [item["id"] for item in evidence],
                "attempt": attempt, "strategy": mode,
            }],
        }

    def answer_with_fallback(state, evidence, *, extractive=False):
        if state["trace"][0]["metrics"]["mode"] == "fallback":
            return OfflinePlanner().answer(state["message"], evidence)
        answer = getattr(planner, "select_excerpts", planner.answer) if extractive else planner.answer
        try:
            return answer(state["message"], evidence)
        except PlannerFailure as error:
            response, _ = OfflinePlanner().answer(state["message"], evidence)
            return response, {**error.metrics, "mode": "fallback", "reason": "answer_provider_error",
                              "failure_category": error.category}

    def lookup(state: WorkflowState) -> dict:
        started = perf_counter()
        material = state["decision"]["material"]
        evidence = state.get("evidence")
        if state["trace"][-1].get("strategy") == "temperature_comparison":
            evidence = evidence or []
            sentences = []
            for temperature in requested_temperatures(state["message"]):
                matches = [hit for hit in evidence if hit["material_fields"].get("temperature_k") == temperature]
                if matches:
                    for hit in matches:
                        fields = hit["material_fields"]
                        sentences.append({
                            "text": f"{temperature:g} K · {fields.get('formula', '')} · {fields['value']} {fields['unit']} · {hit['title']}",
                            "citations": [hit["id"]],
                        })
                else:
                    sentences.append({"text": f"{temperature:g} K · 未找到对应资料。", "citations": []})
            citations = [hit["id"] for hit in evidence]
            return {"result": {
                "kind": "reference", "answer": "\n".join(item["text"] for item in sentences),
                "citations": citations, "cited_sentences": sentences, "evidence": evidence,
                "abstained": not citations, "comparisons": compare_evidence(evidence),
            }, "trace": [*state["trace"], {"step": "lookup", "citations": citations, "elapsed_ms": elapsed(started)}]}
        retrieval_ms = None
        if evidence is None:
            retrieval_started = perf_counter()
            filters = evidence_filters(state["message"])
            evidence = knowledge.search(state["message"], material, **({"filters": filters} if filters else {}))
            retrieval_ms = elapsed(retrieval_started)
        metrics = {"mode": "skipped"}
        citations = []
        answer = ABSTENTION
        if evidence:
            response, metrics = answer_with_fallback(state, evidence)
            available = {item["id"] for item in evidence}
            if response.citations and set(response.citations) <= available:
                citations = list(dict.fromkeys(response.citations))
                answer = response.answer
        return {
            "result": {
                "kind": "reference", "reference": search_reference(material),
                "answer": answer, "citations": citations, "evidence": evidence,
                "comparisons": compare_evidence(evidence),
                "abstained": not citations,
            },
            "trace": [*state["trace"], {
                "step": "lookup", "material": material, "elapsed_ms": elapsed(started),
                "metrics": metrics, "citations": citations, "retrieval_elapsed_ms": retrieval_ms,
            }],
        }

    def draft(state: WorkflowState) -> dict:
        started = perf_counter()
        evidence = excerpts(state["evidence"])
        candidate = None
        metrics = {"mode": "skipped"}
        if evidence:
            response, metrics = answer_with_fallback(state, evidence, extractive=True)
            candidate = response.model_dump()
        return {
            "draft": candidate,
            "used_evidence": [*state.get("used_evidence", []), *(item["id"] for item in evidence)],
            "trace": [*state["trace"], {
                "step": "draft", "elapsed_ms": elapsed(started), "attempted": bool(evidence),
                "context_chars": sum(len(item["text"]) for item in evidence), "metrics": metrics,
            }],
        }

    def verify(state: WorkflowState) -> dict:
        started = perf_counter()
        evidence = excerpts(state["evidence"])
        answer, citations, outcome = review(state.get("draft"), evidence)
        trace = [*state["trace"], {
            "step": "verify", "outcome": outcome, "citations": citations, "elapsed_ms": elapsed(started),
        }]
        update = {"trace": trace}
        if outcome == "verified" or sum(item["step"] == "retrieve" for item in trace) >= MAX_RETRIEVALS:
            update["result"] = {
                "kind": "reference", "answer": answer or ABSTENTION, "citations": citations,
                "evidence": evidence, "abstained": not citations,
                "reference": search_reference(state["decision"]["material"]),
                "cited_sentences": cited_sentences(answer, citations, evidence),
                "comparisons": compare_evidence(evidence),
            }
        return update

    def prepare_potential(state: WorkflowState) -> dict:
        source = state.get("source")
        if not source:
            return {"result": {"kind": "unsupported_potential", "reason": "选择其他势函数时，请先指定来源结构"}}
        try:
            settings = potential_settings(state["potential"], re.findall(r"[A-Z][a-z]?", source["formula"]),
                                          state.get("source_calculation", "energy"))
        except ValueError as error:
            return {"result": {"kind": "unsupported_potential", "reason": str(error)}}
        return {"potential_settings": settings}

    def approve(state: WorkflowState) -> dict:
        source = state.get("source")
        parameters = (
            {"material": source["formula"], "calculation": state.get("source_calculation", "energy"), "backend": "ase",
             "source": source_summary(source)} if source else
            {**state["decision"], "backend": state.get("backend", "mock")}
        )
        if state.get("potential_settings"):
            parameters["potential"] = state["potential_settings"]
        if state.get("energy_unit") and parameters["backend"] == "ase":
            parameters["energy_unit"] = state["energy_unit"]
        supplied = Parameters.model_validate(interrupt({
            "missing": ["approved"], "parameters": parameters,
            "evidence": state.get("evidence", []),
        }))
        return {
            "approved": supplied.approved,
            "trace": [*state["trace"], {"step": "approve", "approved": supplied.approved}],
        }

    def decline(state: WorkflowState) -> dict:
        return {"result": {"kind": "declined"}}

    def unsupported(state: WorkflowState) -> dict:
        return {"result": {"kind": "unsupported", "reason": "ASE backend supports aluminum only"}}

    def cancel_task(state: WorkflowState) -> dict:
        targets = state["cancel_targets"]
        if not targets:
            return {"result": {"kind": "cancellation_unavailable", "reason": "会话内没有正在等待或运行的任务，请指定任务 ID。"}}
        if len(targets) == 1:
            target = targets[0]
        else:
            options = [{"task_id": task_id, "formula": task["parameters"]["material"], "created_at": task["created_at"]}
                       for task_id in targets if (task := store.get(task_id))]
            selected = Parameters.model_validate(interrupt({"missing": ["source_task_id"], "source_options": options,
                                                           "purpose": "cancel"}))
            target = selected.source_task_id
        if state.get("require_approval") or state.get("profile") == "verified":
            approved = Parameters.model_validate(interrupt({
                "missing": ["approved"], "parameters": {"action": "cancel_task", "task_id": target},
                "purpose": "cancel_approval",
            }))
            if not approved.approved:
                return {"result": {"kind": "declined", "action": "cancel_task"}}
        status = store.cancel(target)
        if status != "cancelled":
            return {"result": {"kind": "cancellation_unavailable", "reason": "该任务已结束或不存在。"}}
        return {"result": {"kind": "task_cancelled", "task_id": target}}

    def queue(state: WorkflowState) -> dict:
        started = perf_counter()
        extra = {"conversation_id": state["conversation_id"]} if state.get("conversation_id") else {}
        if state.get("energy_unit") and (state.get("source") or state.get("backend") == "ase"):
            extra["energy_unit"] = state["energy_unit"]
        if source := state.get("source"):
            structure = {"xyz": source["xyz"], "cell": source["cell"], "sha256": source["sha256"]}
            if "structure_id" in source:
                structure.update(source_stage=source["stage"], source_structure_id=source["structure_id"])
            if state.get("potential_settings"):
                structure["potential"] = state["potential_settings"]
            task_id = submit(
                state["run_id"], source["formula"], state.get("source_calculation", "energy"), "normal", "ase", **extra,
                structure=structure,
                source_task_id=source["task_id"],
            )
            return {
                "result": {"kind": "task", "task_id": task_id, "source": source_summary(source)},
                "trace": [*state["trace"], {"step": "queue", "task_id": task_id, "elapsed_ms": elapsed(started)}],
            }
        decision = Decision.model_validate(state["decision"])
        assert decision.material is not None and decision.calculation is not None
        task_id = submit(
            state["run_id"], decision.material, decision.calculation, state["scenario"],
            state.get("backend", "mock"), **extra,
        )
        return {
            "result": {"kind": "task", "task_id": task_id, "evidence": state.get("evidence", [])},
            "trace": [*state["trace"], {
                "step": "queue", "task_id": task_id, "elapsed_ms": elapsed(started),
            }],
        }

    def after_clarify(state: WorkflowState) -> str:
        if "result" in state:
            return END
        if "cancel_targets" in state:
            return "cancel_task"
        if "source_candidates" in state:
            if not state.get("source"):
                return END
            return "prepare_potential" if state.get("potential", "emt") != "emt" else "approve"
        action = state["decision"]["action"]
        if action != "lookup" and state.get("potential", "emt") != "emt":
            return "prepare_potential"
        native = state.get("backend") == "ase"
        if action != "lookup" and native and state["decision"]["material"] != "aluminum":
            return "unsupported"
        if action in {"lookup", "research_calculate"}:
            return "retrieve"
        return "approve" if native or state.get("require_approval") or state.get("profile") == "verified" else "queue"

    def after_retrieve(state: WorkflowState) -> str:
        if state["decision"]["action"] != "lookup":
            return "approve"
        if state["trace"][-1].get("strategy") == "temperature_comparison":
            return "lookup"
        return "draft" if state.get("profile") == "verified" else "lookup"

    graph = StateGraph(WorkflowState)
    graph.add_node("plan", lambda state: plan_request(state, planner, store))
    graph.add_node("clarify", clarify)
    graph.add_node("retrieve", retrieve)
    graph.add_node("lookup", lookup)
    graph.add_node("draft", draft)
    graph.add_node("verify", verify)
    graph.add_node("approve", approve)
    graph.add_node("prepare_potential", prepare_potential)
    graph.add_node("decline", decline)
    graph.add_node("unsupported", unsupported)
    graph.add_node("queue", queue)
    graph.add_node("cancel_task", cancel_task)
    graph.add_edge(START, "plan")
    graph.add_edge("plan", "clarify")
    graph.add_conditional_edges(
        "clarify", after_clarify, ["retrieve", "approve", "prepare_potential", "queue", "unsupported", "cancel_task", END],
    )
    graph.add_conditional_edges("prepare_potential", lambda state: END if "result" in state else "approve", [END, "approve"])
    graph.add_conditional_edges("retrieve", after_retrieve, ["lookup", "draft", "approve"])
    graph.add_edge("draft", "verify")
    graph.add_conditional_edges(
        "verify", lambda state: END if "result" in state else "retrieve", [END, "retrieve"],
    )
    graph.add_conditional_edges(
        "approve", lambda state: "queue" if state["approved"] else "decline", ["queue", "decline"],
    )
    graph.add_edge("lookup", END)
    graph.add_edge("queue", END)
    graph.add_edge("cancel_task", END)
    graph.add_edge("decline", END)
    graph.add_edge("unsupported", END)
    return graph.compile(checkpointer=checkpoints)


def elapsed(started: float) -> float:
    return round((perf_counter() - started) * 1000, 2)
