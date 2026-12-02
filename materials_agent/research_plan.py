"""Editable research plans whose steps exchange completed task outputs."""

import json
import re
from contextlib import closing
from graphlib import CycleError, TopologicalSorter
from typing import Annotated, Literal
from uuid import NAMESPACE_URL, uuid5

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator

from .calculator import VOLUME_SCALES
from .intent import EnergyUnit, control_intent, requested_energy_unit
from .planner import OfflinePlanner
from .potentials import Potential, PotentialConfigurationError
from .reports import report_markdown, verified_conclusions_markdown, verify_conclusions
from .structures import Approved, OptimizationSettings
from .tasks import MAX_ATTEMPTS, MAX_LOCAL_WORKER_SLOTS, TaskConflict, TaskStore
from .tool_catalog import KnowledgeQuery, StructureStage, TaskId
from .workflow import source_snapshot
from .worker import CALCULATION_TIMEOUT

StepId = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_-]{0,31}$")]
MAX_PLAN_STEPS = 32


class TemplateRef(BaseModel):
    id: TaskId
    version: int = Field(ge=1)


class Step(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: StepId


class Search(Step):
    kind: Literal["search"]
    query: KnowledgeQuery


class Structure(Step):
    kind: Literal["structure"]
    task_id: TaskId
    stage: StructureStage = "final"


class Calculate(Step):
    kind: Literal["calculate"]
    source: StepId
    evidence: StepId | None = None
    calculation: Literal["relaxation", "energy", "eos"]
    potential: Potential = "emt"
    optimization: OptimizationSettings | None = None
    energy_unit: EnergyUnit | None = None
    priority: int = Field(default=0, ge=-10, le=10)

    @model_validator(mode="after")
    def check_parameters(self):
        if self.evidence == self.source:
            raise ValueError("结构和资料需要引用不同步骤")
        if self.optimization and self.calculation != "relaxation":
            raise ValueError("优化设置只适用于几何优化")
        if self.energy_unit and self.calculation != "energy":
            raise ValueError("结果单位只适用于单点能量")
        return self


class Compare(Step):
    kind: Literal["compare"]
    before: StepId
    after: StepId


class NumericConclusion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    experiment: StepId
    dataset: str = Field(pattern=r"^[a-z][a-z0-9_]{0,39}$")
    point: int = Field(default=0, ge=0)
    field: str = Field(pattern=r"^[a-z][a-z0-9_]{0,63}$")
    value: FiniteFloat
    unit: str = Field(max_length=24)


class EvidenceQuotation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    evidence_id: str = Field(min_length=1, max_length=200, pattern=r"\S")
    excerpt: str = Field(min_length=1, max_length=600, pattern=r"\S")


class Report(Step):
    kind: Literal["report"]
    experiment: StepId
    evidence: StepId | None = None
    comparison: StepId | None = None
    claims: list[NumericConclusion] = Field(default_factory=list, max_length=16)
    quotations: list[EvidenceQuotation] = Field(default_factory=list, max_length=8)

    @model_validator(mode="after")
    def check_sources(self):
        sources = [item for item in (self.experiment, self.evidence, self.comparison) if item is not None]
        if len(set(sources)) != len(sources):
            raise ValueError("报告的实验、资料和对照步骤必须分别指定")
        if any(claim.experiment in {self.evidence, self.comparison} for claim in self.claims):
            raise ValueError("数值结论必须引用计算步骤")
        if self.quotations and not self.evidence:
            raise ValueError("引用摘录需要指定资料步骤")
        return self


PlanStep = Annotated[Search | Structure | Calculate | Compare | Report, Field(discriminator="kind")]


def dependencies(step: PlanStep) -> dict[str, tuple[str, ...]]:
    if isinstance(step, Calculate):
        inputs = {step.source: ("structure", "calculate")}
        if step.evidence:
            inputs[step.evidence] = ("search",)
        return inputs
    if isinstance(step, Compare):
        return {step.before: ("calculate",), step.after: ("calculate",)}
    if isinstance(step, Report):
        inputs = {name: (kind,) for name, kind in (
            (step.experiment, "calculate"), (step.evidence, "search"), (step.comparison, "compare"),
        ) if name is not None}
        inputs.update({claim.experiment: ("calculate",) for claim in step.claims})
        return inputs
    return {}


class ResearchPlan(BaseModel):
    message: str = Field(min_length=1, max_length=1200, pattern=r"\S")
    conversation_id: TaskId | None = None
    steps: list[PlanStep] = Field(min_length=1, max_length=MAX_PLAN_STEPS)
    parallelism: int = Field(default=1, ge=1, le=MAX_LOCAL_WORKER_SLOTS)
    failure_policy: Literal["continue", "stop"] = "continue"
    template: TemplateRef | None = None

    def ordered_steps(self) -> tuple[PlanStep, ...]:
        by_id = {step.id: step for step in self.steps}
        if len(by_id) != len(self.steps):
            raise ValueError("步骤 ID 必须唯一")
        graph = {}
        for step in self.steps:
            inputs = dependencies(step)
            if isinstance(step, Compare) and step.before == step.after:
                raise ValueError(f"{step.id} 需要两个不同的计算步骤")
            for name, kinds in inputs.items():
                if name not in by_id:
                    raise ValueError(f"{step.id} 引用的步骤 {name} 不存在")
                source = by_id[name]
                if source.kind not in kinds:
                    raise ValueError(f"{step.id} 无法使用 {name} 的输出")
                if isinstance(step, Compare) and source.calculation == "eos":
                    raise ValueError(f"{step.id} 的比较需要几何优化或单点能量")
            graph[step.id] = tuple(inputs)
        try:
            return tuple(by_id[name] for name in TopologicalSorter(graph).static_order())
        except CycleError as error:
            raise ValueError("计划包含循环依赖") from error

    @model_validator(mode="after")
    def check_dependencies(self):
        self.ordered_steps()
        return self


class PlanDraftRequest(BaseModel):
    message: Annotated[str, Field(min_length=1, max_length=1200, pattern=r"\S")]
    conversation_id: TaskId | None = None
    source_task_id: TaskId | None = None


class PlanSubmission(BaseModel):
    plan: ResearchPlan
    approved: Approved
    calculation_limit: int | None = Field(default=None, ge=0)


class PlanAdditions(BaseModel):
    steps: list[PlanStep] = Field(min_length=1, max_length=MAX_PLAN_STEPS - 1)


class ApprovedAdditions(PlanAdditions):
    base_step_count: int = Field(ge=1, le=MAX_PLAN_STEPS)
    calculation_limit: int = Field(ge=0)
    approved: Approved


class PlanControl(BaseModel):
    action: Literal["pause", "resume", "skip"]
    step_id: StepId | None = None

    @model_validator(mode="after")
    def check_step(self):
        if (self.action == "skip") != (self.step_id is not None):
            raise ValueError("跳过时必须指定步骤 ID")
        return self


class StepReview(BaseModel):
    action: Literal["continue_relaxation", "use_last_structure", "retry_backend", "retry_failed", "replace_structure", "stop"]
    attempt: int = Field(ge=0, le=1)
    source_task_id: TaskId | None = None

    @model_validator(mode="after")
    def check_source(self):
        if (self.action == "replace_structure") != (self.source_task_id is not None):
            raise ValueError("替换结构时必须指定来源任务 ID")
        return self


class StructureUnavailable(ValueError):
    pass


def draft_plan(request: PlanDraftRequest, store: TaskStore) -> ResearchPlan:
    query = request.message.casefold()
    if control_intent(query) is not None:
        raise ValueError("请明确说明要执行的步骤")
    task_ids = list(dict.fromkeys(re.findall(r"(?<![0-9a-f])[0-9a-f]{32}(?![0-9a-f])", query)))
    task_id = task_ids[0] if task_ids else request.source_task_id
    if task_id is None and request.conversation_id:
        task_id = store.current_source(request.conversation_id)
    if task_id is None:
        raise ValueError("请先固定会话结构，或在请求中填写来源任务 ID")
    steps: list[PlanStep] = []
    search = re.search(r"查询?|检索|\b(?:search|look up|find references)\b", query)
    if search:
        question = re.split(r"[,;，；。]|\bthen\b", query[search.end():], maxsplit=1)[0].strip()
        question = (question or request.message)[:300]
        steps.append(Search(id="evidence", kind="search", query=question))
    stage = "initial" if re.search(r"初始|initial", query) else "final"
    steps.append(Structure(id="source", kind="structure", task_id=task_id, stage=stage))
    relax = bool(re.search(r"优化|弛豫|\b(?:optimize|relax|relaxation)\b", query))
    eos = bool(re.search(r"体积扫描|状态方程|volume scan|equation of state", query))
    energy = bool(re.search(r"能量|复算|\b(?:energy|recalculate)\b", query))
    compare = bool(re.search(r"比较|对照|\bcompare\b", query))
    if not (relax or eos or energy):
        raise ValueError("请指定几何优化、单点能量或体积扫描")
    if compare and not relax:
        raise ValueError("自动生成能量对照时，请同时指定几何优化")
    potential = "morse" if re.search(r"\bmorse\b", query) else "mace" if re.search(r"\bmace\b", query) else "emt"
    source = "source"
    evidence = "evidence" if search else None
    if relax:
        steps.append(Calculate(id="relax", kind="calculate", source=source, evidence=evidence,
                               calculation="relaxation", potential=potential))
        source = "relax"
        evidence = None
    if energy or compare:
        steps.append(Calculate(id="energy", kind="calculate", source=source, evidence=evidence,
                               calculation="energy", potential=potential, energy_unit=requested_energy_unit(query)))
    if compare:
        steps.append(Compare(id="compare", kind="compare", before="relax", after="energy"))
    if eos:
        steps.append(Calculate(id="scan", kind="calculate", source=source, evidence=evidence,
                               calculation="eos", potential=potential))
    if re.search(r"报告|\breport\b", query):
        experiment = "scan" if eos else "energy" if energy or compare else "relax"
        steps.append(Report(id="report", kind="report", experiment=experiment,
                            evidence="evidence" if search else None, comparison="compare" if compare else None))
    if len(task_ids) > 1:
        steps = expand_candidates(steps, task_ids)
    plan = ResearchPlan(message=request.message, conversation_id=request.conversation_id, steps=steps,
                        parallelism=2 if len(task_ids) > 1 else 1)
    for step in plan.steps:
        if isinstance(step, Structure):
            require_structure(store, step.task_id, step.stage)
    return plan


def expand_candidates(template: list[PlanStep], task_ids: list[str]) -> list[PlanStep]:
    steps = [step for step in template if isinstance(step, Search)]
    for index, task_id in enumerate(task_ids, start=1):
        names = {step.id: f"{step.id}-{index}" for step in template if not isinstance(step, Search)}
        for step in template:
            if isinstance(step, Search):
                continue
            fields = {"id": names[step.id]}
            if isinstance(step, Structure):
                fields["task_id"] = task_id
            elif isinstance(step, Calculate):
                fields["source"] = names[step.source]
            elif isinstance(step, Compare):
                fields.update(before=names[step.before], after=names[step.after])
            elif isinstance(step, Report):
                fields.update(experiment=names[step.experiment], comparison=names.get(step.comparison))
            steps.append(step.model_copy(update=fields))
    return steps


def plan_record(row) -> dict:
    plan = ResearchPlan.model_validate_json(row["definition"])
    states = json.loads(row["state"])
    return {"plan_id": row["id"], "status": row["status"], "plan": plan.model_dump(mode="json"),
            "steps": states, "budget": plan_budget(plan, states)}


def plan_budget(plan: ResearchPlan, states: dict | None = None) -> dict:
    states = states or {}
    candidates = {
        (states.get(step.id, {}).get("replacement_task_id", step.task_id), step.stage)
        for step in plan.steps if isinstance(step, Structure)
    }
    calculations = [step for step in plan.steps if isinstance(step, Calculate)]
    recoveries = []
    submitted = set()
    for step in calculations:
        state = states.get(step.id, {})
        if task_id := state.get("task_id"):
            submitted.add(task_id)
        for review in state.get("reviews", []):
            if task_id := review.get("task_id"):
                submitted.add(task_id)
                if review["action"] in {"continue_relaxation", "retry_backend", "retry_failed"}:
                    recoveries.append((step, review))
    limit = len(calculations) + len(recoveries)
    optimization_steps = sum((step.optimization or OptimizationSettings()).max_steps for step in calculations
                             if step.calculation == "relaxation")
    optimization_steps += sum(
        review["observation"].get("additional_steps", (step.optimization or OptimizationSettings()).max_steps)
        for step, review in recoveries if step.calculation == "relaxation"
    )
    scan_points = len(VOLUME_SCALES) * (sum(step.calculation == "eos" for step in calculations)
                                       + sum(step.calculation == "eos" for step, _ in recoveries))
    return {
        "candidates": len(candidates), "calculation_steps": len(calculations),
        "calculation_limit": limit, "submitted_calculations": len(submitted), "model_calls_limit": 0,
        "step_limit": MAX_PLAN_STEPS,
        "worker_slots": min(plan.parallelism, limit), "optimization_steps_limit": optimization_steps, "scan_points": scan_points,
        "calculator_seconds_limit": limit * MAX_ATTEMPTS * CALCULATION_TIMEOUT,
    }


def load_plan(store: TaskStore, plan_id: str) -> dict | None:
    with closing(store.connect()) as db:
        row = db.execute("SELECT * FROM research_plans WHERE id = ?", (plan_id,)).fetchone()
    return plan_record(row) if row else None


def start_plan(store: TaskStore, plan_id: str, plan: ResearchPlan, calculation_limit: int | None = None) -> dict:
    if calculation_limit is not None and calculation_limit != plan_budget(plan)["calculation_limit"]:
        raise TaskConflict("预算与计划不一致，请重新核对并批准")
    definition = plan.model_dump_json()
    state = json.dumps({step.id: {"status": "pending"} for step in plan.steps})
    with store.write() as db:
        if plan.template and not db.execute(
            "SELECT 1 FROM plan_templates WHERE id = ? AND version = ?", (plan.template.id, plan.template.version),
        ).fetchone():
            raise ValueError("模板版本不存在")
        db.execute("""INSERT OR IGNORE INTO research_plans
                      (id, definition, state, status, initial_step_count) VALUES (?, ?, ?, 'running', ?)""",
                   (plan_id, definition, state, len(plan.steps)))
        row = db.execute("SELECT * FROM research_plans WHERE id = ?", (plan_id,)).fetchone()
        initial = ResearchPlan.model_validate_json(row["definition"])
        if row["initial_step_count"] is not None:
            initial = initial.model_copy(update={"steps": initial.steps[:row["initial_step_count"]]})
        if initial != plan:
            raise TaskConflict("幂等键已用于另一份计划")
    return plan_record(row)


def with_additions(current: ResearchPlan, additions: PlanAdditions) -> ResearchPlan:
    return ResearchPlan.model_validate({
        **current.model_dump(), "steps": [*current.steps, *additions.steps],
    })


def quote_additions(record: dict, additions: PlanAdditions) -> dict:
    plan = ResearchPlan.model_validate(record["plan"])
    expanded = with_additions(plan, additions)
    return {"base_step_count": len(plan.steps), "budget": plan_budget(expanded, record["steps"])}


def append_steps(store: TaskStore, plan_id: str, additions: ApprovedAdditions) -> dict | None:
    with store.write() as db:
        row = db.execute("SELECT * FROM research_plans WHERE id = ?", (plan_id,)).fetchone()
        if row is None:
            return None
        plan = ResearchPlan.model_validate_json(row["definition"])
        if len(plan.steps) != additions.base_step_count:
            if plan.steps[additions.base_step_count:] == additions.steps:
                return plan_record(row)
            raise TaskConflict("计划步骤已更新，请重新核对预算")
        expanded = with_additions(plan, additions)
        states = json.loads(row["state"])
        if additions.calculation_limit != plan_budget(expanded, states)["calculation_limit"]:
            raise TaskConflict("新增步骤超出已确认预算，请重新核对并批准")
        states.update({step.id: {"status": "pending"} for step in additions.steps})
        status = "paused" if row["status"] == "paused" else "running"
        db.execute("""UPDATE research_plans SET definition = ?, state = ?, status = ?,
                         initial_step_count = COALESCE(initial_step_count, ?) WHERE id = ?""",
                   (expanded.model_dump_json(), json.dumps(states, ensure_ascii=False), status, len(plan.steps), plan_id))
        updated = db.execute("SELECT * FROM research_plans WHERE id = ?", (plan_id,)).fetchone()
    return plan_record(updated)


def control_plan(store: TaskStore, plan_id: str, request: PlanControl) -> dict | None:
    with store.write() as db:
        row = db.execute("SELECT * FROM research_plans WHERE id = ?", (plan_id,)).fetchone()
        if row is None:
            return None
        status, states = row["status"], json.loads(row["state"])
        if request.action == "pause":
            if status not in {"running", "needs_input", "paused"}:
                raise TaskConflict("计划没有可暂停的工作")
            status = "paused"
        elif request.action == "resume":
            if status == "paused":
                status = "running"
        else:
            state = states.get(request.step_id)
            if state is None:
                return None
            if state["status"] not in {"pending", "needs_input", "skipped"}:
                raise TaskConflict("只能跳过尚未执行或等待处理的步骤")
            state["status"] = "skipped"
            if status != "paused":
                status = "running"
        db.execute("UPDATE research_plans SET state = ?, status = ? WHERE id = ?",
                   (json.dumps(states, ensure_ascii=False), status, plan_id))
        updated = db.execute("SELECT * FROM research_plans WHERE id = ?", (plan_id,)).fetchone()
    return plan_record(updated)


def require_structure(store, task_id, stage="final"):
    task = store.get(task_id)
    source = source_snapshot(task, stage) if task and task["status"] == "succeeded" else None
    if source is None:
        raise StructureUnavailable(f"任务 {task_id} 没有可用的已完成结构")
    return source


def compare_energies(before: dict, after: dict) -> dict:
    first, second = before["result"], after["result"]
    if (first["ase_version"], first["potential"], first["material"], first["atom_count"]) != (
        second["ase_version"], second["potential"], second["material"], second["atom_count"],
    ):
        raise ValueError("能量对照需要相同组成、原子数、势函数和 ASE 版本")
    initial, final = first["energy_ev_per_atom"], second["energy_ev_per_atom"]
    return {"before_task_id": before["id"], "after_task_id": after["id"],
            "before_ev_per_atom": initial, "after_ev_per_atom": final, "delta_ev_per_atom": final - initial}


def advance_plans(store, knowledge, prepare_calculation) -> None:
    with closing(store.connect()) as db:
        rows = db.execute("SELECT * FROM research_plans WHERE status = 'running'").fetchall()
    for row in rows:
        plan = ResearchPlan.model_validate_json(row["definition"])
        states = json.loads(row["state"])
        ordered = plan.ordered_steps()
        for step in ordered:
            state = states[step.id]
            if state["status"] not in {"pending", "running"}:
                continue
            inputs = [states[name]["status"] for name in dependencies(step)]
            if any(status in {"failed", "blocked", "skipped"} for status in inputs):
                state.update(status="blocked", error="上游步骤未成功")
            elif all(status == "completed" for status in inputs):
                if not isinstance(step, Calculate) or state["status"] == "running":
                    advance_with_observation(store, knowledge, prepare_calculation, plan, row["id"], step, states)
        dispatch = []
        budget = plan_budget(plan, states)
        available = plan.parallelism - sum(state["status"] == "running" for state in states.values())
        ready = sorted(
            (step for step in ordered if isinstance(step, Calculate) and states[step.id]["status"] == "pending"
             and all(states[name]["status"] == "completed" for name in dependencies(step))),
            key=lambda step: -step.priority,
        )
        for step in ready:
            if len(dispatch) >= available or stop_dispatch(plan, states):
                break
            if budget["submitted_calculations"] + len(dispatch) >= budget["calculation_limit"]:
                states[step.id].update(status="failed", error="已达到批准的计算次数")
                continue
            work = advance_with_observation(store, knowledge, prepare_calculation, plan, row["id"], step, states)
            if work is not None:
                dispatch.append((step.id, work))
        statuses = {state["status"] for state in states.values()}
        if dispatch or "running" in statuses:
            status = "running"
        elif "needs_input" in statuses:
            status = "needs_input"
        elif "pending" in statuses and not stop_dispatch(plan, states):
            status = "running"
        else:
            status = "failed" if "failed" in statuses else "completed"
        if dispatch or states != json.loads(row["state"]) or status != row["status"]:
            with store.write() as db:
                current = db.execute("SELECT * FROM research_plans WHERE id = ?", (row["id"],)).fetchone()
                if current is None or tuple(current) != tuple(row):
                    continue
                for step_id, work in dispatch:
                    try:
                        task_id = store.submit(**work, research_plan_id=row["id"], connection=db)
                        states[step_id].update(status="running", task_id=task_id)
                    except TaskConflict as error:
                        states[step_id].update(status="failed", error=str(error))
                db.execute("UPDATE research_plans SET state = ?, status = ? WHERE id = ?",
                           (json.dumps(states, ensure_ascii=False), status, row["id"]))


def stop_dispatch(plan, states):
    return plan.failure_policy == "stop" and any(
        state["status"] == "failed" or (
            state["status"] == "needs_input"
            and state["observation"]["code"] in {"backend_unavailable", "missing_structure"}
        )
        for state in states.values()
    )


def advance_with_observation(store, knowledge, prepare_calculation, plan, plan_id, step, states):
    state = states[step.id]
    try:
        return advance_step(store, knowledge, prepare_calculation, plan, plan_id, step, states)
    except PotentialConfigurationError as error:
        observe_issue(state, "backend_unavailable", str(error), "retry_backend")
    except StructureUnavailable as error:
        if isinstance(step, Structure):
            observe_issue(state, "missing_structure", str(error), "replace_structure")
        else:
            state.update(status="failed", error=str(error))
    except ValueError as error:
        state.update(status="failed", error=str(error))
    return None


def observe_issue(state, code, message, retry_action):
    attempt = state.get("recovery_count", 0)
    observation = {"code": code, "message": message, "attempt": attempt}
    if attempt == 0:
        observation["actions"] = [retry_action, "stop"]
        state.update(status="needs_input", observation=observation)
    else:
        state.update(status="failed", error=message, observation=observation)


def observe_relaxation(task, state):
    result = task["result"]
    last = (result.get("trajectory") or [{}])[-1]
    residual = last.get("optimizer_max_force_ev_per_angstrom", result.get("max_force_ev_per_angstrom"))
    threshold = result.get("force_threshold_ev_per_angstrom")
    attempt = state.get("recovery_count", 0)
    actions = ["use_last_structure", "stop"]
    observation = {
        "code": "non_convergence", "message": "优化达到步数上限", "attempt": attempt,
        "steps": result.get("steps"), "residual_ev_per_angstrom": residual,
        "threshold_ev_per_angstrom": threshold,
    }
    if residual is None or threshold is None or not result.get("structure_xyz") or not result.get("optimization"):
        state.update(status="failed", error="优化结果缺少残余力、阈值或末步结构",
                     observation={"code": "missing_output", "attempt": attempt})
        return
    if attempt == 0:
        actions.insert(0, "continue_relaxation")
        observation["additional_steps"] = max(OptimizationSettings().max_steps, result["optimization"]["max_steps"])
    observation["actions"] = actions
    state.update(status="needs_input", observation=observation)


def review_step(store: TaskStore, plan_id: str, step_id: str, request: StepReview) -> dict | None:
    with store.write() as db:
        row = db.execute("SELECT * FROM research_plans WHERE id = ?", (plan_id,)).fetchone()
        if row is None:
            return None
        record = plan_record(row)
        state = record["steps"].get(step_id)
        if state is None:
            return None
        observation = state.get("observation", {})
        if (state["status"] not in {"needs_input", "failed"} or request.attempt != observation.get("attempt")
                or request.action not in observation.get("actions", [])):
            raise TaskConflict("当前步骤没有对应的待确认操作")
        if request.action == "replace_structure":
            step = next(step for step in record["plan"]["steps"] if step["id"] == step_id)
            require_structure(store, request.source_task_id, step["stage"])
            state["replacement_task_id"] = request.source_task_id
        if request.action == "continue_relaxation":
            state["continuation"] = {"task_id": state["task_id"], "max_steps": observation["additional_steps"]}
        if request.action == "retry_failed":
            state["retry_task_id"] = state["task_id"]
        resolution = {"observation": state.pop("observation"), "action": request.action}
        if task_id := state.get("task_id"):
            resolution["task_id"] = task_id
        state.setdefault("reviews", []).append(resolution)
        if request.action == "use_last_structure":
            state["status"] = "completed"
        elif request.action == "stop":
            state.update(status="failed", error=observation["message"])
        else:
            state.update(status="pending", recovery_count=request.attempt + 1)
            state.pop("task_id", None)
            state.pop("error", None)
            plan = ResearchPlan.model_validate(record["plan"])
            restarting = {step_id}
            for step in plan.ordered_steps():
                if record["steps"][step.id]["status"] == "blocked" and restarting.intersection(dependencies(step)):
                    record["steps"][step.id] = {"status": "pending"}
                    restarting.add(step.id)
        record["status"] = "paused" if row["status"] == "paused" else "running"
        db.execute("UPDATE research_plans SET state = ?, status = ? WHERE id = ?",
                   (json.dumps(record["steps"], ensure_ascii=False), record["status"], plan_id))
        record["budget"] = plan_budget(ResearchPlan.model_validate(record["plan"]), record["steps"])
    return record


def advance_step(store, knowledge, prepare_calculation, plan, plan_id, step, states):
    state = states[step.id]
    if isinstance(step, Search):
        decision, _ = OfflinePlanner().decide(step.query)
        hits = knowledge.search(step.query, decision.material, limit=12)
        state.update(status="completed", hits=[
            hit for hit in hits if hit.get("material") in {None, decision.material}
        ][:3])
    elif isinstance(step, Structure):
        task_id = state.get("replacement_task_id", step.task_id)
        require_structure(store, task_id, step.stage)
        state.update(status="completed", task_id=task_id, stage=step.stage)
    elif isinstance(step, Calculate):
        if state["status"] == "pending":
            key = f"materials-agent:plan-step:{plan_id}:{step.id}"
            if count := state.get("recovery_count"):
                key += f":recovery:{count}"
            run_id = uuid5(NAMESPACE_URL, key).hex
            if retry_id := state.get("retry_task_id"):
                previous = store.get(retry_id)
                if previous is None or previous["status"] != "failed":
                    raise ValueError("原失败任务不可用于重试")
                parameters = {name: value for name, value in previous["parameters"].items() if name != "research_plan_id"}
                return {"run_id": run_id, **parameters}
            parent = states[step.source]
            continuation = state.get("continuation")
            if continuation:
                previous = store.get(continuation["task_id"])
                source = require_structure(store, continuation["task_id"])
                settings = {**previous["result"]["optimization"], "max_steps": continuation["max_steps"]}
                resumed = step.model_copy(update={"optimization": OptimizationSettings.model_validate(settings)})
                formula, structure = prepare_calculation(resumed, source)
                original_potential = previous["result"]["potential"]
                if step.potential != "emt" and structure.get("potential") != original_potential:
                    raise ValueError("续算要求沿用原势函数配置")
            else:
                source = require_structure(store, parent["task_id"], parent.get("stage", "final"))
                formula, structure = prepare_calculation(step, source)
            structure.update(sha256=source["sha256"], source_stage=source["stage"],
                             source_structure_id=source["structure_id"])
            return {
                "run_id": run_id, "material": formula, "calculation": step.calculation,
                "scenario": "normal", "backend": "ase", "structure": structure,
                "source_task_id": source["task_id"], "conversation_id": plan.conversation_id,
                "energy_unit": step.energy_unit, "priority": step.priority,
            }
        else:
            task = store.get(state["task_id"])
            if task is None:
                state.update(status="failed", error="计划的计算任务不存在")
            elif task["status"] == "succeeded":
                result = task["result"] or {}
                if step.calculation == "relaxation" and result.get("converged") is False:
                    observe_relaxation(task, state)
                elif step.calculation == "relaxation" and result.get("converged") is not True:
                    state.update(status="failed", error="优化结果缺少收敛状态",
                                 observation={"code": "missing_output", "fields": ["converged"]})
                else:
                    state["status"] = "completed"
            elif task["status"] in {"failed", "cancelled"}:
                reason = task["error"] or "任务已取消"
                if task.get("error_category") == "backend_unavailable":
                    observe_issue(state, "backend_unavailable", reason, "retry_backend")
                else:
                    state.update(status="failed", error=reason)
                    if task["status"] == "failed" and not state.get("recovery_count"):
                        state["observation"] = {
                            "code": task.get("error_category") or "execution", "message": reason,
                            "attempt": 0, "actions": ["retry_failed"],
                        }
    elif isinstance(step, Compare):
        before = store.get(states[step.before]["task_id"])
        after = store.get(states[step.after]["task_id"])
        state.update(status="completed", **compare_energies(before, after))
    elif isinstance(step, Report):
        names = dict.fromkeys([step.experiment, *(claim.experiment for claim in step.claims)])
        tasks = {name: store.get(states[name]["task_id"]) for name in names}
        evidence = states[step.evidence]["hits"] if step.evidence else []
        verification = verify_conclusions(step.claims, step.quotations, tasks, evidence)
        if verification["status"] != "verified":
            state.update(status="failed", error="报告结论核验未通过", verification=verification)
        else:
            state.update(status="completed", task_id=states[step.experiment]["task_id"], verification=verification)


def plan_report(store, record, step_id, base_url) -> str:
    plan = ResearchPlan.model_validate(record["plan"])
    by_id = {step.id: step for step in plan.steps}
    report = by_id.get(step_id)
    if not isinstance(report, Report) or record["steps"][step_id]["status"] != "completed":
        raise ValueError("报告步骤尚未完成")
    states = record["steps"]
    task = store.get(states[step_id]["task_id"])
    evidence = states[report.evidence]["hits"] if report.evidence else []
    markdown = report_markdown(task, evidence, base_url)
    if verification := states[step_id].get("verification"):
        if verification["status"] != "verified":
            raise ValueError("报告结论核验未通过")
        markdown += verified_conclusions_markdown(verification, base_url)
    if report.comparison:
        comparison = states[report.comparison]
        markdown += "\n## 能量对照\n\n"
        for key, label in (("before", "基准能量"), ("after", "对照能量")):
            markdown += f"- [{label}]({base_url.rstrip('/')}/?experiment={comparison[key + '_task_id']}) · {comparison[key + '_ev_per_atom']:.10g} eV/atom\n"
        markdown += f"- 差值 · {comparison['delta_ev_per_atom']:.10g} eV/atom\n"
    ordered = plan.ordered_steps()
    relevant = {step_id}
    for step in reversed(ordered):
        if step.id in relevant:
            relevant.update(dependencies(step))
    accepted = [
        review for step in ordered if step.id in relevant for review in states[step.id].get("reviews", [])
        if review["action"] == "use_last_structure"
    ]
    if accepted:
        markdown += "\n## 未收敛结构\n\n"
        for review in accepted:
            link = f"{base_url.rstrip('/')}/?experiment={review['task_id']}"
            force = review["observation"]["residual_ev_per_angstrom"]
            markdown += f"- 经确认使用[未收敛末步结构]({link})，残余力 {force:.6g} eV/Å。\n"
    return markdown
