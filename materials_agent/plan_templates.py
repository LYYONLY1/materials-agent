"""Immutable revisions of approved research plans."""

from contextlib import closing
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from .intent import EnergyUnit
from .potentials import Potential
from .research_plan import Calculate, ResearchPlan, Search, StepId, Structure, TemplateRef, require_structure
from .structures import OptimizationSettings
from .tasks import TaskConflict, TaskStore
from .tool_catalog import KnowledgeQuery, TaskId


class TemplateName(BaseModel):
    name: str = Field(min_length=1, max_length=80, pattern=r"\S")


class SaveTemplate(TemplateName):
    plan_id: TaskId


class CalculationParameters(BaseModel):
    model_config = ConfigDict(extra="forbid")

    backend: Literal["ase"] = "ase"
    potential: Potential | None = None
    optimization: OptimizationSettings | None = None
    energy_unit: EnergyUnit | None = None


class TemplateParameters(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sources: dict[StepId, TaskId] = Field(default_factory=dict)
    calculations: dict[StepId, CalculationParameters] = Field(default_factory=dict)
    queries: dict[StepId, KnowledgeQuery] = Field(default_factory=dict)


class InstantiateTemplate(TemplateParameters):
    conversation_id: TaskId | None = None


class ReviseTemplate(TemplateParameters):
    expected_version: int = Field(ge=1)
    name: str | None = Field(default=None, min_length=1, max_length=80, pattern=r"\S")
    restore_version: int | None = Field(default=None, ge=1)
    plan_id: TaskId | None = None


def template_view(row) -> dict:
    plan = ResearchPlan.model_validate_json(row["definition"])
    return {
        "id": row["id"], "name": row["name"], "version": row["version"], "origin_plan_id": row["origin_plan_id"],
        "parameters": {
            "sources": {step.id: step.task_id for step in plan.steps if isinstance(step, Structure)},
            "calculations": {
                step.id: {"backend": "ase", "potential": step.potential,
                          "optimization": (step.optimization or OptimizationSettings()).model_dump()
                          if step.calculation == "relaxation" else None, "energy_unit": step.energy_unit}
                for step in plan.steps if isinstance(step, Calculate)
            },
            "queries": {step.id: step.query for step in plan.steps if isinstance(step, Search)},
        },
        "plan": plan.model_dump(mode="json"),
    }


def template_row(db, template_id, version):
    row = db.execute("SELECT * FROM plan_templates WHERE id = ? AND version = ?", (template_id, version)).fetchone()
    if row is None:
        raise KeyError(template_id)
    return row


def list_templates(store: TaskStore):
    with closing(store.connect()) as db:
        rows = db.execute("""SELECT id, max(version) AS version, name FROM plan_templates
                             GROUP BY id ORDER BY name, id""").fetchall()
    return [dict(row) for row in rows]


def template_details(store, template_id, version):
    with closing(store.connect()) as db:
        return template_view(template_row(db, template_id, version))


def insert_template(db, template_id, version, name, definition, origin):
    db.execute("INSERT INTO plan_templates VALUES (?, ?, ?, ?, ?)",
               (template_id, version, name.strip(), definition, origin))
    return template_view(template_row(db, template_id, version))


def approved_definition(db, plan_id):
    source = db.execute("SELECT definition FROM research_plans WHERE id = ?", (plan_id,)).fetchone()
    if source is None:
        raise KeyError(plan_id)
    definition = ResearchPlan.model_validate_json(source["definition"])
    return definition.model_copy(update={"template": None, "conversation_id": None})


def save_template(store, request: SaveTemplate):
    with store.write() as db:
        definition = approved_definition(db, request.plan_id)
        return insert_template(db, uuid4().hex, 1, request.name, definition.model_dump_json(), request.plan_id)


def copy_template(store, template_id, version, name):
    with store.write() as db:
        row = template_row(db, template_id, version)
        return insert_template(db, uuid4().hex, 1, name, row["definition"], row["origin_plan_id"])


def bind_parameters(plan: ResearchPlan, request: TemplateParameters) -> ResearchPlan:
    stages = {step.id: step for step in plan.steps}
    edits = {}
    for values, model in ((request.sources, Structure), (request.calculations, Calculate), (request.queries, Search)):
        for name, value in values.items():
            if not isinstance(stages.get(name), model):
                raise ValueError(f"模板参数不适用于步骤 {name}")
            if isinstance(value, CalculationParameters):
                changes = value.model_dump(exclude={"backend"}, exclude_unset=True)
                if isinstance(changes.get("optimization"), dict):
                    original = stages[name].optimization or OptimizationSettings()
                    changes["optimization"] = {**original.model_dump(), **changes["optimization"]}
            else:
                changes = {"task_id" if model is Structure else "query": value}
            edits[name] = changes
    payload = plan.model_dump()
    payload["steps"] = [{**step, **edits.get(step["id"], {})} for step in payload["steps"]]
    return ResearchPlan.model_validate(payload)


def revise_template(store, template_id, request: ReviseTemplate):
    with store.write() as db:
        latest = db.execute("SELECT max(version) FROM plan_templates WHERE id = ?", (template_id,)).fetchone()[0]
        if latest is None:
            raise KeyError(template_id)
        if request.expected_version != latest:
            raise TaskConflict("模板版本已更新，请重新读取")
        if request.restore_version and (request.sources or request.calculations or request.queries):
            raise ValueError("回滚时请直接选取旧版本")
        if request.restore_version and request.plan_id:
            raise ValueError("回滚与替换计划需分别操作")
        row = template_row(db, template_id, request.restore_version or latest)
        plan = approved_definition(db, request.plan_id) if request.plan_id else ResearchPlan.model_validate_json(row["definition"])
        definition = bind_parameters(plan, request)
        return insert_template(db, template_id, latest + 1, request.name or row["name"],
                               definition.model_dump_json(), request.plan_id or row["origin_plan_id"])


def instantiate_template(store, template_id, version, request: InstantiateTemplate):
    data = template_details(store, template_id, version)
    plan = bind_parameters(ResearchPlan.model_validate(data["plan"]), request)
    sources = {}
    for step in plan.steps:
        if isinstance(step, Structure):
            source = require_structure(store, step.task_id, step.stage)
            sources[step.id] = {"task_id": step.task_id, "formula": source["formula"], "sha256": source["sha256"]}
    plan = plan.model_copy(update={
        "conversation_id": request.conversation_id, "template": TemplateRef(id=template_id, version=version),
    })
    return {"plan": plan.model_dump(mode="json"), "sources": sources}
