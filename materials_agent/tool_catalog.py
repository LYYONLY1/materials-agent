"""Typed operations available to the materials planner."""

from dataclasses import dataclass
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, TypeAdapter
from typing_extensions import NotRequired, TypedDict

TaskId = Annotated[str, Field(pattern=r"^[a-f0-9]{32}$")]
KnowledgeQuery = Annotated[str, Field(min_length=1, max_length=300)]
ExperimentLimit = Annotated[int, Field(ge=1, le=50)]
StructureStage = Literal["initial", "final"]
StructureStep = Annotated[int, Field(ge=0)]
ReportFormat = Literal["md", "html", "csv", "bib"]


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    input: Any
    output: Any
    method: str
    path: str
    read_only: bool
    preconditions: tuple[str, ...] = ()
    units: tuple[str, ...] = ()
    errors: tuple[str, ...] = ("invalid_input",)

    def model_description(self) -> dict:
        return {
            "name": self.name,
            "description": " ".join((self.description, *self.preconditions)),
            "parameters": {"type": "object", **TypeAdapter(self.input).json_schema()},
        }

    def describe(self) -> dict:
        return {
            "model_tool": {"type": "function", "function": self.model_description()},
            "output_schema": TypeAdapter(self.output).json_schema(),
            "method": self.method, "path": self.path, "read_only": self.read_only,
            "preconditions": self.preconditions, "units": self.units, "errors": self.errors,
        }


class ToolValidation(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    arguments: dict[str, Any]


class TaskInput(BaseModel):
    task_id: TaskId


class StructureInput(TaskInput):
    stage: StructureStage = "final"
    step: StructureStep | None = None


class ReportInput(TaskInput):
    format: ReportFormat = "md"


class ExperimentListInput(BaseModel):
    limit: ExperimentLimit = 20


class RunInput(BaseModel):
    run_id: TaskId


class TaskQueued(BaseModel):
    task_id: TaskId


class SearchResult(TypedDict):
    hits: list[dict]
    comparisons: NotRequired[list[dict]]


class ExperimentList(TypedDict):
    experiments: list[dict]


class TaskResult(TypedDict):
    id: TaskId
    run_id: str
    status: Literal["queued", "running", "succeeded", "failed", "cancelled"]
    attempts: int
    remote_execution: NotRequired[dict]
    parameters: dict
    result: dict | None
    error: str | None
    created_at: float
    updated_at: float
    events: list[dict]
    recovery: NotRequired[dict]
    reproduction: NotRequired[dict]
    error_category: NotRequired[str | None]
    outcome: NotRequired[str]


class RelativeEnergyResult(TypedDict):
    kind: Literal["adsorption", "vacancy", "surface"]
    value: float
    unit: Literal["eV", "eV/Å²"]
    formula: str
    potential: str
    ase_version: str
    references: list[dict]
    chemical_potentials_ev_per_atom: NotRequired[dict[str, float]]
    face_area_angstrom2: NotRequired[float]
    face_count: NotRequired[int]


class PlanPreview(TypedDict):
    decision: dict
    source_options: list[dict]


class RunResult(TypedDict):
    run_id: TaskId
    status: Literal["pending", "needs_input", "completed", "superseded"]
    missing: list[str]
    pending_parameters: dict | None
    pending_evidence: list[dict]
    source_options: list[dict]
    purpose: str | None
    result: dict | None
    trace: list[dict]
    profile: str
    audit: dict
    request_parameters: dict
    revision_of: NotRequired[str]
    superseded_by: NotRequired[str]
