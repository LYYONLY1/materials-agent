import asyncio
import json
import os
import re
import sqlite3
from hashlib import sha256
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from threading import Lock
from time import monotonic
from typing import Annotated, Literal, get_args
from uuid import NAMESPACE_URL, uuid4, uuid5

from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi import Path as fastapi_path
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, RedirectResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command
from pydantic import BaseModel, Field, StrictBool, TypeAdapter, model_validator
from pydantic import ValidationError
from typing_extensions import TypedDict

from .harness import Profile, summarize
from .data_lock import data_lock
from .evidence_quantities import EvidenceClaim, check_claim, compare_evidence
from .execution_policy import ExecutionPolicy, RequestLimit
from .intent import EnergyUnit
from .knowledge_library import KnowledgeLibrary
from .material_metadata import MaterialFilters
from .observability import TraceRates, task_trace, trace_view
from .planner import ChatCompletionsPlanner, Material, ModelCapabilities, OfflinePlanner, Planner, PlannerFailure
from .project_access import ProjectAccess, install_project_access
from .plan_templates import (
    InstantiateTemplate, ReviseTemplate, SaveTemplate, TemplateName, copy_template, instantiate_template,
    list_templates, revise_template, save_template, template_details,
)
from .research_plan import (
    ApprovedAdditions, Calculate, PlanAdditions, PlanControl, PlanDraftRequest, PlanSubmission,
    ResearchPlan, StepId, StepReview, advance_plans, append_steps, control_plan, draft_plan,
    load_plan, plan_budget, plan_report, quote_additions, review_step, start_plan,
)
from .structures import (
    EMT_ELEMENTS, MAX_ATOMS, PROPERTY_AMPLITUDES, Approved, DynamicsSettings, ExperimentRequest, StructureCalculation, StructureRequest,
    geometry_metadata, minimum_distance, parse_structure, require_periodic_cubic, validate_property_structure,
)
from .tasks import MAX_LOCAL_WORKER_SLOTS, TaskConflict, TaskStore
from .tool_catalog import (
    ExperimentLimit, ExperimentList, ExperimentListInput, KnowledgeQuery, PlanPreview, RelativeEnergyResult,
    ReportFormat, ReportInput, RunInput, RunResult, SearchResult, StructureInput, StructureStage, StructureStep,
    TaskId, TaskInput, TaskQueued, TaskResult, Tool, ToolValidation,
)
from .relative_energy import RelativeEnergyRequest, relative_energy
from .route_replay import RouteFeedback, fingerprint, route_record, router_fingerprint
from .semantic_search import SearchMode
from .reports import report_bibtex, report_csv, report_html, report_markdown
from .reproduction import MAX_BUNDLE_BYTES, pack_reproduction, read_reproduction, reproduction_environment
from .remote_ase import Executor, RemoteConfig, Resources
from .properties import fit_diffusion
from .potentials import Potential, PotentialConfigurationError, potential_capabilities, potential_settings, potential_signature
from .espresso import EspressoInput, espresso_deck, espresso_runtime, parse_espresso_output, pseudopotential_hashes
from .transforms import Transformation, transformed
from .worker import run_worker
from .workflow import Backend, Parameters, Scenario, build_workflow, plan_request, source_snapshot, source_summary

EVENT_PAGE_SIZE = 50
HEARTBEAT_SECONDS = 10


Identifier = TaskId
ConversationPath = Annotated[str, fastapi_path(pattern=r"^[a-f0-9]{32}$")]

class ConversationSource(BaseModel):
    task_id: Identifier | None


class StructurePreviewRequest(StructureRequest):
    transformations: list[Transformation] = Field(default_factory=list, max_length=8)


class StructureExperimentRequest(ExperimentRequest):
    transformations: list[Transformation] = Field(default_factory=list, max_length=8)
    reuse_cached: StrictBool = False
    executor: Executor = "local"
    resources: Resources | None = None
    expected_potential_signature: Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")] | None = None


class EspressoOutput(BaseModel):
    output: str = Field(min_length=1, max_length=1_000_000)


class EspressoSubmission(EspressoInput):
    approved: Approved


Tag = Annotated[str, Field(min_length=1, max_length=32)]


class ExperimentNotes(BaseModel):
    tags: list[Tag] = Field(default_factory=list, max_length=12)
    notes: str = Field(default="", max_length=6000)
    conclusion: str = Field(default="", max_length=4000)
    comparisons: list[Identifier] = Field(default_factory=list, max_length=12)


class RunRequest(BaseModel):
    message: str = Field(min_length=1, max_length=1200, pattern=r"\S")
    scenario: Scenario = "normal"
    require_approval: bool = False
    backend: Backend = "mock"
    profile: Profile = "standard"
    conversation_id: Identifier | None = None
    source_task_id: Identifier | None = None
    potential: Potential = "emt"

    @model_validator(mode="after")
    def validate_backend(self):
        if self.backend == "ase" and self.scenario != "normal":
            raise ValueError("Fault injection is only available for the mock backend")
        if self.source_task_id and self.scenario != "normal":
            raise ValueError("Structure follow-up requires a real calculation")
        if self.potential != "emt" and self.backend != "ase":
            raise ValueError("选择势函数时使用 ASE 后端")
        return self


class ProjectPreferences(BaseModel):
    backend: Backend | None = None
    profile: Profile | None = None
    require_approval: bool | None = None


class RunRevision(BaseModel):
    message: str | None = Field(default=None, min_length=1, max_length=1200, pattern=r"\S")
    backend: Backend | None = None
    profile: Profile | None = None
    scenario: Scenario | None = None
    source_task_id: Identifier | None = None
    potential: Potential | None = None


class RunFavorite(BaseModel):
    favorite: StrictBool


class KnowledgeSearch(MaterialFilters):
    q: KnowledgeQuery
    material: Material | None = None
    mode: SearchMode = "hybrid"


DiffusionStart = Annotated[float, Field(ge=0, le=400)]
DiffusionEnd = Annotated[float, Field(gt=0, le=400)]


class DiffusionInput(TaskInput):
    start_fs: DiffusionStart
    end_fs: DiffusionEnd


class StructurePreview(TypedDict):
    formula: str
    atom_count: int
    xyz: str
    cell: float
    lattice: list[list[float]]
    pbc: list[bool]
    derivation: dict | None
    diagnostics: dict


class EspressoResult(TypedDict):
    qe_version: str
    job_done: bool
    electronic_converged: bool | None
    formula: str
    atom_count: int
    energy_ev: float | None
    fermi_ev: float | None
    k_points: list[dict]
    bands: list[dict]
    band_run: bool


class DiffusionResult(TypedDict):
    start_fs: float
    end_fs: float
    points: int
    r_squared: float
    slope_angstrom2_per_fs: float
    half_slopes_angstrom2_per_fs: list[float]
    diffusion_m2_per_s: float | None


class CancellationResult(TypedDict):
    status: Literal["cancelled"]


TOOLS = {tool.name: tool for tool in (
    Tool("search_knowledge", "Find evidence in the local materials knowledge base.",
         KnowledgeSearch, SearchResult, "GET", "/api/knowledge/search", True),
    Tool("get_task_structure", "Read an initial, final or trajectory-frame structure as extxyz.",
         StructureInput, str, "GET", "/api/tasks/{task_id}/structure", True,
         ("The selected task and structure stage or frame must exist.",), ("Å",),
         ("invalid_input", "not_found")),
    Tool("submit_experiment", "Queue an ASE calculation with an explicit atomic structure.",
         StructureExperimentRequest, TaskQueued, "POST", "/api/experiments", False,
         ("Requires user approval and a structure compatible with the selected potential and calculation.",),
         ("Å", "eV", "eV/Å", "K", "fs", *get_args(EnergyUnit)),
         ("invalid_input", "conflict")),
    Tool("get_task_status", "Read task status, recorded results, and worker events.",
         TaskInput, TaskResult, "GET", "/api/tasks/{task_id}", True,
         ("The task must exist.",), errors=("invalid_input", "not_found")),
    Tool("list_experiments", "List recent structure calculations.",
         ExperimentListInput, ExperimentList, "GET", "/api/experiments", True),
    Tool("relative_energy", "Compare completed ASE/EMT tasks for adsorption, vacancy or surface energy.",
         RelativeEnergyRequest, RelativeEnergyResult, "POST", "/api/analysis/relative-energy", True,
         ("Use compatible completed tasks calculated with the same ASE version.",), ("eV", "eV/Å²"),
         ("invalid_input", "not_found")),
    Tool("export_task_report", "Export an experiment report as Markdown, HTML, CSV or BibTeX.",
         ReportInput, str, "GET", "/api/tasks/{task_id}/report.{format}", True,
         ("The task must exist.",), errors=("invalid_input", "not_found")),
    Tool("preview_plan", "Classify a research request and show candidate structures.",
         RunRequest, PlanPreview, "POST", "/api/plans/preview", True,
         errors=("invalid_input", "planner_unavailable")),
    Tool("start_run", "Create a research run and return the approval or result state.",
         RunRequest, RunResult, "POST", "/api/runs", False,
         ("Set require_approval to request approval for simulated submissions as well as ASE calculations.",),
         errors=("invalid_input", "conflict", "planner_unavailable")),
    Tool("get_run", "Read a research run's parameters, pending fields and result.",
         RunInput, RunResult, "GET", "/api/runs/{run_id}", True,
         ("The run must exist.",), errors=("invalid_input", "not_found")),
    Tool("preview_structure", "Read or transform a structure and return normalized extxyz.",
         StructurePreviewRequest, StructurePreview, "POST", "/api/structures/preview", True,
         ("Supply a valid structure in the selected format.",), ("Å",)),
    Tool("cancel_task", "Cancel a queued or running task by ID.",
         TaskInput, CancellationResult, "POST", "/api/tasks/{task_id}/cancel", False,
         ("The task must exist and be active or already cancelled.",),
         errors=("invalid_input", "not_found", "conflict")),
    Tool("fit_diffusion", "Fit a diffusion coefficient over a selected MSD window.",
         DiffusionInput, DiffusionResult, "GET", "/api/tasks/{task_id}/diffusion", True,
         ("Requires a molecular dynamics task with multi-origin MSD and at least ten points in the window.",),
         ("fs", "Å²/fs", "m²/s"), ("invalid_input", "not_found")),
    Tool("export_espresso_input", "Generate a Quantum ESPRESSO input deck.",
         EspressoInput, str, "POST", "/api/espresso/input", True,
         ("Supply structure, k-point and pseudopotential settings.",), ("Å", "Ry")),
    Tool("submit_espresso", "Queue an approved local Quantum ESPRESSO SCF job.",
         EspressoSubmission, TaskQueued, "POST", "/api/espresso/jobs", False,
         ("Requires approval, a local pw.x executable and local pseudopotentials.",), ("Å", "Ry"),
         ("invalid_input", "conflict", "backend_unavailable")),
    Tool("import_espresso_output", "Parse convergence, energies and bands from pw.x output.",
         EspressoOutput, EspressoResult, "POST", "/api/espresso/output", True,
         ("The output must contain a structure and a parseable electronic step.",), ("eV", "Å⁻¹")),
)}


def create_app(data_dir: Path, *, start_worker: bool = True,
               planner: Planner | None = None, worker_slots: int | None = None,
               trace_rates: TraceRates | None = None, project_access: ProjectAccess | None = None) -> FastAPI:
    locks = [Lock() for _ in range(32)]
    versions = {
        "router_sha256": router_fingerprint(),
        "tool_contract_sha256": fingerprint([tool.describe() for tool in TOOLS.values()]),
    }
    rates = trace_rates if trace_rates is not None else TraceRates.model_validate_json(os.getenv("MATERIALS_TRACE_RATES", "{}"))
    slots = int(os.getenv("MATERIALS_WORKER_SLOTS", "2")) if worker_slots is None else worker_slots
    if not 1 <= slots <= MAX_LOCAL_WORKER_SLOTS:
        raise ValueError(f"MATERIALS_WORKER_SLOTS 必须在 1–{MAX_LOCAL_WORKER_SLOTS} 之间")
    config = os.getenv("MATERIALS_ACCESS_FILE")
    access = project_access if project_access is not None else (
        ProjectAccess.model_validate_json(Path(config).read_text(encoding="utf-8")) if config else None
    )
    policy = access.permissions if access else ExecutionPolicy(
        external_files=True, model_context=True, external_tools=os.getenv("MATERIALS_ALLOW_NETWORK_TOOLS") == "1",
    )
    remote_file = os.getenv("MATERIALS_REMOTE_CONFIG") if policy.external_tools else None
    remote = RemoteConfig.model_validate_json(Path(remote_file).read_text(encoding="utf-8")) if remote_file else None

    def batch_resources(record: dict) -> dict:
        record["budget"]["local_worker_slots"] = slots
        return record

    def run_lock(run_id: str):
        return locks[hash(run_id) % len(locks)]

    def view_run(snapshot):
        reading = run_view(snapshot)
        reading["request_parameters"] = {field: snapshot.values[field] for field in
                                         ("message", "backend", "profile", "scenario", "potential") if field in snapshot.values}
        if snapshot.values.get("revision_of"):
            reading["revision_of"] = snapshot.values["revision_of"]
        successor = app.state.store.successor(reading["run_id"])
        if successor:
            reading.update(status="superseded", superseded_by=successor, missing=[],
                           pending_parameters=None, pending_evidence=[], source_options=[])
        return reading

    @asynccontextmanager
    async def lifespan(app):
        data_dir.mkdir(parents=True, exist_ok=True)
        with data_lock(data_dir):
            store = TaskStore(data_dir / "tasks.sqlite", max_active_tasks=access.max_active_tasks if access else None,
                              allow_submission=policy.task_submission, remote=remote)
            connection = sqlite3.connect(data_dir / "checkpoints.sqlite", check_same_thread=False)
            try:
                app.state.store = store
                app.state.knowledge = KnowledgeLibrary(data_dir, allow_external=policy.external_files)
                app.state.planner = (planner or configured_planner()) if policy.model_context else OfflinePlanner()
                app.state.graph = build_workflow(
                    app.state.planner,
                    SqliteSaver(connection), store.submit, app.state.knowledge, store=store,
                )
                worker = asyncio.create_task(run_worker(
                    store, lambda: advance_plans(store, app.state.knowledge, prepare_plan_calculation), worker_slots=slots,
                )) if start_worker else None
                try:
                    yield
                finally:
                    if worker is not None:
                        worker.cancel()
                        with suppress(asyncio.CancelledError):
                            await worker
            finally:
                connection.close()

    app = FastAPI(title="Materials Agent", lifespan=lifespan)
    app.add_middleware(RequestLimit, max_bytes=policy.max_request_bytes)
    web = Path(__file__).with_name("web")
    app.mount("/assets", StaticFiles(directory=web), name="assets")
    if access:
        install_project_access(app, access, web)
    else:
        @app.get("/api/session", include_in_schema=False)
        def local_session():
            return {"role": "local"}

    @app.exception_handler(TaskConflict)
    async def task_conflict(_request: Request, error: TaskConflict):
        return JSONResponse({"detail": str(error)}, status_code=409)

    @app.get("/", include_in_schema=False)
    def index(run: str | None = None):
        if run and re.fullmatch(r"[a-f0-9]{32}", run):
            return RedirectResponse(f"/agent?run={run}")
        return FileResponse(web / "lab.html")

    @app.get("/agent", include_in_schema=False)
    def agent():
        return FileResponse(Path(__file__).with_name("console.html"))

    @app.get("/api/health")
    def health():
        return {"status": "ok"}

    @app.get("/api/capabilities")
    def capabilities():
        active = app.state.planner
        model = getattr(active, "capabilities", ModelCapabilities(tool_calling=False))
        return {
            "knowledge_materials": get_args(Material),
            "permissions": policy.model_dump(),
            "executors": ["local", *(["ssh"] if remote else []), *(["slurm"] if remote and remote.slurm else [])],
            "model": {"name": getattr(active, "model", None), **model.model_dump()},
            "calculation_backends": {
                "ase": {
                    "calculator": "EMT", "elements": EMT_ELEMENTS, "max_atoms": MAX_ATOMS,
                    "calculations": get_args(StructureCalculation), "builtin_sample": "aluminum",
                    "potentials": ["emt", "morse", "mace"],
                    "potential_details": potential_capabilities(get_args(StructureCalculation), EMT_ELEMENTS),
                },
                "mock": {"simulated": True},
            },
        }

    @app.get("/api/tools")
    def tool_catalog():
        return {"tools": [tool.describe() for tool in TOOLS.values()]}

    @app.post("/api/research-plans/preview")
    def preview_research_plan(request: PlanDraftRequest):
        try:
            return draft_plan(request, app.state.store)
        except ValueError as error:
            raise HTTPException(422, str(error)) from error

    def template_operation(operation, *args):
        try:
            return operation(app.state.store, *args)
        except KeyError as error:
            raise HTTPException(404, "找不到计划或模板版本") from error
        except TaskConflict as error:
            raise HTTPException(409, str(error)) from error
        except ValueError as error:
            raise HTTPException(422, str(error)) from error

    @app.get("/api/plan-templates")
    def get_plan_templates():
        return {"templates": list_templates(app.state.store)}

    @app.post("/api/plan-templates", status_code=201)
    def create_plan_template(request: SaveTemplate):
        return template_operation(save_template, request)

    @app.get("/api/plan-templates/{template_id}/versions/{version}")
    def get_plan_template(template_id: TaskId, version: int):
        return template_operation(template_details, template_id, version)

    @app.post("/api/plan-templates/{template_id}/versions", status_code=201)
    def create_template_version(template_id: TaskId, request: ReviseTemplate):
        return template_operation(revise_template, template_id, request)

    @app.post("/api/plan-templates/{template_id}/versions/{version}/copy", status_code=201)
    def duplicate_template(template_id: TaskId, version: int, request: TemplateName):
        return template_operation(copy_template, template_id, version, request.name)

    @app.post("/api/plan-templates/{template_id}/versions/{version}/preview")
    def preview_template(template_id: TaskId, version: int, request: InstantiateTemplate):
        return template_operation(instantiate_template, template_id, version, request)

    @app.post("/api/research-plans/budget")
    def preview_research_budget(plan: ResearchPlan):
        return {**plan_budget(plan), "local_worker_slots": slots}

    @app.post("/api/research-plans", status_code=202)
    def submit_research_plan(request: PlanSubmission, key: Annotated[
        str | None, Header(alias="Idempotency-Key", min_length=1, max_length=128)
    ] = None):
        plan_id = uuid5(NAMESPACE_URL, f"materials-agent:plan:{key}").hex if key else uuid4().hex
        try:
            return batch_resources(start_plan(app.state.store, plan_id, request.plan, request.calculation_limit))
        except TaskConflict as error:
            raise HTTPException(409, str(error)) from error
        except ValueError as error:
            raise HTTPException(422, str(error)) from error

    @app.get("/api/research-plans/{plan_id}")
    def get_research_plan(plan_id: TaskId):
        if (record := load_plan(app.state.store, plan_id)) is None:
            raise HTTPException(404, "找不到研究计划")
        return batch_resources(record)

    @app.post("/api/research-plans/{plan_id}/additions/preview")
    def preview_research_additions(plan_id: TaskId, request: PlanAdditions):
        try:
            return batch_resources(quote_additions(get_research_plan(plan_id), request))
        except ValueError as error:
            raise HTTPException(422, str(error)) from error

    @app.post("/api/research-plans/{plan_id}/additions")
    def add_research_steps(plan_id: TaskId, request: ApprovedAdditions):
        try:
            record = append_steps(app.state.store, plan_id, request)
        except TaskConflict as error:
            raise HTTPException(409, str(error)) from error
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        if record is None:
            raise HTTPException(404, "找不到研究计划")
        return batch_resources(record)

    @app.post("/api/research-plans/{plan_id}/control")
    def change_research_plan(plan_id: TaskId, request: PlanControl):
        try:
            record = control_plan(app.state.store, plan_id, request)
        except TaskConflict as error:
            raise HTTPException(409, str(error)) from error
        if record is None:
            raise HTTPException(404, "找不到计划或步骤")
        return batch_resources(record)

    @app.post("/api/research-plans/{plan_id}/steps/{step_id}/review")
    def review_research_step(plan_id: TaskId, step_id: StepId, request: StepReview):
        try:
            record = review_step(app.state.store, plan_id, step_id, request)
        except TaskConflict as error:
            raise HTTPException(409, str(error)) from error
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        if record is None:
            raise HTTPException(404, "找不到计划或步骤")
        return batch_resources(record)

    @app.get("/api/research-plans/{plan_id}/reports/{step_id}.md")
    def download_research_report(plan_id: TaskId, step_id: str, request: Request):
        record = get_research_plan(plan_id)
        try:
            output = plan_report(app.state.store, record, step_id, str(request.base_url))
        except ValueError as error:
            raise HTTPException(409, str(error)) from error
        return PlainTextResponse(output, media_type="text/markdown", headers={
            "Content-Disposition": f'attachment; filename="plan-{plan_id}-{step_id}.md"',
        })

    @app.post("/api/tools/validate")
    def validate_tool(call: ToolValidation):
        if (tool := TOOLS.get(call.name)) is None:
            raise HTTPException(422, {"code": "unknown_tool", "field": "name", "allowed": list(TOOLS)})
        adapter = TypeAdapter(tool.input)
        try:
            arguments = adapter.validate_python(call.arguments, extra="forbid")
        except ValidationError as error:
            raise HTTPException(422, [
                {"code": issue["type"], "field": ".".join(map(str, issue["loc"])), "message": issue["msg"]}
                for issue in error.errors(include_context=False, include_input=False, include_url=False)
            ]) from error
        if isinstance(arguments, StructureExperimentRequest):
            prepare_experiment(arguments)
        elif isinstance(arguments, StructureInput):
            try:
                get_structure(**arguments.model_dump())
            except HTTPException as error:
                raise HTTPException(error.status_code, {
                    "code": "structure_unavailable", "field": "task_id", "message": error.detail,
                }) from error
        return {"name": tool.name, "arguments": adapter.dump_python(arguments, mode="json")}

    @app.get("/api/knowledge/search", response_model=SearchResult)
    def search(request: Annotated[KnowledgeSearch, Query()]):
        filters = request.model_dump(exclude_none=True, exclude={"q", "material", "mode"})
        try:
            hits = app.state.knowledge.search(request.q, request.material, mode=request.mode, filters=filters)
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        return {"hits": hits, "comparisons": compare_evidence(hits)}

    @app.post("/api/knowledge/verify")
    def verify_knowledge_claim(claim: EvidenceClaim):
        fields = app.state.knowledge.evidence_fields(claim.evidence_id)
        if fields is None:
            raise HTTPException(404, "找不到当前证据")
        return {"status": check_claim(fields, claim), "evidence_id": claim.evidence_id, "reported": fields}

    @app.get("/api/knowledge/documents")
    def knowledge_documents():
        return app.state.knowledge.status()

    @app.post("/api/knowledge/rebuild")
    def rebuild_knowledge():
        try:
            return app.state.knowledge.rebuild()
        except ValueError as error:
            raise HTTPException(422, str(error)) from error

    @app.delete("/api/knowledge/documents/{document}")
    def remove_knowledge_document(document: Annotated[str, fastapi_path(pattern=r"^[a-f0-9]{64}$")]):
        try:
            status = app.state.knowledge.remove(document)
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        if status is None:
            raise HTTPException(404, "找不到该资料版本")
        return status

    @app.get("/api/knowledge/pdfs/{version}")
    def open_knowledge_pdf(version: Annotated[str, fastapi_path(pattern=r"^[a-f0-9]{64}$")]):
        data = app.state.knowledge.pdf(version)
        if data is None:
            raise HTTPException(404, "这个版本的 PDF 不可用")
        return Response(data, media_type="application/pdf", headers={"X-Content-Type-Options": "nosniff"})

    @app.post("/api/plans/preview", response_model=PlanPreview)
    def preview_plan(request: RunRequest):
        try:
            planned = plan_request(request.model_dump(), app.state.planner, app.state.store)
        except PlannerFailure as error:
            raise HTTPException(502, "Planner request failed or returned an invalid decision") from error
        return {"decision": planned["trace"][0],
                "source_options": [source_summary(source) for source in planned.get("source_candidates", [])]}

    @app.post("/api/plans/replay")
    def replay_plan(request: RunRequest):
        state = plan_request(request.model_dump(), OfflinePlanner(), app.state.store)
        return route_record({**state, **versions})

    @app.post("/api/runs", response_model=RunResult)
    def submit(request: RunRequest, key: Annotated[str | None, Header(
        alias="Idempotency-Key", min_length=1, max_length=128
    )] = None):
        run_id = uuid5(NAMESPACE_URL, f"materials-agent:{key}").hex if key else uuid4().hex
        config = run_config(run_id)
        graph = app.state.graph
        with run_lock(run_id):
            snapshot = graph.get_state(config)
            if snapshot.values.get("run_id"):
                previous = {"require_approval": False, "backend": "mock", "profile": "standard", "potential": "emt",
                            **snapshot.values}
                if any(previous.get(field) != value for field, value in request.model_dump().items()):
                    raise HTTPException(409, "Idempotency key already used with a different request")
                if snapshot.next and not snapshot.interrupts and not app.state.store.successor(run_id):
                    invoke(graph, None, config)
            else:
                invoke(graph, {"run_id": run_id, **request.model_dump(), **versions}, config)
            if request.conversation_id:
                app.state.store.remember_run(request.conversation_id, run_id, request.message)
            return view_run(graph.get_state(config))

    @app.get("/api/preferences")
    def get_preferences():
        return app.state.store.preferences()

    @app.put("/api/preferences")
    def update_preferences(request: ProjectPreferences):
        settings = request.model_dump(exclude_none=True)
        app.state.store.save_preferences(settings)
        return settings

    @app.get("/api/conversations/{conversation_id}")
    def get_conversation(conversation_id: ConversationPath, limit: Annotated[int, Query(ge=1, le=50)] = 20,
                         q: Annotated[str, Query(max_length=1200)] = "", favorites_only: bool = False):
        store = app.state.store
        return {
            "runs": store.conversation_runs(conversation_id, limit, q.strip(), favorites_only),
            "source_task_id": store.current_source(conversation_id),
        }

    @app.put("/api/conversations/{conversation_id}/runs/{run_id}/favorite")
    def favorite_conversation_run(conversation_id: ConversationPath, run_id: TaskId, selection: RunFavorite):
        if not app.state.store.set_run_favorite(conversation_id, run_id, selection.favorite):
            raise HTTPException(404, "此会话中没有该运行记录")
        return {"favorite": selection.favorite}

    @app.put("/api/conversations/{conversation_id}/source")
    def set_conversation_source(conversation_id: ConversationPath, selection: ConversationSource):
        store = app.state.store
        if selection.task_id is not None:
            task = store.get(selection.task_id)
            if task is None:
                raise HTTPException(404, "找不到实验")
            if task["status"] != "succeeded" or not (task["result"] or {}).get("structure_xyz"):
                raise HTTPException(409, "请选择已有最终结构的实验")
        store.set_current_source(conversation_id, selection.task_id)
        return {"source_task_id": selection.task_id}

    @app.get("/api/runs/{run_id}", response_model=RunResult)
    def get_run(run_id: TaskId):
        with run_lock(run_id):
            return view_run(require_run(app.state.graph, run_config(run_id)))

    @app.get("/api/runs/{run_id}/trace")
    def get_run_trace(run_id: TaskId):
        with run_lock(run_id):
            state = require_run(app.state.graph, run_config(run_id)).values
        outcome = state.get("result") or {}
        task = app.state.store.get(outcome["task_id"]) if outcome.get("kind") == "task" else None
        return trace_view(run_id, state.get("conversation_id"), state.get("trace", []),
                          read_task_trace(task) if task else None, rates)

    @app.post("/api/runs/{run_id}/feedback")
    def export_route_feedback(run_id: TaskId, feedback: RouteFeedback):
        with run_lock(run_id):
            state = require_run(app.state.graph, run_config(run_id)).values
        recorded = route_record(state)
        if recorded["plan"]["action"] is None:
            raise HTTPException(409, "该运行尚无路由决定")
        request = {key: state[key] for key in RunRequest.model_fields if key in state}
        return {
            "version": 1,
            "case": "route-" + run_id,
            "request": request,
            "feedback": feedback.model_dump(),
            "recorded": recorded,
        }

    @app.post("/api/runs/{run_id}/revise")
    def revise_run(run_id: str, changes: RunRevision):
        graph = app.state.graph
        store = app.state.store
        with run_lock(run_id):
            previous = require_run(graph, run_config(run_id))
            if not previous.interrupts:
                raise HTTPException(409, "只能修订仍在等待输入的当前计划")
            values = {field: value for field, value in previous.values.items() if field in RunRequest.model_fields}
            edits = changes.model_dump(exclude_unset=True)
            if not any(values.get(field) != value for field, value in edits.items()):
                raise HTTPException(422, "请先修改计划参数")
            kept = {}
            if edits.get("message", values["message"]) == values["message"]:
                if "source_task_id" not in edits and previous.values.get("source"):
                    values["source_task_id"] = previous.values["source"]["task_id"]
                if "source_task_id" not in edits and previous.values.get("decision"):
                    kept["decision_override"] = previous.values["decision"]
            try:
                request = RunRequest.model_validate({**values, **edits, "require_approval": True})
            except ValidationError as error:
                raise HTTPException(422, "计划参数组合无效") from error
            revision_id = uuid5(NAMESPACE_URL, f"materials-agent:revision:{run_id}:{request.model_dump_json()}").hex
            config = run_config(revision_id)
            successor = store.successor(run_id)
            if successor:
                if successor == revision_id:
                    return view_run(require_run(graph, config))
                raise HTTPException(409, "计划已有更新的版本")
            candidate = graph.get_state(config)
            if not candidate.values.get("run_id"):
                invoke(graph, {"run_id": revision_id, "revision_of": run_id, **request.model_dump(), **kept, **versions}, config)
            elif candidate.next and not candidate.interrupts:
                invoke(graph, None, config)
            store.save_revision(run_id, revision_id, request.conversation_id, request.message)
            return view_run(graph.get_state(config))

    @app.post("/api/runs/{run_id}/resume")
    def resume(run_id: str, parameters: Parameters):
        config = run_config(run_id)
        graph = app.state.graph
        with run_lock(run_id):
            snapshot = require_run(graph, config)
            if app.state.store.successor(run_id):
                raise HTTPException(409, "计划已被修订，请审批新版本")
            if not snapshot.interrupts:
                raise HTTPException(409, "Run is not awaiting input")
            required = set(snapshot.interrupts[0].value["missing"])
            supplied = parameters.model_dump(exclude_none=True)
            if set(supplied) != required:
                raise HTTPException(422, {"required_fields": sorted(required)})
            if "source_task_id" in required and supplied["source_task_id"] not in {
                source["task_id"] for source in snapshot.interrupts[0].value["source_options"]
            }:
                raise HTTPException(422, "请选择已列出的来源实验")
            invoke(graph, Command(resume=supplied), config)
            return view_run(graph.get_state(config))

    @app.get("/api/tasks/{task_id}", response_model=TaskResult)
    def get_task(task_id: TaskId):
        task = app.state.store.get(task_id)
        if task is None:
            raise HTTPException(404, "Task not found")
        return task

    def read_task_trace(task):
        return task_trace(task, app.state.store.artifact_manifest(task["id"]))

    @app.get("/api/tasks/{task_id}/trace")
    def get_task_trace(task_id: TaskId):
        task = read_task_trace(get_task(task_id))
        run_id = task["run_id"]
        with run_lock(run_id):
            state = app.state.graph.get_state(run_config(run_id)).values
        return trace_view(run_id, task["conversation_id"], state.get("trace", []), task, rates)

    @app.get("/api/tasks/{task_id}/reproduction.zip")
    def download_reproduction(task_id: TaskId):
        task = get_task(task_id)
        if not task.get("reproduction") or task["status"] not in {"succeeded", "failed"}:
            raise HTTPException(409, "该实验没有已保存的复现产物")
        try:
            data = pack_reproduction(task_id, app.state.store.artifacts(task_id))
        except ValueError as error:
            raise HTTPException(409, str(error)) from error
        return Response(data, media_type="application/zip", headers={
            "Content-Disposition": f'attachment; filename="experiment-{task_id}.zip"',
        })

    @app.post("/api/reproductions/preview")
    async def preview_reproduction(request: Request):
        body = bytearray()
        async for part in request.stream():
            if len(body) + len(part) > MAX_BUNDLE_BYTES:
                raise HTTPException(413, "复现包超过允许的大小")
            body.extend(part)
        try:
            def preview():
                return reproduction_environment(read_reproduction(bytes(body)))

            return await asyncio.to_thread(preview)
        except ValueError as error:
            raise HTTPException(422, str(error)) from error

    def task_evidence(task):
        run_id = task["run_id"]
        with run_lock(run_id):
            snapshot = app.state.graph.get_state(run_config(run_id))
        outcome = snapshot.values.get("result") or {}
        return outcome.get("evidence", []) if outcome.get("task_id") == task["id"] else []

    @app.get("/api/tasks/{task_id}/notebook")
    def read_notebook(task_id: str):
        task = get_task(task_id)
        return {**app.state.store.notebook(task), "evidence": task_evidence(task),
                "derivation": (task["parameters"].get("structure") or {}).get("derivation")}

    @app.put("/api/tasks/{task_id}/notebook")
    def write_notebook(task_id: str, entry: ExperimentNotes):
        get_task(task_id)
        data = entry.model_dump()
        data["tags"] = list(dict.fromkeys(tag.strip() for tag in data["tags"] if tag.strip()))
        data["comparisons"] = list(dict.fromkeys(data["comparisons"]))
        try:
            app.state.store.save_notebook(task_id, data)
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        return read_notebook(task_id)

    @app.get("/api/tasks/{task_id}/report.{format}")
    def task_report(task_id: TaskId, format: ReportFormat, request: Request):
        task = get_task(task_id)
        evidence = task_evidence(task) if format != "csv" else []
        if format in {"md", "html"}:
            task["notebook"] = app.state.store.notebook(task)
        if format == "csv":
            output, media_type = report_csv(task), "text/csv"
        elif format == "bib":
            output, media_type = report_bibtex(evidence), "application/x-bibtex"
        elif format == "html":
            output, media_type = report_html(task, evidence, str(request.base_url)), "text/html"
        else:
            output, media_type = report_markdown(task, evidence, str(request.base_url)), "text/markdown"
        return PlainTextResponse(output, media_type=media_type, headers={
            "Content-Disposition": f'attachment; filename="experiment-{task_id}.{format}"',
        })

    @app.post("/api/tasks/{task_id}/cancel", response_model=CancellationResult)
    def cancel_task(task_id: TaskId):
        status = app.state.store.cancel(task_id)
        if status is None:
            raise HTTPException(404, "Task not found")
        if status != "cancelled":
            raise HTTPException(409, "任务已结束")
        return {"status": status}

    @app.post("/api/analysis/relative-energy", response_model=RelativeEnergyResult)
    def analyze_relative_energy(request: RelativeEnergyRequest):
        try:
            return relative_energy(request, app.state.store.get)
        except KeyError:
            raise HTTPException(404, "找不到参考任务") from None
        except ValueError as error:
            raise HTTPException(422, str(error)) from error

    @app.get("/api/tasks/{task_id}/diffusion", response_model=DiffusionResult)
    def diffusion(task_id: TaskId, start_fs: DiffusionStart, end_fs: DiffusionEnd):
        task = get_task(task_id)
        result = task.get("result") or {}
        if result.get("calculation") != "md" or not result.get("lag_msd"):
            raise HTTPException(422, "请选择包含多时间原点 MSD 的全周期分子动力学任务")
        try:
            return fit_diffusion(result["lag_msd"], start_fs, end_fs)
        except ValueError as error:
            raise HTTPException(422, str(error)) from error

    @app.post("/api/structures/preview", response_model=StructurePreview)
    def preview_structure(request: StructurePreviewRequest):
        from .calculator import structure_xyz

        atoms = checked_structure(request)
        occupancy_approximation = atoms.info.get("occupancy_approximation", 0)
        atoms, derivation, derived_xyz = checked_transformations(atoms, request.transformations)
        return {"formula": atoms.get_chemical_formula(), "atom_count": len(atoms),
                "xyz": derived_xyz or structure_xyz(atoms), "cell": float(atoms.cell.lengths()[0]), **geometry_metadata(atoms),
                "derivation": derivation, "diagnostics": {
                    "length_unit": "angstrom", "min_distance_angstrom": minimum_distance(atoms),
                    "elements": sorted(set(atoms.get_chemical_symbols())),
                    "occupancy_approximation_sites": occupancy_approximation,
                }}

    @app.post("/api/espresso/input", response_class=PlainTextResponse)
    def export_espresso_input(request: EspressoInput):
        try:
            deck, _ = espresso_deck(request)
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        return PlainTextResponse(deck, headers={"Content-Disposition": 'attachment; filename="pw.in"'})

    @app.post("/api/espresso/jobs", status_code=202, response_model=TaskQueued)
    def submit_espresso(request: EspressoSubmission, key: Annotated[str | None, Header(
        alias="Idempotency-Key", min_length=1, max_length=128
    )] = None):
        run_id = uuid5(NAMESPACE_URL, f"materials-agent:espresso:{key}").hex if key else uuid4().hex
        try:
            deck, atoms = espresso_deck(request)
            _, pseudo_dir = espresso_runtime()
            hashes = pseudopotential_hashes(pseudo_dir, request.pseudopotentials.values())
            task_id = app.state.store.submit(
                run_id, atoms.get_chemical_formula(), "qe-scf", "normal", "espresso",
                structure={"input": deck, "pseudopotentials_sha256": hashes,
                           "settings": request.model_dump(mode="json", exclude={"approved"})},
            )
        except TaskConflict as error:
            raise HTTPException(409, str(error)) from error
        except OSError as error:
            raise HTTPException(503, str(error)) from error
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        return {"task_id": task_id}

    @app.post("/api/espresso/output", response_model=EspressoResult)
    def import_espresso_output(request: EspressoOutput):
        try:
            return parse_espresso_output(request.output)
        except ValueError as error:
            raise HTTPException(422, str(error)) from error

    @app.get("/api/potentials/{potential}/identity")
    def read_potential_identity(potential: Potential):
        try:
            settings = potential_settings(potential, ["Cu"], "energy")
            return {"signature": potential_signature(settings), "settings": settings}
        except (OSError, ValueError) as error:
            raise HTTPException(503, str(error)) from error

    @app.get("/api/experiments", response_model=ExperimentList)
    def experiments(limit: ExperimentLimit = 20):
        return {"experiments": app.state.store.experiments(limit)}

    @app.post("/api/experiments", status_code=202, response_model=TaskQueued)
    def add_experiment(request: StructureExperimentRequest, key: Annotated[str | None, Header(
        alias="Idempotency-Key", min_length=1, max_length=128
    )] = None, conversation_id: Identifier | None = None):
        if request.executor != "local":
            if not policy.external_tools:
                raise HTTPException(403, "项目未授权远程执行")
            if remote is None or (request.executor == "slurm" and not remote.slurm):
                raise HTTPException(503, "所选远程执行器未配置")
            if request.reuse_cached:
                raise HTTPException(422, "远程实验需要重新计算")
        experiment_id = uuid5(NAMESPACE_URL, f"materials-agent:experiment:{key}").hex if key else uuid4().hex
        formula, structure = prepare_experiment(request)
        if request.executor != "local":
            try:
                fingerprint = remote.fingerprint()
            except (OSError, ValueError) as error:
                raise HTTPException(503, "远端主机验证文件不可用") from error
            structure.update(executor=request.executor, resources=(request.resources or Resources()).model_dump(),
                             remote_config=fingerprint)
        try:
            task_id = app.state.store.submit(
                experiment_id, formula, request.calculation, "normal", "ase",
                structure=structure, conversation_id=conversation_id, energy_unit=request.energy_unit,
                reuse_cached=request.reuse_cached,
            )
        except TaskConflict as error:
            raise HTTPException(409, str(error)) from error
        return {"task_id": task_id}

    @app.get("/api/tasks/{task_id}/structure-summary")
    def get_structure_summary(task_id: TaskId):
        task = app.state.store.get(task_id)
        snapshot = source_snapshot(task, "final") if task and task["status"] == "succeeded" else None
        if not snapshot:
            raise HTTPException(404, "实验没有可用的最终结构")
        return source_summary(snapshot)

    @app.get("/api/tasks/{task_id}/structure", response_class=PlainTextResponse)
    def get_structure(task_id: TaskId, stage: StructureStage = "final", step: StructureStep | None = None):
        task = app.state.store.get(task_id)
        result = (task or {}).get("result") or {}
        if step is None:
            structure = result.get("initial_structure_xyz" if stage == "initial" else "structure_xyz")
            filename = "aluminum.extxyz" if result.get("material") == "aluminum" and stage == "final" else f"{stage}.extxyz"
        else:
            frames = result.get("frames", [])
            structure = frames[step]["xyz"] if step < len(frames) else None
            filename = f"step-{step}.extxyz"
        if not structure:
            raise HTTPException(404, "No structure available for this task")
        return PlainTextResponse(structure, headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
        })

    @app.get("/api/tasks/{task_id}/events")
    async def task_events(task_id: str, request: Request,
                          after: Annotated[int, Query(ge=0)] = 0,
                          last_event_id: Annotated[int, Header(ge=0)] = 0):
        store = app.state.store
        start_cursor = max(after, last_event_id)
        first_page = await asyncio.to_thread(store.event_page, task_id, start_cursor, EVENT_PAGE_SIZE)
        if first_page is None:
            raise HTTPException(404, "Task not found")

        async def stream():
            cursor = start_cursor
            page = first_page
            last_sent = monotonic()
            while not await request.is_disconnected():
                status, events = page
                for event in events:
                    cursor = event["id"]
                    yield f"id: {cursor}\nevent: task_event\ndata: {json.dumps(event)}\n\n"
                if events:
                    last_sent = monotonic()
                if len(events) < EVENT_PAGE_SIZE and status in {"succeeded", "failed", "cancelled"}:
                    yield f"event: done\ndata: {json.dumps({'status': status})}\n\n"
                    return
                if monotonic() - last_sent >= HEARTBEAT_SECONDS:
                    yield ": heartbeat\n\n"
                    last_sent = monotonic()
                if len(events) < EVENT_PAGE_SIZE:
                    await asyncio.sleep(0.15)
                page = await asyncio.to_thread(store.event_page, task_id, cursor, EVENT_PAGE_SIZE)
                if page is None:
                    return

        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    return app


def checked_structure(request: StructureRequest):
    try:
        return parse_structure(request.xyz, request.cell, format=request.format, lattice=request.lattice,
                               pbc=request.pbc, occupancy=request.occupancy)
    except ValueError as error:
        raise HTTPException(422, str(error)) from error


def checked_transformations(atoms, operations: list[Transformation]):
    if not operations:
        return atoms, None, None
    from .calculator import structure_xyz

    source_xyz = structure_xyz(atoms)
    try:
        atoms = transformed(atoms, operations)
    except (ValueError, RuntimeError, OverflowError) as error:
        raise HTTPException(422, str(error)) from error
    derived_xyz = structure_xyz(atoms)
    return atoms, {
        "source_sha256": sha256(source_xyz.encode("utf-8")).hexdigest(),
        "operations": [operation.model_dump(mode="json") for operation in operations],
        "derived_sha256": sha256(derived_xyz.encode("utf-8")).hexdigest(),
    }, derived_xyz


def prepare_experiment(request: StructureExperimentRequest) -> tuple[str, dict]:
    atoms = checked_structure(request)
    structure = {"xyz": request.xyz, "cell": float(atoms.cell.lengths()[0])}
    if request.format != "xyz":
        structure["format"] = request.format
    if request.occupancy != "reject" and request.format == "cif":
        structure["occupancy"] = request.occupancy
        structure["occupancy_approximation_sites"] = atoms.info.get("occupancy_approximation", 0)
    if request.lattice is not None or request.pbc is not None:
        structure.update(geometry_metadata(atoms))
    atoms, derivation, derived_xyz = checked_transformations(atoms, request.transformations)
    if derivation:
        structure.update(derivation=derivation, derived_xyz=derived_xyz)
    try:
        potential = potential_settings(request.potential, atoms.get_chemical_symbols(), request.calculation)
        if request.expected_potential_signature and potential_signature(potential) != request.expected_potential_signature:
            raise HTTPException(409, "批次锁定的势函数版本与当前服务不一致")
        if request.potential != "emt":
            structure["potential"] = potential
        if request.calculation == "eos" or (request.optimization and request.optimization.relax_cell):
            require_periodic_cubic(atoms)
        if request.optimization is not None:
            request.optimization.validate_indices(len(atoms))
            structure["optimization"] = request.optimization.model_dump()
        if request.calculation == "md":
            if len(atoms) < 2:
                raise ValueError("分子动力学至少需要两个原子")
            structure["dynamics"] = (request.dynamics or DynamicsSettings()).model_dump()
        if request.calculation in PROPERTY_AMPLITUDES:
            validate_property_structure(atoms, request.calculation)
            structure["amplitude"] = request.amplitude or PROPERTY_AMPLITUDES[request.calculation]
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    return atoms.get_chemical_formula(), structure


def prepare_plan_calculation(step: Calculate, source: dict) -> tuple[str, dict]:
    request = StructureExperimentRequest(
        xyz=source["xyz"], lattice=source["lattice"], pbc=source["pbc"],
        calculation=step.calculation, potential=step.potential, optimization=step.optimization,
        energy_unit=step.energy_unit, approved=True,
    )
    try:
        return prepare_experiment(request)
    except HTTPException as error:
        if isinstance(error.__cause__, PotentialConfigurationError):
            raise error.__cause__ from None
        raise ValueError(error.detail) from error


def configured_planner():
    mode = os.getenv("MATERIALS_MODEL_MODE", "auto")
    if mode == "offline":
        return OfflinePlanner()
    if mode != "auto":
        raise ValueError("MATERIALS_MODEL_MODE must be auto or offline")
    key = os.getenv("MATERIALS_MODEL_API_KEY")
    base_url = os.getenv("MATERIALS_MODEL_BASE_URL")
    model = os.getenv("MATERIALS_MODEL_NAME")
    if any((key, base_url, model)):
        if not all((key, base_url, model)):
            raise RuntimeError("Set all three MATERIALS_MODEL_* variables to enable the model")
        capabilities = ModelCapabilities.model_validate_json(os.getenv("MATERIALS_MODEL_CAPABILITIES", "{}"))
        return ChatCompletionsPlanner(base_url, key, model, capabilities)
    return OfflinePlanner()


def run_config(run_id: str) -> dict:
    return {"configurable": {"thread_id": run_id}}


def require_run(graph, config):
    snapshot = graph.get_state(config)
    if not snapshot.values.get("run_id"):
        raise HTTPException(404, "Run not found")
    return snapshot


def invoke(graph, value, config):
    try:
        graph.invoke(value, config, durability="sync")
    except PlannerFailure as error:
        raise HTTPException(502, "Planner request failed or returned an invalid decision") from error


def run_view(snapshot) -> dict:
    result = snapshot.values.get("result")
    pending = snapshot.interrupts[0].value if snapshot.interrupts else None
    status = "completed" if result else "needs_input" if pending else "pending"
    trace = snapshot.values.get("trace", [])
    return {
        "run_id": snapshot.values["run_id"],
        "status": status,
        "missing": pending["missing"] if pending else [],
        "pending_parameters": pending.get("parameters") if pending else None,
        "pending_evidence": pending.get("evidence", []) if pending else [],
        "source_options": pending.get("source_options", []) if pending else [],
        "purpose": pending.get("purpose") if pending else None,
        "result": result,
        "trace": trace,
        "profile": snapshot.values.get("profile", "standard"),
        "audit": summarize(trace),
    }


app = create_app(Path(os.getenv("MATERIALS_DATA_DIR", "var")))
