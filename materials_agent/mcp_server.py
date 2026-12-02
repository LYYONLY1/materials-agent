"""MCP tools over stdio for a local Materials Agent installation."""

import os
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any, Literal

import httpx
from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations
from pydantic import BaseModel, Field

from .client import MaterialsClient
from .evidence_quantities import compare_evidence
from .knowledge_library import KnowledgeLibrary
from .material_metadata import MaterialFilters
from .planner import Material
from .semantic_search import SearchMode
from .tasks import TaskStore
from .tool_catalog import ExperimentLimit, KnowledgeQuery, ReportFormat, StructureStage, TaskId

server = FastMCP("Materials Agent")
api_url = os.getenv("MATERIALS_API_URL")


@lru_cache(maxsize=1)
def knowledge_index(data_dir: Path, index_updated_at: int | None) -> KnowledgeLibrary:
    return KnowledgeLibrary(data_dir, persist=False)


class SearchOutput(BaseModel):
    hits: list[dict]
    comparisons: list[dict]


class TaskOutput(BaseModel):
    task: dict | None


class ExperimentsOutput(BaseModel):
    experiments: list[dict]


class StructureOutput(BaseModel):
    xyz: str | None
    source_task_id: str | None


def local_store() -> TaskStore | None:
    if os.getenv("MATERIALS_ACCESS_FILE"):
        raise ValueError("Shared project tools require MATERIALS_API_URL and the member token")
    path = Path(os.getenv("MATERIALS_DATA_DIR", "var")) / "tasks.sqlite"
    return TaskStore(path, readonly=True) if path.is_file() else None


def lookup_task(task_id: str) -> dict | None:
    if api_url:
        with MaterialsClient(api_url) as client:
            try:
                return client.task(task_id)
            except httpx.HTTPStatusError as error:
                if error.response.status_code != 404:
                    raise
                return None
    store = local_store()
    return store.get(task_id) if store else None


@server.tool(annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=False))
def search_knowledge(query: KnowledgeQuery,
                     material: Material | None = None, filters: MaterialFilters | None = None,
                     mode: SearchMode = "hybrid") -> SearchOutput:
    """Search the local materials knowledge base and return ranked evidence."""
    selected = filters.model_dump(exclude_none=True) if filters else {}
    if api_url:
        with MaterialsClient(api_url) as client:
            params = {**selected, "q": query, "mode": mode}
            if material:
                params["material"] = material
            reading = client.request("GET", "/api/knowledge/search", params=params).json()
            return SearchOutput(hits=reading["hits"], comparisons=reading.get("comparisons", []))
    if os.getenv("MATERIALS_ACCESS_FILE"):
        raise ValueError("Shared project tools require MATERIALS_API_URL and the member token")
    data_dir = Path(os.getenv("MATERIALS_DATA_DIR", "var"))
    try:
        updated = (data_dir / "knowledge-index.json").stat().st_mtime_ns
    except FileNotFoundError:
        updated = None
    hits = knowledge_index(data_dir, updated).search(
        query, material, mode=mode, filters=selected,
    )
    return SearchOutput(hits=hits, comparisons=compare_evidence(hits))


@server.tool(annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=False))
def get_task_status(task_id: TaskId) -> TaskOutput:
    """Read an existing task's state and event history using its task ID."""
    return TaskOutput(task=lookup_task(task_id))


@server.tool(annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=False))
def list_experiments(limit: ExperimentLimit = 20) -> ExperimentsOutput:
    """List recent local structure experiments and their task IDs."""
    if api_url:
        with MaterialsClient(api_url) as client:
            return ExperimentsOutput.model_validate(client.request("GET", "/api/experiments", params={"limit": limit}).json())
    store = local_store()
    return ExperimentsOutput(experiments=store.experiments(limit) if store else [])


@server.tool(annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=False))
def get_task_structure(task_id: TaskId, stage: StructureStage = "final") -> StructureOutput:
    """Read a completed task's initial or final structure in extxyz format."""
    task = lookup_task(task_id)
    result = (task or {}).get("result") or {}
    key = "initial_structure_xyz" if stage == "initial" else "structure_xyz"
    return StructureOutput(xyz=result.get(key), source_task_id=(task or {}).get("parameters", {}).get("source_task_id"))


if api_url:
    Message = Annotated[str, Field(min_length=1, max_length=1200)]
    LocalBackend = Literal["mock", "ase"]

    @server.tool(annotations=ToolAnnotations(readOnlyHint=True))
    def preview_plan(message: Message, backend: LocalBackend = "mock", conversation_id: TaskId | None = None,
                     source_task_id: TaskId | None = None) -> dict[str, Any]:
        """Route a request and show candidate structures without creating a run."""
        with MaterialsClient(api_url) as client:
            return client.plan(message, backend=backend, conversation_id=conversation_id, source_task_id=source_task_id)

    @server.tool(annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=False))
    def get_run(run_id: TaskId) -> dict[str, Any]:
        """Read the current plan, approval state, or task ID for a run."""
        with MaterialsClient(api_url) as client:
            return client.run(run_id)

    @server.tool(annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=False))
    def export_task_report(task_id: TaskId, format: ReportFormat = "md") -> str:
        """Read an experiment report in Markdown, HTML, CSV or BibTeX."""
        with MaterialsClient(api_url) as client:
            return client.report(task_id, format)

    @server.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False))
    def request_run_approval(
        message: Message, backend: LocalBackend = "mock", conversation_id: TaskId | None = None,
        source_task_id: TaskId | None = None,
        key: Annotated[str | None, Field(min_length=1, max_length=128)] = None,
    ) -> dict[str, Any]:
        """Create a run and return the review URL for any required input or approval."""
        with MaterialsClient(api_url) as client:
            run = client.start(message, key=key, backend=backend, conversation_id=conversation_id,
                               source_task_id=source_task_id)
        return {**run, "review_url": f"{api_url.rstrip('/')}/agent?run={run['run_id']}"}


if __name__ == "__main__":
    server.run(transport="stdio")
