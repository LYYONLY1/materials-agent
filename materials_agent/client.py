import os
from time import monotonic, sleep
from uuid import uuid4

import httpx

from .tool_catalog import ReportFormat, StructureStage

TERMINAL_STATUS = {"succeeded", "failed", "cancelled"}


class MaterialsClient:
    def __init__(self, base_url: str = "http://127.0.0.1:8000", *, transport: httpx.BaseTransport | None = None):
        token = os.getenv("MATERIALS_API_TOKEN")
        target = httpx.URL(base_url)
        if token and target.scheme != "https" and target.host not in {"127.0.0.1", "localhost", "::1"}:
            raise ValueError("Project tokens require HTTPS outside the loopback interface")
        headers = {"Authorization": "Bearer " + token} if token else None
        self.http = httpx.Client(base_url=base_url, transport=transport, timeout=15, trust_env=False, headers=headers)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.http.close()

    def request(self, method: str, route: str, **kwargs) -> httpx.Response:
        response = self.http.request(method, route, **kwargs)
        response.raise_for_status()
        return response

    def plan(self, message: str, **options) -> dict:
        return self.request("POST", "/api/plans/preview", json={**options, "message": message}).json()

    def start(self, message: str, *, key: str | None = None, **options) -> dict:
        return self.request("POST", "/api/runs",
                            json={**options, "message": message, "require_approval": True},
                            headers={"Idempotency-Key": key or uuid4().hex}).json()

    def run(self, run_id: str) -> dict:
        return self.request("GET", f"/api/runs/{run_id}").json()

    def resume(self, run_id: str, **fields) -> dict:
        return self.request("POST", f"/api/runs/{run_id}/resume", json=fields).json()

    def task(self, task_id: str) -> dict:
        return self.request("GET", f"/api/tasks/{task_id}").json()

    def wait(self, task_id: str, timeout: float = 60) -> dict:
        deadline = monotonic() + timeout
        while True:
            task = self.task(task_id)
            if task["status"] in TERMINAL_STATUS:
                return task
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise TimeoutError(f"Task {task_id} is still {task['status']}")
            sleep(min(0.25, remaining))

    def structure(self, task_id: str, *, stage: StructureStage = "final", step: int | None = None) -> str:
        params = {"stage": stage} if step is None else {"step": step}
        return self.request("GET", f"/api/tasks/{task_id}/structure", params=params).text

    def report(self, task_id: str, format: ReportFormat = "md") -> str:
        return self.request("GET", f"/api/tasks/{task_id}/report.{format}").text
