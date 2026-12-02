import asyncio
import csv
import errno
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from io import StringIO
from uuid import uuid4

import httpx
import pytest
from ase.io import read
from fastapi.testclient import TestClient

from materials_agent.api import create_app
from materials_agent.cli import execute as execute_cli, parser as cli_parser
from materials_agent.client import MaterialsClient
from materials_agent.observability import TraceRates
from materials_agent.planner import ChatCompletionsPlanner
from materials_agent.tasks import TaskStore
from materials_agent.worker import execute


def submit(client, message, scenario="normal", key=None):
    response = client.post(
        "/api/runs",
        json={"message": message, "scenario": scenario},
        headers={"Idempotency-Key": key or uuid4().hex},
    )
    assert response.status_code == 200, response.text
    return response.json()


def completed_task(client, task_id):
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        response = client.get(f"/api/tasks/{task_id}")
        assert response.status_code == 200, response.text
        task = response.json()
        if task["status"] in {"succeeded", "failed"}:
            return task
        time.sleep(0.04)
    raise AssertionError("Task did not reach a terminal state")


def test_reference_has_source_and_correct_tool(tmp_path):
    with TestClient(create_app(tmp_path)) as client:
        run = submit(client, "查一下硅的资料")
        assert run["result"]["reference"]["url"].endswith("/Silicon")
        assert "硅" in run["result"]["answer"]
        assert run["result"]["citations"] == ["silicon-identity"]
        assert [step["step"] for step in run["trace"]] == ["plan", "retrieve", "lookup"]


def test_clarification_survives_app_restart(tmp_path):
    with TestClient(create_app(tmp_path)) as client:
        run = submit(client, "提交能量计算")
        assert run["status"] == "needs_input"
        assert run["missing"] == ["material"]
    with TestClient(create_app(tmp_path)) as client:
        run_url = f"/api/runs/{run['run_id']}"
        assert client.get(run_url).json()["missing"] == ["material"]
        assert client.post(f"{run_url}/resume", json={"material": "copper"}).status_code == 422
        assert client.post(f"{run_url}/resume", json={"calculation": "energy"}).status_code == 422
        resumed = client.post(f"{run_url}/resume", json={"material": "iron"}).json()
        assert [step["step"] for step in resumed["trace"]] == ["plan", "clarify", "queue"]
        task = completed_task(client, resumed["result"]["task_id"])
        assert task["result"]["material"] == "iron"
        assert client.post(f"{run_url}/resume", json={"material": "iron"}).status_code == 409


def test_duplicate_request_and_key_conflict(tmp_path):
    message = "calculate silicon energy"
    with TestClient(create_app(tmp_path)) as client:
        with ThreadPoolExecutor(max_workers=4) as pool:
            runs = list(pool.map(lambda _: submit(client, message, key="same-key"), range(4)))
        run = runs[0]
        task_id = run["result"]["task_id"]
        assert {run["result"]["task_id"] for run in runs} == {task_id}
        conflict = client.post("/api/runs", json={"message": "look up silicon"},
                               headers={"Idempotency-Key": "same-key"})
        assert conflict.status_code == 409
        task = completed_task(client, task_id)
        assert task["attempts"] == 1
        assert [event["event"] for event in task["events"]] == ["queued", "started", "succeeded"]
    with TestClient(create_app(tmp_path)) as client:
        assert submit(client, message, key="same-key")["result"]["task_id"] == task_id


def test_timeout_retries_once_and_succeeds(tmp_path):
    with TestClient(create_app(tmp_path)) as client:
        run = submit(client, "提交铝的能量计算", "timeout_once")
        task = completed_task(client, run["result"]["task_id"])
        assert task["status"] == "succeeded"
        assert task["attempts"] == 2
        assert [event["event"] for event in task["events"]] == [
            "queued", "started", "retry_scheduled", "started", "succeeded",
        ]
        assert task["events"][2]["details"]["error"] == "Calculation tool timed out"
        assert task["events"][2]["details"]["category"] == "timeout"
        assert task["result"]["simulation"] is True


def test_permanent_timeout_stops_at_retry_budget(tmp_path):
    with TestClient(create_app(tmp_path)) as client:
        run = submit(client, "模拟硅的几何优化", "always_timeout")
        task = completed_task(client, run["result"]["task_id"])
        assert task["status"] == "failed"
        assert task["attempts"] == 2
        assert task["result"] is None
        assert task["events"][-1]["event"] == "failed"
        assert task["error_category"] == "timeout"


def test_worker_restart_reclaims_lease_and_blocks_stale_result(tmp_path):
    path = tmp_path / "tasks.sqlite"
    previous = TaskStore(path)
    task_id = previous.submit("fixed-run", "silicon", "energy", "normal")
    now = time.time()
    lost_claim = previous.claim(now=now, lease_seconds=3)
    restarted = TaskStore(path)
    assert restarted.submit("fixed-run", "silicon", "energy", "normal") == task_id
    assert restarted.claim(now=now + 2) is None
    retry = restarted.claim(now=now + 4)
    assert retry.task_id == lost_claim.task_id == task_id
    assert not previous.finish(lost_claim, result={"stale": True})
    asyncio.run(execute(restarted, retry))
    task = restarted.get(task_id)
    assert task["attempts"] == 2
    assert task["status"] == "succeeded"
    assert task["events"][2]["details"]["error"] == "Worker lease expired"
    assert task["events"][2]["details"]["category"] == "temporary"
    assert sum(event["event"] == "succeeded" for event in task["events"]) == 1


def test_temporary_process_error_retries_but_invalid_input_does_not(tmp_path, monkeypatch):
    store = TaskStore(tmp_path / "tasks.sqlite")
    task_id = store.submit("temporary", "aluminum", "energy", "normal", "ase")

    async def transient(_claim):
        raise OSError(errno.EAGAIN, "Temporary process resource")

    with monkeypatch.context() as temporary:
        temporary.setattr("materials_agent.worker.run_ase", transient)
        asyncio.run(execute(store, store.claim()))
    task = store.get(task_id)
    assert task["status"] == "queued" and task["error_category"] == "temporary"
    asyncio.run(execute(store, store.claim()))
    assert store.get(task_id)["status"] == "succeeded"

    invalid = store.submit("invalid", "Cu", "energy", "normal", "ase",
                           structure={"xyz": "broken", "cell": 3.61})
    asyncio.run(execute(store, store.claim()))
    task = store.get(invalid)
    assert task["status"] == "failed" and task["error_category"] == "invalid_input"
    assert task["attempts"] == 1
    assert store.claim() is None


def test_replay_after_task_commit_does_not_enqueue_twice(tmp_path, monkeypatch):
    original = TaskStore.submit
    stored_ids = []

    def interrupted_submit(store, *args):
        task_id = original(store, *args)
        stored_ids.append(task_id)
        raise RuntimeError("Simulated interruption before graph checkpoint")

    request = {"message": "calculate silicon energy"}
    headers = {"Idempotency-Key": "graph-replay"}
    with monkeypatch.context() as patch:
        patch.setattr(TaskStore, "submit", interrupted_submit)
        with TestClient(create_app(tmp_path, start_worker=False),
                        raise_server_exceptions=False) as client:
            assert client.post("/api/runs", json=request, headers=headers).status_code == 500
    with TestClient(create_app(tmp_path)) as client:
        run = client.post("/api/runs", json=request, headers=headers).json()
        assert [run["result"]["task_id"]] == stored_ids
        task = completed_task(client, stored_ids[0])
        assert task["attempts"] == 1
        assert [event["event"] for event in task["events"]] == ["queued", "started", "succeeded"]


def test_model_adapter_uses_structured_tool_and_cited_context(tmp_path, monkeypatch):
    requests = []

    def fake_post(url, *, headers, json, timeout):
        requests.append(json)
        if json["tool_choice"]["function"]["name"] == "plan_materials_request":
            reply = {"tool_calls": [{"function": {
                "name": "plan_materials_request",
                "arguments": '{"action":"lookup","material":"silicon","calculation":null}',
            }}]}
        else:
            assert "硅是元素 Si" in json["messages"][-1]["content"]
            reply = {"tool_calls": [{"function": {
                "name": "report_grounded_answer",
                "arguments": '{"answer":"硅是元素 Si。","citations":["silicon-identity"]}',
            }}]}
        return httpx.Response(200, request=httpx.Request("POST", url),
                              json={"choices": [{"message": reply}],
                                    "usage": {"prompt_tokens": 10, "completion_tokens": 6,
                                              "total_tokens": 16}})

    monkeypatch.setattr(httpx, "post", fake_post)
    planner = ChatCompletionsPlanner("https://example.com/v1", "test-only", "local-test")
    with TestClient(create_app(tmp_path, planner=planner)) as client:
        run = submit(client, "硅是什么")
        assert run["result"]["answer"] == "硅是元素 Si。"
        assert run["result"]["reference"]["url"].endswith("/Silicon")
        assert run["trace"][-1]["metrics"]["total_tokens"] == 16
    assert len(requests) == 2
    assert [request["max_tokens"] for request in requests] == [256, 512]


def test_run_trace_separates_model_retrieval_queue_and_real_calculation(tmp_path, monkeypatch):
    def fake_post(url, *, headers, json, timeout):
        time.sleep(0.045)
        return httpx.Response(200, request=httpx.Request("POST", url), json={
            "choices": [{"message": {"tool_calls": [{"function": {
                "name": "plan_materials_request",
                "arguments": '{"action":"research_calculate","material":"aluminum","calculation":"relaxation"}',
            }}]}}],
            "usage": {"prompt_tokens": 90, "completion_tokens": 10, "total_tokens": 100},
        })

    monkeypatch.setattr(httpx, "post", fake_post)
    planner = ChatCompletionsPlanner("https://example.test/v1", "test-only", "local-test")
    rates = TraceRates.model_validate({
        "worker_slot_hour": 0.36,
        "models": {"local-test": {"input_per_million": 1, "output_per_million": 2}},
    })
    app = create_app(tmp_path, start_worker=False, planner=planner, trace_rates=rates)
    conversation = uuid4().hex
    with TestClient(app) as client:
        search = app.state.knowledge.search

        def slow_search(*args, **kwargs):
            time.sleep(0.016)
            return search(*args, **kwargs)

        monkeypatch.setattr(app.state.knowledge, "search", slow_search)
        run = client.post("/api/runs", json={
            "message": "请查资料后优化铝晶体", "conversation_id": conversation, "backend": "ase",
        }).json()
        endpoint = "/api/runs/" + run["run_id"]
        approved = client.post(endpoint + "/resume", json={"approved": True}).json()
        task_id = approved["result"]["task_id"]
        assert client.get(endpoint + "/trace").json()["metered"]["calculator_ms"] is None
        time.sleep(0.08)
        asyncio.run(execute(app.state.store, app.state.store.claim()))
        response = client.get(endpoint + "/trace")
        assert response.status_code == 200, response.text
        trace = response.json()
        assert trace == client.get(f"/api/tasks/{task_id}/trace").json()
    metric = trace["metered"]
    assert metric["model_ms"] >= 40 and metric["retrieval_ms"] >= 15
    assert metric["queue_wait_ms"] >= 70
    assert metric["worker_slot_ms"] >= metric["calculator_ms"] > 0
    assert metric["provider_tokens"] == {"prompt_tokens": 90, "completion_tokens": 10, "total_tokens": 100}
    cost = trace["estimated_cost"]
    assert cost["model"] == pytest.approx(0.00011)
    assert cost["worker_slot"] == pytest.approx(metric["worker_slot_ms"] * 0.36 / 3_600_000)
    assert cost["total"] == pytest.approx(cost["model"] + cost["worker_slot"])
    assert trace["conversation_id"] == trace["task"]["conversation_id"] == conversation
    assert trace["task"]["run_id"] == run["run_id"]
    queue = next(tool for tool in trace["tools"] if tool["step"] == "queue")
    assert queue["task_id"] == trace["task"]["task_id"] == task_id
    assert queue["tool_id"].startswith(run["run_id"] + ":")
    assert any(artifact["name"] == "final-structure.extxyz" and len(artifact["artifact_id"]) == 64
               for artifact in trace["task"]["artifacts"])


def test_ase_relaxation_requires_approval_and_exports_structure(tmp_path):
    with TestClient(create_app(tmp_path)) as client:
        request = {"message": "先查铝的资料，再提交几何优化", "backend": "ase"}
        response = client.post("/api/runs", json=request)
        assert response.status_code == 200, response.text
        run = response.json()
        assert run["missing"] == ["approved"]
        assert run["pending_parameters"]["backend"] == "ase"
        assert run["pending_evidence"]
        with closing(TaskStore(tmp_path / "tasks.sqlite").connect()) as db:
            assert db.execute("SELECT COUNT(*) FROM tasks").fetchone()[0] == 0

        response = client.post(f"/api/runs/{run['run_id']}/resume", json={"approved": True})
        assert response.status_code == 200, response.text
        task_id = response.json()["result"]["task_id"]
        task = completed_task(client, task_id)
        assert task["status"] == "succeeded", task
        result = task["result"]
        assert result["backend"] == "ase"
        assert result["converged"] and result["steps"] > 0
        assert result["energy_ev"] < result["initial_energy_ev"]
        assert result["max_force_ev_per_angstrom"] <= result["force_threshold_ev_per_angstrom"]

        download = client.get(f"/api/tasks/{task_id}/structure")
        assert download.status_code == 200
        assert "aluminum.extxyz" in download.headers["content-disposition"]
        atoms = read(StringIO(download.text), format="extxyz")
        assert atoms.get_chemical_formula() == "Al4"
        assert all(atoms.pbc)
        report_url = f"/api/tasks/{task_id}/report."
        exported = {}
        for extension in ("md", "html", "csv", "bib"):
            artifact = client.get(report_url + extension)
            assert artifact.status_code == 200
            assert f'experiment-{task_id}.{extension}' in artifact.headers["content-disposition"]
            exported[extension] = artifact.text
        assert "summary.energy_ev" in exported["md"]
        assert "optimization" in exported["md"]
        assert "<svg " in exported["html"] and "<code>trajectory</code>" in exported["html"]
        assert report_url + "csv" in exported["html"]
        public_source = next(evidence["url"] for evidence in run["pending_evidence"] if evidence["url"])
        assert public_source in exported["html"] and public_source in exported["bib"]
        assert "@misc{source1" in exported["bib"]
        rows = list(csv.DictReader(StringIO(exported["csv"])))
        assert all(row["task_id"] == task_id for row in rows)
        last_energy = next(row for row in rows if row["dataset"] == "trajectory"
                           and row["point"] == str(result["steps"]) and row["field"] == "energy_ev")
        assert float(last_energy["value"]) == result["energy_ev"] and last_energy["unit"] == "eV"

        def transport(request):
            response = client.request(request.method, request.url.raw_path.decode("ascii"), content=request.content,
                                      headers=request.headers)
            return httpx.Response(response.status_code, content=response.content, headers=response.headers)

        with MaterialsClient(transport=httpx.MockTransport(transport)) as sdk:
            args = cli_parser().parse_args(["task", task_id])
            assert execute_cli(args, sdk)["id"] == task_id
            assert sdk.run(run["run_id"])["result"]["task_id"] == task_id
            assert sdk.wait(task_id, timeout=1)["result"]["energy_ev"] == result["energy_ev"]
            assert sdk.report(task_id, "csv") == exported["csv"]


def test_cli_plan_is_read_only_and_start_requires_approval(tmp_path):
    with TestClient(create_app(tmp_path, start_worker=False)) as client:
        def transport(request):
            response = client.request(request.method, request.url.raw_path.decode("ascii"), content=request.content,
                                      headers=request.headers)
            return httpx.Response(response.status_code, content=response.content)

        with MaterialsClient(transport=httpx.MockTransport(transport)) as sdk:
            plan = execute_cli(cli_parser().parse_args(["plan", "calculate silicon energy"]), sdk)
            assert plan["decision"]["action"] == "calculate"
            assert client.get("/api/experiments").json()["experiments"] == []
            with closing(TaskStore(tmp_path / "tasks.sqlite").connect()) as db:
                assert db.execute("SELECT COUNT(*) FROM tasks").fetchone()[0] == 0
            pending = execute_cli(cli_parser().parse_args(["start", "calculate silicon energy", "--key", "cli"]), sdk)
            assert pending["missing"] == ["approved"]
            assert pending["trace"][0]["parameters"] == plan["decision"]["parameters"]
            rejected = execute_cli(cli_parser().parse_args(["resume", pending["run_id"], '{"approved":false}']), sdk)
            assert rejected["result"]["kind"] == "declined"
            with closing(TaskStore(tmp_path / "tasks.sqlite").connect()) as db:
                assert db.execute("SELECT COUNT(*) FROM tasks").fetchone()[0] == 0


def test_project_preferences_and_plan_revision_after_restart(tmp_path):
    payload = {"message": "提交能量计算", "require_approval": True}
    headers = {"Idempotency-Key": "revision-test"}
    preferences = {"backend": "ase", "profile": "verified", "require_approval": True}
    with TestClient(create_app(tmp_path, start_worker=False)) as client:
        assert client.put("/api/preferences", json=preferences).json() == preferences
        original = client.post("/api/runs", json=payload, headers=headers).json()
        assert original["missing"] == ["material"]
        old_url = f"/api/runs/{original['run_id']}"
    with TestClient(create_app(tmp_path, start_worker=False)) as client:
        assert client.get("/api/preferences").json() == preferences
        assert client.get(old_url).json()["missing"] == ["material"]
        clarified = client.post(old_url + "/resume", json={"material": "aluminum"}).json()
        assert clarified["pending_parameters"]["material"] == "aluminum"
        assert client.post(old_url + "/revise", json={"backend": "mock"}).status_code == 422
        response = client.post(old_url + "/revise", json={"backend": "ase"})
        assert response.status_code == 200, response.text
        revision = response.json()
        assert revision["revision_of"] == original["run_id"]
        assert revision["missing"] == ["approved"]
        assert revision["pending_parameters"]["material"] == "aluminum"
        assert revision["pending_parameters"]["backend"] == "ase"
        new_url = f"/api/runs/{revision['run_id']}"
        replay = client.post(old_url + "/revise", json={"backend": "ase"}).json()
        assert replay["run_id"] == revision["run_id"]
        assert client.post(old_url + "/revise", json={"profile": "verified"}).status_code == 409
        assert client.post(old_url + "/resume", json={"approved": True}).status_code == 409
        old = client.post("/api/runs", json=payload, headers=headers).json()
        assert old["status"] == "superseded" and old["superseded_by"] == revision["run_id"]
        assert client.put("/api/preferences", json={}).json() == {}
    with TestClient(create_app(tmp_path)) as client:
        assert client.get("/api/preferences").json() == {}
        assert client.get(old_url).json()["status"] == "superseded"
        approved = client.post(new_url + "/resume", json={"approved": True}).json()
        task = completed_task(client, approved["result"]["task_id"])
        assert task["status"] == "succeeded" and task["result"]["backend"] == "ase"
        with closing(TaskStore(tmp_path / "tasks.sqlite").connect()) as db:
            assert db.execute("SELECT COUNT(*) FROM tasks").fetchone()[0] == 1


def test_ase_rejects_unsupported_material_and_fault_injection(tmp_path):
    with TestClient(create_app(tmp_path)) as client:
        unsupported = client.post("/api/runs", json={
            "message": "提交铁的能量计算", "backend": "ase",
        }).json()
        assert unsupported["result"]["kind"] == "unsupported"
        assert client.post("/api/runs", json={
            "message": "提交铝的能量计算", "backend": "ase", "scenario": "timeout_once",
        }).status_code == 422
        with closing(TaskStore(tmp_path / "tasks.sqlite").connect()) as db:
            assert db.execute("SELECT COUNT(*) FROM tasks").fetchone()[0] == 0


def test_task_created_before_backend_field_still_executes(tmp_path):
    store = TaskStore(tmp_path / "tasks.sqlite")
    task_id = store.submit("old-run", "silicon", "energy", "normal")
    with store.write() as db:
        db.execute(
            "UPDATE tasks SET parameters = ? WHERE id = ?",
            ('{"material":"silicon","calculation":"energy","scenario":"normal"}', task_id),
        )
    with TestClient(create_app(tmp_path)) as client:
        assert completed_task(client, task_id)["result"]["simulation"] is True
        assert client.get(f"/api/tasks/{task_id}/structure").status_code == 404
