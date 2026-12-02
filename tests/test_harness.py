from contextlib import closing
from time import monotonic, sleep

import httpx
import pytest
from fastapi.testclient import TestClient

from materials_agent.api import create_app
from materials_agent.local_demo import COPPER
from materials_agent.planner import ChatCompletionsPlanner, GroundedAnswer, ModelCapabilities, OfflinePlanner, PlannerFailure
from materials_agent.tasks import TaskStore


def test_known_request_bypasses_model_router_and_verifies_quote(tmp_path):
    class UnusedRouter(OfflinePlanner):
        def decide(self, message):
            raise AssertionError("Known intent should not call the planner")

    with TestClient(create_app(tmp_path, start_worker=False, planner=UnusedRouter())) as client:
        run = client.post("/api/runs", json={
            "profile": "verified", "message": "硅的晶体结构是什么？",
        }).json()
    assert run["result"]["citations"] == ["silicon-structure"]
    assert run["result"]["answer"] == run["result"]["evidence"][0]["text"]
    assert run["audit"]["route"] == "rule"
    assert run["audit"]["retrievals"] == 1
    assert run["audit"]["review"] == "verified"


def test_fabrication_with_valid_reference_retries_only_with_new_evidence(tmp_path, monkeypatch):
    original = {"id": "first", "text": "硅在常温常压下采用金刚石立方结构。"}
    alternate = {"id": "second", "text": "硅常见的晶体结构是金刚石立方。"}

    class TwoSources:
        def search(self, query, material, *, mode):
            assert material == "silicon"
            return [original] if mode == "hybrid" else [original, alternate]

    class OneBadDraft(OfflinePlanner):
        def answer(self, message, evidence):
            if evidence == [original]:
                return GroundedAnswer(answer="硅是面心立方金属。", citations=["first"]), {"mode": "test"}
            assert evidence == [alternate]
            return super().answer(message, evidence)

    monkeypatch.setattr("materials_agent.api.KnowledgeLibrary", lambda *_args, **_kwargs: TwoSources())
    with TestClient(create_app(tmp_path, start_worker=False, planner=OneBadDraft())) as client:
        run = client.post("/api/runs", json={
            "profile": "verified", "message": "硅的晶体结构是什么？",
        }).json()
    assert run["audit"]["retrievals"] == run["audit"]["drafts"] == 2
    assert [step["outcome"] for step in run["trace"] if step["step"] == "verify"] == [
        "unverified_excerpt", "verified",
    ]
    assert run["result"]["answer"] == alternate["text"]
    assert run["result"]["citations"] == ["second"]


def test_no_sources_stops_without_model_draft(tmp_path):
    with TestClient(create_app(tmp_path, start_worker=False)) as client:
        run = client.post("/api/runs", json={
            "profile": "verified", "message": "火星天气",
        }).json()
    assert run["result"]["abstained"]
    assert run["audit"]["retrievals"] == 2
    assert run["audit"]["drafts"] == 0
    assert run["audit"]["model_responses"] == 0


def test_verified_write_requires_approval_and_router_failure_is_read_only(tmp_path):
    class UnavailableRouter(OfflinePlanner):
        def decide(self, message):
            raise PlannerFailure("unavailable")

    request = {"profile": "verified", "message": "提交铝的能量计算"}
    with TestClient(create_app(tmp_path, start_worker=False)) as client:
        pending = client.post("/api/runs", json=request).json()
        assert pending["missing"] == ["approved"]
        path = f"/api/runs/{pending['run_id']}/resume"
        assert client.post(path, json={"approved": False}).json()["result"]["kind"] == "declined"
    with TestClient(create_app(tmp_path, start_worker=False, planner=UnavailableRouter())) as client:
        fallback = client.post("/api/runs", json=request).json()
    assert fallback["audit"]["route"] == "fallback"
    assert fallback["result"]["kind"] == "reference"
    with closing(TaskStore(tmp_path / "tasks.sqlite", readonly=True).connect()) as db:
        assert db.execute("SELECT COUNT(*) FROM tasks").fetchone()[0] == 0


def test_offline_fallback_preserves_preview_queries_and_real_copper_recalculation(tmp_path, monkeypatch):
    requests = []
    failure = "timeout"

    def provider(url, *, headers, json, timeout):
        requests.append(json["tool_choice"]["function"]["name"])
        request = httpx.Request("POST", url)
        if failure == "timeout":
            raise httpx.ReadTimeout("test timeout", request=request)
        if failure == "quota":
            return httpx.Response(429, request=request)
        return httpx.Response(200, request=request, json={"choices": [{"message": {
            "tool_calls": [{"function": {"name": requests[-1], "arguments": "invalid json"}}],
        }}], "usage": {"total_tokens": 7}})

    monkeypatch.setattr(httpx, "post", provider)
    planner = ChatCompletionsPlanner("https://example.test/v1", "fake-key", "local-test")
    with TestClient(create_app(tmp_path, planner=planner)) as client:
        conversation = "a" * 32
        payload = {"xyz": COPPER, "cell": 3.61}
        preview = client.post("/api/structures/preview", json=payload)
        assert preview.status_code == 200 and preview.json()["formula"] == "Cu4"
        created = client.post(f"/api/experiments?conversation_id={conversation}", json={
            **payload, "calculation": "energy", "approved": True,
        }).json()

        def read_task(task_id):
            deadline = monotonic() + 15
            while monotonic() < deadline:
                task = client.get("/api/tasks/" + task_id).json()
                if task["status"] == "succeeded":
                    return task
                assert task["status"] not in {"failed", "cancelled"}, task
                sleep(0.05)
            pytest.fail("Copper task timed out")

        source = read_task(created["task_id"])
        client.put(f"/api/conversations/{conversation}/source", json={"task_id": source["id"]}).raise_for_status()
        for failure in ("timeout", "quota", "invalid_format"):
            calls = len(requests)
            fallback = client.post("/api/runs", json={
                "message": "提交铝的能量计算",
                "backend": "ase", "conversation_id": conversation, "profile": "standard",
            }).json()
            assert len(requests) == calls + 1
            assert fallback["audit"]["route"] == "fallback" and fallback["audit"]["failure_category"] == failure
            assert fallback["audit"]["answer_route"] == "offline"
            assert fallback["result"]["kind"] == "reference" and fallback["result"]["citations"]
            assert len(fallback["trace"][0]["metrics"]["prompt_version"]) == 64
            assert len(client.get("/api/experiments").json()["experiments"]) == 1

        calls = len(requests)
        query = client.post("/api/runs", json={"message": "硅的晶体结构是什么？", "profile": "verified"}).json()
        assert len(requests) == calls + 1
        assert query["audit"]["route"] == "rule" and query["audit"]["answer_route"] == "fallback"
        assert query["audit"]["review"] == "verified" and query["result"]["citations"] == ["silicon-structure"]

        pending = client.post("/api/runs", json={
            "message": "用它算单点能量", "backend": "ase", "conversation_id": conversation,
        }).json()
        assert pending["audit"]["route"] == "rule" and pending["missing"] == ["approved"]
        assert pending["pending_parameters"]["source"]["task_id"] == source["id"]
        resumed = client.post("/api/runs/" + pending["run_id"] + "/resume", json={"approved": True}).json()
        recalculated = read_task(resumed["result"]["task_id"])
        assert recalculated["result"]["energy_ev"] == pytest.approx(source["result"]["energy_ev"], abs=1e-8, rel=0)
        assert len(requests) == calls + 1


def test_declared_structured_output_records_prompt_and_reported_model(tmp_path, monkeypatch):
    requests = []

    def provider(url, *, headers, json, timeout):
        requests.append(json)
        assert "tools" not in json and json["response_format"]["type"] == "json_schema"
        name = json["response_format"]["json_schema"]["name"]
        arguments = ('{"action":"lookup","material":"silicon","calculation":null}' if name == "plan_materials_request"
                     else '{"answer":"硅是元素 Si。","citations":["silicon-identity"]}')
        return httpx.Response(200, request=httpx.Request("POST", url), json={
            "model": "test-2026-12", "choices": [{"message": {"content": arguments}}],
        })

    monkeypatch.setattr(httpx, "post", provider)
    planner = ChatCompletionsPlanner("https://example.test/v1", "fake-key", "test",
                                     ModelCapabilities(tool_calling=False, structured_output=True))
    with TestClient(create_app(tmp_path, planner=planner, start_worker=False)) as client:
        capabilities = client.get("/api/capabilities").json()["model"]
        assert capabilities == {"name": "test", "tool_calling": False, "structured_output": True}
        versions = []
        for message in ("硅元素的资料", "列一下硅元素资料"):
            run = client.post("/api/runs", json={"message": message}).json()
            assert run["result"]["answer"] == "硅是元素 Si。" and run["audit"]["route"] == "model"
            steps = client.get(f"/api/runs/{run['run_id']}/trace").json()["tools"]
            calls = [item["model_call"] for item in steps if "model_call" in item]
            assert all(call["protocol"] == "structured_output" and call["reported_model"] == "test-2026-12" for call in calls)
            versions.append([call["prompt_version"] for call in calls])
        assert versions[0] == versions[1] and len(set(versions[0])) == 2
    assert len(requests) == 4


def test_explicit_offline_mode_ignores_online_configuration(tmp_path, monkeypatch):
    monkeypatch.setenv("MATERIALS_MODEL_MODE", "offline")
    monkeypatch.setenv("MATERIALS_MODEL_NAME", "existing-online-model")

    def no_provider(*args, **kwargs):
        pytest.fail("Offline mode contacted the model")

    monkeypatch.setattr(httpx, "post", no_provider)
    with TestClient(create_app(tmp_path, start_worker=False)) as client:
        assert client.get("/api/capabilities").json()["model"] == {
            "name": None, "tool_calling": False, "structured_output": False,
        }
        assert client.post("/api/runs", json={"message": "查一下硅的资料"}).json()["audit"]["route"] == "offline"
