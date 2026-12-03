import asyncio
import json
import time
from contextlib import closing
from hashlib import sha256
from io import BytesIO
from sys import executable
from zipfile import ZipFile

import pytest
import numpy as np
from fastapi.testclient import TestClient

from materials_agent import potentials, worker
from materials_agent.api import create_app, prepare_plan_calculation
from materials_agent.calculator import fit_volume_scan
from materials_agent.maintenance import prune_task
from materials_agent.research_plan import advance_plans
from materials_agent.reproduction import execution_context, pack_reproduction
from materials_agent.structures import parse_structure
from materials_agent.tasks import TaskStore
from materials_agent.worker import run_claim


COPPER = """4
Copper FCC
Cu 0.12 0.04 0.06
Cu 0 1.805 1.805
Cu 1.805 0 1.805
Cu 1.805 1.805 0
"""


def wait_for_result(client, task_id):
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        task = client.get(f"/api/tasks/{task_id}").json()
        if task["status"] in {"failed", "succeeded"}:
            assert task["status"] == "succeeded", task
            return task
        time.sleep(0.05)
    pytest.fail(f"任务 {task_id} 未在期限内完成")


def test_tool_catalog_validates_before_queueing_real_copper_calculation(tmp_path):
    with TestClient(create_app(tmp_path)) as client:
        tools = {item["model_tool"]["function"]["name"]: item for item in client.get("/api/tools").json()["tools"]}
        openapi = client.get("/openapi.json").json()
        method = openapi["paths"]["/api/experiments"]["post"]
        component = method["requestBody"]["content"]["application/json"]["schema"]["$ref"].rsplit("/", 1)[-1]
        endpoint_schema = openapi["components"]["schemas"][component]
        tool = tools["submit_experiment"]
        input_schema = tool["model_tool"]["function"]["parameters"]
        assert input_schema["required"] == endpoint_schema["required"]
        assert input_schema["properties"]["energy_unit"]["anyOf"] == endpoint_schema["properties"]["energy_unit"]["anyOf"]
        assert not tool["read_only"] and tool["output_schema"]["required"] == ["task_id"]
        assert tools["relative_energy"]["model_tool"]["function"]["parameters"]["type"] == "object"
        for entry in tools.values():
            assert entry["method"].lower() in openapi["paths"][entry["path"]]

        def validate(name, args):
            return client.post("/api/tools/validate", json={"name": name, "arguments": args})

        unknown = validate("missing_tool", {})
        assert unknown.status_code == 422
        assert unknown.json()["detail"]["field"] == "name"
        assert "submit_experiment" in unknown.json()["detail"]["allowed"]
        invalid = {"calculation": "energy", "approved": True, "energy_unit": "J"}
        rejected = validate("submit_experiment", invalid)
        assert rejected.status_code == 422
        assert {issue["field"] for issue in rejected.json()["detail"]} == {"xyz", "energy_unit"}
        assert client.post("/api/experiments", json=invalid).status_code == 422
        missing = validate("get_task_structure", {"task_id": "0" * 32})
        assert missing.status_code == 404 and missing.json()["detail"]["field"] == "task_id"

        valid = {**invalid, "xyz": COPPER, "cell": 3.61, "energy_unit": "meV/atom"}
        assert validate("submit_experiment", {**valid, "approved": False}).status_code == 422
        assert validate("submit_experiment", {**valid, "approved": 1}).status_code == 422
        approved = validate("submit_experiment", valid)
        assert approved.status_code == 200, approved.text
        assert client.get("/api/experiments").json()["experiments"] == []
        submitted = client.post("/api/experiments", json=approved.json()["arguments"])
        assert submitted.status_code == 202, submitted.text
        task_id = submitted.json()["task_id"]
        result = wait_for_result(client, task_id)["result"]
        assert result["energy_reading"]["unit"] == "meV/atom"
        assert result["energy_reading"]["value"] == pytest.approx(result["energy_ev"] * 250)
        assert validate("get_task_structure", {"task_id": task_id}).status_code == 200


def test_research_plan_runs_edited_dependencies_after_restart(tmp_path):
    with TestClient(create_app(tmp_path)) as client:
        source_id = client.post("/api/experiments", json={
            "xyz": COPPER, "cell": 3.61, "calculation": "energy", "approved": True,
        }).json()["task_id"]
        wait_for_result(client, source_id)
    with TestClient(create_app(tmp_path, start_worker=False)) as client:
        preview = client.post("/api/research-plans/preview", json={
            "message": f"先查几何优化的资料，取任务 {source_id} 的铜结构，优化、复算单点能量、比较并导出报告",
        })
        assert preview.status_code == 200, preview.text
        plan = preview.json()
        assert [step["id"] for step in plan["steps"]] == ["evidence", "source", "relax", "energy", "compare", "report"]
        by_id = {step["id"]: step for step in plan["steps"]}
        assert by_id["relax"]["evidence"] == "evidence"
        assert by_id["energy"]["source"] == "relax"
        by_id["relax"]["optimization"] = {"fmax": 0.02}
        plan["steps"].reverse()
        body = {"plan": plan, "approved": True}
        headers = {"Idempotency-Key": "copper-research-plan"}
        assert client.post("/api/research-plans", json={**body, "approved": False}).status_code == 422
        invalid = {**plan, "steps": [{**by_id["relax"], "source": "energy"}, by_id["energy"], by_id["evidence"]]}
        cycle = client.post("/api/research-plans", json={"plan": invalid, "approved": True})
        assert cycle.status_code == 422 and "循环依赖" in cycle.json()["detail"][0]["msg"]
        invalid["steps"] = [by_id["energy"]]
        missing = client.post("/api/research-plans", json={"plan": invalid, "approved": True})
        assert missing.status_code == 422 and "不存在" in missing.json()["detail"][0]["msg"]
        invalid["steps"] = [{"id": f"lookup-{i}", "kind": "search", "query": "晶体结构"} for i in range(33)]
        exceeded = client.post("/api/research-plans", json={"plan": invalid, "approved": True})
        assert exceeded.status_code == 422 and exceeded.json()["detail"][0]["type"] == "too_long"
        started = client.post("/api/research-plans", json=body, headers=headers)
        assert started.status_code == 202, started.text
        assert client.post("/api/research-plans", json=body, headers=headers).json() == started.json()
        plan_id = started.json()["plan_id"]
        assert set(step["status"] for step in started.json()["steps"].values()) == {"pending"}
        endpoint = f"/api/research-plans/{plan_id}"
        assert client.get(endpoint + "/reports/report.md").status_code == 409
        assert len(client.get("/api/experiments").json()["experiments"]) == 1
    with TestClient(create_app(tmp_path)) as client:
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            record = client.get(endpoint).json()
            if record["status"] != "running":
                break
            if record["steps"]["relax"]["status"] != "completed":
                assert record["steps"]["energy"] == {"status": "pending"}
            time.sleep(0.05)
        assert record["status"] == "completed", record
        assert record["steps"]["evidence"]["hits"]
        upstream = record["steps"]["relax"]["task_id"]
        downstream = record["steps"]["energy"]["task_id"]
        assert client.get(f"/api/tasks/{upstream}").json()["parameters"]["structure"]["optimization"]["fmax"] == 0.02
        energy = client.get(f"/api/tasks/{downstream}").json()
        assert energy["parameters"]["source_task_id"] == upstream
        assert energy["parameters"]["structure"]["source_structure_id"].startswith(f"{upstream}:final:")
        assert record["steps"]["compare"]["delta_ev_per_atom"] == pytest.approx(0, abs=1e-8)
        report = client.get(endpoint + "/reports/report.md")
        assert report.status_code == 200
        assert "参考资料" in report.text and "能量对照" in report.text
        assert "Silicon · PubChem" not in report.text
        assert upstream in report.text and downstream in report.text
        assert len(client.get("/api/experiments").json()["experiments"]) == 3
    app = create_app(tmp_path, start_worker=False)
    with TestClient(app) as client:
        second = client.post("/api/research-plans", json=body).json()
        endpoint = f"/api/research-plans/{second['plan_id']}"
        advance_plans(app.state.store, app.state.knowledge, prepare_plan_calculation)
        execution = client.get(endpoint).json()
        cancelled = execution["steps"]["relax"]["task_id"]
        assert execution["steps"]["energy"] == {"status": "pending"}
        assert client.post(f"/api/tasks/{cancelled}/cancel").status_code == 200
        advance_plans(app.state.store, app.state.knowledge, prepare_plan_calculation)
        execution = client.get(endpoint).json()
        assert execution["status"] == "failed"
        assert execution["steps"]["relax"]["status"] == "failed"
        assert all(execution["steps"][step]["status"] == "blocked" and "task_id" not in execution["steps"][step]
                   for step in ("energy", "compare", "report"))
        assert len(client.get("/api/experiments").json()["experiments"]) == 4


def test_research_report_verifies_values_units_and_quoted_evidence(tmp_path):
    with TestClient(create_app(tmp_path)) as client:
        source = client.post("/api/experiments", json={
            "xyz": COPPER, "cell": 3.61, "approved": True, "calculation": "energy",
        }).json()["task_id"]
        wait_for_result(client, source)
        steps = [
            {"id": "source", "kind": "structure", "task_id": source},
            {"id": "energy", "kind": "calculate", "source": "source", "calculation": "energy"},
            {"id": "evidence", "kind": "search", "query": "几何优化资料"},
        ]
        started = client.post("/api/research-plans", json={
            "plan": {"message": "核验铜能量报告", "steps": steps}, "approved": True,
        }).json()
        path = "/api/research-plans/" + started["plan_id"]

        def finish():
            deadline = time.monotonic() + 15
            while time.monotonic() < deadline:
                record = client.get(path).json()
                if record["status"] != "running":
                    return record
                time.sleep(0.05)
            pytest.fail("Report plan did not finish")

        completed = finish()
        assert completed["status"] == "completed", completed
        task_id = completed["steps"]["energy"]["task_id"]
        result = client.get("/api/tasks/" + task_id).json()["result"]
        hit = completed["steps"]["evidence"]["hits"][0]
        report = {"kind": "report", "experiment": "energy", "evidence": "evidence"}
        claim = {"experiment": "energy", "dataset": "summary", "field": "energy_ev",
                 "value": result["energy_ev"], "unit": "eV"}
        quote = {"evidence_id": hit["id"], "excerpt": hit["text"][:20]}
        additions = {"steps": [
            {**report, "id": "verified", "claims": [claim], "quotations": [quote]},
            {**report, "id": "incorrect", "claims": [
                {**claim, "value": claim["value"] + 1}, {**claim, "unit": "meV"},
                {**claim, "point": 999},
            ], "quotations": [
                {**quote, "excerpt": "文献宣称铜在室温下采用金刚石结构。"}, {**quote, "evidence_id": "unknown"},
            ]},
        ]}
        estimate = client.post(path + "/additions/preview", json=additions).json()
        approval = client.post(path + "/additions", json={
            **additions, "base_step_count": estimate["base_step_count"],
            "calculation_limit": estimate["budget"]["calculation_limit"], "approved": True,
        })
        assert approval.status_code == 200, approval.text
        final = finish()
        assert final["status"] == "failed"
        issues = final["steps"]["incorrect"]["verification"]["issues"]
        assert [issue["code"] for issue in issues] == [
            "value_mismatch", "unit_mismatch", "missing_result", "excerpt_mismatch", "unknown_evidence",
        ]
        first = issues[0]
        assert (first["task_id"], first["dataset"], first["point"], first["field"]) == (task_id, "summary", 0, "energy_ev")
        assert first["expected_value"] == result["energy_ev"]
        assert client.get(path + "/reports/incorrect.md").status_code == 409
        verification = final["steps"]["verified"]["verification"]
        assert verification["status"] == "verified" and verification["quotations"] == [quote]
        document = client.get(path + "/reports/verified.md")
        assert document.status_code == 200
        assert "已核验的结论" in document.text and quote["excerpt"] in document.text
        assert "/api/tasks/" + task_id + "/report.csv" in document.text
        assert len(client.get("/api/experiments").json()["experiments"]) == 2


def test_approved_workflow_template_versions_reuse_copper_on_aluminum(tmp_path):
    with TestClient(create_app(tmp_path)) as client:
        copper, aluminum = [
            wait_for_result(client, client.post("/api/experiments", json={
                "xyz": xyz, "cell": cell, "calculation": "energy", "approved": True,
            }).json()["task_id"])
            for xyz, cell in ((COPPER, 3.61), (COPPER.replace("Cu ", "Al "), 3.61))
        ]

        def run(plan):
            response = client.post("/api/research-plans", json={"plan": plan, "approved": True})
            assert response.status_code == 202, response.text
            url = "/api/research-plans/" + response.json()["plan_id"]
            deadline = time.monotonic() + 15
            while time.monotonic() < deadline:
                result = client.get(url).json()
                if result["status"] != "running":
                    assert result["status"] == "completed", result
                    return result, url
                time.sleep(0.05)
            pytest.fail("Template workflow timed out")

        original, _ = run({"message": "先优化结构，再生成报告", "steps": [
            {"id": "source", "kind": "structure", "task_id": copper["id"]},
            {"id": "relax", "kind": "calculate", "calculation": "relaxation", "source": "source",
             "optimization": {"optimizer": "FIRE", "max_steps": 100}},
            {"id": "report", "kind": "report", "experiment": "relax"},
        ]})
        base = "/api/plan-templates"
        assert client.post(base, json={"plan_id": "0" * 32, "name": "Unknown"}).status_code == 404
        created = client.post(base, json={"plan_id": original["plan_id"], "name": "弛豫和报告"})
        assert created.status_code == 201
        template = created.json()
        path = f"{base}/{template['id']}/versions"
        assert template["parameters"]["calculations"]["relax"]["backend"] == "ase"
        preview = client.post(path + "/1/preview", json={
            "sources": {"source": aluminum["id"]}, "calculations": {"relax": {"optimization": {"fmax": 0.04}}},
        }).json()
        assert preview["sources"]["source"]["formula"] == "Al4"
        assert len(client.get("/api/experiments").json()["experiments"]) == 3
        reused, history = run(preview["plan"])
        task_id = reused["steps"]["relax"]["task_id"]
        task = client.get("/api/tasks/" + task_id).json()
        assert task["parameters"]["source_task_id"] == aluminum["id"]
        assert task["result"]["material"] == "Al4"
        assert task["result"]["optimization"]["optimizer"] == "FIRE"
        assert task["result"]["optimization"]["fmax"] == 0.04
        update = {"expected_version": 1, "sources": {"source": aluminum["id"]}}
        assert client.post(path, json=update).json()["version"] == 2
        assert client.post(path, json=update).status_code == 409
        restored = client.post(path, json={"expected_version": 2, "restore_version": 1}).json()
        assert restored["version"] == 3 and restored["parameters"] == template["parameters"]
        copy = client.post(path + "/2/copy", json={"name": "铝版副本"}).json()
        assert copy["version"] == 1 and copy["id"] != template["id"]
        assert copy["parameters"]["sources"]["source"] == aluminum["id"]
        replacement = client.post(path, json={"expected_version": 3, "plan_id": reused["plan_id"]}).json()
        assert replacement["version"] == 4 and replacement["origin_plan_id"] == reused["plan_id"]
        assert replacement["parameters"]["calculations"]["relax"]["optimization"]["fmax"] == 0.04
        assert client.get(history).json()["plan"]["template"] == {"id": template["id"], "version": 1}
        assert client.get(path + "/1").json() == template
        assert "Al4" in client.get(history + "/reports/report.md").text
    with TestClient(create_app(tmp_path, start_worker=False)) as client:
        assert client.get(history).json()["plan"]["template"] == {"id": template["id"], "version": 1}
        assert client.get(path + "/1").json() == template
        assert client.get(path + "/3").json()["parameters"] == template["parameters"]


def test_plan_observes_residual_and_resumes_approved_copper_relaxation(tmp_path, monkeypatch):
    monkeypatch.delenv("MATERIALS_MACE_MODEL", raising=False)
    with TestClient(create_app(tmp_path)) as client:
        first = client.post("/api/experiments", json={
            "xyz": COPPER, "cell": 3.61, "calculation": "energy", "approved": True,
        }).json()["task_id"]
        wait_for_result(client, first)

        def submit_steps(steps):
            submission = client.post("/api/research-plans", json={
                "plan": {"message": "铜结构研究", "steps": steps}, "approved": True,
            })
            assert submission.status_code == 202, submission.text
            return f"/api/research-plans/{submission.json()['plan_id']}"

        def wait_plan(url, status):
            deadline = time.monotonic() + 60
            while time.monotonic() < deadline:
                reading = client.get(url).json()
                if reading["status"] != "running":
                    assert reading["status"] == status, reading
                    return reading["steps"]
                time.sleep(0.05)
            pytest.fail(f"未完成研究计划 {url}")

        source = {"id": "source", "kind": "structure", "task_id": first}
        relax = {"id": "relax", "kind": "calculate", "source": "source", "calculation": "relaxation",
                 "optimization": {"max_steps": 1, "fmax": 0.001, "optimizer": "FIRE", "fixed_atoms": [1]}}
        recalc = {"id": "energy", "kind": "calculate", "source": "relax", "calculation": "energy"}
        url = submit_steps([source, relax, recalc])
        waiting = wait_plan(url, "needs_input")
        original = waiting["relax"]["task_id"]
        original_result = client.get(f"/api/tasks/{original}").json()["result"]
        observation = waiting["relax"]["observation"]
        assert waiting["energy"] == {"status": "pending"}
        assert observation["code"] == "non_convergence" and observation["steps"] == 1
        assert observation["residual_ev_per_angstrom"] == original_result["max_force_ev_per_angstrom"]
        assert observation["residual_ev_per_angstrom"] > observation["threshold_ev_per_angstrom"] == 0.001
        assert observation["actions"] == ["continue_relaxation", "use_last_structure", "stop"]
        review = url + "/steps/relax/review"
        action = {"action": "continue_relaxation", "attempt": 0}
        assert client.post(review, json=action).status_code == 200
        assert client.post(review, json=action).status_code == 409
        resumed = wait_plan(url, "completed")
        continued = client.get(f"/api/tasks/{resumed['relax']['task_id']}").json()
        assert continued["parameters"]["source_task_id"] == original
        assert continued["parameters"]["structure"]["xyz"] == original_result["structure_xyz"]
        np.testing.assert_allclose(
            parse_structure(continued["result"]["initial_structure_xyz"], format="extxyz").positions,
            parse_structure(original_result["structure_xyz"], format="extxyz").positions,
            atol=1e-8,
        )
        assert continued["result"]["converged"]
        assert continued["result"]["optimization"] == {
            **original_result["optimization"], "max_steps": observation["additional_steps"],
        }
        assert resumed["relax"]["reviews"][0]["task_id"] == original
        calc = client.get(f"/api/tasks/{resumed['energy']['task_id']}").json()
        assert calc["parameters"]["source_task_id"] == continued["id"]
        assert client.get(f"/api/tasks/{original}").json()["result"] == original_result

        accepted = submit_steps([source, relax, recalc, {"id": "report", "kind": "report", "experiment": "energy"}])
        old = wait_plan(accepted, "needs_input")["relax"]["task_id"]
        assert client.post(accepted + "/steps/relax/review", json={
            "action": "use_last_structure", "attempt": 0,
        }).status_code == 200
        assert wait_plan(accepted, "completed")["relax"]["task_id"] == old
        report = client.get(accepted + "/reports/report.md")
        assert report.status_code == 200 and "未收敛末步结构" in report.text and old in report.text

        unavailable = submit_steps([source, {**recalc, "source": "source", "potential": "mace"}])
        backend = wait_plan(unavailable, "needs_input")["energy"]
        assert backend["observation"]["code"] == "backend_unavailable"
        assert "MATERIALS_MACE_MODEL" in backend["observation"]["message"]
        again = unavailable + "/steps/energy/review"
        assert client.post(again, json={"action": "retry_backend", "attempt": 0}).status_code == 200
        stopped = wait_plan(unavailable, "failed")["energy"]
        assert stopped["observation"]["attempt"] == 1
        assert client.post(again, json={"action": "retry_backend", "attempt": 1}).status_code == 409

        missing = submit_steps([{**source, "task_id": "0" * 32}, {**recalc, "source": "source"}])
        blocked = wait_plan(missing, "needs_input")
        assert blocked["source"]["observation"]["actions"] == ["replace_structure", "stop"]
        assert blocked["energy"] == {"status": "pending"}
        assert client.post(missing + "/steps/source/review", json={
            "action": "replace_structure", "source_task_id": first, "attempt": 0,
        }).status_code == 200
        assert wait_plan(missing, "completed")["source"]["task_id"] == first


def test_research_budget_approves_three_scans_and_preserves_results_on_append(tmp_path):
    with TestClient(create_app(tmp_path)) as client:
        source_id = client.post("/api/experiments", json={
            "xyz": COPPER, "cell": 3.61, "calculation": "energy", "approved": True,
        }).json()["task_id"]
        wait_for_result(client, source_id)

    def scan(number):
        return {"id": f"scan{number}", "kind": "calculate", "source": "source", "calculation": "eos"}

    plan = {"message": "三项铜体积扫描", "steps": [
        {"id": "source", "kind": "structure", "task_id": source_id}, scan(1), scan(2), scan(3),
        {"id": "notes", "kind": "search", "query": "体积扫描"},
        {"id": "optional", "kind": "report", "experiment": "scan1", "evidence": "notes"},
    ]}
    app = create_app(tmp_path, start_worker=False)
    headers = {"Idempotency-Key": "three-volume-scans"}
    request = {"plan": plan, "approved": True, "calculation_limit": 3}
    with TestClient(app) as client:
        budget = client.post("/api/research-plans/budget", json=plan).json()
        assert budget["calculation_limit"] == 3 and budget["candidates"] == 1
        assert budget["scan_points"] == 27 and budget["model_calls_limit"] == 0
        assert budget["worker_slots"] == 1 and budget["calculator_seconds_limit"] > 0
        rejected = client.post("/api/research-plans", json={**request, "calculation_limit": 2}, headers=headers)
        assert rejected.status_code == 409
        initial = client.post("/api/research-plans", json=request, headers=headers)
        assert initial.status_code == 202, initial.text
        endpoint = f"/api/research-plans/{initial.json()['plan_id']}"
        control = endpoint + "/control"
        assert client.post(control, json={"action": "pause"}).json()["status"] == "paused"
        assert client.post(control, json={"action": "skip", "step_id": "notes"}).json()["steps"]["notes"]["status"] == "skipped"
        assert client.post(control, json={"action": "resume"}).json()["status"] == "running"
        advance_plans(app.state.store, app.state.knowledge, prepare_plan_calculation)
        first = client.get(endpoint).json()["steps"]["scan1"]["task_id"]
        assert client.get(f"/api/tasks/{first}").json()["status"] == "queued"
        assert client.post(control, json={"action": "pause"}).json()["status"] == "paused"
        assert app.state.store.claim() is None

    def finish(client):
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            record = client.get(endpoint).json()
            if record["status"] != "running":
                assert record["status"] == "completed", record
                return record
            time.sleep(0.05)
        pytest.fail("体积扫描计划超时")

    with TestClient(create_app(tmp_path)) as client:
        assert client.get(endpoint).json()["status"] == "paused"
        assert client.get(f"/api/tasks/{first}").json()["attempts"] == 0
        assert client.post(control, json={"action": "resume"}).status_code == 200
        original = finish(client)
        assert original["budget"]["submitted_calculations"] == 3
        assert original["steps"]["optional"]["status"] == "blocked"
        completed = {number: original["steps"][f"scan{number}"]["task_id"] for number in range(1, 4)}
        results = {task_id: client.get(f"/api/tasks/{task_id}").json()["result"] for task_id in completed.values()}
        assert all(len(result["eos"]["points"]) == 9 and result["eos"]["fit"]["bulk_modulus_gpa"] > 0
                   for result in results.values())
        additions = {"steps": [scan(4), {"id": "reuse", "kind": "report", "experiment": "scan1"}]}
        quote = client.post(endpoint + "/additions/preview", json=additions).json()
        assert quote["budget"]["calculation_limit"] == 4
        revision = {**additions, "approved": True, "base_step_count": quote["base_step_count"]}
        assert client.post(endpoint + "/additions", json={**revision, "calculation_limit": 3}).status_code == 409
        assert client.get(endpoint).json() == original
        added = {**revision, "calculation_limit": 4}
        assert client.post(endpoint + "/additions", json=added).status_code == 200
        assert client.post(endpoint + "/additions", json=added).status_code == 200
        final = finish(client)
        assert final["budget"]["submitted_calculations"] == final["budget"]["calculation_limit"] == 4
        assert final["steps"]["reuse"]["task_id"] == first
        assert all(final["steps"][f"scan{number}"]["task_id"] == task_id for number, task_id in completed.items())
        assert first in client.get(endpoint + "/reports/reuse.md").text
        assert client.post("/api/research-plans", json=request, headers=headers).json()["plan_id"] == final["plan_id"]
        assert len(client.get("/api/experiments").json()["experiments"]) == 5


def test_batch_retries_only_two_failed_scans_and_limits_slots(tmp_path, monkeypatch):
    actual_ase = worker.run_ase
    active = peak = 0
    started = []
    fault_sources = set()
    injected_sources = set()

    async def controlled_ase(claim):
        nonlocal active, peak
        parameters = claim.parameters
        if parameters["calculation"] != "eos":
            return await actual_ase(claim)
        source = parameters["source_task_id"]
        started.append((source, parameters["priority"]))
        active += 1
        peak = max(peak, active)
        try:
            if source in fault_sources and source not in injected_sources:
                injected_sources.add(source)
                await asyncio.sleep(0.12)
                raise worker.CalculationError("测试注入的子任务执行失败")
            return await actual_ase(claim)
        finally:
            active -= 1

    monkeypatch.setattr(worker, "run_ase", controlled_ase)
    app = create_app(tmp_path, worker_slots=2)
    with TestClient(app) as client:
        inputs = [
            (app.state.store.submit(f"batch-input-{i}", "Cu4", "energy", "normal", "ase",
                                    structure={"xyz": COPPER, "cell": length}), length)
            for i, length in enumerate(3.56 + i * 0.007 for i in range(10))
        ]
        for task_id, _ in inputs:
            wait_for_result(client, task_id)
        fault_sources.update([inputs[1][0], inputs[5][0]])

        request = client.post("/api/research-plans/preview", json={
            "message": "对这些铜结构做体积扫描 " + "、".join(task_id for task_id, _ in inputs),
        })
        assert request.status_code == 200, request.text
        plan = request.json()
        plan["parallelism"] = 3
        for index, step in enumerate((step for step in plan["steps"] if step["kind"] == "calculate"), start=1):
            step["priority"] = 11 - index
        plan["steps"].append({"id": "report-two", "kind": "report", "experiment": "scan-2"})
        submit = client.post("/api/research-plans", json={"plan": plan, "approved": True, "calculation_limit": 10})
        assert submit.status_code == 202, submit.text
        endpoint = f"/api/research-plans/{submit.json()['plan_id']}"

        def terminal(url, status):
            deadline = time.monotonic() + 150
            while time.monotonic() < deadline:
                batch = client.get(url).json()
                if batch["status"] != "running":
                    assert batch["status"] == status, batch
                    return batch
                time.sleep(0.05)
            pytest.fail("批次计算超时")

        failed = terminal(endpoint, "failed")
        assert failed["budget"]["calculation_limit"] == failed["budget"]["submitted_calculations"] == 10
        assert failed["budget"]["local_worker_slots"] == 2 and peak == 2
        assert started[0:2] == [(inputs[0][0], 10), (inputs[1][0], 9)]
        failed_steps = {name for name, state in failed["steps"].items() if state["status"] == "failed"}
        assert failed_steps == {"scan-2", "scan-6"}
        assert failed["steps"]["report-two"]["status"] == "blocked"
        original = {step["id"]: failed["steps"][step["id"]]["task_id"]
                    for step in plan["steps"] if step["kind"] == "calculate"}
        assert client.post(endpoint + "/steps/scan-1/review", json={"action": "retry_failed", "attempt": 0}).status_code == 409
        for step_id in sorted(failed_steps):
            retry = endpoint + f"/steps/{step_id}/review"
            assert client.post(retry, json={"action": "retry_failed", "attempt": 0}).status_code == 200
            assert client.post(retry, json={"action": "retry_failed", "attempt": 0}).status_code == 409
        finished = terminal(endpoint, "completed")
        assert finished["budget"]["calculation_limit"] == finished["budget"]["submitted_calculations"] == 12
        assert len(started) == 12 and peak == 2
        assert finished["steps"]["report-two"]["task_id"] == finished["steps"]["scan-2"]["task_id"]
        for index, (source_id, cell) in enumerate(inputs, start=1):
            name = f"scan-{index}"
            step = finished["steps"][name]
            current = client.get(f"/api/tasks/{step['task_id']}").json()
            previous = client.get(f"/api/tasks/{original[name]}").json()
            assert current["parameters"] == previous["parameters"]
            assert current["parameters"]["source_task_id"] == source_id
            assert current["parameters"]["structure"]["cell"] == pytest.approx(cell)
            assert current["result"]["eos"]["points"][4]["volume_angstrom3"] == pytest.approx(cell ** 3)
            if name in failed_steps:
                assert current["id"] != previous["id"] and previous["status"] == "failed"
                assert step["reviews"][0]["task_id"] == previous["id"]
            else:
                assert current["id"] == previous["id"]

        fault_sources.add(inputs[0][0])
        halt = client.post("/api/research-plans", json={"plan": {
            **plan, "parallelism": 1, "failure_policy": "stop", "steps": plan["steps"][:4],
        }, "approved": True}).json()
        paused = terminal(f"/api/research-plans/{halt['plan_id']}", "failed")
        assert paused["steps"]["scan-1"]["status"] == "failed"
        assert paused["steps"]["scan-2"] == {"status": "pending"}
        assert paused["budget"]["submitted_calculations"] == 1


def test_reproduction_bundle_and_opt_in_cache_use_exact_scientific_input(tmp_path, monkeypatch):
    actual_ase = worker.run_ase
    executed = []

    async def record_process(claim):
        executed.append(claim.task_id)
        return await actual_ase(claim)

    monkeypatch.setattr(worker, "run_ase", record_process)
    request = {
        "xyz": COPPER, "cell": 3.61, "approved": True, "calculation": "relaxation",
        "optimization": {"fmax": 0.03},
    }
    app = create_app(tmp_path / "data")
    with TestClient(app) as client:
        def calculate(**options):
            submission = client.post("/api/experiments", json={**request, **options})
            assert submission.status_code == 202, submission.text
            return wait_for_result(client, submission.json()["task_id"])

        original = calculate()
        cached = calculate(reuse_cached=True)
        assert cached["result"] == original["result"]
        assert cached["reproduction"]["cached_from"] == original["id"]
        assert cached["reproduction"]["cache_key"] == original["reproduction"]["cache_key"]
        trace = client.get(f"/api/tasks/{cached['id']}/trace").json()
        assert trace["metered"]["cache_hits"] == 1 and trace["metered"]["calculator_ms"] == 0
        assert trace["task"]["cached_from"] == original["id"]
        assert [item["details"].get("cached_from") for item in cached["events"] if item["event"] == "succeeded"] == [original["id"]]
        assert executed == [original["id"]]

        stricter = calculate(optimization={"fmax": 0.01}, reuse_cached=True)
        morse = calculate(potential="morse", reuse_cached=True)
        assert all(task["reproduction"]["cached_from"] is None for task in (stricter, morse))
        assert stricter["result"]["force_threshold_ev_per_angstrom"] == 0.01
        assert morse["result"]["potential"]["id"] == "morse"
        assert executed == [original["id"], stricter["id"], morse["id"]]
        assert len({task["reproduction"]["cache_key"] for task in (original, stricter, morse)}) == 3

        export = client.get(f"/api/tasks/{original['id']}/reproduction.zip")
        copy = client.get(f"/api/tasks/{cached['id']}/reproduction.zip")
        assert export.status_code == copy.status_code == 200
        with ZipFile(BytesIO(export.content)) as archive, ZipFile(BytesIO(copy.content)) as reused:
            files = json.loads(archive.read("manifest.json"))["files"]
            assert files == json.loads(reused.read("manifest.json"))["files"]
            assert {"input.json", "input-structure.extxyz", "final-structure.extxyz",
                    "frames.json", "trajectory.json", "stderr.log", "environment.json",
                    "uv.lock", "model.json", "result.json"} <= set(files)
            assert all(sha256(archive.read(name)).hexdigest() == checksum for name, checksum in files.items())
            assert archive.read("input-structure.extxyz").decode() == original["result"]["initial_structure_xyz"]
            assert archive.read("final-structure.extxyz").decode() == original["result"]["structure_xyz"]
            altered = BytesIO()
            with ZipFile(altered, "w") as tampered:
                for name in archive.namelist():
                    tampered.writestr(name, b"corrupted" if name == "input.json" else archive.read(name))
        with closing(app.state.store.connect()) as db:
            rows = db.execute("SELECT digest FROM task_artifacts WHERE name = 'result.json' AND task_id IN (?, ?)",
                              (original["id"], cached["id"])).fetchall()
            assert len(rows) == 2 and rows[0] == rows[1]

    blocked = prune_task(tmp_path / "data", original["id"])
    assert not blocked["can_delete"] and "有复用该结果的缓存任务" in blocked["references"]
    assert prune_task(tmp_path / "data", cached["id"], apply=True)["deleted"]
    assert "result.json" in TaskStore(tmp_path / "data" / "tasks.sqlite").artifacts(original["id"])

    with TestClient(create_app(tmp_path / "clean", start_worker=False)) as client:
        imported = client.post("/api/reproductions/preview", content=export.content)
        assert imported.status_code == 200, imported.text
        reading = imported.json()
        assert reading["source_task_id"] == original["id"]
        assert reading["input"]["structure"] == original["parameters"]["structure"]
        assert reading["environment"]["numeric_precision"] == "ASE float64"
        assert reading["environment"]["lock_sha256"] == reading["files"]["uv.lock"]
        assert reading["cache_key"] == original["reproduction"]["cache_key"]
        checks = {item["field"]: item for item in reading["environment_checks"]}
        assert checks["lock_sha256"]["status"] == "match"
        assert checks["packages.ase"]["status"] == "match"
        assert client.get("/api/experiments").json()["experiments"] == []
        bad = client.post("/api/reproductions/preview", content=altered.getvalue())
        assert bad.status_code == 422 and "input.json" in bad.json()["detail"]


def test_reproduction_preview_reports_changed_mace_weights(tmp_path, monkeypatch):
    weights = tmp_path / "weights.model"
    weights.write_bytes(b"original")
    monkeypatch.setenv("MATERIALS_MACE_MODEL", str(weights))
    release = potentials.version
    monkeypatch.setattr(potentials, "version", lambda name: "test" if name == "mace-torch" else release(name))
    bundle = pack_reproduction("0" * 32, execution_context({
        "backend": "ase", "material": "Cu", "calculation": "energy",
        "structure": {"potential": potentials.potential_settings("mace", ["Cu"], "energy")},
    }))
    with TestClient(create_app(tmp_path, start_worker=False)) as client:
        def weight_check():
            reply = client.post("/api/reproductions/preview", content=bundle)
            assert reply.status_code == 200, reply.text
            return next(item for item in reply.json()["environment_checks"] if item["field"] == "MACE 权重 SHA-256")

        assert weight_check()["status"] == "match"
        weights.write_bytes(b"replaced")
        check = weight_check()
        assert check["status"] == "different" and check["recorded"] != check["current"]


def test_reproduction_preview_reports_mismatched_pseudopotential(tmp_path, monkeypatch):
    pseudo = tmp_path / "Si.upf"
    pseudo.write_bytes(b"original")
    monkeypatch.setenv("MATERIALS_QE_PW", executable)
    monkeypatch.setenv("MATERIALS_QE_PSEUDO_DIR", str(tmp_path))
    bundle = pack_reproduction("1" * 32, execution_context({
        "backend": "espresso", "material": "Si", "calculation": "qe-scf",
        "structure": {"pseudopotentials_sha256": {pseudo.name: sha256(pseudo.read_bytes()).hexdigest()}},
    }))
    pseudo.write_bytes(b"replaced")
    with TestClient(create_app(tmp_path, start_worker=False)) as client:
        reply = client.post("/api/reproductions/preview", content=bundle)
        assert reply.status_code == 200, reply.text
        checks = {item["field"]: item for item in reply.json()["environment_checks"]}
        assert checks["赝势 Si.upf"]["status"] == "different"


def test_custom_structure_relaxes_and_survives_restart(tmp_path):
    request = {"xyz": COPPER, "cell": 3.61, "calculation": "relaxation", "approved": True}
    headers = {"Idempotency-Key": "copper-relaxation"}
    with TestClient(create_app(tmp_path)) as client:
        preview = client.post("/api/structures/preview", json=request)
        assert preview.status_code == 200
        assert preview.json()["formula"] == "Cu4"
        created = client.post("/api/experiments", json=request, headers=headers)
        assert created.status_code == 202
        task_id = created.json()["task_id"]
        assert client.post("/api/experiments", json=request, headers=headers).json()["task_id"] == task_id
        changed = client.post("/api/experiments", json={**request, "calculation": "energy"}, headers=headers)
        assert changed.status_code == 409
        wait_for_result(client, task_id)
    with TestClient(create_app(tmp_path)) as client:
        assert client.get("/api/experiments").json()["experiments"][0]["id"] == task_id
        result = client.get(f"/api/tasks/{task_id}").json()["result"]
        assert result["converged"]
        assert result["energy_ev"] < result["initial_energy_ev"]
        trajectory = result["trajectory"]
        assert [point["step"] for point in trajectory] == list(range(result["steps"] + 1))
        assert trajectory[-1]["max_force_ev_per_angstrom"] <= result["force_threshold_ev_per_angstrom"]
        initial = client.get(f"/api/tasks/{task_id}/structure", params={"stage": "initial"})
        final = client.get(f"/api/tasks/{task_id}/structure")
        assert initial.text.startswith("4\nLattice=")
        assert initial.text != final.text
        imported = {**request, "xyz": final.text, "cell": 4.05, "calculation": "energy"}
        preview = client.post("/api/structures/preview", json=imported)
        assert preview.json()["cell"] == 3.61
        created = client.post("/api/experiments", json=imported)
        assert created.status_code == 202
        repeat = wait_for_result(client, created.json()["task_id"])
        assert repeat["parameters"]["structure"]["cell"] == 3.61
        assert repeat["result"]["cell_angstrom"] == 3.61
        assert repeat["result"]["energy_ev"] == pytest.approx(result["energy_ev"], abs=1e-8, rel=0)


@pytest.mark.parametrize("header", [
    'Lattice="3 0 0 0 4 0 0 0 0"',
    'Lattice="3 0 0 0 3 0 0 0 3" pbc="T F"',
    'Lattice="3 0 0"',
    'Properties=species:S:1:forces:R:3',
])
def test_incompatible_extxyz_is_rejected_before_submission(tmp_path, header):
    with TestClient(create_app(tmp_path, start_worker=False)) as client:
        data = {"xyz": COPPER.replace("Copper FCC", header), "cell": 3.61,
                "calculation": "energy", "approved": True}
        for url in ("/api/structures/preview", "/api/experiments"):
            assert client.post(url, json=data).status_code == 422
        assert client.get("/api/experiments").json() == {"experiments": []}


def test_preview_rejects_periodic_overlap_and_experiments_require_approval(tmp_path):
    with TestClient(create_app(tmp_path, start_worker=False)) as client:
        rejected = client.post("/api/structures/preview", json={"xyz": "2\n\nCu 0 0 0\nCu 4 0 0", "cell": 4})
        assert rejected.status_code == 422
        assert "周期边界" in rejected.json()["detail"]
        unapproved = client.post("/api/experiments", json={
            "xyz": COPPER, "cell": 3.61, "calculation": "energy", "approved": False,
        })
        assert unapproved.status_code == 422
        assert client.get("/api/experiments").json() == {"experiments": []}


def test_bookmarked_agent_runs_keep_their_route(tmp_path):
    with TestClient(create_app(tmp_path, start_worker=False)) as client:
        run_id = client.post("/api/runs", json={"message": "查一下硅的资料"}).json()["run_id"]
        bookmark = client.get("/", params={"run": run_id}, follow_redirects=False)
        assert bookmark.status_code == 307
        assert bookmark.headers["location"] == f"/agent?run={run_id}"
        assert client.get("/assets/vendor/3Dmol-min.js").status_code == 200


def test_agent_recalculates_saved_structure_after_restart(tmp_path):
    conversation = "a" * 32
    payload = {"xyz": COPPER, "cell": 3.61, "calculation": "relaxation", "approved": True}
    follow_up = {"message": "用刚才优化后的铜结构算单点能量", "conversation_id": conversation}
    headers = {"Idempotency-Key": "recalculate-final-structure"}
    with TestClient(create_app(tmp_path)) as client:
        older = client.post("/api/experiments", params={"conversation_id": conversation}, json=payload).json()["task_id"]
        first = wait_for_result(client, older)
        newer = client.post("/api/experiments", params={"conversation_id": conversation}, json={
            **payload, "cell": 3.7,
        }).json()["task_id"]
        wait_for_result(client, newer)
        omitted = client.post("/api/runs", json={**follow_up, "conversation_id": "b" * 32}).json()
        assert omitted["result"]["kind"] == "source_unavailable"
        run = client.post("/api/runs", json=follow_up, headers=headers).json()
        assert run["missing"] == ["source_task_id"]
        assert {item["task_id"] for item in run["source_options"]} == {older, newer}
        resume = f"/api/runs/{run['run_id']}/resume"
        assert client.post(resume, json={"source_task_id": "c" * 32}).status_code == 422
        pending = client.post(resume, json={"source_task_id": older}).json()
        assert pending["pending_parameters"]["source"]["cell"] == 3.61
        assert "xyz" not in pending["pending_parameters"]["source"]
        summary = client.get(f"/api/tasks/{older}/structure-summary").json()
        assert summary == pending["pending_parameters"]["source"]
        assert summary["sha256"] == sha256(first["result"]["structure_xyz"].encode()).hexdigest()
        unrelated = {"message": "优化这个结构", "source_task_id": older}
        assert client.post("/api/plans/preview", json=unrelated).json()["decision"]["action"] == "no_action"
        assert client.post("/api/runs", json=unrelated).json()["result"]["kind"] == "source_unavailable"
        declined = client.post("/api/runs", json={**follow_up, "source_task_id": older}).json()
        assert client.post(f"/api/runs/{declined['run_id']}/resume", json={"approved": False}).json()["result"]["kind"] == "declined"
        assert len(client.get("/api/experiments").json()["experiments"]) == 2
        history_path = "/api/conversations/" + conversation
        favorite_path = history_path + f"/runs/{run['run_id']}/favorite"
        foreign_path = "/api/conversations/" + "b" * 32 + f"/runs/{run['run_id']}/favorite"
        assert client.put(foreign_path, json={"favorite": True}).status_code == 404
        assert client.put(favorite_path, json={"favorite": "true"}).status_code == 422
        assert client.put(favorite_path, json={"favorite": True}).status_code == 200
        assert client.put(history_path + "/source", json={"task_id": newer}).status_code == 200
        assert client.get(f"/api/runs/{run['run_id']}").json()["pending_parameters"]["source"]["task_id"] == older
        notebook_path = f"/api/tasks/{older}/notebook"
        entry = {"tags": ["铜", "体相"], "notes": "对照 <样品 B>", "conclusion": "待复算", "comparisons": [newer]}
        assert client.put(notebook_path, json={**entry, "comparisons": [older]}).status_code == 422
        assert client.put(notebook_path, json={**entry, "comparisons": ["0" * 32]}).status_code == 422
        saved = client.put(notebook_path, json=entry)
        assert saved.status_code == 200, saved.text
    with TestClient(create_app(tmp_path)) as client:
        notebook = client.get(notebook_path).json()
        assert {key: notebook[key] for key in entry} == entry
        assert notebook["links"][0]["relations"] == ["comparison"]
        reverse = client.get(f"/api/tasks/{newer}/notebook").json()
        assert reverse["links"][0]["task_id"] == older
        history = client.get(history_path).json()
        assert history["source_task_id"] == newer
        assert {entry["run_id"] for entry in history["runs"]} == {run["run_id"], declined["run_id"]}
        filtered = client.get(history_path, params={"q": "铜结构", "favorites_only": True, "limit": 1}).json()
        assert [(entry["run_id"], entry["favorite"]) for entry in filtered["runs"]] == [(run["run_id"], True)]
        assert client.get(history_path, params={"q": "%"}).json()["runs"] == []
        assert client.put(favorite_path, json={"favorite": False}).status_code == 200
        assert client.get(history_path, params={"favorites_only": True}).json()["runs"] == []
        assert client.get("/api/conversations/" + "b" * 32).json()["source_task_id"] is None
        current = client.post("/api/runs", json={**follow_up, "message": "用当前结构算单点能量"}).json()
        assert current["pending_parameters"]["source"]["task_id"] == newer
        direct = client.post("/api/runs", json={**follow_up, "message": "帮我算铜能量"}).json()
        assert direct["pending_parameters"]["source"]["task_id"] == newer
        consult = client.post("/api/runs", json={**follow_up, "message": "如何算铜能量"}).json()
        assert consult["result"]["kind"] == "reference"
        alias = client.post("/api/plans/preview", json={
            **follow_up, "message": "Calculate the energy of copper using it, in meV/atom",
        }).json()
        assert alias["source_options"][0]["task_id"] == newer
        result = client.post(resume, json={"approved": True}).json()["result"]
        assert client.post(resume, json={"approved": True}).status_code == 409
        assert result["source"]["task_id"] == older
        task = wait_for_result(client, result["task_id"])
        assert task["parameters"]["source_task_id"] == older
        assert task["parameters"]["structure"]["sha256"] == sha256(first["result"]["structure_xyz"].encode()).hexdigest()
        assert task["result"]["energy_ev"] == pytest.approx(first["result"]["energy_ev"], abs=1e-8, rel=0)
        assert task["result"]["energy_ev_per_atom"] == task["result"]["energy_ev"] / 4
        assert client.post("/api/runs", json=follow_up, headers=headers).json()["result"] == result
        assert len(client.get(history_path).json()["runs"]) == 5
        assert len(client.get("/api/experiments").json()["experiments"]) == 3
        scan = client.post("/api/runs", json={
            **follow_up, "message": "用刚才优化后的铜结构算平衡晶格常数和体模量",
        }).json()
        scan_resume = f"/api/runs/{scan['run_id']}/resume"
        pending_scan = client.post(scan_resume, json={"source_task_id": older}).json()
        assert pending_scan["pending_parameters"]["calculation"] == "eos"
        created_scan = client.post(scan_resume, json={"approved": True}).json()["result"]
        scan_task = wait_for_result(client, created_scan["task_id"])
        assert scan_task["parameters"]["source_task_id"] == older
        assert scan_task["result"]["eos"]["fit"]["bulk_modulus_gpa"] > 0
        notebook = client.get(notebook_path).json()
        assert any(link["task_id"] == scan_task["id"] and "child" in link["relations"] for link in notebook["links"])
        child_notebook = client.get(f"/api/tasks/{scan_task['id']}/notebook").json()
        assert child_notebook["links"][0]["task_id"] == older
        assert child_notebook["links"][0]["relations"] == ["parent"]
        child_report = client.get(f"/api/tasks/{scan_task['id']}/report.html").text
        assert f"/?experiment={older}" in child_report
        assert f"/api/tasks/{scan_task['id']}/report.csv" in child_report
        assert "<code>volume_scan</code>" in child_report
        assert "<code>energy_ev</code>" in child_report
        sample = client.post("/api/runs", json={
            **follow_up, "message": "用上一批第二个算每原子能量，单位 meV/atom",
        }).json()
        assert sample["pending_parameters"]["source"]["stage"] == "sample-2"
        assert sample["pending_parameters"]["source"]["task_id"] == scan_task["id"]
        assert sample["pending_parameters"]["energy_unit"] == "meV/atom"
        sample_result = client.post(f"/api/runs/{sample['run_id']}/resume", json={"approved": True}).json()
        measured = wait_for_result(client, sample_result["result"]["task_id"])["result"]
        original_energy = scan_task["result"]["eos"]["points"][1]["energy_ev"]
        assert measured["energy_ev"] == pytest.approx(original_energy, abs=1e-8, rel=0)
        assert measured["energy_reading"]["value"] == pytest.approx(original_energy * 250, abs=1e-5)
        assert measured["energy_reading"]["unit"] == "meV/atom"
        for overrides in ({"message": "用上一批第十个算每原子能量"}, {"conversation_id": "b" * 32}):
            missing = client.post("/api/runs", json={
                **follow_up, "message": "用上一批第二个算每原子能量", **overrides,
            }).json()
            assert missing["result"]["kind"] == "source_unavailable"
        parent_report = client.get(f"/api/tasks/{older}/report.html").text
        assert f"/?experiment={scan_task['id']}" in parent_report
        assert f"/?experiment={newer}" in parent_report
        assert "对照 &lt;样品 B&gt;" in parent_report and "<样品 B>" not in parent_report
        initial_run = client.post("/api/runs", json={
            **follow_up, "message": f"用任务 {older} 的初始结构算单点能量，单位 kJ/mol",
        }).json()
        initial_source = initial_run["pending_parameters"]["source"]
        assert initial_source["structure_id"].startswith(f"{older}:initial:")
        initial_task = client.post(
            f"/api/runs/{initial_run['run_id']}/resume", json={"approved": True},
        ).json()["result"]
        initial_calc = wait_for_result(client, initial_task["task_id"])
        assert initial_calc["parameters"]["structure"]["source_structure_id"] == initial_source["structure_id"]
        assert initial_calc["result"]["energy_ev"] == pytest.approx(first["result"]["initial_energy_ev"], abs=1e-8)
        reading = initial_calc["result"]["energy_reading"]
        assert reading["unit"] == "kJ/mol"
        assert reading["value"] == pytest.approx(first["result"]["initial_energy_ev"] / 4 * 96.485, rel=1e-5)


def test_dialogue_negation_hypotheses_and_cancel_selection(tmp_path):
    app = create_app(tmp_path, start_worker=False)
    conversation = "a" * 32
    with TestClient(app) as client:
        first = app.state.store.submit("first", "Cu", "energy", "normal", "ase", conversation_id=conversation)
        second = app.state.store.submit("second", "Al", "energy", "normal", "ase", conversation_id=conversation)
        other = app.state.store.submit("other", "Ni", "energy", "normal", "ase", conversation_id="b" * 32)
        for message, kind in (
            ("不要提交铜的能量计算", "no_action"),
            ("Don't cancel the current task", "no_action"),
            ("假设用 EMT 提交铜的能量计算，会得到什么", "reference"),
            ("How do I submit an energy calculation for copper?", "reference"),
        ):
            response = client.post("/api/runs", json={"message": message, "conversation_id": conversation})
            assert response.json()["result"]["kind"] == kind
        plan = client.post("/api/plans/preview", json={"message": "取消当前任务", "conversation_id": conversation})
        assert plan.json()["decision"]["action"] == "cancel_task"
        assert app.state.store.get(first)["status"] == "queued"
        draft = client.post("/api/runs", json={"message": "取消当前任务", "conversation_id": conversation}).json()
        assert draft["purpose"] == "cancel" and draft["missing"] == ["source_task_id"]
        assert {item["task_id"] for item in draft["source_options"]} == {first, second}
        url = f"/api/runs/{draft['run_id']}/resume"
        assert client.post(url, json={"source_task_id": other}).status_code == 422
        assert client.post(url, json={"source_task_id": first}).json()["result"]["task_id"] == first
        assert app.state.store.get(first)["status"] == "cancelled"
        assert app.state.store.get(second)["status"] == app.state.store.get(other)["status"] == "queued"
        review = client.post("/api/runs", json={
            "message": f"取消任务 {second}", "require_approval": True, "conversation_id": conversation,
        }).json()
        assert review["purpose"] == "cancel_approval" and review["missing"] == ["approved"]
        assert app.state.store.get(second)["status"] == "queued"
        decision = client.post(f"/api/runs/{review['run_id']}/resume", json={"approved": False}).json()
        assert decision["result"]["kind"] == "declined" and app.state.store.get(second)["status"] == "queued"


@pytest.mark.parametrize("running", [False, True])
def test_cancellation_is_terminal_and_replayed_over_sse(tmp_path, running):
    app = create_app(tmp_path, start_worker=False)
    with TestClient(app) as client:
        task_id = client.post("/api/experiments", json={
            "xyz": COPPER, "cell": 3.61, "calculation": "energy", "approved": True,
        }).json()["task_id"]
        claim = app.state.store.claim() if running else None
        for _ in range(2):
            assert client.post(f"/api/tasks/{task_id}/cancel").json() == {"status": "cancelled"}
        assert app.state.store.claim() is None
        if claim:
            assert not app.state.store.owns_claim(claim)
            assert not app.state.store.finish(claim, result={"stale": True})
        task = client.get(f"/api/tasks/{task_id}").json()
        assert task["result"] is None
        assert [item["event"] for item in task["events"]].count("cancelled") == 1
        events = client.get(f"/api/tasks/{task_id}/events").text
        assert 'event: done\ndata: {"status": "cancelled"}' in events


def test_worker_stops_running_calculation_on_cancel(tmp_path, monkeypatch):
    store = TaskStore(tmp_path / "tasks.sqlite")
    task_id = store.submit("run", "aluminum", "energy", "normal", "ase")
    claim = store.claim()

    async def check():
        started = asyncio.Event()
        original = asyncio.create_subprocess_exec
        child = None

        async def slow_calculation(executable, *_arguments, **kwargs):
            nonlocal child
            child = await original(executable, "-c", "import sys,time; sys.stdout.write('x'*500000); sys.stdout.flush(); time.sleep(30)", **kwargs)
            started.set()
            return child

        monkeypatch.setattr(asyncio, "create_subprocess_exec", slow_calculation)
        worker = asyncio.create_task(run_claim(store, claim))
        await asyncio.wait_for(started.wait(), timeout=3)
        await asyncio.sleep(0.25)
        assert child.returncode is None
        assert store.cancel(task_id) == "cancelled"
        await asyncio.wait_for(worker, timeout=5)
        assert child.returncode is not None
        assert store.get(task_id)["status"] == "cancelled"

    asyncio.run(check())


def test_volume_scan_fits_copper_and_exports_the_lowest_sample(tmp_path):
    copper = """4
Copper FCC
Cu 0 0 0
Cu 0 1.805 1.805
Cu 1.805 0 1.805
Cu 1.805 1.805 0
"""
    request = {"xyz": copper, "cell": 3.61, "calculation": "eos", "approved": True}
    with TestClient(create_app(tmp_path)) as client:
        created = client.post("/api/experiments", json=request)
        assert created.status_code == 202
        task_id = created.json()["task_id"]
        result = wait_for_result(client, task_id)["result"]
        scan = result["eos"]
        fit = scan["fit"]
        assert len(scan["points"]) == 9
        assert scan["points"][4]["volume_angstrom3"] == pytest.approx(3.61 ** 3)
        assert scan["points"][0]["volume_angstrom3"] == pytest.approx(0.92 * 3.61 ** 3)
        assert fit["lattice_angstrom"] == pytest.approx(3.59, abs=0.03)
        assert 100 < fit["bulk_modulus_gpa"] < 180
        assert fit["rmse_ev"] < 1e-3
        assert scan["best_sample"]["energy_ev"] == min(p["energy_ev"] for p in scan["points"])
        exported = client.get(f"/api/tasks/{task_id}/structure")
        assert exported.status_code == 200
        reread = client.post("/api/structures/preview", json={"xyz": exported.text, "cell": 4.05})
        assert reread.json()["cell"] == pytest.approx(scan["best_sample"]["lattice_angstrom"])
        missing = [dict(point) for point in scan["points"]]
        missing[2]["energy_ev"] = None
        assert fit_volume_scan(missing)["fit"]["lattice_angstrom"] == pytest.approx(fit["lattice_angstrom"], abs=1e-3)


def test_volume_fit_does_not_extrapolate_boundary_minimum():
    monotonic = [{"volume_angstrom3": v, "energy_ev": v / 10} for v in range(40, 49)]
    assert fit_volume_scan(monotonic)["reason"] == "minimum_outside_scan"
    assert fit_volume_scan(monotonic[:4])["reason"] == "insufficient_points"


def test_configurable_optimization_exports_each_frame(tmp_path):
    request = {"xyz": COPPER, "cell": 3.61, "calculation": "relaxation", "approved": True}
    options = {"optimizer": "FIRE", "fmax": 0.001, "max_steps": 3, "fixed_atoms": [1], "relax_cell": False}
    with TestClient(create_app(tmp_path)) as client:
        invalid = client.post("/api/experiments", json={**request, "optimization": {**options, "fixed_atoms": [4]}})
        assert invalid.status_code == 422
        task_id = client.post("/api/experiments", json={**request, "optimization": options}).json()["task_id"]
        task = wait_for_result(client, task_id)
        result = task["result"]
        assert result["optimization"] == options
        assert result["steps"] == 3 and not result["converged"]
        assert task["outcome"] == "non_convergence" and task["attempts"] == 1
        assert len(result["frames"]) == len(result["trajectory"]) == 4
        for frame in result["frames"]:
            assert frame["forces_ev_per_angstrom"][1] == [0, 0, 0]
            assert parse_structure(frame["xyz"], 3.61).positions[1] == pytest.approx([0, 1.805, 1.805])
        exported = client.get(f"/api/tasks/{task_id}/structure", params={"step": 1})
        assert exported.text == result["frames"][1]["xyz"]
        assert client.get(f"/api/tasks/{task_id}/structure", params={"step": 4}).status_code == 404
        replay = client.post("/api/experiments", json={**request, "xyz": exported.text, "calculation": "energy"})
        energy = wait_for_result(client, replay.json()["task_id"])["result"]["energy_ev"]
        assert energy == pytest.approx(result["trajectory"][1]["energy_ev"], abs=1e-8, rel=0)


def test_real_potential_revision_and_missing_mace_model(tmp_path, monkeypatch):
    monkeypatch.delenv("MATERIALS_MACE_MODEL", raising=False)
    source = {"xyz": "2\nCu dimer\nCu 0 0 0\nCu 2.866 0 0", "cell": 12,
              "pbc": [False, False, False], "calculation": "energy", "approved": True}
    with TestClient(create_app(tmp_path)) as client:
        unavailable = client.post("/api/experiments", json={**source, "potential": "mace"})
        assert unavailable.status_code == 422 and "MATERIALS_MACE_MODEL" in unavailable.json()["detail"]
        alloy = {**source, "xyz": source["xyz"].replace("Cu 2.866", "Ni 2.866"), "potential": "morse"}
        assert client.post("/api/experiments", json=alloy).status_code == 422
        initial = client.post("/api/experiments", json=source)
        emt = wait_for_result(client, initial.json()["task_id"])
        assert emt["result"]["potential"]["id"] == "emt"
        drafted = client.post("/api/runs", json={
            "message": "用最终结构计算单点能量", "backend": "ase", "source_task_id": emt["id"],
        }).json()
        run_url = f"/api/runs/{drafted['run_id']}"
        revision = client.post(run_url + "/revise", json={"potential": "morse"})
        assert revision.status_code == 200, revision.text
        model = revision.json()["pending_parameters"]["potential"]
        assert model["id"] == "morse" and model["parameters"]["epsilon"] == 0.3429
        assert client.post(run_url + "/resume", json={"approved": True}).status_code == 409
        approved = client.post(f"/api/runs/{revision.json()['run_id']}/resume", json={"approved": True}).json()
        result = wait_for_result(client, approved["result"]["task_id"])["result"]
        assert result["potential"] == model
        assert result["energy_ev"] == pytest.approx(-0.3429, abs=1e-10)
        assert result["max_force_ev_per_angstrom"] < 1e-10
        assert result["energy_ev"] != pytest.approx(emt["result"]["energy_ev"])


def test_cubic_cell_relaxation_agrees_with_copper_equation_of_state(tmp_path):
    request = {"xyz": "4\nCopper FCC\nCu 0 0 0\nCu 0 1.9 1.9\nCu 1.9 0 1.9\nCu 1.9 1.9 0",
               "cell": 3.8, "calculation": "relaxation", "approved": True}
    with TestClient(create_app(tmp_path)) as client:
        incompatible = {**request, "optimization": {"relax_cell": True, "fixed_atoms": [0]}}
        assert client.post("/api/experiments", json=incompatible).status_code == 422
        response = client.post("/api/experiments", json={**request, "optimization": {"relax_cell": True, "fmax": 0.002}})
        assert response.status_code == 202
        task_id = response.json()["task_id"]
        result = wait_for_result(client, task_id)["result"]
        first, last = result["trajectory"][0], result["trajectory"][-1]
        assert result["converged"]
        assert first["max_force_ev_per_angstrom"] < 1e-8
        assert first["optimizer_max_force_ev_per_angstrom"] > 0.002
        assert last["optimizer_max_force_ev_per_angstrom"] <= 0.002
        assert abs(last["pressure_gpa"]) < 0.05
        assert result["initial_cell_angstrom"] == 3.8
        assert result["cell_angstrom"] == pytest.approx(3.5898, abs=0.002)
        for frame in result["frames"]:
            atoms = parse_structure(frame["xyz"], 4.05)
            assert atoms.cell.lengths() == pytest.approx([frame["cell_angstrom"]] * 3)
        exported = client.get(f"/api/tasks/{task_id}/structure", params={"step": 1})
        recalc = client.post("/api/experiments", json={**request, "xyz": exported.text, "calculation": "energy"})
        assert recalc.status_code == 202
        energy = wait_for_result(client, recalc.json()["task_id"])["result"]["energy_ev"]
        assert energy == pytest.approx(result["trajectory"][1]["energy_ev"], abs=1e-7, rel=0)


CIF = """data_mixed
_cell_length_a 4
_cell_length_b 4
_cell_length_c 12
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 60
_space_group_name_H-M_alt 'P 1'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
Cu1 Cu 0 0 0.5 1
Ni1 Ni 0.5 0.5 0.5 1
"""

POSCAR = """Cu Ni skew cell
1
4 0 0
2 3.464101615137755 0
0 0 12
Cu Ni
1 1
Direct
0 0 0.5
0.5 0.5 0.5
"""

SLAB = """2
Lattice="4 0 0 2 3.464101615137755 0 0 0 12" Properties=species:S:1:pos:R:3 pbc="T T F"
Cu 0 0 -1
Ni 3 1.732050807568877 6
"""


@pytest.mark.parametrize(("format", "data", "pbc"), [
    ("cif", CIF, [True, True, True]),
    ("poscar", POSCAR, [True, True, True]),
    ("extxyz", SLAB, [True, True, False]),
])
def test_skew_cell_import_compute_and_round_trip(tmp_path, format, data, pbc):
    request = {"xyz": data, "format": format, "calculation": "energy", "approved": True}
    with TestClient(create_app(tmp_path)) as client:
        preview = client.post("/api/structures/preview", json=request)
        assert preview.status_code == 200
        geometry = preview.json()
        assert geometry["formula"] == "CuNi"
        assert geometry["pbc"] == pbc
        assert np.array(geometry["lattice"]) == pytest.approx(np.array([[4, 0, 0], [2, 12 ** 0.5, 0], [0, 0, 12]]))
        assert client.post("/api/experiments", json={**request, "calculation": "eos"}).status_code == 422
        accepted = client.post("/api/experiments", json=request)
        assert accepted.status_code == 202
        task_id = accepted.json()["task_id"]
        result = wait_for_result(client, task_id)["result"]
        assert result["geometry"] == {"lattice": geometry["lattice"], "pbc": pbc}
        exported = client.get(f"/api/tasks/{task_id}/structure").text
        atoms = parse_structure(exported, format="extxyz")
        assert atoms.get_chemical_symbols() == ["Cu", "Ni"]
        assert atoms.cell.volume == pytest.approx(4 * (12 ** 0.5) * 12)
        assert atoms.pbc.tolist() == pbc
        if not pbc[2]:
            assert atoms.positions[0, 2] == -1
        repeated = client.post("/api/experiments", json={**request, "xyz": exported, "format": "extxyz"})
        energy = wait_for_result(client, repeated.json()["task_id"])["result"]["energy_ev"]
        assert energy == pytest.approx(result["energy_ev"], abs=1e-7, rel=0)


def test_partial_occupancy_and_excessive_poscar_counts_return_422(tmp_path):
    with TestClient(create_app(tmp_path, start_worker=False)) as client:
        cif = CIF.replace("Ni 0.5 0.5 0.5 1", "Ni 0.5 0.5 0.5 0.5")
        cis = client.post("/api/structures/preview", json={"format": "cif", "xyz": cif})
        assert cis.status_code == 422 and "占位" in cis.json()["detail"]
        poscar = POSCAR.replace("1 1\nDirect", "9999999 1\nDirect")
        assert client.post("/api/structures/preview", json={"format": "poscar", "xyz": poscar}).status_code == 422


def test_cif_occupancy_choice_matches_preview_and_worker(tmp_path):
    cif = CIF.replace("Ni1 Ni 0.5 0.5 0.5 1", "Ni1 Ni 0.5 0.5 0.5 0.7\nAg1 Ag 0.5 0.5 0.5 0.3")
    request = {"format": "cif", "xyz": cif, "occupancy": "dominant", "calculation": "energy", "approved": True}
    with TestClient(create_app(tmp_path)) as client:
        tied = {**request, "xyz": cif.replace("0.7", "0.5").replace("0.3", "0.5")}
        invalid = client.post("/api/structures/preview", json=tied)
        assert invalid.status_code == 422 and "并列" in invalid.json()["detail"]
        response = client.post("/api/structures/preview", json=request)
        assert response.status_code == 200, response.text
        preview = response.json()
        assert preview["formula"] == "CuNi"
        diagnostics = preview["diagnostics"]
        assert diagnostics["occupancy_approximation_sites"] == 1
        assert diagnostics["length_unit"] == "angstrom"
        assert diagnostics["elements"] == ["Cu", "Ni"]
        assert diagnostics["min_distance_angstrom"] > 0.8
        created = client.post("/api/experiments", json=request)
        assert created.status_code == 202, created.text
        task = wait_for_result(client, created.json()["task_id"])
        assert task["parameters"]["structure"]["occupancy"] == "dominant"
        assert task["result"]["initial_structure_xyz"] == preview["xyz"]


def test_xyz_accepts_explicit_geometry_and_extxyz_extra_columns(tmp_path):
    with TestClient(create_app(tmp_path, start_worker=False)) as client:
        lattice = [[4, 0, 0], [2, 3.464101615137755, 0], [0, 0, 12]]
        pbc = [True, True, False]
        plain = {"xyz": "1\nslab\nCu 0 0 -1", "lattice": lattice, "pbc": pbc}
        preview = client.post("/api/structures/preview", json=plain)
        assert preview.status_code == 200
        assert preview.json()["lattice"] == lattice
        extended = preview.json()["xyz"].replace(
            "species:S:1:pos:R:3", "pos:R:3:species:S:1:forces:R:3",
        )
        header = extended.splitlines()[1]
        extra = {"xyz": f"1\n{header}\n0 0 -1 Cu 1 2 3", "format": "extxyz"}
        reread = client.post("/api/structures/preview", json=extra)
        assert reread.status_code == 200
        assert reread.json() == preview.json()


def test_structure_transform_chain_replays_in_worker(tmp_path):
    base = {"xyz": COPPER, "cell": 3.61}
    operations = [
        {"kind": "supercell", "repeats": [2, 2, 2]},
        {"kind": "strain", "percent": [1, 0, -1]},
        {"kind": "substitute", "index": 0, "element": "Ni"},
        {"kind": "vacancy", "index": 1},
    ]
    with TestClient(create_app(tmp_path)) as client:
        plain = client.post("/api/structures/preview", json=base).json()
        enlarged = client.post("/api/structures/preview", json={**base, "transformations": operations[:1]}).json()
        assert enlarged["atom_count"] == 8 * plain["atom_count"]
        request = {**base, "transformations": operations}
        preview = client.post("/api/structures/preview", json=request)
        assert preview.status_code == 200
        derived = preview.json()
        assert derived["formula"] == "Cu30Ni"
        assert derived["atom_count"] == 31
        assert derived["cell"] == pytest.approx(2 * 3.61 * 1.01)
        assert derived["derivation"]["source_sha256"] == sha256(plain["xyz"].encode()).hexdigest()
        assert derived["derivation"]["derived_sha256"] == sha256(derived["xyz"].encode()).hexdigest()
        response = client.post("/api/experiments", json={**request, "calculation": "energy", "approved": True})
        assert response.status_code == 202
        task = wait_for_result(client, response.json()["task_id"])
        assert task["parameters"]["structure"]["derivation"] == derived["derivation"]
        assert task["result"]["atom_count"] == 31
        assert task["result"]["initial_structure_xyz"] == derived["xyz"]


def test_surface_and_adsorption_have_controllable_geometry(tmp_path):
    base = {"xyz": COPPER, "cell": 3.61}
    surface = {"kind": "surface", "miller": [1, 1, 1], "layers": 3, "vacuum": 8}
    adsorbate = {"kind": "adsorbate", "element": "Ni", "fraction": [0.25, 0.25], "height": 2}
    with TestClient(create_app(tmp_path, start_worker=False)) as client:
        for invalid in ([adsorbate], [{"kind": "supercell", "repeats": [8, 8, 8]}],
                        [{"kind": "vacancy", "index": 9}], [{**surface, "miller": [0, 0, 0]}]):
            response = client.post("/api/structures/preview", json={**base, "transformations": invalid})
            assert response.status_code == 422
        response = client.post("/api/structures/preview", json={**base, "transformations": [surface, adsorbate]})
        assert response.status_code == 200
        derived = response.json()
        assert derived["pbc"] == [True, True, False]
        assert derived["formula"] == "Cu12Ni"
        atoms = parse_structure(derived["xyz"], format="extxyz")
        assert atoms.positions[-1, 2] - atoms.positions[:-1, 2].max() == pytest.approx(2)


def test_relative_energies_use_traceable_total_energies(tmp_path):
    base = {"xyz": COPPER, "cell": 3.61, "calculation": "energy", "approved": True}
    surface = {"kind": "surface", "miller": [1, 1, 1], "layers": 3, "vacuum": 8}
    adsorbate = {"kind": "adsorbate", "element": "Cu", "fraction": [0.25, 0.25], "height": 2}
    with TestClient(create_app(tmp_path)) as client:
        def compute(payload):
            response = client.post("/api/experiments", json=payload)
            assert response.status_code == 202, response.text
            task = wait_for_result(client, response.json()["task_id"])
            return task["id"], task["result"]

        bulk, bulk_result = compute(base)
        defect, defect_result = compute({**base, "transformations": [{"kind": "vacancy", "index": 0}]})
        slab, slab_result = compute({**base, "transformations": [surface]})
        combined, combined_result = compute({**base, "transformations": [surface, adsorbate]})
        atom, atom_result = compute({**base, "xyz": "1\nisolated\nCu 0 0 0", "pbc": [False, False, False]})
        url = "/api/analysis/relative-energy"
        adsorption = {"kind": "adsorption", "combined": combined, "slab": slab, "adsorbate": atom}
        vacancy = {"kind": "vacancy", "defect": defect, "pristine": bulk, "reference": bulk}
        surface_energy = {"kind": "surface", "slab": slab, "equivalent_faces": True, "references": {"Cu": bulk}}
        bulk_e, defect_e, slab_e, combined_e, atom_e = (
            result["energy_ev"] for result in (bulk_result, defect_result, slab_result, combined_result, atom_result)
        )
        lattice = slab_result["geometry"]["lattice"]
        area = np.linalg.norm(np.cross(lattice[0], lattice[1]))
        for request, expected, unit, references in (
            (adsorption, combined_e - slab_e - atom_e, "eV", {combined, slab, atom}),
            (vacancy, defect_e - bulk_e + bulk_e / 4, "eV", {defect, bulk}),
            (surface_energy, (slab_e - 12 * bulk_e / 4) / (2 * area), "eV/Å²", {slab, bulk}),
        ):
            response = client.post(url, json=request)
            assert response.status_code == 200, response.text
            reading = response.json()
            assert reading["value"] == pytest.approx(expected, abs=1e-10, rel=0)
            assert reading["unit"] == unit
            assert {entry["task_id"] for entry in reading["references"]} == references
        assert client.post(url, json={**adsorption, "adsorbate": bulk}).status_code == 422
        assert client.post(url, json={**vacancy, "defect": bulk}).status_code == 422
        assert client.post(url, json={**surface_energy, "equivalent_faces": False}).status_code == 422
        assert client.post(url, json={**surface_energy, "references": {"Ni": bulk}}).status_code == 422
        assert client.post(url, json={**adsorption, "adsorbate": "0" * 32}).status_code == 404


def test_nve_trajectory_and_energy_drift_in_worker(tmp_path):
    request = {
        "xyz": COPPER, "cell": 3.61, "calculation": "md", "approved": True,
        "transformations": [{"kind": "supercell", "repeats": [2, 2, 2]}],
        "dynamics": {"ensemble": "nve", "temperature_k": 300, "timestep_fs": 0.5, "steps": 60, "seed": 21},
    }
    with TestClient(create_app(tmp_path)) as client:
        rejected = client.post("/api/experiments", json={**request, "xyz": "1\nCu\nCu 0 0 0", "transformations": []})
        assert rejected.status_code == 422
        created = client.post("/api/experiments", json=request)
        assert created.status_code == 202
        task_id = created.json()["task_id"]
        result = wait_for_result(client, task_id)["result"]
        assert result["dynamics"] == request["dynamics"]
        assert len(result["trajectory"]) == len(result["frames"]) == 61
        first, last = result["trajectory"][0], result["trajectory"][-1]
        assert last["time_fs"] == 30
        assert last["total_energy_ev"] == pytest.approx(last["energy_ev"] + last["kinetic_energy_ev"])
        assert first["msd_angstrom2"] == 0 and last["msd_angstrom2"] > 0
        assert result["max_total_energy_drift_ev_per_atom"] < 1e-4
        assert result["rdf"]["sampled_frames"] == 31
        assert max(result["rdf"]["g"]) > 0
        exported = client.get(f"/api/tasks/{task_id}/structure", params={"step": 10})
        assert exported.text == result["frames"][10]["xyz"]
        assert "32\n" == exported.text[:3]
        assert len(result["lag_msd"]) == 30
        assert client.get(f"/api/tasks/{task_id}/diffusion", params={"start_fs": 0.5, "end_fs": 3}).status_code == 422
        estimate = client.get(f"/api/tasks/{task_id}/diffusion", params={"start_fs": 0.5, "end_fs": 15})
        assert estimate.status_code == 200
        assert estimate.json()["diffusion_m2_per_s"] is None


def test_elastic_and_vibrational_calculations_report_amplitude_convergence(tmp_path):
    from ase.build import bulk

    from materials_agent.calculator import structure_xyz

    atoms = bulk("Cu", "fcc", a=3.5898, cubic=True)
    request = {"xyz": structure_xyz(atoms), "format": "extxyz", "approved": True}
    with TestClient(create_app(tmp_path)) as client:
        for kind, amplitude in (("elastic", 0.005), ("vibrations", 0.01)):
            posted = client.post("/api/experiments", json={**request, "calculation": kind, "amplitude": amplitude})
            assert posted.status_code == 202, posted.text
            result = wait_for_result(client, posted.json()["task_id"])["result"]
            properties = result["property"]
            assert properties["amplitude"] == amplitude
            assert np.max(np.abs(np.array(properties["coarse"]) - properties["fine"])) == pytest.approx(
                properties["max_difference"],
            )
            if kind == "elastic":
                assert properties["max_difference"] < 0.1
                assert properties["max_asymmetry_gpa"] < 1e-4
                assert properties["bulk_modulus_voigt_gpa"] == pytest.approx(134.34, abs=1)
                assert np.linalg.eigvalsh(properties["fine"]).min() > 0
            else:
                assert properties["max_difference"] < 0.01
                assert properties["imaginary_modes"] == 0
                assert len(properties["fine"]) == 12
                assert properties["fine"][:3] == pytest.approx([0, 0, 0], abs=1e-4)
                assert min(properties["fine"][3:]) > 10
        atoms.pbc[2] = False
        slab = client.post("/api/experiments", json={**request, "xyz": structure_xyz(atoms), "calculation": "elastic"})
        assert slab.status_code == 422
