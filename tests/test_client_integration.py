import asyncio
import csv
import json
import os
import socket
import subprocess
import sys
import threading
import time
from unittest.mock import patch

import httpx
import pytest
import uvicorn
from fastapi.testclient import TestClient
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from materials_agent import potentials
from materials_agent.api import create_app
from materials_agent.cli import execute, parser
from materials_agent.client import MaterialsClient
from materials_agent.potentials import calculator_for, potential_settings
from materials_agent.screening import screening_report
from materials_agent.structures import parse_structure


def test_screening_signature_rejects_replaced_mace_weights(tmp_path, monkeypatch):
    weights = tmp_path / "weights.model"
    weights.write_bytes(b"original weights")
    monkeypatch.setenv("MATERIALS_MACE_MODEL", str(weights))
    release = potentials.version
    monkeypatch.setattr(potentials, "version", lambda name: "test" if name == "mace-torch" else release(name))
    with TestClient(create_app(tmp_path, start_worker=False)) as client:
        saved = client.get("/api/potentials/mace/identity").json()
        weights.write_bytes(b"replaced weights")
        current = client.get("/api/potentials/mace/identity").json()
        assert saved["settings"]["model_sha256"] != current["settings"]["model_sha256"]
        assert saved["signature"] != current["signature"]
        response = client.post("/api/experiments", json={
            "xyz": "4\nCu FCC\nCu 0 0 0\nCu 0 1.805 1.805\nCu 1.805 0 1.805\nCu 1.805 1.805 0\n",
            "cell": 3.61, "calculation": "energy", "potential": "mace", "approved": True,
            "expected_potential_signature": saved["signature"],
        })
        assert response.status_code == 409
        assert client.get("/api/experiments").json()["experiments"] == []


def test_browser_api_cli_and_online_mcp_share_task(tmp_path):
    async def check_mcp(base, task_id):
        env = {**os.environ, "MATERIALS_API_URL": base, "MATERIALS_DATA_DIR": str(tmp_path)}
        params = StdioServerParameters(command=sys.executable, args=["-m", "materials_agent.mcp_server"], env=env)
        async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
            await session.initialize()

            async def call(name, arguments):
                result = await session.call_tool(name, arguments)
                assert not result.isError, result.content
                return result.structuredContent

            task = await call("get_task_status", {"task_id": task_id})
            assert task["task"]["id"] == task_id
            message = {"message": "calculate aluminum energy"}
            draft = await call("preview_plan", message)
            assert draft["decision"]["action"] == "calculate"
            pending = await call("request_run_approval", {**message, "key": "mcp-review"})
            assert pending["missing"] == ["approved"]
            assert pending["review_url"] == base + "/agent?run=" + pending["run_id"]
            run = await call("get_run", {"run_id": pending["run_id"]})
            assert run["status"] == "needs_input" and run["result"] is None
            report = await call("export_task_report", {"task_id": task_id, "format": "csv"})
            assert task_id in report["result"]

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(create_app(tmp_path), port=port, log_level="error"))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 10
            while not server.started:
                assert thread.is_alive() and time.monotonic() < deadline, "Local server did not start"
                time.sleep(0.05)
            base = f"http://127.0.0.1:{port}"
            with MaterialsClient(base) as client:
                pending = client.request("POST", "/api/runs", json={
                    "message": "calculate aluminum energy", "backend": "ase",
                }).json()
                assert pending["missing"] == ["approved"]
                run = client.resume(pending["run_id"], approved=True)
                task_id = run["result"]["task_id"]
            output = subprocess.check_output(
                [sys.executable, "-m", "materials_agent.cli", "--url", base, "wait", task_id, "--timeout", "15"],
                text=True, timeout=20,
            )
            task = json.loads(output)
            assert task["id"] == task_id and task["status"] == "succeeded"
            asyncio.run(check_mcp(base, task_id))
        finally:
            server.should_exit = True
            thread.join(timeout=5)


def test_screen_resumes_after_lost_submission_and_interrupted_review(tmp_path, monkeypatch):
    with TestClient(create_app(tmp_path / "data")) as server, MaterialsClient() as client:
        client.http.close()
        client.http = server
        source = client.request("POST", "/api/experiments", json={
            "xyz": "4\nCu FCC\nCu 0 0 0\nCu 0 1.805 1.805\nCu 1.805 0 1.805\nCu 1.805 1.805 0\n",
            "cell": 3.61, "calculation": "energy", "approved": True,
        }).json()["task_id"]
        assert client.wait(source)["status"] == "succeeded"
        batch_dir = tmp_path / "batch"
        args = parser().parse_args([
            "screen", source, "--strains", "-1", "0", "1", "--review-budget", "2",
            "--potential", "morse", "--batch-dir", str(batch_dir), "--approved",
        ])
        request, wait = client.request, client.wait
        submitted = {}

        def interrupt(method, route, **kwargs):
            response = request(method, route, **kwargs)
            if method == "POST" and route == "/api/experiments":
                key = kwargs["headers"]["Idempotency-Key"]
                task_id = response.json()["task_id"]
                if not submitted:
                    submitted[key] = task_id
                    raise httpx.ReadError("response lost after submission")
                assert submitted.setdefault(key, task_id) == task_id
            return response

        def interrupt_review(task_id):
            if len(submitted) == 4:
                raise TimeoutError("client stopped waiting for review")
            return wait(task_id)

        with patch.object(client, "request", side_effect=interrupt):
            assert execute(args, client)["status"] == "partial"
            with patch.object(client, "wait", side_effect=interrupt_review):
                paused = execute(args, client)
            assert paused["status"] == "partial"
            review_id = paused["reviews"][0]["task_id"]
            progress = screening_report(paused, format="html")
            assert "初筛 3/3" in progress and "复核 0/2" in progress
            assert f"已提交任务 {review_id}，可查询原任务或恢复批次" in progress
            with monkeypatch.context() as changed_server:
                from materials_agent.api import potential_signature

                changed_server.setattr("materials_agent.api.potential_signature",
                                       lambda settings: "a" * 64 if settings["id"] == "morse" else potential_signature(settings))
                with pytest.raises(ValueError, match="morse 势函数版本已变化"):
                    execute(args, client)
            assert len(submitted) == 4
            assert json.loads((batch_dir / "screening.json").read_text(encoding="utf-8")) == paused
            result = execute(args, client)
            with patch.object(client, "request", wraps=request) as calls:
                assert execute(args, client) == result
            assert all(call.args[0] != "POST" for call in calls.call_args_list)
        assert result["status"] == "completed"
        assert result["batch_id"] == paused["batch_id"]
        assert result["reviews"][0]["task_id"] == review_id
        assert len(submitted) == 5
        ids = {row["id"] for row in client.request("GET", "/api/experiments").json()["experiments"]}
        assert ids == {source, *submitted.values()}
        report_path = batch_dir / "screening.json"
        assert json.loads(report_path.read_text(encoding="utf-8")) == result

        csv_path, html_path = tmp_path / "screen.csv", tmp_path / "screen.html"
        for output in (csv_path, html_path):
            subprocess.run(
                [sys.executable, "-m", "materials_agent.cli", "--url", "http://127.0.0.1:1",
                 "screen-report", str(report_path), "--format", output.suffix[1:], "--output", str(output)],
                check=True, timeout=20,
            )
        with csv_path.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == 3
        assert {row["source_task_id"] for row in rows} == {source}
        first, = (row for row in rows if row["review_order"] == "1")
        second, = (row for row in rows if row["review_order"] == "2")
        low = {float(row["strain_percent"]): float(row["prescreen_energy_ev"]) for row in rows}
        first_strain = float(first["strain_percent"])
        assert first_strain == min(low, key=lambda strain: (low[strain], strain))
        residual = float(first["review_energy_ev"]) - low[first_strain]
        span = max(low) - min(low)
        scale = max(low.values()) - min(low.values())
        scores = {
            strain: energy + residual - scale * abs(strain - first_strain) / span
            for strain, energy in low.items() if strain != first_strain
        }
        second_strain = float(second["strain_percent"])
        assert second_strain == min(scores, key=lambda strain: (scores[strain], strain))
        assert float(second["selection_score_ev"]) == pytest.approx(scores[second_strain])
        html = html_path.read_text(encoding="utf-8")
        assert "初筛能量最低" in html and "覆盖奖励" in html and review_id in html

        best, = (row for row in rows if row["is_best_review"] == "True")
        assert float(best["strain_percent"]) == result["best_review"]
        atoms = parse_structure(client.structure(best["review_task_id"]), format="extxyz")
        atoms.calc = calculator_for(potential_settings(best["review_method"], atoms.get_chemical_symbols(), "energy"))
        assert atoms.get_potential_energy() == pytest.approx(float(best["review_energy_ev"]), abs=1e-8, rel=0)
