import asyncio
import json
import subprocess
import sys
import time
from dataclasses import replace

import pytest

from materials_agent.calculator import calculate
from materials_agent.checkpoints import CheckpointMismatch, OptimizationCheckpoint
from materials_agent.structures import OptimizationSettings, parse_structure
from materials_agent.tasks import TaskStore
from materials_agent.worker import execute, run_claim

COPPER = "4\nCopper\nCu 0.12 0.04 0.06\nCu 0 1.805 1.805\nCu 1.805 0 1.805\nCu 1.805 1.805 0"


def test_heartbeat_renews_current_token_without_reviving_old_claim(tmp_path):
    store = TaskStore(tmp_path / "tasks.sqlite")
    task_id = store.submit("heartbeat", "copper", "energy", "normal")
    now = time.time()
    first = store.claim(now=now)
    assert store.heartbeat(first, now=now + 2)
    assert store.get(task_id)["recovery"]["heartbeat_at"] == now + 2
    assert store.claim(now=now + 4) is None
    assert not store.heartbeat(first, now=now + 5)
    replacement = store.claim(now=now + 6)
    assert replacement.task_id == task_id and replacement.token != first.token
    assert not store.heartbeat(first, now=now + 7)
    assert not store.finish(first, result={"stale": True})


def test_live_worker_records_heartbeat_during_calculation(tmp_path, monkeypatch):
    store = TaskStore(tmp_path / "tasks.sqlite")
    task_id = store.submit("live", "aluminum", "energy", "normal", "ase")
    claim = store.claim()

    async def slow_energy(_claim):
        deadline = time.monotonic() + 5
        while not store.get(task_id).get("recovery", {}).get("heartbeat_at"):
            assert time.monotonic() < deadline, "Worker did not record a heartbeat"
            await asyncio.sleep(0.05)
        return {"energy_ev": 1.0}

    # Shorten the renewal interval without shortening the initial lease.
    monkeypatch.setattr("materials_agent.worker.run_ase", slow_energy)
    asyncio.run(run_claim(store, replace(claim, lease_seconds=3)))
    assert store.get(task_id)["status"] == "succeeded"


@pytest.mark.parametrize("optimizer,cell_relaxation", [("BFGS", True), ("FIRE", False)])
def test_interrupted_process_restarts_from_last_complete_optimization_step(tmp_path, optimizer, cell_relaxation):
    code = """
import time
from materials_agent.calculator import main
from materials_agent.checkpoints import OptimizationCheckpoint

original = OptimizationCheckpoint.save
def pause_after_save(self, *args):
    original(self, *args)
    time.sleep(25)
OptimizationCheckpoint.save = pause_after_save
main()
"""
    store = TaskStore(tmp_path / "tasks.sqlite")
    options = OptimizationSettings(optimizer=optimizer, relax_cell=cell_relaxation, max_steps=10, fmax=0.01)
    payload = {"xyz": COPPER, "cell": 3.61, "optimization": options.model_dump()}
    task_id = store.submit("interrupted", "Cu4", "relaxation", "normal", "ase", structure=payload)
    first = store.claim()
    process = subprocess.Popen(
        [sys.executable, "-c", code, "relaxation", "--structure", "--checkpoint-db", str(store.path),
         "--task-id", task_id, "--lease-token", first.token],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    try:
        process.stdin.write(json.dumps(payload).encode())
        process.stdin.close()
        process.stdin = None
        deadline = time.monotonic() + 8
        while store.get(task_id).get("recovery", {}).get("checkpoint_step") != 1:
            assert process.poll() is None, process.stderr.read().decode(errors="replace")
            assert time.monotonic() < deadline, "No optimizer checkpoint"
            time.sleep(0.03)
    finally:
        if process.poll() is None:
            process.kill()
        process.communicate(timeout=5)
    snapshot = store.load_checkpoint(task_id, first.token)
    assert snapshot["step"] == 1
    replacement = store.claim(now=time.time() + first.lease_seconds + 1)
    assert replacement.task_id == task_id and replacement.attempt == 2
    assert not store.save_checkpoint(task_id, first.token, snapshot)
    assert not store.finish(first, result={"from_old_worker": True})
    missing_input = OptimizationCheckpoint(store.path, task_id, replacement.token, tmp_path / "restart.json")
    with pytest.raises(CheckpointMismatch):
        missing_input.load("different fingerprint")
    asyncio.run(execute(store, replacement))
    finished = store.get(task_id)
    assert finished["status"] == "succeeded", finished.get("error")
    result = finished["result"]
    expected = calculate(parse_structure(COPPER, 3.61), "relaxation", material="Cu4", optimization=options)
    assert result["resumed_from_step"] == 1
    assert result["steps"] == expected["steps"]
    assert result["energy_ev"] == pytest.approx(expected["energy_ev"], abs=1e-10, rel=0)
    assert [point["step"] for point in result["trajectory"]] == list(range(result["steps"] + 1))
    assert finished["recovery"]["checkpoint_step"] is None
