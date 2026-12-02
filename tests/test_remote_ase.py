import asyncio
from subprocess import CompletedProcess

from materials_agent import remote_ase, remote_runner
from materials_agent.remote_ase import RemoteConfig, Resources
from materials_agent.tasks import TaskStore


def test_remote_result_reuses_job_and_retains_cursor_after_connection_error(tmp_path, monkeypatch):
    store = TaskStore(tmp_path / "tasks.sqlite")
    resources = Resources(minutes=1).model_dump()
    task_id = store.submit("run", "Cu4", "energy", "normal", "ase",
                           structure={"executor": "ssh", "resources": resources})
    claim = store.claim(lease_seconds=20)
    attempts = []

    async def remote_call(config, task, command, *, cursor=0, payload=None):
        assert task == task_id
        attempts.append((command, cursor))
        if command == "start":
            return {"job_id": "123", "workdir": "/computes/" + task_id}
        if len(attempts) == 2:
            raise OSError("SSH connection interrupted")
        return {"status": "succeeded", "cursor": 5, "log": "done\n", "more_log": False,
                "result": {"energy_ev": -0.02}}

    monkeypatch.setattr(remote_ase, "call_remote", remote_call)
    config = RemoteConfig(host="compute.test", known_hosts=tmp_path / "known_hosts", work_root="/computes")
    result = asyncio.run(remote_ase.run_remote(store, claim, config))
    assert result["energy_ev"] == -0.02
    saved = store.get(task_id)["remote_execution"]
    assert saved["job_id"] == "123" and saved["log_cursor"] == 5 and saved["log_tail"] == "done\n"
    assert attempts == [("start", 0), ("status", 0), ("status", 0)]
    assert store.cancel(task_id) == "cancelled"
    assert store.remote_cancellations() == [task_id]
    store.remote_cancelled(task_id)
    assert store.remote_cancellations() == []


def test_slurm_launch_uses_resources_and_cancel_uses_same_job_id(tmp_path, monkeypatch):
    recorded = []

    def command(arguments, **options):
        recorded.append(arguments)
        return CompletedProcess(arguments, 0, stdout="5412;cluster\n", stderr="")

    monkeypatch.setattr(remote_runner.subprocess, "run", command)
    job = remote_runner.Job(calculation="energy", structure={}, executor="slurm",
                            resources=Resources(cpus=3, memory_mib=3000, minutes=2))
    first = remote_runner.start(tmp_path, job)
    assert remote_runner.start(tmp_path, job) == first
    assert first["job_id"] == "5412" and len(recorded) == 1
    assert {"--cpus-per-task=3", "--mem=3000M", "--time=2"} <= set(recorded[0])
    remote_runner.cancel(tmp_path)
    assert recorded[1] == ["scancel", "5412"]
    assert remote_runner.status(tmp_path, 0)["status"] == "cancelled"
