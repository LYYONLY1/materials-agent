import asyncio
import io
import sqlite3
from contextlib import closing
from zipfile import ZipFile

import pytest
from fastapi.testclient import TestClient

from materials_agent.api import create_app
from materials_agent.maintenance import backup_data, prune_task, restore_data
from materials_agent.tasks import TASK_SCHEMA_VERSION, TaskStore
from materials_agent.worker import run_claim


def test_restore_keeps_structures_and_pending_approval(tmp_path):
    original = tmp_path / "original"
    archive = tmp_path / "backup.zip"
    app = create_app(original, start_worker=False)
    with TestClient(app) as client:
        started = client.post("/api/runs", json={
            "message": "calculate aluminum energy", "backend": "ase",
        }).json()
        task_id = client.post(f"/api/runs/{started['run_id']}/resume", json={"approved": True}).json()["result"]["task_id"]
        asyncio.run(run_claim(app.state.store, app.state.store.claim()))
        source = client.get(f"/api/tasks/{task_id}/structure").text
        assert source.startswith("4\n")
        follow_up = client.post("/api/runs", json={
            "message": "用最终结构计算单点能量", "source_task_id": task_id,
        }).json()
        assert follow_up["missing"] == ["approved"]
        with pytest.raises(RuntimeError, match="正在使用"):
            backup_data(original, archive)
    assert not archive.exists()
    backup_data(original, archive)
    with pytest.raises(FileExistsError):
        backup_data(original, archive)
    restored = tmp_path / "restored"
    restored.mkdir()
    restore_data(archive, restored)
    with TestClient(create_app(restored, start_worker=False)) as client:
        assert client.get(f"/api/tasks/{task_id}/structure").text == source
        url = f"/api/runs/{follow_up['run_id']}"
        pending = client.get(url).json()
        assert pending["pending_parameters"]["source"]["task_id"] == task_id
        resumed = client.post(url + "/resume", json={"approved": True}).json()
        child = resumed["result"]["task_id"]
        notebook = client.get(f"/api/tasks/{child}/notebook").json()
        assert notebook["links"][0]["task_id"] == task_id
        assert notebook["links"][0]["relations"] == ["parent"]
    assert prune_task(restored, task_id)["can_delete"] is False
    with pytest.raises(ValueError, match="须为空"):
        restore_data(archive, restored)


def test_upgrade_unversioned_database_and_safe_pruning(tmp_path):
    store = TaskStore(tmp_path / "tasks.sqlite")
    orphan = store.submit("standalone", "copper", "energy", "normal")
    referenced = store.submit("referenced", "copper", "energy", "normal")
    store.cancel(orphan)
    store.cancel(referenced)
    store.set_current_source("a" * 32, referenced)
    with closing(sqlite3.connect(store.path)) as db:
        db.executescript("DROP TABLE experiment_notes; PRAGMA user_version=0;")
    with TestClient(create_app(tmp_path, start_worker=False)) as client:
        assert client.get(f"/api/tasks/{orphan}/notebook").status_code == 200
    with closing(sqlite3.connect(store.path)) as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == TASK_SCHEMA_VERSION
    assert not prune_task(tmp_path, orphan)["deleted"]
    assert store.get(orphan) is not None
    assert "被固定为会话结构" in prune_task(tmp_path, referenced, apply=True)["references"]
    assert store.get(referenced) is not None
    assert prune_task(tmp_path, orphan, apply=True)["deleted"]
    assert store.get(orphan) is None


def test_invalid_archive_does_not_install_partial_snapshot(tmp_path):
    with TestClient(create_app(tmp_path / "original", start_worker=False)):
        pass
    archive = tmp_path / "good.zip"
    backup_data(tmp_path / "original", archive)
    broken = tmp_path / "broken.zip"
    buffer = io.BytesIO()
    with ZipFile(archive) as original, ZipFile(buffer, "w") as copy:
        for name in original.namelist():
            data = original.read(name)
            copy.writestr(name, data + b"tampered" if name == "checkpoints.sqlite" else data)
    broken.write_bytes(buffer.getvalue())
    with pytest.raises(ValueError, match="摘要校验失败"):
        restore_data(broken, tmp_path / "restored")
    assert not (tmp_path / "restored").exists()
