import argparse
import hashlib
import json
import os
import re
import shutil
import sqlite3
import sys
import tempfile
from contextlib import closing
from pathlib import Path
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Interrupt

from .data_lock import data_lock
from .tasks import TASK_SCHEMA_VERSION, TaskStore

DATABASES = ("tasks.sqlite", "checkpoints.sqlite")
MANIFEST = "manifest.json"


def read_database(path: Path):
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def backup_data(data_dir: Path, archive: Path) -> None:
    if archive.exists():
        raise FileExistsError(archive)
    with data_lock(data_dir), tempfile.TemporaryDirectory(dir=archive.parent) as temporary:
        stage = Path(temporary)
        manifest = {"format": 1, "databases": {}}
        for name in DATABASES:
            snapshot = stage / name
            with closing(read_database(data_dir / name)) as source, closing(sqlite3.connect(snapshot)) as target:
                source.backup(target)
            manifest["databases"][name] = file_hash(snapshot)
        packed = stage / "backup.zip"
        with ZipFile(packed, "w", compression=ZIP_DEFLATED) as output:
            for name in DATABASES:
                output.write(stage / name, name)
            output.writestr(MANIFEST, json.dumps(manifest, indent=2))
        os.link(packed, archive)


def restore_data(archive: Path, destination: Path) -> None:
    if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
        raise ValueError("恢复目录须为空")
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary, ZipFile(archive) as packed:
        expected = {*DATABASES, MANIFEST}
        if len(packed.namelist()) != len(expected) or set(packed.namelist()) != expected:
            raise ValueError("备份文件清单不匹配")
        if packed.getinfo(MANIFEST).file_size > 4096:
            raise ValueError("备份清单超出预期大小")
        manifest = json.loads(packed.read(MANIFEST))
        if not isinstance(manifest, dict) or manifest.get("format") != 1 or set(manifest.get("databases", {})) != set(DATABASES):
            raise ValueError("备份格式不受支持")
        if sum(packed.getinfo(name).file_size for name in DATABASES) > shutil.disk_usage(temporary).free:
            raise ValueError("磁盘空间不足")
        stage = Path(temporary) / "restored"
        stage.mkdir()
        for name in DATABASES:
            snapshot = stage / name
            with packed.open(name) as source, snapshot.open("xb") as target:
                shutil.copyfileobj(source, target)
            if file_hash(snapshot) != manifest["databases"][name]:
                raise ValueError(f"备份摘要校验失败：{name}")
            with closing(read_database(snapshot)) as db:
                if db.execute("PRAGMA quick_check").fetchone() != ("ok",):
                    raise ValueError(f"SQLite 完整性校验失败：{name}")
                if name == "tasks.sqlite":
                    version = db.execute("PRAGMA user_version").fetchone()[0]
                    if version > TASK_SCHEMA_VERSION or not db.execute(
                        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='tasks'"
                    ).fetchone():
                        raise ValueError("任务库结构不受支持")
        if destination.exists():
            destination.rmdir()
        stage.rename(destination)


def referenced_by_checkpoint(value, task_id: str) -> bool:
    if isinstance(value, str):
        return task_id in value
    if isinstance(value, dict):
        return any(referenced_by_checkpoint(item, task_id) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(referenced_by_checkpoint(item, task_id) for item in value)
    return isinstance(value, Interrupt) and referenced_by_checkpoint(value.value, task_id)


def prune_task(data_dir: Path, task_id: str, *, apply: bool = False) -> dict:
    if not re.fullmatch(r"[a-f0-9]{32}", task_id):
        raise ValueError("无效任务 ID")
    with data_lock(data_dir):
        store = TaskStore(data_dir / "tasks.sqlite")
        task = store.get(task_id)
        if task is None:
            raise ValueError("找不到任务")
        reasons = []
        if task["status"] not in {"succeeded", "failed", "cancelled"}:
            reasons.append("任务尚未结束")
        notebook = store.notebook(task)
        if notebook["links"] and any(
            set(link["relations"]) & {"child", "comparison"} for link in notebook["links"]
        ):
            reasons.append("有派生任务或对照实验引用")
        if any(notebook[key] for key in ("tags", "notes", "conclusion")):
            reasons.append("有实验笔记")
        with closing(read_database(data_dir / "checkpoints.sqlite")) as connection:
            if connection.execute("SELECT 1 FROM sqlite_master WHERE name='checkpoints'").fetchone():
                saver = SqliteSaver(connection)
                # Inspect every revision, including pending writes on an interrupted run.
                saver.is_setup = True
                if any(referenced_by_checkpoint(snapshot.checkpoint["channel_values"], task_id)
                       or referenced_by_checkpoint(snapshot.pending_writes, task_id)
                       for snapshot in saver.list(None)):
                    reasons.append("有 Agent 检查点引用")
        with store.write() as db:
            if db.execute("SELECT 1 FROM conversation_sources WHERE task_id = ?", (task_id,)).fetchone():
                reasons.append("被固定为会话结构")
            if db.execute("""SELECT 1 FROM research_plans
                              WHERE instr(definition, ?) > 0 OR instr(state, ?) > 0 LIMIT 1""",
                          (task_id, task_id)).fetchone():
                reasons.append("有研究计划引用")
            if db.execute("SELECT 1 FROM task_reproductions WHERE cache_source = ?", (task_id,)).fetchone():
                reasons.append("有复用该结果的缓存任务")
            if db.execute("SELECT 1 FROM plan_templates WHERE instr(definition, ?) > 0 LIMIT 1", (task_id,)).fetchone():
                reasons.append("有流程模板引用")
            if apply and not reasons:
                db.execute("DELETE FROM experiment_notes WHERE task_id = ?", (task_id,))
                db.execute("DELETE FROM task_events WHERE task_id = ?", (task_id,))
                db.execute("DELETE FROM task_recovery WHERE task_id = ?", (task_id,))
                db.execute("DELETE FROM tasks WHERE id = ?", (task_id,))
                db.execute("DELETE FROM artifact_blobs WHERE NOT EXISTS (SELECT 1 FROM task_artifacts WHERE digest = artifact_blobs.digest)")
    return {"task_id": task_id, "can_delete": not reasons, "deleted": apply and not reasons, "references": reasons}


def main() -> int:
    parser = argparse.ArgumentParser(description="Offline Materials Agent database maintenance")
    parser.add_argument("--data-dir", type=Path, default=Path(os.getenv("MATERIALS_DATA_DIR", "var")))
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("backup").add_argument("archive", type=Path)
    actions.add_parser("restore").add_argument("archive", type=Path)
    prune = actions.add_parser("prune")
    prune.add_argument("task_id")
    prune.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    try:
        if args.action == "backup":
            backup_data(args.data_dir, args.archive)
        elif args.action == "restore":
            restore_data(args.archive, args.data_dir)
        else:
            result = prune_task(args.data_dir, args.task_id, apply=args.apply)
            print(json.dumps(result, ensure_ascii=False))
            if args.apply and not result["deleted"]:
                return 1
    except (OSError, ValueError, RuntimeError, TypeError, BadZipFile, sqlite3.Error) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
