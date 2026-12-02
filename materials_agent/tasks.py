import json
import sqlite3
import time
from contextlib import closing, contextmanager, nullcontext
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Literal
from uuid import uuid4

MAX_ATTEMPTS = 2
MAX_LOCAL_WORKER_SLOTS = 4
CALCULATION_LEASE_SECONDS = 35
ESPRESSO_LEASE_SECONDS = 105
TASK_SCHEMA_VERSION = 9
FailureCategory = Literal["invalid_input", "temporary", "timeout", "non_convergence", "backend_unavailable", "execution"]


class TaskConflict(ValueError):
    pass


@dataclass(frozen=True)
class Claim:
    task_id: str
    token: str
    parameters: dict
    attempt: int
    lease_seconds: float
    database: Path


class TaskStore:
    def __init__(self, path: Path, *, readonly: bool = False, max_active_tasks: int | None = None,
                 allow_submission: bool = True, remote=None):
        self.path = path
        self.readonly = readonly
        self.max_active_tasks = max_active_tasks
        self.allow_submission = allow_submission
        self.remote = remote
        if readonly:
            return
        with closing(self.connect()) as db:
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version > TASK_SCHEMA_VERSION:
                raise RuntimeError(f"任务库版本 {version} 超过当前支持的版本 {TASK_SCHEMA_VERSION}")
            if version == TASK_SCHEMA_VERSION:
                return
            db.executescript("""
                PRAGMA journal_mode = WAL;
                BEGIN IMMEDIATE;
                CREATE TABLE IF NOT EXISTS tasks (
                    id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL UNIQUE,
                    parameters TEXT NOT NULL,
                    status TEXT NOT NULL,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    lease_token TEXT,
                    lease_until REAL,
                    result TEXT,
                    error TEXT,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS task_poll_order ON tasks(status, created_at);
                CREATE INDEX IF NOT EXISTS task_source ON tasks(json_extract(parameters, '$.source_task_id'));
                CREATE TABLE IF NOT EXISTS experiment_notes (
                    task_id TEXT PRIMARY KEY REFERENCES tasks(id),
                    entry TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS task_events (
                    id INTEGER PRIMARY KEY,
                    task_id TEXT NOT NULL REFERENCES tasks(id),
                    event TEXT NOT NULL,
                    attempt INTEGER NOT NULL,
                    at REAL NOT NULL,
                    details TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS events_by_task ON task_events(task_id, id);
                CREATE TABLE IF NOT EXISTS conversation_runs (
                    run_id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL,
                    message TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS runs_by_conversation
                    ON conversation_runs(conversation_id, created_at DESC, run_id);
                CREATE TABLE IF NOT EXISTS conversation_favorites (
                    run_id TEXT PRIMARY KEY REFERENCES conversation_runs(run_id) ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS conversation_sources (
                    conversation_id TEXT PRIMARY KEY,
                    task_id TEXT NOT NULL REFERENCES tasks(id)
                );
                CREATE TABLE IF NOT EXISTS project_preferences (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    settings TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS run_revisions (
                    old_run_id TEXT PRIMARY KEY,
                    new_run_id TEXT NOT NULL UNIQUE
                );
                CREATE TABLE IF NOT EXISTS task_recovery (
                    task_id TEXT PRIMARY KEY REFERENCES tasks(id),
                    heartbeat_at REAL,
                    checkpoint TEXT
                );
                CREATE TABLE IF NOT EXISTS remote_executions (
                    task_id TEXT PRIMARY KEY REFERENCES tasks(id) ON DELETE CASCADE,
                    details TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS research_plans (
                    id TEXT PRIMARY KEY,
                    definition TEXT NOT NULL,
                    state TEXT NOT NULL,
                    status TEXT NOT NULL,
                    initial_step_count INTEGER
                );
                CREATE INDEX IF NOT EXISTS research_plans_status ON research_plans(status);
                CREATE TABLE IF NOT EXISTS plan_templates (
                    id TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    name TEXT NOT NULL,
                    definition TEXT NOT NULL,
                    origin_plan_id TEXT NOT NULL REFERENCES research_plans(id),
                    PRIMARY KEY (id, version)
                );
                CREATE TABLE IF NOT EXISTS artifact_blobs (
                    digest TEXT PRIMARY KEY,
                    content BLOB NOT NULL
                );
                CREATE TABLE IF NOT EXISTS task_artifacts (
                    task_id TEXT NOT NULL REFERENCES tasks(id) ON DELETE CASCADE,
                    name TEXT NOT NULL,
                    digest TEXT NOT NULL REFERENCES artifact_blobs(digest),
                    PRIMARY KEY(task_id, name)
                );
                CREATE INDEX IF NOT EXISTS artifacts_digest ON task_artifacts(digest);
                CREATE TABLE IF NOT EXISTS task_reproductions (
                    task_id TEXT PRIMARY KEY REFERENCES tasks(id) ON DELETE CASCADE,
                    cache_key TEXT,
                    cache_source TEXT REFERENCES tasks(id)
                );
                CREATE INDEX IF NOT EXISTS result_cache ON task_reproductions(cache_key) WHERE cache_key IS NOT NULL;
                CREATE INDEX IF NOT EXISTS cache_source_task ON task_reproductions(cache_source);
            """)
            if "initial_step_count" not in {row["name"] for row in db.execute("PRAGMA table_info(research_plans)")}:
                db.execute("ALTER TABLE research_plans ADD COLUMN initial_step_count INTEGER")
            if version < 5:
                db.execute("""UPDATE tasks
                    SET parameters = json_set(parameters, '$.research_plan_id', ancestry.plan_id)
                    FROM (
                        SELECT p.id AS plan_id, json_extract(state.value, '$.task_id') AS task_id
                        FROM research_plans AS p, json_each(p.definition, '$.steps') AS step, json_each(p.state) AS state
                        WHERE json_extract(step.value, '$.kind') = 'calculate'
                          AND json_extract(step.value, '$.id') = state.key
                    ) AS ancestry WHERE tasks.id = ancestry.task_id""")
            db.execute(f"PRAGMA user_version = {TASK_SCHEMA_VERSION}")
            db.commit()

    def connect(self):
        target = self.path.resolve().as_uri() + "?mode=ro" if self.readonly else self.path
        db = sqlite3.connect(target, timeout=5, uri=self.readonly)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        return db

    @contextmanager
    def write(self):
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            yield db

    @staticmethod
    def event(db, task_id, event, attempt, at, **details):
        db.execute(
            "INSERT INTO task_events(task_id, event, attempt, at, details) VALUES(?,?,?,?,?)",
            (task_id, event, attempt, at, json.dumps(details)),
        )

    def submit(self, run_id: str, material: str, calculation: str, scenario: str,
               backend: str = "mock", *, structure: dict | None = None,
               conversation_id: str | None = None, source_task_id: str | None = None,
               energy_unit: str | None = None, research_plan_id: str | None = None,
               priority: int = 0, reuse_cached: bool = False, connection: sqlite3.Connection | None = None) -> str:
        parameters = {
            "material": material, "calculation": calculation, "scenario": scenario, "backend": backend,
        }
        if structure is not None:
            parameters["structure"] = structure
        if conversation_id is not None:
            parameters["conversation_id"] = conversation_id
        if source_task_id is not None:
            parameters["source_task_id"] = source_task_id
        if energy_unit is not None:
            parameters["energy_unit"] = energy_unit
        if research_plan_id is not None:
            parameters["research_plan_id"] = research_plan_id
        if priority:
            parameters["priority"] = priority
        if reuse_cached:
            parameters["reuse_cached"] = True
        with (self.write() if connection is None else nullcontext(connection)) as db:
            existing = db.execute("SELECT id, parameters FROM tasks WHERE run_id = ?", (run_id,)).fetchone()
            if existing:
                previous = json.loads(existing["parameters"])
                if research_plan_id and "research_plan_id" not in previous and previous == {
                    key: value for key, value in parameters.items() if key != "research_plan_id"
                }:
                    db.execute("UPDATE tasks SET parameters = ? WHERE id = ?",
                               (json.dumps(parameters), existing["id"]))
                    previous = parameters
                if structure is not None and previous != parameters:
                    raise TaskConflict("Idempotency key already used with a different experiment")
                return existing["id"]
            if not self.allow_submission:
                raise TaskConflict("项目已关闭计算提交")
            if self.max_active_tasks is not None:
                active = db.execute("SELECT COUNT(*) FROM tasks WHERE status IN ('queued', 'running')").fetchone()[0]
                if active >= self.max_active_tasks:
                    raise TaskConflict(f"项目等待及运行的计算已达到 {self.max_active_tasks} 项上限")
            now = time.time()
            task_id = uuid4().hex
            db.execute(
                """INSERT INTO tasks(id, run_id, parameters, status, created_at, updated_at)
                   VALUES(?, ?, ?, 'queued', ?, ?)""",
                (task_id, run_id, json.dumps(parameters), now, now),
            )
            self.event(db, task_id, "queued", 0, now)
            return task_id

    def experiments(self, limit: int) -> list[dict]:
        with closing(self.connect()) as db:
            rows = db.execute(
                """SELECT id, status, created_at,
                          json_extract(parameters, '$.material') AS material,
                          json_extract(parameters, '$.calculation') AS calculation
                   FROM tasks
                   WHERE json_type(parameters, '$.structure') = 'object'
                   ORDER BY created_at DESC, id DESC LIMIT ?""", (limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    def completed_relaxations(self, conversation_id: str) -> list[dict]:
        with closing(self.connect()) as db:
            rows = db.execute(
                """SELECT id, created_at, result FROM tasks
                   WHERE status = 'succeeded'
                     AND json_extract(parameters, '$.conversation_id') = ?
                     AND json_extract(parameters, '$.calculation') = 'relaxation'
                     AND json_type(result, '$.structure_xyz') = 'text'
                   ORDER BY updated_at DESC, id DESC LIMIT 20""", (conversation_id,),
            ).fetchall()
        return [{**dict(row), "result": json.loads(row["result"])} for row in rows]

    def active_in_conversation(self, conversation_id: str) -> list[str]:
        with closing(self.connect()) as db:
            rows = db.execute(
                """SELECT id FROM tasks WHERE status IN ('queued', 'running')
                   AND json_extract(parameters, '$.conversation_id') = ?
                   ORDER BY created_at DESC, id LIMIT 20""", (conversation_id,),
            ).fetchall()
        return [row["id"] for row in rows]

    def latest_volume_scan(self, conversation_id: str) -> str | None:
        with closing(self.connect()) as db:
            row = db.execute(
                """SELECT id FROM tasks WHERE status = 'succeeded'
                   AND json_extract(parameters, '$.conversation_id') = ?
                   AND json_extract(parameters, '$.calculation') = 'eos'
                   ORDER BY updated_at DESC, id DESC LIMIT 1""", (conversation_id,),
            ).fetchone()
        return row["id"] if row else None

    def remember_run(self, conversation_id: str, run_id: str, message: str) -> None:
        with self.write() as db:
            db.execute(
                "INSERT OR IGNORE INTO conversation_runs VALUES (?, ?, ?, ?)",
                (run_id, conversation_id, message, time.time()),
            )

    def conversation_runs(self, conversation_id: str, limit: int, query: str = "",
                          favorites_only: bool = False) -> list[dict]:
        with closing(self.connect()) as db:
            rows = db.execute(
                """SELECT r.run_id, r.message, r.created_at, f.run_id IS NOT NULL AS favorite
                   FROM conversation_runs r LEFT JOIN conversation_favorites f USING (run_id)
                   WHERE r.conversation_id = ? AND instr(lower(r.message), lower(?)) > 0
                     AND (NOT ? OR f.run_id IS NOT NULL)
                   ORDER BY r.created_at DESC, r.run_id DESC LIMIT ?""",
                (conversation_id, query, favorites_only, limit),
            )
            return [{**dict(row), "favorite": bool(row["favorite"])} for row in rows]

    def set_run_favorite(self, conversation_id: str, run_id: str, favorite: bool) -> bool:
        with self.write() as db:
            if not db.execute(
                "SELECT 1 FROM conversation_runs WHERE conversation_id = ? AND run_id = ?", (conversation_id, run_id),
            ).fetchone():
                return False
            if favorite:
                db.execute("INSERT OR IGNORE INTO conversation_favorites VALUES (?)", (run_id,))
            else:
                db.execute("DELETE FROM conversation_favorites WHERE run_id = ?", (run_id,))
            return True

    def current_source(self, conversation_id: str) -> str | None:
        with closing(self.connect()) as db:
            row = db.execute("SELECT task_id FROM conversation_sources WHERE conversation_id = ?", (conversation_id,)).fetchone()
            return row["task_id"] if row is not None else None

    def set_current_source(self, conversation_id: str, task_id: str | None) -> None:
        with self.write() as db:
            if task_id is None:
                db.execute("DELETE FROM conversation_sources WHERE conversation_id = ?", (conversation_id,))
            else:
                db.execute(
                    """INSERT INTO conversation_sources VALUES (?, ?) ON CONFLICT(conversation_id)
                       DO UPDATE SET task_id = excluded.task_id""", (conversation_id, task_id),
                )

    def claim(self, *, lease_seconds: float = 3, now: float | None = None,
              worker_slots: int = MAX_LOCAL_WORKER_SLOTS) -> Claim | None:
        with self.write() as db:
            now = time.time() if now is None else now
            expired = db.execute(
                """SELECT id, attempts, json_extract(parameters, '$.structure.executor') AS executor FROM tasks
                   WHERE status = 'running' AND lease_until <= ?""", (now,),
            ).fetchall()
            for row in expired:
                if row["executor"] in {"ssh", "slurm"}:
                    db.execute("""UPDATE tasks SET status = 'queued', lease_token = NULL, lease_until = NULL,
                                  updated_at = ? WHERE id = ?""", (now, row["id"]))
                    self.event(db, row["id"], "retry_scheduled", row["attempts"], now, category="temporary")
                else:
                    self.record_failure(db, row["id"], row["attempts"], now, "Worker lease expired", category="temporary")
            active = db.execute("SELECT count(*) FROM tasks WHERE status = 'running'").fetchone()[0]
            if active >= min(worker_slots, MAX_LOCAL_WORKER_SLOTS):
                return None
            row = db.execute(
                """SELECT tasks.id, tasks.parameters, tasks.attempts FROM tasks
                   WHERE tasks.status = 'queued' AND NOT EXISTS (
                       SELECT 1 FROM research_plans AS plan WHERE plan.status = 'paused'
                       AND plan.id = json_extract(tasks.parameters, '$.research_plan_id')
                   ) ORDER BY COALESCE(json_extract(tasks.parameters, '$.priority'), 0) DESC, tasks.created_at LIMIT 1"""
            ).fetchone()
            if row is None:
                return None
            attempt = row["attempts"] + 1
            token = uuid4().hex
            parameters = json.loads(row["parameters"])
            if (parameters.get("backend") == "ase"
                    and (parameters.get("structure") or {}).get("executor") not in {"ssh", "slurm"}):
                lease_seconds = max(lease_seconds, CALCULATION_LEASE_SECONDS)
            elif parameters.get("backend") == "espresso":
                lease_seconds = max(lease_seconds, ESPRESSO_LEASE_SECONDS)
            db.execute(
                """UPDATE tasks SET status = 'running', attempts = ?, lease_token = ?,
                   lease_until = ?, updated_at = ? WHERE id = ?""",
                (attempt, token, now + lease_seconds, now, row["id"]),
            )
            self.event(db, row["id"], "started", attempt, now)
            db.execute("UPDATE task_recovery SET heartbeat_at = NULL WHERE task_id = ?", (row["id"],))
            return Claim(row["id"], token, parameters, attempt, lease_seconds, self.path.resolve())

    def heartbeat(self, claim: Claim, *, now: float | None = None) -> bool:
        now = time.time() if now is None else now
        with self.write() as db:
            renewed = db.execute(
                """UPDATE tasks SET lease_until = ?
                   WHERE id = ? AND status = 'running' AND lease_token = ? AND lease_until > ?""",
                (now + claim.lease_seconds, claim.task_id, claim.token, now),
            ).rowcount
            if renewed:
                db.execute(
                    """INSERT INTO task_recovery(task_id, heartbeat_at) VALUES (?, ?)
                       ON CONFLICT(task_id) DO UPDATE SET heartbeat_at = excluded.heartbeat_at""",
                    (claim.task_id, now),
                )
            return bool(renewed)

    def load_checkpoint(self, task_id: str, token: str) -> dict | None:
        with closing(self.connect()) as db:
            row = db.execute(
                """SELECT checkpoint FROM task_recovery JOIN tasks ON tasks.id = task_recovery.task_id
                   WHERE tasks.id = ? AND status = 'running' AND lease_token = ? AND lease_until > ?""",
                (task_id, token, time.time()),
            ).fetchone()
        return json.loads(row["checkpoint"]) if row and row["checkpoint"] else None

    def save_checkpoint(self, task_id: str, token: str, checkpoint: dict) -> bool:
        with self.write() as db:
            return bool(db.execute(
                """INSERT INTO task_recovery(task_id, checkpoint)
                   SELECT id, ? FROM tasks WHERE id = ? AND status = 'running' AND lease_token = ? AND lease_until > ?
                   ON CONFLICT(task_id) DO UPDATE SET checkpoint = excluded.checkpoint""",
                (json.dumps(checkpoint, allow_nan=False), task_id, token, time.time()),
            ).rowcount)

    def finish(self, claim: Claim, *, result: dict | None = None, error: str | None = None,
               retryable: bool = True, elapsed_ms: float | None = None, category: FailureCategory = "execution",
               calculator_elapsed_ms: float | None = None,
               artifacts: dict[str, bytes] | None = None, cache_key: str | None = None,
               cache_source: str | None = None) -> bool:
        with self.write() as db:
            valid = db.execute(
                "SELECT 1 FROM tasks WHERE id = ? AND status = 'running' AND lease_token = ? AND lease_until > ?",
                (claim.task_id, claim.token, time.time()),
            ).fetchone()
            if valid is None:
                return False
            if artifacts is not None and (error is None or not retryable or claim.attempt >= MAX_ATTEMPTS):
                self.save_artifacts(db, claim.task_id, artifacts, cache_key)
            elif cache_source:
                db.execute("INSERT INTO task_reproductions VALUES (?, NULL, ?)", (claim.task_id, cache_source))
                db.execute("""INSERT INTO task_artifacts
                              SELECT ?, name, digest FROM task_artifacts WHERE task_id = ?""",
                           (claim.task_id, cache_source))
            now = time.time()
            if error is not None:
                self.record_failure(
                    db, claim.task_id, claim.attempt, now, error, retryable, elapsed_ms, category=category,
                    calculator_elapsed_ms=calculator_elapsed_ms,
                )
                if result is not None and not retryable:
                    db.execute("UPDATE tasks SET result = ? WHERE id = ?", (json.dumps(result), claim.task_id))
            else:
                db.execute(
                    """UPDATE tasks SET status = 'succeeded', result = ?, error = NULL,
                       lease_token = NULL, lease_until = NULL, updated_at = ? WHERE id = ?""",
                    (json.dumps(result), now, claim.task_id),
                )
                outcome = "non_convergence" if (result or {}).get("converged") is False else "completed"
                self.event(db, claim.task_id, "succeeded", claim.attempt, now,
                           elapsed_ms=elapsed_ms, outcome=outcome,
                           calculator_elapsed_ms=calculator_elapsed_ms,
                           **({"cached_from": cache_source} if cache_source else {}))
                db.execute("UPDATE task_recovery SET checkpoint = NULL WHERE task_id = ?", (claim.task_id,))
            return True

    @staticmethod
    def save_artifacts(db, task_id: str, artifacts: dict[str, bytes], cache_key: str | None):
        db.execute("""INSERT INTO task_reproductions VALUES (?, ?, NULL)
                      ON CONFLICT(task_id) DO UPDATE SET cache_key = excluded.cache_key""", (task_id, cache_key))
        old = db.execute("SELECT digest FROM task_artifacts WHERE task_id = ?", (task_id,)).fetchall()
        db.execute("DELETE FROM task_artifacts WHERE task_id = ?", (task_id,))
        for name, content in artifacts.items():
            digest = sha256(content).hexdigest()
            db.execute("INSERT OR IGNORE INTO artifact_blobs VALUES (?, ?)", (digest, content))
            db.execute("INSERT INTO task_artifacts VALUES (?, ?, ?)", (task_id, name, digest))
        db.executemany("""DELETE FROM artifact_blobs WHERE digest = ? AND NOT EXISTS
                          (SELECT 1 FROM task_artifacts WHERE digest = artifact_blobs.digest)""", old)

    def cached_result(self, key: str) -> tuple[str, dict] | None:
        with closing(self.connect()) as db:
            row = db.execute("""SELECT tasks.id, blob.digest, blob.content FROM task_reproductions AS reproduction
                                JOIN tasks ON tasks.id = reproduction.task_id
                                JOIN task_artifacts AS artifact ON artifact.task_id = tasks.id AND artifact.name = 'result.json'
                                JOIN artifact_blobs AS blob ON artifact.digest = blob.digest
                                WHERE reproduction.cache_key = ? AND tasks.status = 'succeeded'
                                ORDER BY tasks.created_at LIMIT 1""", (key,)).fetchone()
        if row and sha256(row["content"]).hexdigest() == row["digest"]:
            return row["id"], json.loads(row["content"])
        return None

    def artifacts(self, task_id: str) -> dict[str, bytes]:
        with closing(self.connect()) as db:
            rows = db.execute("""SELECT artifact.name, blob.content, blob.digest FROM task_artifacts AS artifact
                                 JOIN artifact_blobs AS blob ON blob.digest = artifact.digest
                                 WHERE artifact.task_id = ? ORDER BY artifact.name""", (task_id,)).fetchall()
        objects = {}
        for row in rows:
            if sha256(row["content"]).hexdigest() != row["digest"]:
                raise ValueError(f"产物摘要损坏 {row['name']}")
            objects[row["name"]] = row["content"]
        return objects

    def artifact_manifest(self, task_id: str) -> list[dict]:
        with closing(self.connect()) as db:
            rows = db.execute("""SELECT name, digest AS sha256 FROM task_artifacts
                                 WHERE task_id = ? ORDER BY name""", (task_id,)).fetchall()
        return [dict(row) for row in rows]

    def cancel(self, task_id: str) -> str | None:
        with self.write() as db:
            row = db.execute("SELECT status, attempts, parameters FROM tasks WHERE id = ?", (task_id,)).fetchone()
            if row is None:
                return None
            if row["status"] in {"queued", "running"}:
                now = time.time()
                db.execute(
                    """UPDATE tasks SET status = 'cancelled', lease_token = NULL,
                       lease_until = NULL, error = NULL, updated_at = ? WHERE id = ?""",
                    (now, task_id),
                )
                self.event(db, task_id, "cancelled", row["attempts"], now)
                structure = json.loads(row["parameters"]).get("structure") or {}
                if structure.get("executor") in {"ssh", "slurm"}:
                    db.execute(
                        """INSERT INTO remote_executions(task_id, details) VALUES (?, ?)
                           ON CONFLICT(task_id) DO UPDATE SET details=json_set(details, '$.cancel_pending', 1)""",
                        (task_id, json.dumps({"executor": structure["executor"], "resources": structure["resources"],
                                              "remote_config": structure.get("remote_config"), "status": "cancelled",
                                              "log_cursor": 0, "log_tail": "", "cancel_pending": 1})),
                    )
                return "cancelled"
            return row["status"]

    def owns_claim(self, claim: Claim) -> bool:
        with closing(self.connect()) as db:
            return db.execute(
                "SELECT 1 FROM tasks WHERE id = ? AND status = 'running' AND lease_token = ? AND lease_until > ?",
                (claim.task_id, claim.token, time.time()),
            ).fetchone() is not None

    def record_failure(self, db, task_id, attempt, now, error, retryable=True, elapsed_ms=None,
                       *, category: FailureCategory = "execution", calculator_elapsed_ms=None):
        retry = retryable and attempt < MAX_ATTEMPTS
        db.execute(
            """UPDATE tasks SET status = ?, error = ?, lease_token = NULL,
               lease_until = NULL, updated_at = ? WHERE id = ?""",
            ("queued" if retry else "failed", error, now, task_id),
        )
        self.event(db, task_id, "retry_scheduled" if retry else "failed", attempt, now,
                   error=error, elapsed_ms=elapsed_ms, calculator_elapsed_ms=calculator_elapsed_ms,
                   category=category, retryable=retryable)

    def get(self, task_id: str) -> dict | None:
        with closing(self.connect()) as db, db:
            db.execute("BEGIN")
            row = db.execute(
                """SELECT id, run_id, status, attempts, parameters, result, error, created_at, updated_at
                   FROM tasks WHERE id = ?""",
                (task_id,),
            ).fetchone()
            if row is None:
                return None
            events = db.execute(
                """SELECT id, event, attempt, at, details FROM task_events
                   WHERE task_id = ? ORDER BY id""", (task_id,),
            ).fetchall()
            task = dict(row)
            task["parameters"] = json.loads(task["parameters"])
            task["result"] = json.loads(task["result"]) if task["result"] is not None else None
            task["events"] = [
                {**dict(event), "details": json.loads(event["details"])} for event in events
            ]
            schema = db.execute("PRAGMA user_version").fetchone()[0]
            if schema >= 3:
                recovery = db.execute(
                    """SELECT heartbeat_at, json_extract(checkpoint, '$.step') AS checkpoint_step
                       FROM task_recovery WHERE task_id = ?""", (task_id,),
                ).fetchone()
                if recovery:
                    task["recovery"] = dict(recovery)
            if schema >= 6:
                reproduction = db.execute("""SELECT stored.cache_source AS cached_from,
                                              COALESCE(stored.cache_key, original.cache_key) AS cache_key
                                              FROM task_reproductions AS stored
                                              LEFT JOIN task_reproductions AS original ON original.task_id = stored.cache_source
                                              WHERE stored.task_id = ?""", (task_id,)).fetchone()
                if reproduction:
                    task["reproduction"] = dict(reproduction)
            if schema >= 9:
                remote = db.execute("SELECT details FROM remote_executions WHERE task_id = ?", (task_id,)).fetchone()
                if remote:
                    task["remote_execution"] = json.loads(remote["details"])
            if task["error"]:
                task["error_category"] = next((event["details"].get("category") for event in reversed(task["events"])
                                                if event["event"] in {"retry_scheduled", "failed"}), None)
            if task["result"] and task["status"] == "succeeded":
                task["outcome"] = "non_convergence" if task["result"].get("converged") is False else "completed"
            return task

    def remote_execution(self, task_id: str) -> dict | None:
        with closing(self.connect()) as db:
            row = db.execute("SELECT details FROM remote_executions WHERE task_id = ?", (task_id,)).fetchone()
            return json.loads(row["details"]) if row else None

    def save_remote_execution(self, claim: Claim, details: dict) -> bool:
        with self.write() as db:
            written = db.execute(
                """INSERT INTO remote_executions(task_id, details)
                   SELECT id, ? FROM tasks WHERE id = ? AND status = 'running' AND lease_token = ? AND lease_until > ?
                   ON CONFLICT(task_id) DO UPDATE SET details = excluded.details""",
                (json.dumps(details), claim.task_id, claim.token, time.time()),
            )
            return bool(written.rowcount)

    def remote_cancellations(self) -> list[str]:
        with closing(self.connect()) as db:
            return [row[0] for row in db.execute(
                "SELECT task_id FROM remote_executions WHERE json_extract(details, '$.cancel_pending') = 1 ORDER BY task_id",
            )]

    def remote_cancelled(self, task_id: str) -> None:
        with self.write() as db:
            db.execute("""UPDATE remote_executions
                          SET details=json_set(details, '$.cancel_pending', 0, '$.status', 'cancelled')
                          WHERE task_id = ?""", (task_id,))

    def preferences(self) -> dict:
        with closing(self.connect()) as db:
            row = db.execute("SELECT settings FROM project_preferences WHERE id = 1").fetchone()
            return json.loads(row["settings"]) if row else {}

    def save_preferences(self, settings: dict) -> None:
        with self.write() as db:
            if settings:
                db.execute(
                    """INSERT INTO project_preferences VALUES (1, ?)
                       ON CONFLICT(id) DO UPDATE SET settings = excluded.settings""",
                    (json.dumps(settings),),
                )
            else:
                db.execute("DELETE FROM project_preferences WHERE id = 1")

    def successor(self, run_id: str) -> str | None:
        with closing(self.connect()) as db:
            row = db.execute("SELECT new_run_id FROM run_revisions WHERE old_run_id = ?", (run_id,)).fetchone()
            return row["new_run_id"] if row else None

    def save_revision(self, old: str, new: str, conversation_id: str | None, message: str) -> None:
        with self.write() as db:
            db.execute("INSERT INTO run_revisions VALUES (?, ?)", (old, new))
            if conversation_id:
                db.execute("INSERT INTO conversation_runs VALUES (?, ?, ?, ?)",
                           (new, conversation_id, message, time.time()))

    def notebook(self, task: dict) -> dict:
        task_id = task["id"]
        parent = task["parameters"].get("source_task_id")
        with closing(self.connect()) as db, db:
            db.execute("BEGIN")
            note = db.execute("SELECT entry FROM experiment_notes WHERE task_id = ?", (task_id,)).fetchone()
            entry = json.loads(note["entry"]) if note else {"tags": [], "notes": "", "conclusion": "", "comparisons": []}
            links = db.execute(
                """SELECT id, status, json_extract(parameters, '$.material') AS material,
                          json_extract(parameters, '$.calculation') AS calculation,
                          id = ? AS is_parent,
                          json_extract(parameters, '$.source_task_id') = ? AS is_child,
                          id IN (SELECT value FROM json_each(?)) OR id IN (
                              SELECT n.task_id FROM experiment_notes n, json_each(n.entry, '$.comparisons') ref
                              WHERE ref.value = ?
                          ) AS is_comparison
                   FROM tasks WHERE is_parent OR is_child OR is_comparison
                   ORDER BY is_parent DESC, created_at DESC, id LIMIT 100""",
                (parent, task_id, json.dumps(entry["comparisons"]), task_id),
            ).fetchall()
        return {**entry, "links": [
            {"task_id": row["id"], "status": row["status"], "material": row["material"], "calculation": row["calculation"],
             "relations": [name for name in ("parent", "child", "comparison") if row[f"is_{name}"]]}
            for row in links
        ]}

    def save_notebook(self, task_id: str, entry: dict) -> None:
        with self.write() as db:
            for reference in entry["comparisons"]:
                if reference == task_id or db.execute("SELECT 1 FROM tasks WHERE id = ?", (reference,)).fetchone() is None:
                    raise ValueError("对照实验须为其他已存在的任务")
            db.execute(
                """INSERT INTO experiment_notes(task_id, entry) VALUES (?, ?)
                   ON CONFLICT(task_id) DO UPDATE SET entry = excluded.entry""",
                (task_id, json.dumps(entry, ensure_ascii=False)),
            )

    def event_page(self, task_id: str, cursor: int, limit: int = 50) -> tuple[str, list[dict]] | None:
        with closing(self.connect()) as db, db:
            db.execute("BEGIN")
            task = db.execute("SELECT status FROM tasks WHERE id = ?", (task_id,)).fetchone()
            if task is None:
                return None
            rows = db.execute(
                """SELECT id, event, attempt, at, details FROM task_events
                   WHERE task_id = ? AND id > ? ORDER BY id LIMIT ?""",
                (task_id, cursor, limit),
            ).fetchall()
            return task["status"], [
                {**dict(event), "details": json.loads(event["details"])} for event in rows
            ]
