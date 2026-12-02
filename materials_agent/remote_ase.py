"""Bounded SSH transport for the installed Materials Agent calculator."""

import asyncio
import json
import re
import shlex
from contextlib import suppress
from hashlib import sha256
from pathlib import Path
from time import monotonic
from typing import Literal

from pydantic import BaseModel, Field

from .execution_policy import redact_diagnostics

Executor = Literal["local", "ssh", "slurm"]
MAX_REMOTE_RESULT = 12 * 1024 * 1024


class Resources(BaseModel):
    cpus: int = Field(default=1, ge=1, le=32)
    memory_mib: int = Field(default=2048, ge=256, le=64_000)
    minutes: int = Field(default=5, ge=1, le=180)


class RemoteConfig(BaseModel):
    host: str = Field(pattern=r"^(?:[a-zA-Z0-9_.-]+@)?[a-zA-Z0-9][a-zA-Z0-9.-]{0,252}$")
    port: int = Field(default=22, ge=1, le=65535)
    known_hosts: Path
    identity_file: Path | None = None
    work_root: str = Field(min_length=1, max_length=240)
    python: str = Field(default="python3", min_length=1, max_length=240)
    slurm: bool = False
    queue_wait_seconds: int = Field(default=600, ge=5, le=7200)

    def fingerprint(self) -> str:
        with self.known_hosts.open("rb") as stream:
            known = stream.read(1_000_001)
        if not known or len(known) > 1_000_000:
            raise ValueError("OpenSSH known_hosts must contain at most 1 MB of pins")
        settings = self.model_dump_json(include={"host", "port", "work_root", "python"})
        return sha256(settings.encode() + known).hexdigest()


async def call_remote(config: RemoteConfig, task_id: str, command: str, *,
                      payload: dict | None = None, cursor: int = 0) -> dict:
    if not re.fullmatch(r"[a-f0-9]{32}", task_id):
        raise ValueError("Invalid remote task identifier")
    arguments = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8",
                 "-o", "StrictHostKeyChecking=yes", "-o", "ClearAllForwardings=yes",
                 "-o", "GlobalKnownHostsFile=none", "-o", "UpdateHostKeys=no",
                 "-o", f"UserKnownHostsFile={config.known_hosts}", "-p", str(config.port)]
    if config.identity_file:
        arguments.extend(["-o", "IdentitiesOnly=yes", "-i", str(config.identity_file)])
    remote = shlex.join([config.python, "-m", "materials_agent.remote_runner", command,
                         config.work_root, task_id, str(cursor)])
    process = await asyncio.create_subprocess_exec(
        *arguments, config.host, remote,
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )
    data = json.dumps(payload, allow_nan=False).encode() if payload is not None else b""
    communication = asyncio.create_task(process.communicate(data))
    try:
        stdout, stderr = await asyncio.wait_for(asyncio.shield(communication), timeout=25)
    finally:
        if process.returncode is None:
            with suppress(ProcessLookupError):
                process.kill()
        if not communication.done():
            await communication
    if process.returncode or len(stdout) > MAX_REMOTE_RESULT:
        detail = redact_diagnostics(stderr.decode("utf-8", errors="replace"))[-500:].strip()
        raise OSError(detail or "Remote calculator control request failed")
    try:
        response = json.loads(stdout)
        if not isinstance(response, dict):
            raise ValueError("expected a JSON object")
        if command == "start" and not isinstance(response.get("workdir"), str):
            raise ValueError("invalid remote registration")
        if command == "status" and (
            response.get("status") not in {"queued", "running", "succeeded", "failed", "cancelled"}
            or type(response.get("cursor")) is not int or response["cursor"] < cursor
            or not isinstance(response.get("log"), str) or type(response.get("more_log")) is not bool
            or (response["status"] == "succeeded" and not response["more_log"] and not isinstance(response.get("result"), dict))
        ):
            raise ValueError("invalid remote status")
        return response
    except ValueError as error:
        raise OSError("Remote calculator did not return a valid response") from error


async def run_remote(store, claim, config: RemoteConfig) -> dict:
    task_id = claim.task_id
    structure = claim.parameters["structure"]
    resources = structure["resources"]
    previous = await asyncio.to_thread(store.remote_execution, task_id) or {}
    details = {"log_cursor": 0, "log_tail": "", **previous, "executor": structure["executor"], "resources": resources,
               "remote_config": structure.get("remote_config")}
    payload = {"calculation": claim.parameters["calculation"], "structure": structure,
               "executor": structure["executor"], "resources": resources}
    deadline = monotonic() + config.queue_wait_seconds + 60 * resources["minutes"]
    response = await call_remote(config, task_id, "start", payload=payload)
    details.update(job_id=response.get("job_id"), workdir=response["workdir"])
    while monotonic() < deadline:
        try:
            response = await call_remote(config, task_id, "status", cursor=details["log_cursor"])
        except (OSError, TimeoutError):
            details["status"] = "reconnecting"
            if not await asyncio.to_thread(store.save_remote_execution, claim, details):
                raise asyncio.CancelledError
            await asyncio.sleep(1)
            continue
        log = redact_diagnostics(response.get("log", ""))
        details.update(status=response["status"], log_cursor=response["cursor"],
                       log_tail=(details["log_tail"] + log)[-8000:])
        if not await asyncio.to_thread(store.save_remote_execution, claim, details):
            raise asyncio.CancelledError
        if response["status"] == "succeeded" and not response["more_log"]:
            return {**response["result"], "_calculator_stderr": details["log_tail"].encode()}
        if response["status"] in {"failed", "cancelled"}:
            raise ValueError(response.get("error") or f"Remote job {response['status']}")
        await asyncio.sleep(0.5)
    try:
        await call_remote(config, task_id, "cancel")
    except (OSError, TimeoutError):
        await asyncio.to_thread(store.save_remote_execution, claim, {**details, "cancel_pending": 1})
    raise TimeoutError("Remote job reached the configured time limit")


async def deliver_cancellations(store):
    while True:
        for task_id in await asyncio.to_thread(store.remote_cancellations):
            try:
                recorded = await asyncio.to_thread(store.remote_execution, task_id)
                if not recorded or recorded["remote_config"] != store.remote.fingerprint():
                    continue
                await call_remote(store.remote, task_id, "cancel")
            except (OSError, TimeoutError, ValueError):
                continue
            await asyncio.to_thread(store.remote_cancelled, task_id)
        await asyncio.sleep(1)
