"""Run an approved ASE job in a durable remote work directory."""

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path
from time import monotonic, sleep

from pydantic import BaseModel

from .data_lock import data_lock
from .remote_ase import MAX_REMOTE_RESULT, Executor, Resources
from .structures import StructureCalculation


class Job(BaseModel):
    calculation: StructureCalculation
    structure: dict
    executor: Executor
    resources: Resources


def write_json(path: Path, data: dict) -> None:
    pending = path.with_suffix(f".{os.getpid()}.pending")
    pending.write_text(json.dumps(data, allow_nan=False), encoding="utf-8")
    os.replace(pending, path)


def command_for(action: str, directory: Path) -> list[str]:
    return [sys.executable, "-m", "materials_agent.remote_runner", action,
            str(directory.parent), directory.name, "0"]


def start(directory: Path, job: Job) -> dict:
    registration = directory / "job.json"
    inputs = directory / "input.json"
    with data_lock(directory):
        if registration.exists():
            if Job.model_validate_json(inputs.read_text(encoding="utf-8")) != job:
                raise ValueError("Remote task ID already has different inputs")
            return json.loads(registration.read_text(encoding="utf-8"))
        write_json(inputs, job.model_dump())
        details = {"workdir": str(directory), "executor": job.executor, "job_id": None}
        if (directory / "cancel").exists():
            write_json(directory / "finished.json", {"status": "cancelled"})
            write_json(registration, details)
            return details
        launch = command_for("execute", directory)
        write_json(registration, details)
        try:
            if job.executor == "slurm":
                output = subprocess.run(
                    ["sbatch", "--parsable", f"--chdir={directory}", "--output=slurm.log",
                     f"--job-name=materials-{directory.name}", f"--cpus-per-task={job.resources.cpus}",
                     f"--mem={job.resources.memory_mib}M", f"--time={job.resources.minutes}", "--wrap", shlex.join(launch)],
                    check=True, capture_output=True, text=True, timeout=15,
                ).stdout.strip().split(";")[0]
                if not re.fullmatch(r"[0-9]+", output):
                    raise ValueError("Invalid Slurm job ID")
                details["job_id"] = output
            elif job.executor == "ssh":
                with (directory / "launcher.log").open("ab") as log:
                    launcher = subprocess.Popen(launch, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                                start_new_session=True)
                details["job_id"] = str(launcher.pid)
            else:
                raise ValueError("Remote execution requires ssh or slurm")
        except (OSError, subprocess.SubprocessError, ValueError) as error:
            write_json(directory / "finished.json", {"status": "failed", "error": str(error)})
        write_json(registration, details)
        return details


def execute(directory: Path) -> dict:
    job = Job.model_validate_json((directory / "input.json").read_text(encoding="utf-8"))
    if (directory / "cancel").exists():
        write_json(directory / "finished.json", {"status": "cancelled"})
        return {}
    (directory / "running").touch()
    limits = {name: str(job.resources.cpus) for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
    command = [sys.executable, "-m", "materials_agent.calculator", job.calculation, "--structure"]
    source = directory / "structure.json"
    write_json(source, job.structure)
    result_file = directory / "result.json"
    try:
        with source.open("rb") as stdin, result_file.open("wb") as stdout, (directory / "calculator.log").open("wb") as log:
            log.write(f"Started ASE {job.calculation} with {job.resources.cpus} requested threads\n".encode())
            log.flush()
            process = subprocess.Popen(command, stdin=stdin, stdout=stdout, stderr=log, env={**os.environ, **limits})
            deadline = monotonic() + job.resources.minutes * 60
            status = {"status": "succeeded"}
            while process.poll() is None:
                if (directory / "cancel").exists():
                    status = {"status": "cancelled"}
                    break
                if monotonic() >= deadline:
                    status = {"status": "failed", "error": "Remote calculator exceeded its execution time"}
                    break
                sleep(0.2)
            if process.poll() is None:
                process.kill()
                process.wait()
            if process.returncode and status["status"] == "succeeded":
                status = {"status": "failed", "error": f"Remote calculator exited with code {process.returncode}"}
            log.seek(0, os.SEEK_END)
            log.write(f"Remote calculation {status['status']}\n".encode())
        if status["status"] == "succeeded" and result_file.stat().st_size > MAX_REMOTE_RESULT - 65536:
            status = {"status": "failed", "error": "Remote calculation result is too large"}
    except OSError as error:
        status = {"status": "failed", "error": str(error)}
    write_json(directory / "finished.json", status)
    return {}


def status(directory: Path, cursor: int) -> dict:
    finished = directory / "finished.json"
    if finished.is_file():
        reading = json.loads(finished.read_text(encoding="utf-8"))
    else:
        reading = {"status": "running" if (directory / "running").exists() else "queued"}
    log_file = directory / "calculator.log"
    log = b""
    more_log = False
    if log_file.is_file():
        with log_file.open("rb") as stream:
            stream.seek(cursor)
            log = stream.read(16384)
            more_log = bool(stream.read(1))
    reading.update(log=log.decode("utf-8", errors="replace"), cursor=cursor + len(log), more_log=more_log)
    if reading["status"] == "succeeded" and not more_log:
        reading["result"] = json.loads((directory / "result.json").read_text(encoding="utf-8"))
    return reading


def cancel(directory: Path) -> dict:
    with data_lock(directory):
        (directory / "cancel").touch()
        registration = directory / "job.json"
        if registration.is_file() and not (directory / "finished.json").is_file():
            job = json.loads(registration.read_text(encoding="utf-8"))
            if job["executor"] == "slurm" and re.fullmatch(r"[0-9]+", job["job_id"] or ""):
                subprocess.run(["scancel", job["job_id"]], capture_output=True, check=True, timeout=10)
                write_json(directory / "finished.json", {"status": "cancelled"})
    return {}


def main() -> None:
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("action", choices=("start", "status", "cancel", "execute"))
    args.add_argument("root", type=Path)
    args.add_argument("task")
    args.add_argument("cursor", type=int)
    request = args.parse_args()
    if not re.fullmatch(r"[a-f0-9]{32}", request.task) or request.cursor < 0:
        args.error("Invalid remote task ID or log cursor")
    root = request.root.resolve()
    directory = root / request.task
    if not request.root.is_absolute() or directory.resolve().parent != root:
        args.error("Remote task must stay within the configured work root")
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    if request.action == "start":
        reading = start(directory, Job.model_validate_json(sys.stdin.buffer.read(1_000_001)))
    elif request.action == "execute":
        reading = execute(directory)
    elif request.action == "cancel":
        reading = cancel(directory)
    else:
        reading = status(directory, request.cursor)
    print(json.dumps(reading, allow_nan=False))


if __name__ == "__main__":
    main()
