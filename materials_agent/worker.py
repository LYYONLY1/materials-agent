import asyncio
import errno
import hashlib
import json
import logging
import sqlite3
import sys
from traceback import format_exc
from contextlib import suppress
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, perf_counter

from .execution_policy import redact_diagnostics
from .remote_ase import deliver_cancellations, run_remote
from .reproduction import cache_allowed, cache_key, cacheable, execution_context, result_artifacts
from .tasks import Claim, FailureCategory, TaskStore

logger = logging.getLogger(__name__)
TOOL_TIMEOUT = 0.35
CALCULATION_TIMEOUT = 25
ESPRESSO_TIMEOUT = 90


class CalculationError(RuntimeError):
    def __init__(self, message: str, category: FailureCategory = "execution", *, stderr: bytes = b""):
        super().__init__(message)
        self.category = category
        self.stderr = stderr


async def simulate(claim: Claim) -> dict:
    parameters = claim.parameters
    timeout = parameters["scenario"] == "always_timeout" or (
        parameters["scenario"] == "timeout_once" and claim.attempt == 1
    )
    await asyncio.sleep(2 if timeout else 0.12)
    digest = hashlib.sha256(
        f"{parameters['material']}:{parameters['calculation']}".encode()
    ).hexdigest()
    return {
        "material": parameters["material"],
        "calculation": parameters["calculation"],
        "simulated_score": round(int(digest[:6], 16) / 0xFFFFFF, 4),
        "simulation": True,
    }


async def run_ase(claim: Claim) -> dict:
    structure = claim.parameters.get("structure")
    if structure is None and claim.parameters["material"] != "aluminum":
        raise CalculationError("ASE backend supports aluminum only", "invalid_input")
    arguments = [sys.executable, "-m", "materials_agent.calculator", claim.parameters["calculation"]]
    if structure is not None:
        arguments.append("--structure")
    if claim.parameters["calculation"] == "relaxation":
        arguments += ["--checkpoint-db", str(claim.database), "--task-id", claim.task_id, "--lease-token", claim.token]
    process = await asyncio.create_subprocess_exec(
        *arguments, stdin=asyncio.subprocess.PIPE if structure is not None else asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )
    payload = json.dumps(structure).encode() if structure is not None else None
    communication = asyncio.create_task(process.communicate(payload))
    try:
        # Keep draining the pipes while a timed-out or cancelled process exits.
        stdout, stderr = await asyncio.wait_for(asyncio.shield(communication), timeout=CALCULATION_TIMEOUT)
    finally:
        if process.returncode is None:
            with suppress(ProcessLookupError):
                process.kill()
        if not communication.done():
            await communication
    if process.returncode != 0:
        detail = redact_diagnostics(stderr.decode("utf-8", errors="replace"))[-1000:].strip()
        logger.error("ASE exited with code %s: %s", process.returncode, detail)
        if process.returncode == 3:
            raise CalculationError(detail or "ASE calculator is unavailable", "backend_unavailable", stderr=stderr)
        if process.returncode == 2:
            raise CalculationError("ASE calculation input is invalid or has changed", "invalid_input", stderr=stderr)
        raise CalculationError("ASE calculation failed", stderr=stderr)
    try:
        result = json.loads(stdout)
        if not isinstance(result, dict):
            raise ValueError("Expected result object")
            result["_calculator_stderr"] = redact_diagnostics(stderr.decode("utf-8", errors="replace")).encode()
        return result
    except (ValueError, UnicodeError) as error:
        raise CalculationError("ASE returned an invalid result", stderr=stderr) from error


async def run_espresso(claim: Claim, data_dir: Path) -> dict:
    from .espresso import espresso_runtime, parse_espresso_output, read_pseudopotential

    executable, source = espresso_runtime()
    structure = claim.parameters["structure"]
    with TemporaryDirectory(prefix="qe-", dir=data_dir) as name:
        scratch = Path(name)
        pseudo = scratch / "pseudo"
        pseudo.mkdir()
        (scratch / "qe-out").mkdir()
        (scratch / "pw.in").write_text(structure["input"], encoding="utf-8")
        for filename, expected_hash in structure["pseudopotentials_sha256"].items():
            contents = read_pseudopotential(source, filename)
            if hashlib.sha256(contents).hexdigest() != expected_hash:
                raise CalculationError(f"赝势已变化，请重新确认 {filename}", "invalid_input")
            (pseudo / filename).write_bytes(contents)
        with (scratch / "pw.out").open("w+b") as stream:
            process = await asyncio.create_subprocess_exec(
                executable, "-in", "pw.in", cwd=scratch, stdin=asyncio.subprocess.DEVNULL,
                stdout=stream, stderr=asyncio.subprocess.STDOUT,
            )
            try:
                await asyncio.wait_for(process.wait(), timeout=ESPRESSO_TIMEOUT)
            finally:
                if process.returncode is None:
                    with suppress(ProcessLookupError):
                        process.kill()
                    await process.wait()
            stream.seek(0)
            raw = stream.read(1_000_001)
        if len(raw) > 1_000_000:
            raise CalculationError("QE 输出超过 1 MB")
        output = raw.decode("utf-8", errors="replace")
        reading = {}
        try:
            reading = parse_espresso_output(output)
        except ValueError:
            pass
        return {**reading, "output": output, "exit_code": process.returncode, "backend": "espresso",
                "calculation": "qe-scf"}


async def execute(store: TaskStore, claim: Claim) -> None:
    started = perf_counter()
    backend = claim.parameters.get("backend")
    remote = (claim.parameters.get("structure") or {}).get("executor") in {"ssh", "slurm"}
    context = None
    key = None
    calculator_started = None
    try:
        if backend in {"ase", "espresso"} and not remote:
            context = await asyncio.to_thread(execution_context, claim.parameters)
        if backend == "ase" and remote:
            if store.remote is None:
                raise CalculationError("远程执行器不可用或未授权", "backend_unavailable")
            try:
                pinned = store.remote.fingerprint()
            except (OSError, ValueError) as error:
                raise CalculationError("远端主机验证文件不可用", "backend_unavailable") from error
            if pinned != claim.parameters["structure"]["remote_config"]:
                raise CalculationError("远端主机或工作目录已变化，需要按原配置恢复作业", "invalid_input")
            calculator_started = perf_counter()
            try:
                result = await run_remote(store, claim, store.remote)
            except OSError as error:
                raise CalculationError(str(error), "temporary") from error
            except ValueError as error:
                raise CalculationError(str(error), "execution") from error
        elif backend == "ase":
            key = cache_key(context)
            if claim.parameters.get("reuse_cached") and await asyncio.to_thread(cache_allowed, claim.parameters, context):
                cached = await asyncio.to_thread(store.cached_result, key)
                if cached is not None:
                    original, result = cached
                    await asyncio.to_thread(store.finish, claim, result=result, cache_source=original,
                                            elapsed_ms=round((perf_counter() - started) * 1000, 2))
                    return
            calculator_started = perf_counter()
            result = await run_ase(claim)
        elif backend == "espresso":
            calculator_started = perf_counter()
            result = await run_espresso(claim, store.path.parent)
        else:
            result = await asyncio.wait_for(simulate(claim), timeout=TOOL_TIMEOUT)
    except TimeoutError:
        calculator_ms = round((perf_counter() - calculator_started) * 1000, 2) if calculator_started is not None else None
        artifacts = result_artifacts(context, None, b"", "Calculation tool timed out") if context else None
        await asyncio.to_thread(
            store.finish, claim, error="Calculation tool timed out", category="timeout",
            elapsed_ms=round((perf_counter() - started) * 1000, 2), artifacts=artifacts, calculator_elapsed_ms=calculator_ms,
        )
    except (CalculationError, OSError, ValueError) as error:
        calculator_ms = round((perf_counter() - calculator_started) * 1000, 2) if calculator_started is not None else None
        logger.warning("Calculation failed for task %s: %s", claim.task_id, redact_diagnostics(str(error)))
        if isinstance(error, CalculationError):
            category = error.category
        elif isinstance(error, OSError) and (
            error.errno in {errno.EAGAIN, errno.EBUSY, errno.EINTR} or getattr(error, "winerror", None) in {32, 33}
        ):
            category = "temporary"
        else:
            category = "invalid_input" if isinstance(error, (FileNotFoundError, ValueError)) else "execution"
        message = redact_diagnostics(str(error)) if isinstance(error, CalculationError) or backend == "espresso" else "Local calculation failed"
        diagnostics = redact_diagnostics(getattr(error, "stderr", b"").decode("utf-8", errors="replace")).encode()
        artifacts = result_artifacts(context, None, diagnostics, message) if context else None
        await asyncio.to_thread(
            store.finish, claim, error=message, category=category, retryable=category == "temporary", artifacts=artifacts,
            elapsed_ms=round((perf_counter() - started) * 1000, 2), calculator_elapsed_ms=calculator_ms,
        )
    else:
        calculator_ms = round((perf_counter() - calculator_started) * 1000, 2) if calculator_started is not None else None
        error = None
        category = "execution"
        stderr = result.pop("_calculator_stderr", b"")
        if backend == "ase" and (unit := claim.parameters.get("energy_unit")) and result.get("energy_ev") is not None:
            from .calculator import energy_reading

            result["energy_reading"] = energy_reading(result["energy_ev"], result["atom_count"], unit)
        if backend == "espresso" and (
            result["exit_code"] != 0 or not result.get("job_done") or result.get("electronic_converged") is not True
        ):
            error = "QE 作业未完成或电子迭代未收敛，请查看原始输出"
            if result.get("electronic_converged") is False:
                category = "non_convergence"
        artifacts = await asyncio.to_thread(result_artifacts, context, result, stderr, error) if context else None
        await asyncio.to_thread(
            store.finish, claim, result=result, error=error, retryable=False, category=category,
            artifacts=artifacts, cache_key=key if error is None and cacheable(result) else None,
            calculator_elapsed_ms=calculator_ms,
            elapsed_ms=round((perf_counter() - started) * 1000, 2),
        )


async def run_claim(store: TaskStore, claim: Claim) -> None:
    execution = asyncio.create_task(execute(store, claim))
    interval = claim.lease_seconds / 3
    heartbeat_at = monotonic() + interval
    try:
        while not execution.done():
            done, _ = await asyncio.wait({execution}, timeout=0.2)
            if not done and not await asyncio.to_thread(store.owns_claim, claim):
                break
            if not done and monotonic() >= heartbeat_at:
                if not await asyncio.to_thread(store.heartbeat, claim):
                    break
                heartbeat_at = monotonic() + interval
        if execution.done():
            await execution
    finally:
        if not execution.done():
            execution.cancel()
            with suppress(asyncio.CancelledError):
                await execution


async def run_worker(store: TaskStore, advance_plans=None, *, worker_slots: int = 2) -> None:
    active = set()
    cancellation = asyncio.create_task(deliver_cancellations(store)) if store.remote else None
    try:
        while True:
            for job in tuple(active):
                if job.done():
                    active.remove(job)
                    try:
                        job.result()
                    except Exception:
                        logger.error("Worker task ended unexpectedly\n%s", redact_diagnostics(format_exc()))
            try:
                if advance_plans is not None:
                    await asyncio.to_thread(advance_plans)
                while len(active) < worker_slots:
                    claim = await asyncio.to_thread(store.claim, worker_slots=worker_slots)
                    if claim is None:
                        break
                    active.add(asyncio.create_task(run_claim(store, claim)))
            except sqlite3.Error:
                logger.error("Worker database operation failed. Polling will continue.\n%s",
                             redact_diagnostics(format_exc()))
            await asyncio.sleep(0.08)
    finally:
        if cancellation is not None:
            cancellation.cancel()
        for job in active:
            job.cancel()
        await asyncio.gather(*active, *([cancellation] if cancellation else []), return_exceptions=True)
