"""Content-addressed execution records and portable reproduction packages."""

from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from io import BytesIO
import json
import os
from pathlib import Path
import platform
import re
import sys
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile

MAX_BUNDLE_BYTES = 24 * 1024 * 1024
INPUT = "input.json"
ENVIRONMENT = "environment.json"
LOCK = "uv.lock"
MODEL = "model.json"
ARTIFACT_NAMES = {
    INPUT, ENVIRONMENT, LOCK, MODEL, "input-structure.extxyz", "final-structure.extxyz",
    "trajectory.json", "frames.json", "result.json", "stderr.log", "pw.in", "pw.out", "execution.json",
}


def digest(data: bytes) -> str:
    return sha256(data).hexdigest()


def json_bytes(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()


def execution_inputs(parameters: dict) -> dict:
    fields = ("material", "backend", "calculation", "structure", "energy_unit")
    values = {field: parameters[field] for field in fields if field in parameters}
    if "structure" in values:
        values["structure"] = {
            key: value for key, value in values["structure"].items()
            if key not in {"source_stage", "source_structure_id", "sha256"}
        }
    return values


def execution_context(parameters: dict) -> dict[str, bytes]:
    directory = Path(__file__).resolve().parent
    lock_path = directory.parent / LOCK
    lock = lock_path.read_bytes() if lock_path.is_file() else None
    inputs = execution_inputs(parameters)
    potential = (inputs.get("structure") or {}).get("potential")
    backend = inputs["backend"]
    modules = ("calculator.py", "structures.py", "potentials.py", "properties.py", "checkpoints.py", "worker.py")
    if backend == "espresso":
        modules = ("espresso.py", "worker.py")
    packages = {}
    needed = ("ase", "numpy", "scipy", "mace-torch", "torch", "e3nn") if (potential or {}).get("id") == "mace" else (
        "ase", "numpy", "scipy",
    )
    for name in needed:
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    environment = {
        "python": sys.version, "platform": platform.platform(), "architecture": platform.machine(),
        "numeric_precision": ("ASE float64; MACE weight precision" if (potential or {}).get("id") == "mace"
                              else "ASE float64" if backend == "ase" else "solver native"),
        "packages": packages, "lock_sha256": digest(lock) if lock is not None else None,
        "code_sha256": {name: digest((directory / name).read_bytes()) for name in modules},
        "thread_settings": {name: os.getenv(name) for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
    }
    model = potential or (
        {"id": "emt", "method": "ASE EMT"} if backend == "ase"
        else {"id": "pw.x", "pseudopotentials_sha256": (inputs.get("structure") or {}).get("pseudopotentials_sha256", {})}
    )
    context = {INPUT: json_bytes(inputs), ENVIRONMENT: json_bytes(environment), MODEL: json_bytes(model)}
    if lock is not None:
        context[LOCK] = lock
    return context


def cache_key(context: dict[str, bytes]) -> str:
    return digest(json_bytes({name: digest(context[name]) for name in (INPUT, ENVIRONMENT, MODEL)}))


def reproduction_environment(reading: dict) -> dict:
    from .espresso import espresso_runtime, pseudopotential_hashes
    from .potentials import potential_settings

    inputs, recorded, model = (reading[name] for name in ("input", "environment", "model"))
    current = json.loads(execution_context({
        "backend": inputs["backend"], "structure": {"potential": {"id": model["id"]}},
    })[ENVIRONMENT])
    checks = []

    def compare(field, original, local):
        status = "unavailable" if local is None else "match" if original == local else "different"
        checks.append({"field": field, "recorded": original, "current": local, "status": status})

    for name in ("python", "platform", "lock_sha256"):
        compare(name, recorded.get(name), current[name])
    packages = recorded.get("packages")
    if isinstance(packages, dict):
        for name, release in packages.items():
            if release is not None:
                compare(f"packages.{name}", release, current["packages"].get(name))
    if model["id"] == "mace":
        try:
            settings = potential_settings("mace", (), "energy")
        except (OSError, ValueError):
            settings = {}
        compare("MACE 权重 SHA-256", model.get("model_sha256"), settings.get("model_sha256"))
    if inputs["backend"] == "espresso":
        hashes = model.get("pseudopotentials_sha256")
        if isinstance(hashes, dict):
            try:
                _, directory = espresso_runtime()
            except OSError:
                directory = None
            for name, checksum in list(hashes.items())[:32]:
                local = None
                if directory and re.fullmatch(r"[A-Z0-9][A-Z0-9_.+\-]{0,120}\.upf", name, re.IGNORECASE):
                    try:
                        local = pseudopotential_hashes(directory, [name])[name]
                    except (OSError, ValueError):
                        pass
                compare(f"赝势 {name}", checksum, local)
    return {**reading, "environment_checks": checks}


def result_artifacts(context, result, stderr, error=None) -> dict[str, bytes]:
    values = dict(context)
    values["execution.json"] = json_bytes({"error": error})
    values["stderr.log"] = stderr
    inputs = json.loads(context[INPUT])
    if inputs["backend"] == "espresso" and (deck := (inputs.get("structure") or {}).get("input")):
        values["pw.in"] = deck.encode()
    if result is not None:
        if inputs["backend"] == "espresso" and result.get("qe_version"):
            values[MODEL] = json_bytes({**json.loads(values[MODEL]), "qe_version": result["qe_version"]})
        values["result.json"] = json_bytes(result)
        for name, field in (
            ("input-structure.extxyz", "initial_structure_xyz"),
            ("final-structure.extxyz", "structure_xyz"),
            ("pw.out", "output"),
        ):
            if text := result.get(field):
                values[name] = text.encode()
        for name in ("frames", "trajectory"):
            if result.get(name):
                values[name + ".json"] = json_bytes(result[name])
    return values


def cacheable(result: dict) -> bool:
    if result.get("backend") != "ase" or result.get("resumed_from_step") is not None:
        return False
    calculation = result.get("calculation")
    if calculation == "relaxation":
        return result.get("converged") is True
    if calculation == "eos":
        eos = result.get("eos") or {}
        return bool(eos.get("points")) and all(point.get("energy_ev") is not None for point in eos["points"])
    return calculation in {"energy", "elastic", "vibrations"} and result.get("energy_ev") is not None


def cache_allowed(parameters: dict, context: dict[str, bytes]) -> bool:
    if parameters.get("backend") != "ase":
        return False
    model = json.loads(context[MODEL])
    if model["id"] != "mace":
        return True
    from .potentials import mace_weights, weight_hash

    try:
        return (version("mace-torch") == model["package_version"]
                and weight_hash(mace_weights()) == model["model_sha256"])
    except (PackageNotFoundError, OSError, ValueError):
        return False


def pack_reproduction(task_id: str, objects: dict[str, bytes]) -> bytes:
    manifest = {"format": 1, "task_id": task_id, "files": {name: digest(data) for name, data in objects.items()}}
    manifest_bytes = json_bytes(manifest)
    if len(manifest_bytes) + sum(map(len, objects.values())) > MAX_BUNDLE_BYTES:
        raise ValueError("复现包超过允许的大小")
    output = BytesIO()
    with ZipFile(output, "w", compression=ZIP_DEFLATED) as bundle:
        bundle.writestr("manifest.json", manifest_bytes)
        for name, data in objects.items():
            bundle.writestr(name, data)
    return output.getvalue()


def read_reproduction(source: bytes) -> dict:
    try:
        with ZipFile(BytesIO(source)) as bundle:
            members = bundle.infolist()
            if len(members) > len(ARTIFACT_NAMES) + 1 or sum(item.file_size for item in members) > MAX_BUNDLE_BYTES:
                raise ValueError("复现包超过允许的大小")
            files = {item.filename for item in members}
            if len(files) != len(members) or not files <= ARTIFACT_NAMES | {"manifest.json"}:
                raise ValueError("复现包文件清单无效")
            manifest = json.loads(bundle.read("manifest.json"))
            expected = manifest["files"]
            task_id = manifest["task_id"]
            if (manifest["format"] != 1 or not isinstance(task_id, str) or not re.fullmatch(r"[a-f0-9]{32}", task_id)
                    or files != set(expected) | {"manifest.json"} or not {INPUT, ENVIRONMENT, MODEL} <= set(expected)):
                raise ValueError("复现包文件清单无效")
            artifacts = {}
            for name, checksum in expected.items():
                data = bundle.read(name)
                if digest(data) != checksum:
                    raise ValueError(f"复现包摘要不一致 {name}")
                artifacts[name] = data
            inputs, environment, model = (json.loads(artifacts[name]) for name in (INPUT, ENVIRONMENT, MODEL))
            if not all(isinstance(value, dict) for value in (inputs, environment, model)):
                raise ValueError("复现包的运行输入无效")
            if (inputs.get("backend") not in {"ase", "espresso"} or not isinstance(inputs.get("calculation"), str)
                    or not isinstance(inputs.get("material"), str) or not isinstance(model.get("id"), str)
                    or not isinstance(environment.get("numeric_precision"), str)
                    or ("structure" in inputs and not isinstance(inputs["structure"], dict))):
                raise ValueError("复现包的运行输入无效")
            for value in (inputs, environment, model):
                json_bytes(value)
            if environment["lock_sha256"] != (digest(artifacts[LOCK]) if LOCK in artifacts else None):
                raise ValueError("依赖锁摘要不一致")
            return {"source_task_id": task_id, "input": inputs, "environment": environment,
                    "model": model, "cache_key": cache_key(artifacts), "files": expected}
    except (BadZipFile, KeyError, TypeError, UnicodeError, RuntimeError) as error:
        raise ValueError("无法读取复现包") from error
