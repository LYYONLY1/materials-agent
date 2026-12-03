import hashlib
import json
import os
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Literal

from ase.calculators.emt import EMT
from ase.calculators.morse import MorsePotential

Potential = Literal["emt", "morse", "mace"]
METHODS = {"emt": "ASE EMT", "morse": "ASE Morse (Cu)", "mace": "MACE"}
MACE_CALCULATIONS = ("energy", "relaxation")
MORSE = {
    "epsilon": 0.3429, "r0": 2.866, "rho0": 1.3588 * 2.866,
    "rcut1": 1.9, "rcut2": 2.7,
}


class PotentialConfigurationError(ValueError):
    pass


def mace_weights() -> Path:
    configured = os.getenv("MATERIALS_MACE_MODEL")
    if not configured or not Path(configured).is_file():
        raise PotentialConfigurationError("MACE 需要在服务端配置本地模型文件 MATERIALS_MACE_MODEL")
    return Path(configured).resolve()


def weight_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def potential_capabilities(calculations: tuple[str, ...], elements) -> dict:
    hint = None
    try:
        mace_weights()
        version("mace-torch")
    except PotentialConfigurationError as error:
        hint = str(error)
    except PackageNotFoundError:
        hint = "请在运行服务的 Python 环境安装 mace-torch"
    return {
        "emt": {"method": METHODS["emt"], "elements": list(elements), "calculations": calculations, "available": True},
        "morse": {"method": METHODS["morse"], "elements": ["Cu"], "calculations": calculations, "available": True},
        "mace": {"method": METHODS["mace"], "elements": list(elements), "calculations": MACE_CALCULATIONS,
                 "available": hint is None, "reason": hint},
    }


def potential_settings(name: Potential, symbols, calculation: str) -> dict:
    if name == "emt":
        return {"id": "emt", "method": METHODS["emt"]}
    if name == "morse":
        if set(symbols) != {"Cu"}:
            raise ValueError("当前 Morse 参数只适用于纯铜")
        return {"id": "morse", "method": METHODS["morse"], "parameters": MORSE,
                "parameter_source": "https://doi.org/10.1103/PhysRev.114.687"}
    if calculation not in MACE_CALCULATIONS:
        raise ValueError("当前 MACE 接口支持单点能量和几何优化")
    weights = mace_weights()
    try:
        release = version("mace-torch")
    except PackageNotFoundError as error:
        raise PotentialConfigurationError("请在运行服务的 Python 环境安装 mace-torch") from error
    return {"id": "mace", "method": METHODS["mace"], "package_version": release,
            "model": weights.name, "model_sha256": weight_hash(weights)}


def calculator_for(settings: dict):
    if settings["id"] == "emt":
        return EMT()
    if settings["id"] == "morse":
        return MorsePotential(**settings["parameters"])
    weights = mace_weights()
    try:
        release = version("mace-torch")
    except PackageNotFoundError as error:
        raise PotentialConfigurationError("计算环境不再包含 mace-torch") from error
    if weight_hash(weights) != settings["model_sha256"] or release != settings["package_version"]:
        raise PotentialConfigurationError("MACE 模型或软件版本已变化，请重新确认计算")
    from mace.calculators import MACECalculator

    return MACECalculator(model_paths=str(weights), device="cpu")


def potential_signature(settings: dict) -> str:
    identity = {key: value for key, value in settings.items() if key != "model"}
    identity["ase_version"] = version("ase")
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
