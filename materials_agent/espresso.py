import re
import os
from hashlib import sha256
from io import StringIO
from pathlib import Path
from shutil import which
from typing import Annotated, Literal

import numpy as np
from ase import Atoms
from ase.data import chemical_symbols
from ase.io.espresso import read_espresso_out, write_espresso_in
from pydantic import Field, model_validator

from .structures import StructureRequest, parse_structure

GridSize = Annotated[int, Field(ge=1, le=24)]


class EspressoInput(StructureRequest):
    pseudopotentials: dict[str, str] = Field(min_length=1, max_length=32)
    k_grid: tuple[GridSize, GridSize, GridSize] = (4, 4, 4)
    ecutwfc_ry: float = Field(ge=5, le=200)
    ecutrho_ry: float = Field(ge=5, le=2000)
    electronic_threshold_ry: float = Field(default=1e-8, ge=1e-12, le=1e-3)
    smearing_ry: float | None = Field(default=None, gt=0, le=0.2)
    spin: Literal["none", "collinear", "noncollinear"] = "none"
    soc: bool = False
    fully_relativistic_pseudopotentials: bool = False
    starting_magnetization: dict[str, Annotated[float, Field(ge=-1, le=1)]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_parameters(self):
        if self.ecutrho_ry < self.ecutwfc_ry:
            raise ValueError("电荷密度截断能需大于或等于波函数截断能")
        if self.soc and (self.spin != "noncollinear" or not self.fully_relativistic_pseudopotentials):
            raise ValueError("SOC 需使用非共线自旋并确认使用全相对论赝势")
        if self.starting_magnetization and self.spin == "none":
            raise ValueError("设置初始磁化需开启自旋")
        return self


def espresso_deck(settings: EspressoInput) -> tuple[str, Atoms]:
    atoms = parse_structure(settings.xyz, settings.cell, format=settings.format, lattice=settings.lattice,
                            pbc=settings.pbc, occupancy=settings.occupancy, allowed_elements=chemical_symbols[1:])
    symbols = set(atoms.get_chemical_symbols())
    if set(settings.pseudopotentials) != symbols or set(settings.starting_magnetization) - symbols:
        raise ValueError("请为结构中的每种元素指定一个赝势，并仅为现有元素设置磁化")
    if any(not re.fullmatch(r"[A-Z0-9][A-Z0-9_.+\-]{0,120}\.upf", name, re.IGNORECASE)
           for name in settings.pseudopotentials.values()):
        raise ValueError("赝势使用 .UPF 文件名")
    if any(grid != 1 and not periodic for grid, periodic in zip(settings.k_grid, atoms.pbc)):
        raise ValueError("使用真空的非周期方向，k 网格需设为 1")
    atoms.set_initial_magnetic_moments([settings.starting_magnetization.get(symbol, 0.0)
                                      for symbol in atoms.get_chemical_symbols()])
    system = {"ecutwfc": settings.ecutwfc_ry, "ecutrho": settings.ecutrho_ry}
    if settings.spin == "collinear":
        system["nspin"] = 2
    elif settings.spin == "noncollinear":
        system.update(noncolin=True, lspinorb=settings.soc)
    if settings.smearing_ry is not None:
        system.update(occupations="smearing", smearing="gaussian", degauss=settings.smearing_ry)
    stream = StringIO()
    write_espresso_in(stream, atoms, pseudopotentials=settings.pseudopotentials, kpts=settings.k_grid,
                      input_data={"control": {"calculation": "scf", "prefix": "materials",
                                              "pseudo_dir": "./pseudo", "outdir": "./qe-out", "verbosity": "high"},
                                  "system": system, "electrons": {"conv_thr": settings.electronic_threshold_ry}})
    return stream.getvalue(), atoms


def espresso_runtime() -> tuple[str, Path]:
    executable = which(os.getenv("MATERIALS_QE_PW", "pw.x"))
    directory = os.getenv("MATERIALS_QE_PSEUDO_DIR")
    if not executable or not directory or not Path(directory).is_dir():
        raise FileNotFoundError("本地 QE 提交需要 pw.x 和有效的 MATERIALS_QE_PSEUDO_DIR")
    return str(Path(executable).resolve()), Path(directory).resolve()


def read_pseudopotential(directory: Path, name: str) -> bytes:
    path = (directory / name).resolve()
    if path.parent != directory or not path.is_file():
        raise ValueError(f"找不到赝势文件 {name}")
    with path.open("rb") as stream:
        contents = stream.read(16_000_001)
    if not 0 < len(contents) <= 16_000_000:
        raise ValueError(f"赝势文件 {name} 为空或超过 16 MB")
    return contents


def pseudopotential_hashes(directory: Path, names) -> dict[str, str]:
    return {name: sha256(read_pseudopotential(directory, name)).hexdigest() for name in sorted(set(names))}


def parse_espresso_output(source: str) -> dict:
    version = re.findall(r"Program\s+PWSCF\s+v\.?\s*([0-9][\w.\-]*)", source)
    if not version:
        raise ValueError("请提供 pw.x 的文本输出")
    run = re.split(r"(?=Program\s+PWSCF\s+v\.?)", source)[-1]
    convergence = re.findall(r"convergence (has been achieved|NOT achieved)", run, re.IGNORECASE)
    status = bool(convergence and convergence[-1].lower() == "has been achieved") if convergence else None
    try:
        frames = list(read_espresso_out(StringIO(run)))
        if not frames and status is False:
            frames = list(read_espresso_out(StringIO(run), results_required=False))
    except (ValueError, TypeError, IndexError, KeyError, AssertionError, RuntimeError, StopIteration) as error:
        raise ValueError("pw.x 输出缺少可解析的结构或电子步骤") from error
    if not frames:
        raise ValueError("pw.x 输出没有含结果的结构")
    atoms = frames[-1]
    calculator = atoms.calc
    energy = calculator.results.get("energy")
    fermi = calculator.get_fermi_level() if re.search(r"the Fermi energy is", run, re.IGNORECASE) else None
    bands = []
    if calculator.kpts:
        coordinates = np.asarray(calculator.get_ibz_k_points())
        cartesian = coordinates @ (atoms.cell.reciprocal().array * 2 * np.pi)
        distances = np.r_[0, np.cumsum(np.linalg.norm(np.diff(cartesian, axis=0), axis=1))]
        for spin in range(calculator.get_number_of_spins()):
            values = [list(calculator.get_eigenvalues(kpt=index, spin=spin)) for index in range(len(coordinates))]
            bands.append({"spin": spin, "energies_ev": values})
        path = [{"crystal": coordinate.tolist(), "distance_inverse_angstrom": float(distance)}
                for coordinate, distance in zip(coordinates, distances)]
    else:
        path = []
    return {"qe_version": version[-1], "job_done": "JOB DONE." in run, "electronic_converged": status,
            "formula": atoms.get_chemical_formula(), "atom_count": len(atoms),
            "energy_ev": energy, "fermi_ev": fermi, "k_points": path, "bands": bands,
            "band_run": "End of band structure calculation" in run}
