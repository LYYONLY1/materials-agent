from collections import Counter
from dataclasses import dataclass
from math import isfinite
from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, Field

from .structures import parse_structure
from .transforms import Element

TaskId = Annotated[str, Field(pattern=r"^[a-f0-9]{32}$")]


class AdsorptionEnergy(BaseModel):
    kind: Literal["adsorption"]
    combined: TaskId
    slab: TaskId
    adsorbate: TaskId


class VacancyEnergy(BaseModel):
    kind: Literal["vacancy"]
    defect: TaskId
    pristine: TaskId
    reference: TaskId


class SurfaceEnergy(BaseModel):
    kind: Literal["surface"]
    slab: TaskId
    references: dict[Element, TaskId] = Field(min_length=1, max_length=7)
    equivalent_faces: Literal[True]


RelativeEnergyRequest = Annotated[AdsorptionEnergy | VacancyEnergy | SurfaceEnergy, Field(discriminator="kind")]


@dataclass
class EnergyState:
    task_id: str
    energy: float
    ase_version: str
    composition: Counter[str]
    cell: np.ndarray
    pbc: tuple[bool, bool, bool]
    converged: bool | None


def load_state(task_id: str, lookup) -> EnergyState:
    task = lookup(task_id)
    if task is None:
        raise KeyError(task_id)
    result = task.get("result") or {}
    energy = result.get("energy_ev")
    if (task["status"] != "succeeded" or result.get("backend") != "ase"
            or result.get("calculation") not in {"energy", "relaxation"}
            or not result.get("method", "").startswith("ASE EMT")
            or not result.get("ase_version") or not isinstance(energy, (float, int)) or not isfinite(energy)
            or not result.get("structure_xyz")):
        raise ValueError("参考任务须是已完成且包含版本信息的 ASE/EMT 总能量计算")
    atoms = parse_structure(result["structure_xyz"], result.get("cell_angstrom"))
    return EnergyState(task_id, energy, result["ase_version"], Counter(atoms.get_chemical_symbols()),
                       atoms.cell.array, tuple(atoms.pbc.tolist()), result.get("converged"))


def reservoir_energy(state: EnergyState, element: str) -> float:
    if set(state.composition) != {element} or not all(state.pbc):
        raise ValueError(f"{element} 的化学势参考须是该元素的全周期纯相")
    return state.energy / state.composition[element]


def matched_cells(first: EnergyState, second: EnergyState, periodicity: tuple, description: str):
    if first.pbc != periodicity or second.pbc != periodicity or not np.allclose(
        first.cell, second.cell, rtol=0, atol=1e-6,
    ):
        raise ValueError(description)


def relative_energy(request: RelativeEnergyRequest, lookup) -> dict:
    roles = {}

    def state(role, task_id):
        roles[role] = load_state(task_id, lookup)
        return roles[role]

    details = {}
    unit = "eV"
    if isinstance(request, AdsorptionEnergy):
        combined = state("combined", request.combined)
        slab = state("slab", request.slab)
        adsorbate = state("adsorbate", request.adsorbate)
        matched_cells(combined, slab, (True, True, False), "吸附前后须使用同一晶格的 a、b 周期表面")
        if any(adsorbate.pbc) or combined.composition != slab.composition + adsorbate.composition:
            raise ValueError("吸附物须是孤立参考，且吸附后组成须等于洁净表面与吸附物之和")
        value = combined.energy - slab.energy - adsorbate.energy
        formula = "E_combined − E_slab − E_adsorbate"
    elif isinstance(request, VacancyEnergy):
        defect = state("defect", request.defect)
        pristine = state("pristine", request.pristine)
        matched_cells(defect, pristine, (True, True, True), "空位结构与完整体相须使用同一全周期晶格")
        removed = pristine.composition.copy()
        removed.subtract(defect.composition)
        removed = {element: count for element, count in removed.items() if count}
        if list(removed.values()) != [1]:
            raise ValueError("缺陷结构须且仅须比完整结构少一个原子")
        element = next(iter(removed))
        mu = reservoir_energy(state(f"reference_{element}", request.reference), element)
        value = defect.energy - pristine.energy + mu
        formula = "E_defect − E_pristine + μ"
        details["chemical_potentials_ev_per_atom"] = {element: mu}
    else:
        slab = state("slab", request.slab)
        if slab.pbc != (True, True, False) or set(request.references) != set(slab.composition):
            raise ValueError("表面须沿 a、b 周期、沿 c 非周期，并提供各元素的化学势参考")
        chemical_potentials = {element: reservoir_energy(state(f"reference_{element}", task_id), element)
                               for element, task_id in request.references.items()}
        area = float(np.linalg.norm(np.cross(slab.cell[0], slab.cell[1])))
        value = (slab.energy - sum(count * chemical_potentials[element]
                                   for element, count in slab.composition.items())) / (2 * area)
        formula = "(E_slab − Σ Nᵢμᵢ) / (2A)"
        unit = "eV/Å²"
        details.update(chemical_potentials_ev_per_atom=chemical_potentials, face_area_angstrom2=area, face_count=2)

    versions = {entry.ase_version for entry in roles.values()}
    if len(versions) != 1:
        raise ValueError("请使用同一 ASE 版本的 EMT 任务")
    return {
        "kind": request.kind, "value": value, "unit": unit, "formula": formula,
        "potential": "ASE EMT", "ase_version": versions.pop(),
        "references": [{"role": role, "task_id": entry.task_id, "energy_ev": entry.energy,
                        "composition": dict(entry.composition), "converged": entry.converged}
                       for role, entry in roles.items()],
        **details,
    }
