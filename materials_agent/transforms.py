from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, Field

from .structures import MAX_ATOMS, validate_geometry

Element = Literal["Al", "Ni", "Cu", "Pd", "Ag", "Pt", "Au"]
Repeat = Annotated[int, Field(ge=1, le=8)]
StrainPercent = Annotated[float, Field(ge=-30, le=30)]
MillerIndex = Annotated[int, Field(ge=-4, le=4)]
Fraction = Annotated[float, Field(ge=0, lt=1)]


class Supercell(BaseModel):
    kind: Literal["supercell"]
    repeats: tuple[Repeat, Repeat, Repeat]


class Strain(BaseModel):
    kind: Literal["strain"]
    percent: tuple[StrainPercent, StrainPercent, StrainPercent]


class Substitute(BaseModel):
    kind: Literal["substitute"]
    index: int = Field(ge=0)
    element: Element


class Vacancy(BaseModel):
    kind: Literal["vacancy"]
    index: int = Field(ge=0)


class Surface(BaseModel):
    kind: Literal["surface"]
    miller: tuple[MillerIndex, MillerIndex, MillerIndex]
    layers: int = Field(ge=1, le=12)
    vacuum: float = Field(ge=2, le=15)


class Adsorbate(BaseModel):
    kind: Literal["adsorbate"]
    element: Element
    fraction: tuple[Fraction, Fraction]
    height: float = Field(ge=0.8, le=10)


Transformation = Annotated[
    Supercell | Strain | Substitute | Vacancy | Surface | Adsorbate,
    Field(discriminator="kind"),
]


def transformed(atoms, operations: list[Transformation]):
    from ase import Atom
    from ase.build import surface

    for operation in operations:
        if isinstance(operation, Supercell):
            if len(atoms) * np.prod(operation.repeats) > MAX_ATOMS:
                raise ValueError(f"超胞最多支持 {MAX_ATOMS} 个原子")
            if any(repeat > 1 and not periodic for repeat, periodic in zip(operation.repeats, atoms.pbc)):
                raise ValueError("超胞只可沿周期晶格矢量扩展")
            atoms = atoms.repeat(operation.repeats)
        elif isinstance(operation, Strain):
            scaling = 1 + np.asarray(operation.percent) / 100
            atoms.set_cell(atoms.cell.array * scaling[:, None], scale_atoms=True)
        elif isinstance(operation, (Substitute, Vacancy)):
            if operation.index >= len(atoms):
                raise ValueError(f"原子索引需小于当前原子数 {len(atoms)}")
            if isinstance(operation, Substitute):
                atoms[operation.index].symbol = operation.element
            else:
                del atoms[operation.index]
        elif isinstance(operation, Surface):
            if not atoms.pbc.all() or not any(operation.miller):
                raise ValueError("切表面要求全周期体相晶胞及非零 Miller 指数")
            if len(atoms) * operation.layers > MAX_ATOMS:
                raise ValueError(f"表面结构最多支持 {MAX_ATOMS} 个原子")
            atoms = surface(atoms, operation.miller, operation.layers, vacuum=operation.vacuum, periodic=False)
        elif isinstance(operation, Adsorbate):
            if atoms.pbc.tolist() != [True, True, False]:
                raise ValueError("放置吸附原子要求沿 a、b 周期且沿 c 非周期的表面结构")
            a, b, c = atoms.cell.array
            normal = np.cross(a, b)
            normal /= np.linalg.norm(normal)
            if normal @ c < 0:
                normal = -normal
            u, v = operation.fraction
            top = np.max(atoms.positions @ normal)
            position = u * a + v * b + (top + operation.height) * normal
            if position @ normal >= c @ normal:
                raise ValueError("吸附位置超出晶胞，请加大真空厚度或降低吸附高度")
            atoms.append(Atom(operation.element, position))
        validate_geometry(atoms)
        atoms.wrap()
    return atoms
