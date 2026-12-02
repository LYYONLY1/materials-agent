import re
from io import BytesIO, StringIO
from math import hypot, isfinite
from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, BeforeValidator, Field, model_validator

from .intent import EnergyUnit
from .potentials import Potential

EMT_ELEMENTS = {"Al": "铝", "Ni": "镍", "Cu": "铜", "Pd": "钯", "Ag": "银", "Pt": "铂", "Au": "金"}
METALS = tuple(EMT_ELEMENTS)
MAX_ATOMS = 128
StructureCalculation = Literal["energy", "relaxation", "eos", "md", "elastic", "vibrations"]
PROPERTY_AMPLITUDES = {"elastic": 0.005, "vibrations": 0.01}
StructureFormat = Literal["xyz", "extxyz", "cif", "poscar"]
Vector = tuple[float, float, float]
Lattice = tuple[Vector, Vector, Vector]
Periodicity = tuple[bool, bool, bool]
OccupancyStrategy = Literal["reject", "dominant"]


def require_approval(value) -> Literal[True]:
    if value is not True:
        raise ValueError("提交计算需要明确批准")
    return value


Approved = Annotated[Literal[True], BeforeValidator(require_approval)]


class StructureRequest(BaseModel):
    xyz: str = Field(min_length=1, max_length=16000)
    cell: float | None = Field(default=None, ge=2.5, le=35)
    format: StructureFormat = "xyz"
    lattice: Lattice | None = None
    pbc: Periodicity | None = None
    occupancy: OccupancyStrategy = "reject"


class OptimizationSettings(BaseModel):
    fmax: float = Field(default=0.03, ge=0.001, le=1)
    max_steps: int = Field(default=60, ge=1, le=100)
    optimizer: Literal["BFGS", "FIRE"] = "BFGS"
    fixed_atoms: list[int] = Field(default_factory=list, max_length=MAX_ATOMS)
    relax_cell: bool = False

    @model_validator(mode="after")
    def validate_cell_mode(self):
        if self.relax_cell and self.fixed_atoms:
            raise ValueError("等比例晶胞弛豫时请清除固定原子索引")
        return self

    def validate_indices(self, count: int) -> None:
        if len(set(self.fixed_atoms)) != len(self.fixed_atoms) or any(
            index < 0 or index >= count for index in self.fixed_atoms
        ):
            raise ValueError("固定原子索引必须唯一，并从 0 开始")
        if len(self.fixed_atoms) == count:
            raise ValueError("至少保留一个可移动原子")


class DynamicsSettings(BaseModel):
    ensemble: Literal["nve", "nvt"] = "nve"
    temperature_k: float = Field(default=300, ge=1, le=1500)
    timestep_fs: float = Field(default=1, ge=0.1, le=2)
    steps: int = Field(default=50, ge=1, le=200)
    seed: int = Field(default=42, ge=0, le=2**32 - 1)


class ExperimentRequest(StructureRequest):
    calculation: StructureCalculation
    approved: Approved
    optimization: OptimizationSettings | None = None
    dynamics: DynamicsSettings | None = None
    amplitude: float | None = Field(default=None, ge=0.001, le=0.03)
    potential: Potential = "emt"
    energy_unit: EnergyUnit | None = None

    @model_validator(mode="after")
    def validate_optimization(self):
        if self.optimization is not None and self.calculation != "relaxation":
            raise ValueError("优化设置只适用于几何优化")
        if self.dynamics is not None and self.calculation != "md":
            raise ValueError("动力学设置只适用于分子动力学")
        if self.amplitude is not None and self.calculation not in PROPERTY_AMPLITUDES:
            raise ValueError("扰动幅度只适用于弹性或振动计算")
        if self.energy_unit is not None and self.calculation != "energy":
            raise ValueError("每原子或摩尔能量单位只适用于单点能量")
        return self


def validate_property_structure(atoms, calculation: str) -> None:
    if calculation == "elastic" and not atoms.pbc.all():
        raise ValueError("弹性张量需要全周期体相结构")
    if calculation == "vibrations" and len(atoms) > 32:
        raise ValueError("有限位移振动计算最多支持 32 个原子")


def parse_structure(source: str, cell: float | None = None, *, format: StructureFormat = "xyz",
                    lattice: Lattice | None = None, pbc: Periodicity | None = None,
                    occupancy: OccupancyStrategy = "reject", allowed_elements=METALS):
    if format in {"xyz", "extxyz"}:
        atoms = parse_xyz(source, cell, lattice, pbc, require_lattice=format == "extxyz", allowed_elements=allowed_elements)
    else:
        atoms = parse_cell_file(source, format, occupancy)
    validate_geometry(atoms, allowed_elements)
    atoms.wrap()
    return atoms


def parse_xyz(source, cell, lattice, pbc, *, require_lattice, allowed_elements):
    from ase import Atoms

    rows = source.strip().splitlines()
    try:
        count = int(rows[0])
    except (IndexError, ValueError) as error:
        raise ValueError("XYZ 首行应是原子数") from error
    if not 1 <= count <= MAX_ATOMS or len(rows) != count + 2:
        raise ValueError(f"仅支持单帧 XYZ，原子数需为 1–{MAX_ATOMS}，并与坐标行数一致")

    fields = xyz_fields(rows[1])
    if "Lattice" in fields:
        lattice = np.asarray(fields["Lattice"], dtype=float).T
    elif require_lattice:
        raise ValueError("extxyz 需要 Lattice 晶格字段")
    if "pbc" in fields:
        pbc = np.asarray(fields["pbc"])
        if pbc.dtype.kind != "b" or pbc.shape not in ((), (3,)):
            raise ValueError("pbc 必须是一个或三个布尔值")
    if lattice is None and cell is None:
        raise ValueError("普通 XYZ 需要晶胞边长或晶格矩阵")
    symbol_column, position_column, column_count = xyz_columns(fields.get("Properties", "species:S:1:pos:R:3"))

    symbols = []
    positions = []
    for row in rows[2:]:
        columns = row.split()
        if len(columns) != column_count or columns[symbol_column] not in allowed_elements:
            raise ValueError("每行需要适用的元素和三个坐标")
        try:
            coordinates = [float(value) for value in columns[position_column:position_column + 3]]
        except ValueError as error:
            raise ValueError("XYZ 坐标必须是数字") from error
        if any(not isfinite(value) or abs(value) > 1000 for value in coordinates):
            raise ValueError("坐标需为 ±1000 Å 内的有限数值")
        symbols.append(columns[symbol_column])
        positions.append(coordinates)

    return Atoms(symbols, positions=positions, cell=lattice if lattice is not None else [cell] * 3,
                 pbc=pbc if pbc is not None else True)


def parse_cell_file(source, format, occupancy):
    from ase.io import read

    try:
        if format == "poscar":
            lines = source.rstrip().splitlines()
            symbols = lines[5].split()
            counts = [int(token) for token in lines[6].split("!", 1)[0].split()]
            if not symbols or len(symbols) != len(counts) or any(count < 1 for count in counts):
                raise ValueError("POSCAR 需要显式元素名和对应原子数（VASP 5 格式）")
            if sum(counts) > MAX_ATOMS:
                raise ValueError(f"POSCAR 最多支持 {MAX_ATOMS} 个原子")
            atoms = read(StringIO(source), format="vasp")
        else:
            images = read(BytesIO(source.encode("utf-8")), format="cif", index=":")
            if len(images) != 1:
                raise ValueError("CIF 必须包含一个结构")
            atoms = images[0]
    except (ValueError, TypeError, IndexError, KeyError, OSError, RuntimeError, OverflowError) as error:
        raise ValueError(f"无法导入 {format.upper()}。{error}") from error
    sites = atoms.info.get("occupancy", {})
    affected = {key for key, site in sites.items() if len(site) != 1 or not np.isclose(sum(site.values()), 1)}
    if affected:
        if occupancy == "reject":
            raise ValueError("存在混合或部分占位，请选择占位处理方式")
        for key in affected:
            fractions = sorted(sites[key].values(), reverse=True)
            if (not fractions or not np.isfinite(fractions).all() or min(fractions) < 0
                    or sum(fractions) > 1.00001 or max(fractions) <= 0):
                raise ValueError("CIF 占位率需要有效的正占位元素，且每个位点的总占位率不得超过 1")
            if len(fractions) > 1 and np.isclose(fractions[0], fractions[1]):
                raise ValueError("CIF 位点有并列最高占位率，请先指定该位点的元素")
        kinds = atoms.arrays.get("spacegroup_kinds", range(len(atoms)))
        atoms.info["occupancy_approximation"] = sum(str(index) in affected for index in kinds)
    if atoms.constraints:
        raise ValueError("请在优化参数中设定固定原子")
    return atoms


def validate_geometry(atoms, allowed_elements=METALS):
    count = len(atoms)
    if not 1 <= count <= MAX_ATOMS or set(atoms.get_chemical_symbols()) - set(allowed_elements):
        raise ValueError(f"结构需要 1–{MAX_ATOMS} 个受支持原子")
    if not np.isfinite(atoms.positions).all() or (abs(atoms.positions) > 1000).any():
        raise ValueError("坐标需为 ±1000 Å 内的有限数值")
    if not np.isfinite(atoms.cell).all() or (atoms.cell.lengths() < 2.5).any() or (atoms.cell.lengths() > 35).any():
        raise ValueError("晶格矢量长度需为 2.5–35 Å 内的有限数值")
    if np.linalg.svd(atoms.cell, compute_uv=False)[-1] < 1.0:
        raise ValueError("晶格矩阵过于扁平或奇异")
    distance = minimum_distance(atoms)
    if distance is not None and distance < 0.8:
        raise ValueError("周期边界下至少有两个原子间距小于 0.8 Å")


def minimum_distance(atoms) -> float | None:
    if len(atoms) < 2:
        return None
    distances = atoms.get_all_distances(mic=True)
    distances.flat[::len(atoms) + 1] = float("inf")
    return float(distances.min())


def xyz_fields(header: str) -> dict:
    from ase.io.extxyz import key_val_str_to_dict

    if not re.search(r"(?:^|\s)(?:Lattice|Properties|pbc)\s*=", header):
        return {}
    try:
        fields = key_val_str_to_dict(header)
    except (ValueError, TypeError, IndexError, OverflowError) as error:
        raise ValueError("无法解析 extxyz 结构头") from error
    if "Lattice" in fields and np.asarray(fields["Lattice"]).shape != (3, 3):
        raise ValueError("Lattice 必须包含九个数值")
    return fields


def xyz_columns(properties) -> tuple[int, int, int]:
    fields = str(properties).split(":")
    if len(fields) % 3:
        raise ValueError("无效的 extxyz Properties")
    column_count = 0
    columns = {}
    for name, kind, width_text in zip(fields[::3], fields[1::3], fields[2::3]):
        try:
            width = int(width_text)
        except ValueError as error:
            raise ValueError("无效的 extxyz 属性列数") from error
        if not name or name in columns or kind not in {"S", "R", "I", "L"} or not 1 <= width <= 128:
            raise ValueError("无效的 extxyz 属性定义")
        columns[name] = (column_count, kind, width)
        column_count += width
    symbol_column, symbol_kind, symbol_width = columns.get("species", (0, None, 0))
    position_column, position_kind, position_width = columns.get("pos", (0, None, 0))
    if (symbol_kind, symbol_width, position_kind, position_width) != ("S", 1, "R", 3):
        raise ValueError("extxyz 需要 species:S:1 和 pos:R:3")
    return symbol_column, position_column, column_count


def geometry_metadata(atoms) -> dict:
    return {"lattice": atoms.cell.array.tolist(), "pbc": atoms.pbc.tolist()}


def require_periodic_cubic(atoms) -> None:
    lengths = atoms.cell.lengths()
    if not atoms.pbc.all() or not np.allclose(atoms.cell.array @ atoms.cell.array.T, np.eye(3) * lengths[0] ** 2):
        raise ValueError("体积扫描和晶胞弛豫需要三个方向周期的立方晶胞")


def max_force(atoms) -> float:
    return max(hypot(*force) for force in atoms.get_forces())
