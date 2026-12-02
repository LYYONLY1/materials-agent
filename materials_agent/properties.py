import numpy as np
from ase import units
from ase.vibrations.data import VibrationsData

VOIGT = ("xx", "yy", "zz", "yz", "xz", "xy")
SHEARS = ((1, 2), (0, 2), (0, 1))


def elastic_tensor(atoms, strain: float) -> np.ndarray:
    cell = atoms.cell.array.copy()
    tensor = np.empty((6, 6))
    for column in range(6):
        deformation = np.zeros((3, 3))
        if column < 3:
            deformation[column, column] = strain
        else:
            i, j = SHEARS[column - 3]
            deformation[i, j] = deformation[j, i] = strain / 2
        atoms.set_cell(cell @ (np.eye(3) + deformation), scale_atoms=True)
        positive = atoms.get_stress()
        atoms.set_cell(cell @ (np.eye(3) - deformation), scale_atoms=True)
        negative = atoms.get_stress()
        tensor[:, column] = (positive - negative) / (2 * strain * units.GPa)
    atoms.set_cell(cell, scale_atoms=True)
    return tensor


def vibrational_modes(atoms, displacement: float) -> np.ndarray:
    positions = atoms.positions.copy()
    dimension = 3 * len(atoms)
    hessian = np.empty((dimension, dimension))
    for column in range(dimension):
        index, axis = divmod(column, 3)
        atoms.positions[index, axis] = positions[index, axis] + displacement
        positive = atoms.get_forces().ravel()
        atoms.positions[index, axis] = positions[index, axis] - displacement
        negative = atoms.get_forces().ravel()
        atoms.positions[index, axis] = positions[index, axis]
        hessian[:, column] = -(positive - negative) / (2 * displacement)
    modes = VibrationsData.from_2d(atoms, (hessian + hessian.T) / 2).get_energies()
    return 1000 * (modes.real - modes.imag)


def evaluate_property(atoms, calculation: str, amplitude: float) -> dict:
    if calculation == "elastic":
        primary = elastic_tensor(atoms, amplitude)
        refined = elastic_tensor(atoms, amplitude / 2)
        return {
            "amplitude": amplitude, "amplitude_unit": "strain", "unit": "GPa", "voigt": VOIGT,
            "max_difference": float(np.max(np.abs(primary - refined))),
            "max_asymmetry_gpa": float(np.max(np.abs(refined - refined.T))),
            "bulk_modulus_voigt_gpa": float(refined[:3, :3].sum() / 9),
            "coarse": primary.tolist(), "fine": refined.tolist(),
        }
    primary = vibrational_modes(atoms, amplitude)
    refined = vibrational_modes(atoms, amplitude / 2)
    return {
        "amplitude": amplitude, "amplitude_unit": "angstrom", "unit": "meV",
        "max_difference": float(np.max(np.abs(primary - refined))),
        "imaginary_modes": int(np.count_nonzero(refined < -0.1)),
        "coarse": primary.tolist(), "fine": refined.tolist(),
    }


def fit_diffusion(points: list[dict], start_fs: float, end_fs: float) -> dict:
    selected = [point for point in points if start_fs <= point["time_fs"] <= end_fs]
    if len(selected) < 10:
        raise ValueError("拟合窗口至少需要 10 个时间滞后测点")
    time = np.array([point["time_fs"] for point in selected])
    msd = np.array([point["msd_angstrom2"] for point in selected])
    slope, intercept = np.polyfit(time, msd, 1)
    split = len(time) // 2
    early = np.polyfit(time[:split], msd[:split], 1)[0]
    late = np.polyfit(time[split:], msd[split:], 1)[0]
    variation = np.sum((msd - msd.mean()) ** 2)
    r_squared = float(1 - np.sum((msd - (slope * time + intercept)) ** 2) / variation) if variation else 0.0
    usable = slope > 0 and r_squared >= 0.95 and abs(early - late) <= 0.3 * slope
    return {
        "start_fs": float(time[0]), "end_fs": float(time[-1]), "points": len(time),
        "r_squared": r_squared, "slope_angstrom2_per_fs": float(slope),
        "half_slopes_angstrom2_per_fs": [float(early), float(late)],
        "diffusion_m2_per_s": float(slope / 6 * 1e-5) if usable else None,
    }
