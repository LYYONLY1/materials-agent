"""Run a local ASE/EMT calculation in an isolated process."""

import argparse
import json
import sys
from contextlib import ExitStack, redirect_stdout
from hashlib import sha256
from io import StringIO
from math import hypot, isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from warnings import catch_warnings, simplefilter

from ase import __version__ as ase_version
from ase import units
from ase.build import bulk
from ase.calculators.calculator import CalculationFailed
from ase.constraints import FixAtoms
from ase.eos import EquationOfState
from ase.filters import FrechetCellFilter
from ase.io import write
from ase.optimize import BFGS, FIRE
import numpy as np
from scipy.optimize import OptimizeWarning

from .properties import evaluate_property
from .checkpoints import CheckpointMismatch, OptimizationCheckpoint
from .potentials import PotentialConfigurationError, calculator_for
from .structures import (
    PROPERTY_AMPLITUDES, DynamicsSettings, OptimizationSettings, geometry_metadata, max_force, minimum_distance, parse_structure,
    require_periodic_cubic, validate_property_structure,
)

VOLUME_SCALES = (0.92, 0.94, 0.96, 0.98, 1.0, 1.02, 1.04, 1.06, 1.08)
DEFAULT_POTENTIAL = {"id": "emt", "method": "ASE EMT"}


def energy_reading(energy_ev: float, atom_count: int, unit: str) -> dict:
    factors = {"eV/atom": 1, "meV/atom": 1000, "kJ/mol": units.mol / units.kJ}
    return {"value": energy_ev / atom_count * factors[unit], "unit": unit}


def structure_xyz(atoms) -> str:
    stream = StringIO()
    write(stream, atoms, format="extxyz", columns=["symbols", "positions"], write_results=False)
    return stream.getvalue()


def calculate(atoms, calculation: str, *, material: str, optimization: OptimizationSettings | None = None,
              potential: dict | None = None, checkpoint: OptimizationCheckpoint | None = None) -> dict:
    if calculation not in {"energy", "relaxation"}:
        raise ValueError("Unsupported calculation")
    initial_structure = structure_xyz(atoms)
    initial_cell = float(atoms.cell.lengths()[0])
    initial_geometry = geometry_metadata(atoms)
    potential = potential or DEFAULT_POTENTIAL
    atoms.calc = calculator_for(potential)
    trajectory = []
    options = optimization or OptimizationSettings()
    frames = []
    if options.relax_cell:
        require_periodic_cubic(atoms)
    target = FrechetCellFilter(atoms, hydrostatic_strain=True) if options.relax_cell else atoms
    resumed_from_step = None

    def record():
        max_atomic_force = max_force(atoms)
        point = {
            "step": len(trajectory),
            "energy_ev": float(atoms.get_potential_energy()),
            "max_force_ev_per_angstrom": max_atomic_force,
        }
        if options.relax_cell:
            point.update(
                optimizer_max_force_ev_per_angstrom=max(hypot(*row) for row in target.get_forces()),
                pressure_gpa=-float(atoms.get_stress()[:3].mean()) / units.GPa,
            )
        trajectory.append(point)
        if calculation == "relaxation":
            frames.append({"xyz": structure_xyz(atoms), "forces_ev_per_angstrom": atoms.get_forces().tolist(),
                           "cell_angstrom": float(atoms.cell.lengths()[0]), "geometry": geometry_metadata(atoms)})
            if checkpoint and optimizer.nsteps:
                checkpoint.save(fingerprint, optimizer, atoms, trajectory, frames)

    converged = None
    if calculation == "relaxation":
        options.validate_indices(len(atoms))
        if options.fixed_atoms:
            atoms.set_constraint(FixAtoms(indices=options.fixed_atoms))
        if checkpoint:
            material_input = [1, ase_version, potential, options.model_dump(), atoms.get_chemical_symbols(),
                              initial_geometry, atoms.positions.tolist()]
            fingerprint = sha256(json.dumps(material_input, sort_keys=True).encode("utf-8")).hexdigest()
            snapshot = checkpoint.load(fingerprint)
            if snapshot:
                atoms.set_cell(snapshot["cell"], apply_constraint=False)
                atoms.set_positions(snapshot["positions"], apply_constraint=False)
                trajectory, frames = snapshot["trajectory"], snapshot["frames"]
                resumed_from_step = snapshot["step"]
        optimizer = {"BFGS": BFGS, "FIRE": FIRE}[options.optimizer](
            target, logfile=None, restart=str(checkpoint.restart) if checkpoint else None,
        )
        if resumed_from_step is not None:
            optimizer.nsteps = resumed_from_step
            if "fire" in snapshot:
                optimizer.dt = snapshot["fire"]["dt"]
                optimizer.a = snapshot["fire"]["a"]
                optimizer.Nsteps = snapshot["fire"]["Nsteps"]
        optimizer.attach(record, interval=1)
        converged = bool(optimizer.run(fmax=options.fmax, steps=options.max_steps - optimizer.nsteps))
    else:
        record()

    initial, final = trajectory[0], trajectory[-1]
    return {
        "material": material,
        "calculation": calculation,
        "backend": "ase",
        "potential": potential,
        "method": potential["method"] if calculation == "energy" else (
            f"{potential['method']} / {options.optimizer}" + (" / cubic cell" if options.relax_cell else "")
        ),
        "ase_version": ase_version,
        "initial_structure_sha256": sha256(initial_structure.encode("utf-8")).hexdigest(),
        "atom_count": len(atoms),
        "cell_angstrom": float(atoms.cell.lengths()[0]),
        "initial_cell_angstrom": initial_cell,
        "initial_geometry": initial_geometry,
        "geometry": geometry_metadata(atoms),
        "energy_ev": final["energy_ev"],
        "energy_ev_per_atom": final["energy_ev"] / len(atoms),
        "initial_energy_ev": initial["energy_ev"],
        "max_force_ev_per_angstrom": final["max_force_ev_per_angstrom"],
        "initial_max_force_ev_per_angstrom": initial["max_force_ev_per_angstrom"],
        "force_threshold_ev_per_angstrom": options.fmax if calculation == "relaxation" else None,
        "steps": final["step"],
        "converged": converged,
        "initial_structure_xyz": initial_structure,
        "structure_xyz": structure_xyz(atoms),
        "trajectory": trajectory,
        "optimization": options.model_dump() if calculation == "relaxation" else None,
        "frames": frames,
        "resumed_from_step": resumed_from_step,
    }


def calculate_aluminum(calculation: str, checkpoint: OptimizationCheckpoint | None = None) -> dict:
    atoms = bulk("Al", "fcc", a=4.05, cubic=True)
    atoms.positions[0] += [0.12, -0.06, 0.04]
    return calculate(atoms, calculation, material="aluminum", checkpoint=checkpoint)


def fit_volume_scan(points: list[dict]) -> dict:
    valid = [point for point in points if point["energy_ev"] is not None]
    failure = {"model": "Birch–Murnaghan", "fit": None}
    if len(valid) < 5:
        return {**failure, "reason": "insufficient_points"}
    volumes = [point["volume_angstrom3"] for point in valid]
    energies = [point["energy_ev"] for point in valid]
    if not min(energies[0], energies[-1]) > min(energies):
        return {**failure, "reason": "minimum_outside_scan"}
    eos = EquationOfState(volumes, energies, eos="birchmurnaghan")
    try:
        with catch_warnings():
            simplefilter("error", OptimizeWarning)
            volume, energy, modulus = (float(value) for value in eos.fit(warn=False))
    except (OptimizeWarning, ValueError, RuntimeError, FloatingPointError):
        return {**failure, "reason": "fit_failed"}
    if not all(isfinite(value) for value in (volume, energy, modulus)) or modulus <= 0:
        return {**failure, "reason": "fit_failed"}
    if not volumes[0] < volume < volumes[-1]:
        return {**failure, "reason": "minimum_outside_scan"}
    errors = eos.func(eos.v, *eos.eos_parameters) - eos.e
    rmse = float((errors @ errors / len(valid)) ** 0.5)
    if not isfinite(rmse):
        return {**failure, "reason": "fit_failed"}
    return {"model": "Birch–Murnaghan", "fit": {
        "volume_angstrom3": volume,
        "lattice_angstrom": volume ** (1 / 3),
        "energy_ev": energy,
        "bulk_modulus_gpa": modulus / units.GPa,
        "rmse_ev": rmse,
    }}


def scan_volume(atoms, *, material: str, potential: dict | None = None) -> dict:
    require_periodic_cubic(atoms)
    potential = potential or DEFAULT_POTENTIAL
    calculator = calculator_for(potential)
    points = []
    best_structure = None
    best_geometry = None
    best = None
    min_distance = minimum_distance(atoms)
    for scale in VOLUME_SCALES:
        sample = atoms.copy()
        length_scale = scale ** (1 / 3)
        sample.set_cell(atoms.cell * length_scale, scale_atoms=True)
        point = {"volume_scale": scale, "volume_angstrom3": sample.get_volume(),
                 "lattice_angstrom": float(sample.cell.lengths()[0]), "energy_ev": None}
        if not 2.5 <= point["lattice_angstrom"] <= 35 or (min_distance is not None and min_distance * length_scale < 0.8):
            points.append({**point, "error": "outside_structure_limits"})
            continue
        sample.calc = calculator
        try:
            energy = float(sample.get_potential_energy())
            if isfinite(energy):
                point["energy_ev"] = energy
            else:
                point["error"] = "nonfinite_energy"
        except (CalculationFailed, FloatingPointError):
            point["error"] = "calculation_failed"
        points.append(point)
        if point["energy_ev"] is not None and (best is None or energy < best["energy_ev"]):
            best, best_structure = point, structure_xyz(sample)
            best_geometry = geometry_metadata(sample)
    initial = structure_xyz(atoms)
    return {
        "material": material, "calculation": "eos", "backend": "ase",
        "method": potential["method"] + " / Birch–Murnaghan", "potential": potential,
        "ase_version": ase_version, "atom_count": len(atoms),
        "initial_structure_xyz": initial, "initial_structure_sha256": sha256(initial.encode("utf-8")).hexdigest(),
        "structure_xyz": best_structure, "cell_angstrom": best["lattice_angstrom"] if best else None,
        "initial_cell_angstrom": float(atoms.cell.lengths()[0]),
        "initial_geometry": geometry_metadata(atoms), "geometry": best_geometry,
        "eos": {**fit_volume_scan(points), "points": points, "best_sample": best},
    }


def simulate_dynamics(atoms, settings: DynamicsSettings, *, material: str, potential: dict | None = None) -> dict:
    from ase.md.langevin import Langevin
    from ase.md.verlet import VelocityVerlet

    if len(atoms) < 2:
        raise ValueError("分子动力学至少需要两个原子")
    potential = potential or DEFAULT_POTENTIAL
    atoms.calc = calculator_for(potential)
    start = atoms.positions.copy()
    masses = atoms.get_masses()
    rng = np.random.default_rng(settings.seed)
    momentum_scale = np.sqrt(masses[:, None] * units.kB * settings.temperature_k)
    atoms.set_momenta(rng.standard_normal((len(atoms), 3)) * momentum_scale)
    timestep = settings.timestep_fs * units.fs
    if settings.ensemble == "nvt":
        integrator = Langevin(atoms, timestep, temperature_K=settings.temperature_k,
                              friction=0.01 / units.fs, fixcm=False, rng=rng, logfile=None)
    else:
        integrator = VelocityVerlet(atoms, timestep, logfile=None)
    geometry = geometry_metadata(atoms)
    length = float(atoms.cell.lengths()[0])
    trajectory = []
    frames = []
    histogram = None
    unwrapped = []
    if atoms.pbc.all():
        rmax = 0.5 / np.linalg.norm(np.linalg.inv(atoms.cell.array), axis=0).max()
        edges = np.linspace(0, rmax, 31)
        pair_indices = np.triu_indices(len(atoms), k=1)
        histogram = np.zeros(len(edges) - 1)

    def record():
        step = integrator.nsteps
        potential = float(atoms.get_potential_energy())
        kinetic = float(atoms.get_kinetic_energy())
        displacement = atoms.positions - start
        displacement -= np.average(displacement, axis=0, weights=masses)
        if histogram is not None:
            unwrapped.append(displacement)
        trajectory.append({
            "step": step, "time_fs": step * settings.timestep_fs, "energy_ev": potential,
            "kinetic_energy_ev": kinetic, "total_energy_ev": potential + kinetic,
            "temperature_k": float(atoms.get_temperature()),
            "msd_angstrom2": float(np.mean(np.sum(displacement ** 2, axis=1))),
        })
        snapshot = atoms.copy()
        snapshot.wrap()
        frames.append({"xyz": structure_xyz(snapshot), "cell_angstrom": length, "geometry": geometry,
                       "forces_ev_per_angstrom": atoms.get_forces().tolist()})
        if histogram is not None and step >= (settings.steps + 1) // 2:
            counts, _ = np.histogram(atoms.get_all_distances(mic=True)[pair_indices], bins=edges)
            histogram[:] += counts

    integrator.attach(record, interval=1)
    integrator.run(settings.steps)
    first, last = trajectory[0], trajectory[-1]
    total_drift = max(abs(point["total_energy_ev"] - first["total_energy_ev"]) for point in trajectory)
    rdf = None
    lag_msd = None
    if histogram is not None:
        frame_count = settings.steps // 2 + 1
        shell_volumes = (4 * np.pi / 3) * np.diff(edges ** 3)
        expected = frame_count * len(pair_indices[0]) * shell_volumes / atoms.get_volume()
        rdf = {"radius_angstrom": ((edges[:-1] + edges[1:]) / 2).tolist(),
               "g": (histogram / expected).tolist(), "sampled_frames": frame_count}
        positions = np.array(unwrapped)
        lag_msd = []
        for lag in range(1, settings.steps // 2 + 1):
            differences = positions[lag:] - positions[:-lag]
            lag_msd.append({"time_fs": lag * settings.timestep_fs,
                            "msd_angstrom2": float(np.mean(np.sum(differences ** 2, axis=-1)))})
    initial_xyz = frames[0]["xyz"]
    return {
        "material": material, "calculation": "md", "backend": "ase",
        "method": potential["method"] + " / " + ("Langevin" if settings.ensemble == "nvt" else "Velocity Verlet"),
        "potential": potential,
        "ase_version": ase_version, "atom_count": len(atoms), "cell_angstrom": length,
        "initial_cell_angstrom": length, "initial_geometry": geometry, "geometry": geometry,
        "initial_structure_xyz": initial_xyz, "initial_structure_sha256": sha256(initial_xyz.encode()).hexdigest(),
        "structure_xyz": frames[-1]["xyz"], "energy_ev": last["energy_ev"],
        "dynamics": settings.model_dump(), "trajectory": trajectory, "frames": frames, "rdf": rdf, "lag_msd": lag_msd,
        "max_total_energy_drift_ev_per_atom": total_drift / len(atoms) if settings.ensemble == "nve" else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("calculation", choices=["energy", "relaxation", "eos", "md", "elastic", "vibrations"])
    parser.add_argument("--structure", action="store_true")
    parser.add_argument("--checkpoint-db", type=Path)
    parser.add_argument("--task-id")
    parser.add_argument("--lease-token")
    args = parser.parse_args()
    if args.calculation not in {"energy", "relaxation"} and not args.structure:
        parser.error("This calculation requires an explicit structure")
    checkpoint_args = (args.checkpoint_db, args.task_id, args.lease_token)
    if any(checkpoint_args) and (not all(checkpoint_args) or args.calculation != "relaxation"):
        parser.error("Checkpointing requires all three lease arguments and relaxation")
    with ExitStack() as stack:
        checkpoint = None
        if args.checkpoint_db:
            directory = stack.enter_context(TemporaryDirectory(dir=args.checkpoint_db.parent))
            checkpoint = OptimizationCheckpoint(args.checkpoint_db, args.task_id, args.lease_token,
                                                Path(directory) / "optimizer.json")
        try:
            with redirect_stdout(sys.stderr):
                result = run_calculation(args, parser, checkpoint)
        except PotentialConfigurationError as error:
            parser.exit(3, f"{error}\n")
        except CheckpointMismatch as error:
            parser.error(str(error))
    print(json.dumps(result, allow_nan=False))


def run_calculation(args, parser, checkpoint: OptimizationCheckpoint | None) -> dict:
    if args.structure:
        try:
            data = json.load(sys.stdin)
            if "derived_xyz" in data:
                atoms = parse_structure(data["derived_xyz"], format="extxyz")
            else:
                atoms = parse_structure(data["xyz"], data.get("cell"), format=data.get("format", "xyz"),
                                        lattice=data.get("lattice"), pbc=data.get("pbc"),
                                        occupancy=data.get("occupancy", "reject"))
            optimization = OptimizationSettings.model_validate(data["optimization"]) if "optimization" in data else None
            dynamics = DynamicsSettings.model_validate(data.get("dynamics", {})) if args.calculation == "md" else None
            if args.calculation == "eos" or (optimization and optimization.relax_cell):
                require_periodic_cubic(atoms)
            if optimization:
                optimization.validate_indices(len(atoms))
            if dynamics and len(atoms) < 2:
                raise ValueError("分子动力学至少需要两个原子")
            if args.calculation in PROPERTY_AMPLITUDES:
                validate_property_structure(atoms, args.calculation)
                amplitude = float(data.get("amplitude", PROPERTY_AMPLITUDES[args.calculation]))
        except (KeyError, TypeError, ValueError) as error:
            parser.error(str(error))
        material = atoms.get_chemical_formula()
        potential = data.get("potential")
        if args.calculation == "eos":
            return scan_volume(atoms, material=material, potential=potential)
        if args.calculation == "md":
            return simulate_dynamics(atoms, dynamics, material=material, potential=potential)
        if args.calculation in PROPERTY_AMPLITUDES:
            result = calculate(atoms, "energy", material=material, potential=potential)
            result.update(calculation=args.calculation, property=evaluate_property(atoms, args.calculation, amplitude))
            return result
        return calculate(atoms, args.calculation, material=material, potential=potential,
                         optimization=optimization, checkpoint=checkpoint)
    return calculate_aluminum(args.calculation, checkpoint)


if __name__ == "__main__":
    main()
