from copy import deepcopy
from io import StringIO
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from ase import units
from ase.build import bulk
from ase.calculators.emt import EMT
from ase.io import read

from materials_agent import calculator
from materials_agent.calculator import calculate, scan_volume, simulate_dynamics, structure_xyz
from materials_agent.properties import fit_diffusion
from materials_agent.scientific_evaluation import ENERGY, FORCE, compare_science, evaluate_science
from materials_agent.screening import candidates
from materials_agent.structures import DynamicsSettings, OptimizationSettings


def displaced_copper():
    atoms = bulk("Cu", "fcc", a=3.61, cubic=True)
    atoms.positions[0] += [0.12, 0.04, 0.06]
    return atoms


def test_calculator_json_output_stays_separate_from_plugin_diagnostics(monkeypatch, capsys):
    def noisy_calculator(*args):
        print("Optional acceleration is unavailable")
        return {"energy_ev": -1.0}

    monkeypatch.setattr(calculator, "run_calculation", noisy_calculator)
    monkeypatch.setattr(sys, "argv", ["materials_agent.calculator", "energy"])
    calculator.main()
    captured = capsys.readouterr()
    assert json.loads(captured.out) == {"energy_ev": -1.0}
    assert captured.err.strip() == "Optional acceleration is unavailable"


def test_strain_screen_candidates_are_independent_and_deduplicated():
    xyz = structure_xyz(displaced_copper())
    series = candidates(xyz, [-6, 0, 0, 6])
    assert [row["percent"] for row in series] == [-6, 0, 6]
    assert series == [candidates(xyz, [percent])[0] for percent in (-6, 0, 6)]


def test_emt_periodic_energy_and_forces_are_translation_and_permutation_invariant():
    atoms = displaced_copper()
    reference = calculate(atoms.copy(), "relaxation", material="Cu4")
    order = [2, 0, 3, 1]
    translated = atoms[order]
    translated.translate([3.5, -2.0, 8.5])
    translated.wrap()
    modified = calculate(translated, "relaxation", material="Cu4")
    assert modified["initial_energy_ev"] == pytest.approx(reference["initial_energy_ev"], abs=1e-10, rel=0)
    forces = np.asarray(reference["frames"][0]["forces_ev_per_angstrom"])[order]
    assert modified["frames"][0]["forces_ev_per_angstrom"] == pytest.approx(forces, abs=1e-9, rel=0)


def test_reported_emt_cartesian_force_matches_central_energy_difference():
    atoms = displaced_copper()
    epsilon = 1e-4

    def displaced_energy(dx):
        shifted = atoms.copy()
        shifted.positions[0, 0] += dx
        return calculate(shifted, "energy", material="Cu4")["energy_ev"]

    optimized = calculate(atoms.copy(), "relaxation", material="Cu4")
    force = optimized["frames"][0]["forces_ev_per_angstrom"][0][0]
    derivative = (displaced_energy(epsilon) - displaced_energy(-epsilon)) / (2 * epsilon)
    assert force == pytest.approx(-derivative, abs=1e-6, rel=0)


def test_cubic_relaxation_pressure_and_eos_modulus_have_consistent_units():
    atoms = bulk("Cu", "fcc", a=3.61, cubic=True)
    relaxed = calculate(atoms.copy(), "relaxation", material="Cu4",
                        optimization=OptimizationSettings(relax_cell=True, fmax=0.001))
    assert relaxed["converged"]
    final = read(StringIO(relaxed["structure_xyz"]), format="extxyz")
    volume = final.get_volume()
    delta = volume * 0.001

    def energy_at(displacement):
        sample = final.copy()
        sample.set_cell(final.cell * ((volume + displacement) / volume) ** (1 / 3), scale_atoms=True)
        sample.calc = EMT()
        return sample.get_potential_energy()

    low, center, high = (energy_at(offset) for offset in (-delta, 0, delta))
    pressure = -(high - low) / (2 * delta) / units.GPa
    modulus = volume * (high - 2 * center + low) / delta ** 2 / units.GPa
    fit = scan_volume(atoms, material="Cu4")["eos"]["fit"]
    assert relaxed["trajectory"][-1]["pressure_gpa"] == pytest.approx(pressure, abs=0.002)
    assert fit["bulk_modulus_gpa"] == pytest.approx(modulus, rel=0.002)


def test_nvt_seed_controls_initialization_and_thermostat():
    atoms = bulk("Cu", "fcc", a=3.59, cubic=True)
    options = DynamicsSettings(ensemble="nvt", temperature_k=250, steps=12, seed=5)
    first = simulate_dynamics(atoms.copy(), options, material="Cu4")
    repeated = simulate_dynamics(atoms.copy(), options, material="Cu4")
    alternate = simulate_dynamics(atoms.copy(), options.model_copy(update={"seed": 6}), material="Cu4")
    assert "Langevin" in first["method"]
    assert first["trajectory"] == repeated["trajectory"]
    assert first["structure_xyz"] == repeated["structure_xyz"]
    assert first["trajectory"][-1]["temperature_k"] != alternate["trajectory"][-1]["temperature_k"]
    assert first["max_total_energy_drift_ev_per_atom"] is None
    frame = first["frames"][-1]
    saved = read(StringIO(frame["xyz"]), format="extxyz")
    saved.calc = EMT()
    np.testing.assert_allclose(frame["forces_ev_per_angstrom"], saved.get_forces(), atol=1e-6)


def test_diffusion_fit_checks_units_and_rejects_ballistic_window():
    times = range(1, 26)
    linear = [{"time_fs": time, "msd_angstrom2": 0.06 * time} for time in times]
    estimate = fit_diffusion(linear, 1, 25)
    assert estimate["r_squared"] == pytest.approx(1)
    assert estimate["diffusion_m2_per_s"] == pytest.approx(1e-7)
    ballistic = [{"time_fs": time, "msd_angstrom2": 0.001 * time ** 2} for time in times]
    assert fit_diffusion(ballistic, 1, 25)["diffusion_m2_per_s"] is None
    with pytest.raises(ValueError):
        fit_diffusion(linear, 1, 4)


def test_numerical_version_comparison_localizes_energy_and_force_drift():
    fixtures = Path(__file__).parents[1] / "evals"
    fixture = fixtures / "scientific_references.json"
    reference = evaluate_science(json.loads(fixture.read_text(encoding="utf-8")))
    assert reference["passed"]
    pinned = json.loads((fixtures / "scientific_baseline.json").read_text(encoding="utf-8"))
    assert compare_science(pinned, reference)["passed"]
    current = deepcopy(reference)
    current["cases"][0][ENERGY] += 0.002
    current["cases"][-1][FORCE][1][2] = 0.001
    comparison = compare_science(reference, current)
    assert comparison["passed"] is False
    assert comparison["methods"]["emt"][ENERGY]["max_absolute"] == pytest.approx(0.002)
    assert comparison["methods"]["morse"][FORCE]["samples"] == 30
    assert len(comparison["anomalies"]) == 2
    energy, force = comparison["anomalies"]
    assert energy["case"] == "emt-cu-distorted" and "Lattice=" in energy["structure_xyz"]
    assert (force["case"], force["atom_index"], force["axis"]) == ("morse-cu-dimer", 1, "z")
    assert energy["tolerance"] != force["tolerance"]
