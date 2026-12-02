"""Versioned numerical regression for the supported local copper and aluminum fixtures."""

from hashlib import sha256
from importlib.metadata import version
import json
from math import ceil, isfinite
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.build import bulk

from .calculator import calculate, energy_reading, structure_xyz
from .potentials import potential_settings
from .structures import OptimizationSettings

ENERGY = "energy_ev_per_atom"
FORCE = "forces_ev_per_angstrom"
TOLERANCES = {
    "emt": {ENERGY: 1e-8, FORCE: 1e-7, "force_difference": 1e-6},
    "morse": {ENERGY: 2e-8, FORCE: 2e-7, "force_difference": 2e-6},
}
GEOMETRIES = (
    ("emt-cu-distorted", "emt", "Cu", 3.61, [0.12, 0.04, 0.06]),
    ("emt-al-distorted", "emt", "Al", 4.05, [0.04, 0.08, 0.03]),
    ("emt-cu-expanded", "emt", "Cu", 3.75, [0.03, -0.08, 0.02]),
    ("morse-cu-distorted", "morse", "Cu", 3.61, [0.12, 0.04, 0.06]),
    ("morse-cu-expanded", "morse", "Cu", 3.75, [0.03, -0.08, 0.02]),
)


def fixtures():
    for name, method, element, length, offset in GEOMETRIES:
        atoms = bulk(element, "fcc", a=length, cubic=True)
        atoms.positions[0] += offset
        yield name, method, atoms
    yield "morse-cu-dimer", "morse", Atoms("Cu2", positions=[[0, 0, 0], [2.866, 0, 0]], cell=[12] * 3)


def finite_value(value: float | None) -> float | None:
    return float(value) if value is not None and isfinite(value) else None


def check(name: str, measured: float | None, expected: float | None, tolerance: float) -> dict:
    measured, expected = finite_value(measured), finite_value(expected)
    error = finite_value(abs(measured - expected)) if measured is not None and expected is not None else None
    return {"check": name, "measured": measured, "expected": expected,
            "absolute_error": error, "tolerance": tolerance, "passed": error is not None and error <= tolerance}


def structure_record(name, method, atoms):
    xyz = structure_xyz(atoms)
    return {"case": name, "method": method, "formula": atoms.get_chemical_formula(), "structure_xyz": xyz,
            "structure_sha256": sha256(xyz.encode()).hexdigest()}


def evaluate_case(name, method, atoms, reference):
    formula = atoms.get_chemical_formula()
    potential = potential_settings(method, atoms.get_chemical_symbols(), "relaxation")
    settings = OptimizationSettings(max_steps=1)
    tolerance = TOLERANCES[method]

    def initial_sample(structure):
        data = calculate(structure.copy(), "relaxation", material=formula, optimization=settings, potential=potential)
        return data["initial_energy_ev"] / len(structure), np.array(data["frames"][0][FORCE])

    energy, forces = initial_sample(atoms)
    order = np.arange(len(atoms))[::-1]
    translated = atoms[order]
    translated.translate([3.5, -2.0, 8.5])
    translated.wrap()
    moved_energy, moved_forces = initial_sample(translated)
    dx = 1e-4

    def displaced_energy(offset):
        shifted = atoms.copy()
        shifted.positions[0, 0] += offset
        return calculate(shifted, "energy", material=formula, potential=potential)["energy_ev"]

    difference = (displaced_energy(-dx) - displaced_energy(dx)) / (2 * dx)
    checks = [
        check("translation_permutation_energy", moved_energy, energy, tolerance[ENERGY]),
        check("translation_permutation_force_max", float(np.max(np.abs(moved_forces - forces[order]))), 0, tolerance[FORCE]),
        check("central_difference_force_atom0_x", float(forces[0, 0]), difference, tolerance["force_difference"]),
    ]
    if reference:
        checks.extend([
            check("reference_energy_per_atom", energy, reference[ENERGY], tolerance[ENERGY]),
            check("reference_force_atom0_x", float(forces[0, 0]), reference["force_atom0_x_ev_per_angstrom"], tolerance[FORCE]),
        ])
    return {
        **structure_record(name, method, atoms), "potential": potential,
        "reference": reference, ENERGY: finite_value(energy),
        FORCE: [[finite_value(component) for component in row] for row in forces], "checks": checks,
        "passed": all(item["passed"] for item in checks),
    }


def evaluate_science(references: dict) -> dict:
    cases = []
    for name, method, atoms in fixtures():
        reference = references.get(name)
        try:
            cases.append(evaluate_case(name, method, atoms, reference))
        except (ArithmeticError, ValueError, RuntimeError) as error:
            cases.append({**structure_record(name, method, atoms), "reference": reference, "passed": False,
                          "error": f"{type(error).__name__}: {error}"})
    if set(references) != {case["case"] for case in cases if case["reference"]}:
        raise ValueError("Reference case IDs do not match the numerical fixtures")
    conversions = [
        check("cell_energy_to_energy_per_atom", energy_reading(4, 4, "eV/atom")["value"], 1, 1e-12),
        check("cell_energy_to_mev_per_atom", energy_reading(4, 4, "meV/atom")["value"], 1000, 1e-9),
        check("cell_energy_to_kj_per_mol", energy_reading(4, 4, "kJ/mol")["value"],
              1.602176634e-19 * 6.02214076e23 / 1000, 2e-6),
    ]
    return {
        "format": 1, "versions": {name: version(name) for name in ("ase", "numpy", "scipy")},
        "tolerances": TOLERANCES, "conversions": conversions,
        "conversion_reference": "https://www.bipm.org/en/measurement-units/",
        "passed": all(item["passed"] for item in [*cases, *conversions]), "cases": cases,
    }


def error_distribution(errors: list[float]) -> dict:
    ordered = sorted(errors)
    return {
        "samples": len(ordered),
        "p50_absolute": ordered[ceil(len(ordered) * 0.5) - 1] if ordered else None,
        "p95_absolute": ordered[ceil(len(ordered) * 0.95) - 1] if ordered else None,
        "max_absolute": ordered[-1] if ordered else None,
    }


def compare_science(reference: dict, current: dict) -> dict:
    if reference.get("format") != 1 or current.get("format") != 1:
        raise ValueError("Unsupported scientific report format")
    previous_cases = {case["case"]: case for case in reference["cases"]}
    samples = {method: {ENERGY: [], FORCE: []} for method in TOLERANCES}
    anomalies = []
    for case in current["cases"]:
        old = previous_cases.pop(case["case"], None)
        tag = {"case": case["case"], "method": case["method"], "structure_sha256": case["structure_sha256"],
               "structure_xyz": case["structure_xyz"]}
        if "error" in case or (old and "error" in old):
            anomalies.append({**tag, "reason": "calculation_failed", "error": case.get("error") or old["error"]})
            continue
        if (not old or old["structure_sha256"] != case["structure_sha256"] or old["method"] != case["method"]
                or np.shape(old[FORCE]) != np.shape(case[FORCE])):
            anomalies.append({**tag, "reason": "input_or_sample_shape_changed"})
            continue
        failed_checks = [item for item in case["checks"] if not item["passed"]]
        if failed_checks:
            anomalies.append({**tag, "reason": "physical_check_failed", "checks": failed_checks})
        method = case["method"]
        comparisons = [(ENERGY, None, old[ENERGY], case[ENERGY])]
        comparisons.extend((FORCE, (atom, axis), expected, value)
                           for atom, (old_row, row) in enumerate(zip(old[FORCE], case[FORCE], strict=True))
                           for axis, (expected, value) in enumerate(zip(old_row, row, strict=True)))
        for field, component, expected, measured in comparisons:
            result = check(field, measured, expected, TOLERANCES[method][field])
            if result["absolute_error"] is not None:
                samples[method][field].append(result["absolute_error"])
            if not result["passed"]:
                extra = {"atom_index": component[0], "axis": "xyz"[component[1]]} if component else {}
                anomalies.append({**tag, **extra, **result})
    anomalies.extend({"case": name, "reason": "missing_current_case"} for name in sorted(previous_cases))
    return {
        "reference_versions": reference["versions"], "current_versions": current["versions"],
        "methods": {method: {field: error_distribution(values) for field, values in metrics.items()}
                    for method, metrics in samples.items()},
        "anomalies": anomalies, "passed": reference["passed"] and current["passed"] and not anomalies,
    }


def run_science_evaluation(references: Path, output: Path, baseline: Path | None) -> bool:
    report = evaluate_science(json.loads(references.read_text(encoding="utf-8")))
    if baseline is not None:
        previous = json.loads(baseline.read_text(encoding="utf-8"))
        report["comparison"] = compare_science(previous, report)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    passed = report["passed"] and report.get("comparison", {}).get("passed", True)
    print(f"Scientific cases {sum(case['passed'] for case in report['cases'])}/{len(report['cases'])} · report {output}")
    return passed
