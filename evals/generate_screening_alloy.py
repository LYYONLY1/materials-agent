"""Generate the fixed Cu–Ni screening dataset with a local MACE model."""

import argparse
from hashlib import file_digest
from importlib.metadata import version
import json
from pathlib import Path

from ase.build import bulk
from ase.calculators.emt import EMT
from mace.calculators import MACECalculator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    seed = bulk("Cu", "fcc", a=3.57, cubic=True).repeat((2, 2, 2))
    for atom in seed:
        if atom.index % 2:
            atom.symbol = "Ni"
    with args.model.open("rb") as weights:
        digest = file_digest(weights, "sha256").hexdigest()
    print(f"ASE {version('ase')} · MACE {version('mace-torch')} · model SHA-256 {digest}")
    low = EMT()
    high = MACECalculator(model_paths=str(args.model), device="cpu")
    energies = []
    for percent in range(-6, 7):
        atoms = seed.copy()
        atoms.set_cell(seed.cell * (1 + percent / 100), scale_atoms=True)
        atoms.calc = low
        low_energy = atoms.get_potential_energy()
        atoms.calc = high
        energies.append({
            "percent": percent,
            "low_energy_ev": float(low_energy),
            "high_energy_ev": float(atoms.get_potential_energy()),
        })
    args.output.write_text(json.dumps(energies, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
