import json

import h5py
import numpy as np
import pytest
from scipy.constants import e, hbar
from scipy.linalg import block_diag

from materials_agent.tight_binding import TightBinding


def write_basis(path, orbitals, index_base=0):
    path.write_text(json.dumps({"cell_angstrom": [[1, 0, 0], [0, 1, 0], [0, 0, 5]],
                                "atoms": [{"element": "Si", "orbitals": labels} for labels in orbitals],
                                "index_base": index_base}), encoding="utf-8")


def write_blocks(path, blocks):
    with h5py.File(path, "w") as output:
        frame = output.create_group("0")
        for name, matrix in blocks.items():
            frame[name] = matrix


def test_deeptb_nonorthogonal_bands_match_analytic_reference(tmp_path):
    basis, h, s = [tmp_path / name for name in ("basis.json", "hamiltonians.h5", "overlaps.h5")]
    write_basis(basis, [["s"], ["s"]], index_base=1)
    hopping = {"1_2_0_0_0": [[1.0]], "1_2_-1_0_0": [[1.0]]}
    write_blocks(h, hopping)
    write_blocks(s, {"1_1_0_0_0": [[1.0]], "2_2_0_0_0": [[1.0]],
                     **{name: [[0.1]] for name in hopping}})
    model = TightBinding.read(basis, h, s)
    k = np.column_stack((np.linspace(0., 0.5, 11), np.zeros((11, 2))))
    coupling = 2 * np.cos(np.pi * k[:, 0])
    reference = np.column_stack((-coupling / (1 - 0.1 * coupling), coupling / (1 + 0.1 * coupling)))
    report = model.bands(k, reference)
    assert report["reference"]["max_abs_error_ev"] < 1e-12
    assert report["distance_inverse_angstrom"][-1] == pytest.approx(np.pi)
    assert set(report["input_sha256"]) == {"basis", "hamiltonian", "overlap"}
    with pytest.raises(ValueError, match="orthonormal"):
        model.orbital_hall(np.eye(2), 0, 1e-4, [(8, 8, 1)])
    with h5py.File(h, "a") as data:
        data["0"]["2_1_0_0_0"] = [[2.0]]
    with pytest.raises(ValueError, match="Non-Hermitian"):
        TightBinding.read(basis, h)


def test_orbital_hall_converges_for_two_time_reversed_orbital_sectors(tmp_path):
    basis, h = tmp_path / "basis.json", tmp_path / "hamiltonians.h5"
    write_basis(basis, [["plus-1", "plus-2", "minus-1", "minus-2"]])
    x = np.array([[0, 1], [1, 0]])
    y = np.array([[0, -1j], [1j, 0]])
    z = np.diag([1, -1])
    blocks = {"0_0_0_0_0": block_diag(-z, -z)}
    for name, pauli in (("0_0_1_0_0", x), ("0_0_0_1_0", y)):
        forward = (z - 1j * pauli) / 2
        blocks[name] = block_diag(forward, forward.conj())
    write_blocks(h, blocks)
    model = TightBinding.read(basis, h)
    operator = np.diag([1, 1, -1, -1])
    grid = [(8, 8, 1), (16, 16, 1), (32, 32, 1)]
    values = model.orbital_hall(operator, 0, 1e-6, grid)["readings"]
    expected = 2 / (2 * np.pi * 5) * e ** 2 / hbar * 1e8
    assert values[-1]["conductivity"] == pytest.approx(expected, rel=2e-7)
    assert abs(values[-1]["change_from_previous"]) < abs(values[1]["change_from_previous"])
    cancelled = model.orbital_hall(np.eye(4), 0, 1e-6, [grid[0]])["readings"][0]["conductivity"]
    assert cancelled == pytest.approx(0, abs=1e-10)
