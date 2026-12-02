"""Bands and fixed-operator orbital Hall response from DeePTB real-space blocks."""

import re
from dataclasses import dataclass
from hashlib import file_digest, sha256
from itertools import product
from math import fsum, isfinite, prod
from pathlib import Path
from typing import Literal

import h5py
import numpy as np
from pydantic import BaseModel, Field, FiniteFloat
from scipy.constants import e, hbar
from scipy.linalg import eigh

Vector = tuple[FiniteFloat, FiniteFloat, FiniteFloat]
MAX_FILE_BYTES = 100_000_000
MAX_ORBITALS = 384
MAX_TRANSLATIONS = 128
BLOCK = re.compile(r"([0-9]{1,3})_([0-9]{1,3})_(-?[0-9]{1,2})_(-?[0-9]{1,2})_(-?[0-9]{1,2})")


class AtomBasis(BaseModel):
    element: str = Field(pattern=r"^[A-Z][a-z]?$")
    orbitals: list[str] = Field(min_length=1, max_length=32)


class DeeptbBasis(BaseModel):
    cell_angstrom: tuple[Vector, Vector, Vector]
    atoms: list[AtomBasis] = Field(min_length=1, max_length=128)
    index_base: Literal[0, 1]
    frame: int = Field(default=0, ge=0, le=10_000)


def matrix_file(path: Path, basis: DeeptbBasis) -> dict:
    if path.stat().st_size > MAX_FILE_BYTES:
        raise ValueError("Hamiltonian or overlap file exceeds 100 MB")
    sizes = [len(atom.orbitals) for atom in basis.atoms]
    blocks = {}
    with h5py.File(path, "r") as source:
        frame = str(basis.frame)
        if not isinstance(source.get(frame, getlink=True), h5py.HardLink) or not isinstance(source[frame], h5py.Group):
            raise ValueError(f"Missing DeePTB frame group {frame}")
        group = source[frame]
        for name in group:
            match = BLOCK.fullmatch(name)
            if not match or not isinstance(group.get(name, getlink=True), h5py.HardLink):
                raise ValueError(f"Invalid DeePTB block {name}")
            i, j, x, y, z = map(int, match.groups())
            i, j = i - basis.index_base, j - basis.index_base
            data = group[name]
            if (not 0 <= i < len(sizes) or not 0 <= j < len(sizes) or not isinstance(data, h5py.Dataset)
                    or data.shape != (sizes[i], sizes[j]) or data.dtype.kind not in "fiuc"
                    or data.is_virtual or data.external):
                raise ValueError(f"Block {name} does not match the stated basis")
            block = data[()].astype(np.complex128)
            key = i, j, x, y, z
            if key in blocks or not np.isfinite(block).all():
                raise ValueError(f"Non-finite or duplicate DeePTB block {name}")
            blocks[key] = block
    if not blocks:
        raise ValueError("The DeePTB frame is empty")
    shifts = {key[2:] for key in blocks}
    shifts |= {tuple(-component for component in shift) for shift in shifts}
    width = sum(sizes)
    if len(shifts) > MAX_TRANSLATIONS or width * width * len(shifts) > 6_000_000:
        raise ValueError("Hamiltonian or overlap exceeds the dense solver limit")
    offsets = np.r_[0, np.cumsum(sizes)]
    matrices = {shift: np.zeros((width, width), dtype=np.complex128) for shift in sorted(shifts)}
    for (i, j, x, y, z), block in blocks.items():
        reverse = blocks.get((j, i, -x, -y, -z))
        if reverse is not None and not np.allclose(block, reverse.conj().T, rtol=0, atol=1e-7):
            raise ValueError(f"Non-Hermitian blocks at {(i, j, x, y, z)}")
        row, col = slice(offsets[i], offsets[i + 1]), slice(offsets[j], offsets[j + 1])
        matrices[x, y, z][row, col] = block if reverse is None else (block + reverse.conj().T) / 2
        if reverse is None:
            matrices[-x, -y, -z][col, row] = block.conj().T
    return matrices


@dataclass
class TightBinding:
    basis: DeeptbBasis
    cell: np.ndarray
    shifts: np.ndarray
    hamiltonian: np.ndarray
    overlap: np.ndarray | None
    input_sha256: dict[str, str]

    @classmethod
    def read(cls, basis_file: Path, hamiltonian: Path, overlap: Path | None = None):
        if basis_file.stat().st_size > 64_000:
            raise ValueError("Basis file exceeds 64 KB")
        basis = DeeptbBasis.model_validate_json(basis_file.read_text(encoding="utf-8"))
        width = sum(len(atom.orbitals) for atom in basis.atoms)
        cell = np.asarray(basis.cell_angstrom)
        if width > MAX_ORBITALS or np.max(np.abs(cell)) > 10_000 or abs(np.linalg.det(cell)) < 1e-8:
            raise ValueError("Invalid unit cell or too many orbitals")
        h = matrix_file(hamiltonian, basis)
        s = matrix_file(overlap, basis) if overlap else None
        shifts = sorted(set(h) | set(s or {}))
        if width * width * len(shifts) > 6_000_000:
            raise ValueError("Combined Hamiltonian and overlap exceed the dense solver limit")
        zero = np.zeros((width, width), dtype=np.complex128)
        hashes = {}
        for key, path in (("basis", basis_file), ("hamiltonian", hamiltonian), ("overlap", overlap)):
            if path is not None:
                with path.open("rb") as source:
                    hashes[key] = file_digest(source, "sha256").hexdigest()
        return cls(basis, cell, np.asarray(shifts), np.stack([h.get(shift, zero) for shift in shifts]),
                   np.stack([s.get(shift, zero) for shift in shifts]) if s is not None else None, hashes)

    def phase(self, k):
        return np.exp(2j * np.pi * (self.shifts @ k))

    def metadata(self):
        return {"format": "DeePTB", "basis": self.basis.model_dump(mode="json"), "energy_unit": "eV",
                "translations": self.shifts.tolist(), "overlap": self.overlap is not None,
                "bloch_phase": "exp(+2πi k_fractional·R)", "input_sha256": self.input_sha256}

    def bands(self, points: np.ndarray, reference: np.ndarray | None = None) -> dict:
        if (points.ndim != 2 or not 0 < points.shape[0] <= 1024 or points.shape[1] != 3
                or not np.isrealobj(points) or not np.isfinite(points).all()):
            raise ValueError("Provide 1–1024 finite fractional k-points")
        values = []
        for k in points:
            phase = self.phase(k)
            h = np.einsum("r,rij->ij", phase, self.hamiltonian)
            s = np.einsum("r,rij->ij", phase, self.overlap) if self.overlap is not None else None
            try:
                values.append(eigh(h, s, eigvals_only=True))
            except np.linalg.LinAlgError as error:
                raise ValueError(f"Overlap is not positive definite at {k.tolist()}") from error
        energy = np.asarray(values)
        cartesian = points @ (2 * np.pi * np.linalg.inv(self.cell).T)
        distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(cartesian, axis=0), axis=1))]
        report = {**self.metadata(), "k_points": points.tolist(), "distance_inverse_angstrom": distance.tolist(),
                  "energies_ev": energy.tolist()}
        if reference is not None:
            if reference.shape != energy.shape or not np.isrealobj(reference) or not np.isfinite(reference).all():
                raise ValueError("Reference bands must match the calculated k-point and band dimensions")
            differences = energy - reference
            report["reference"] = {"max_abs_error_ev": float(np.max(np.abs(differences))),
                                   "rms_error_ev": float(np.sqrt(np.mean(differences ** 2)))}
        return report

    def orbital_hall(self, operator: np.ndarray, fermi_ev: float, eta_ev: float,
                     grids: list[tuple[int, int, int]], axes: str = "xy") -> dict:
        if self.overlap is not None:
            raise ValueError("Fixed-operator OHC requires an orthonormal model without an overlap file")
        width = self.hamiltonian.shape[1]
        if (operator.shape != (width, width) or not np.isfinite(operator).all()
                or not np.allclose(operator, operator.conj().T, atol=1e-9, rtol=0)):
            raise ValueError("Provide a finite Hermitian L/ℏ matrix in the stated orbital order")
        if width > 64 or not isfinite(fermi_ev) or not isfinite(eta_ev) or not 1e-8 <= eta_ev <= 1:
            raise ValueError("OHC requires up to 64 orbitals, finite Fermi energy and eta in [1e-8, 1] eV")
        if (len(axes) != 2 or axes[0] == axes[1] or any(axis not in "xyz" for axis in axes)
                or not 1 <= len(grids) <= 5 or any(len(grid) != 3 or min(grid) < 1 for grid in grids)
                or sum(prod(grid) for grid in grids) > 20_000):
            raise ValueError("Provide distinct Cartesian axes and up to five grids totaling at most 20000 points")
        directions = ["xyz".index(axis) for axis in axes]
        lattice_shifts = (self.shifts @ self.cell)[:, directions]
        volume = abs(np.linalg.det(self.cell))

        def curvature(k):
            phase = self.phase(k)
            h = np.einsum("r,rij->ij", phase, self.hamiltonian)
            dx, dy = np.einsum("r,ra,rij->aij", 1j * phase, lattice_shifts, self.hamiltonian)
            eigenvalues, states = eigh(h)
            filled = eigenvalues < fermi_ev
            occupied, empty = states[:, filled], states[:, ~filled]
            current = (operator @ dx + dx @ operator) / 2
            first = occupied.conj().T @ current @ empty
            second = empty.conj().T @ dy @ occupied
            gaps = eigenvalues[filled, None] - eigenvalues[None, ~filled]
            return float(np.sum(-2 * np.imag(first * second.T) / (gaps ** 2 + eta_ev ** 2)))

        readings = []
        previous = None
        for grid in grids:
            points = product(*(np.arange(count) / count for count in grid))
            density = fsum(curvature(point) for point in points) / (prod(grid) * volume)
            conductivity = density * e ** 2 / hbar * 1e8
            readings.append({"grid": list(grid), "conductivity": conductivity,
                             "change_from_previous": None if previous is None else conductivity - previous})
            previous = conductivity
        return {**self.metadata(), "axes": axes, "fermi_ev": fermi_ev, "eta_ev": eta_ev,
                "operator_convention": "fixed L/ℏ; j = {L/ℏ, ∂H/∂k}/2; Berry sign -2 Im",
                "operator_sha256": sha256(np.asarray(operator, dtype="<c16").tobytes()).hexdigest(),
                "conductivity_unit": "(ℏ/e) S/cm", "readings": readings}


def numeric_array(path: Path) -> np.ndarray:
    if path.suffix.casefold() != ".npy" or path.stat().st_size > MAX_FILE_BYTES:
        raise ValueError("Use a numeric .npy file up to 100 MB")
    with path.open("rb") as stream:
        values = np.load(stream, allow_pickle=False)
    if not isinstance(values, np.ndarray) or values.dtype.kind not in "fiuc":
        raise ValueError("Use a numeric .npy array")
    return values
