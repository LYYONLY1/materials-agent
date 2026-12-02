import asyncio
import sys
from hashlib import sha256
from io import StringIO
from types import SimpleNamespace

import numpy as np
import pytest
from ase.io.espresso import read_espresso_in, units
from fastapi.testclient import TestClient

from materials_agent.api import create_app
from materials_agent.worker import run_claim


SILICON = "2\nDiamond primitive cell\nSi 0 0 0\nSi 1.3575 1.3575 1.3575"
LATTICE = [[0, 2.715, 2.715], [2.715, 0, 2.715], [2.715, 2.715, 0]]

# A minimal synthetic pw.x text fixture with two printed points and two bands.
OUTPUT = """     Program PWSCF v.7.2 starts
     celldm(1)= 10.000000
     number of atoms/cell = 1
     number of atomic types = 1
     crystal axes: (cart. coord. in units of alat)
               a(1) = ( 1.0000 0.0000 0.0000 )
               a(2) = ( 0.0000 1.0000 0.0000 )
               a(3) = ( 0.0000 0.0000 1.0000 )
     site n.     atom                  positions (alat units)
         1        Si  tau(   1) = ( 0.0000 0.0000 0.0000 )
     number of k points= 2
     cart. coord. in units 2pi/alat
        k(    1) = (   0.0000000   0.0000000   0.0000000), wk =   0.5000000
        k(    2) = (   0.5000000   0.0000000   0.0000000), wk =   0.5000000
     End of band structure calculation

          k = 0.0000 0.0000 0.0000 (1 PWs)   bands (ev):
    -3.00000  2.00000

          k = 0.5000 0.0000 0.0000 (1 PWs)   bands (ev):
    -2.00000  3.00000

     the Fermi energy is     -0.2500 ev
!    total energy = -10.50000000 Ry
     convergence has been achieved in 4 iterations
     JOB DONE.
"""


def test_espresso_deck_round_trips_non_emt_structure(tmp_path):
    request = {
        "xyz": SILICON, "lattice": LATTICE, "pseudopotentials": {"Si": "Si.rel-pbe.UPF"},
        "k_grid": [4, 6, 8], "ecutwfc_ry": 40, "ecutrho_ry": 320,
        "spin": "noncollinear", "soc": True, "fully_relativistic_pseudopotentials": True,
        "smearing_ry": 0.01, "starting_magnetization": {"Si": 0.2},
    }
    with TestClient(create_app(tmp_path, start_worker=False)) as client:
        response = client.post("/api/espresso/input", json=request)
        assert response.status_code == 200, response.text
        assert 'filename="pw.in"' in response.headers["content-disposition"]
        atoms = read_espresso_in(StringIO(response.text))
        assert atoms.get_chemical_symbols() == ["Si", "Si"]
        assert atoms.cell.array == pytest.approx(np.array(LATTICE))
        assert "4 6 8" in response.text
        assert "ecutwfc" in response.text and "40.0" in response.text
        assert "ecutrho" in response.text and "320.0" in response.text
        assert "noncolin" in response.text and "lspinorb" in response.text
        assert "starting_magnetization(1)" in response.text
        for invalid in (
            {"fully_relativistic_pseudopotentials": False},
            {"pseudopotentials": {"Si": "../Si.UPF"}},
            {"pseudopotentials": {"Cu": "Cu.UPF"}},
            {"pbc": [True, True, False]},
        ):
            assert client.post("/api/espresso/input", json={**request, **invalid}).status_code == 422


def test_espresso_output_energy_bands_and_run_status(tmp_path):
    with TestClient(create_app(tmp_path, start_worker=False)) as client:
        response = client.post("/api/espresso/output", json={"output": OUTPUT})
        assert response.status_code == 200, response.text
        parsed = response.json()
        assert parsed["qe_version"] == "7.2"
        assert parsed["electronic_converged"] and parsed["job_done"]
        assert parsed["energy_ev"] == pytest.approx(-10.5 * units["Ry"])
        assert parsed["fermi_ev"] == -0.25
        assert parsed["band_run"]
        assert parsed["bands"][0]["energies_ev"] == [[-3, 2], [-2, 3]]
        assert parsed["k_points"][1]["crystal"] == pytest.approx([0.5, 0, 0])
        assert parsed["k_points"][1]["distance_inverse_angstrom"] == pytest.approx(np.pi / (10 * units["Bohr"]))
        incomplete = OUTPUT.replace("has been achieved", "NOT achieved").replace("JOB DONE.", "")
        response = client.post("/api/espresso/output", json={"output": incomplete})
        assert response.status_code == 200
        assert response.json()["electronic_converged"] is False and not response.json()["job_done"]
        unconverged = incomplete.split("     End of band structure calculation")[0] + "     convergence NOT achieved"
        response = client.post("/api/espresso/output", json={"output": unconverged})
        assert response.status_code == 200
        assert response.json()["electronic_converged"] is False and response.json()["energy_ev"] is None
        assert client.post("/api/espresso/output", json={"output": "broken data"}).status_code == 422


def test_espresso_submission_runs_with_verified_pseudo_and_keeps_failed_output(tmp_path, monkeypatch):
    request = {
        "xyz": SILICON, "lattice": LATTICE, "pseudopotentials": {"Si": "Si.UPF"},
        "ecutwfc_ry": 40, "ecutrho_ry": 320, "approved": True,
    }
    app = create_app(tmp_path, start_worker=False)
    with TestClient(app) as client:
        url = "/api/espresso/jobs"
        monkeypatch.delenv("MATERIALS_QE_PSEUDO_DIR", raising=False)
        assert client.post(url, json={**request, "approved": False}).status_code == 422
        assert client.post(url, json=request).status_code == 503
        monkeypatch.setenv("MATERIALS_QE_PW", sys.executable)
        pseudos = tmp_path / "pseudopotentials"
        pseudos.mkdir()
        monkeypatch.setenv("MATERIALS_QE_PSEUDO_DIR", str(pseudos))
        assert client.post(url, json=request).status_code == 422
        contents = b"local test pseudopotential"
        pseudo = pseudos / "Si.UPF"
        pseudo.write_bytes(contents)
        headers = {"Idempotency-Key": "si-scf"}
        response = client.post(url, json=request, headers=headers)
        assert response.status_code == 202, response.text
        task_id = response.json()["task_id"]
        assert client.post(url, json=request, headers=headers).json()["task_id"] == task_id
        store = app.state.store
        assert store.get(task_id)["parameters"]["structure"]["pseudopotentials_sha256"] == {
            "Si.UPF": sha256(contents).hexdigest(),
        }
        assert client.get("/api/experiments").json()["experiments"][0]["id"] == task_id
        output = OUTPUT

        async def process(*args, cwd, stdout, **_kwargs):
            assert args[1:] == ("-in", "pw.in")
            assert cwd.parent == tmp_path
            assert "Si.UPF" in (cwd / "pw.in").read_text()
            assert (cwd / "pseudo" / "Si.UPF").read_bytes() == contents
            stdout.write(output.encode())
            stdout.flush()

            async def wait():
                return 0

            return SimpleNamespace(wait=wait, returncode=0)

        monkeypatch.setattr(asyncio, "create_subprocess_exec", process)
        asyncio.run(run_claim(store, store.claim()))
        success = store.get(task_id)
        assert success["status"] == "succeeded"
        assert success["result"]["electronic_converged"] is True
        assert success["result"]["output"] == OUTPUT
        assert not list(tmp_path.glob("qe-*"))
        output = OUTPUT.replace("has been achieved", "NOT achieved")
        failed_id = client.post(url, json=request).json()["task_id"]
        asyncio.run(run_claim(store, store.claim()))
        failed = store.get(failed_id)
        assert failed["status"] == "failed"
        assert failed["error_category"] == "non_convergence"
        assert failed["result"]["output"] == output
        changed_id = client.post(url, json=request).json()["task_id"]
        pseudo.write_bytes(b"changed")
        asyncio.run(run_claim(store, store.claim()))
        changed = store.get(changed_id)
        assert changed["status"] == "failed" and "已变化" in changed["error"]
        assert changed["error_category"] == "invalid_input"
