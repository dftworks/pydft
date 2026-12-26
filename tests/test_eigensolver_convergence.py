"""SCF drivers must report bands that the eigensolver did not converge."""
import warnings

import numpy as np
import pytest

from src.eigensolver import PCGEigensolver, warn_unconverged_bands
from src.gvector import GVector
from src.kpoint_scf import KPointSCF
from src.lattice import Lattice
from src.scf import SCFSolver


def starve(monkeypatch):
    """Allow the eigensolver a single iteration per band."""
    solve = PCGEigensolver.solve

    def short_solve(self, *args, **kwargs):
        kwargs["max_iter"] = 1
        return solve(self, *args, **kwargs)

    monkeypatch.setattr(PCGEigensolver, "solve", short_solve)


def test_helper_warns_only_when_bands_are_missing():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warn_unconverged_bands(4, 4, "Test")
    with pytest.warns(RuntimeWarning, match="Test: 1 of 4 bands"):
        warn_unconverged_bands(3, 4, "Test")


def test_gamma_driver_reports_unconverged_bands(monkeypatch):
    starve(monkeypatch)
    np.random.seed(0)
    solver = SCFSolver(Lattice.cubic(6.0), ecut=2.0, n_bands=2, n_electrons=2)
    with pytest.warns(RuntimeWarning, match="bands did not reach"):
        solver.run(max_iter=1, verbose=False)


def test_kpoint_driver_counts_bands_of_all_kpoints(monkeypatch):
    starve(monkeypatch)
    np.random.seed(0)
    lattice = Lattice.cubic(6.0)
    gvec = GVector(lattice, 2.0)
    vloc = np.zeros(GVector(lattice, 8.0).npw, dtype=complex)
    solver = KPointSCF(lattice, gvec, lattice.volume, 2, 2, vloc)
    solver.setup_kpoints(1, 1, 2, use_symmetry=False)
    total = 2 * solver.nk
    with pytest.warns(RuntimeWarning, match=f"of {total} bands did not reach"):
        solver.run(max_iter=1, verbose=False)
