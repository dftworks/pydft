"""SCF drivers must report bands that the eigensolver did not converge."""
import warnings

import numpy as np
import pytest

from src.eigensolver import PCGEigensolver, warn_unconverged_bands
from src.gvector import GVector
from src.kpoint_scf import KPointSCF
from src.lattice import Lattice
from src.scf import SCFSolver
from src.silicon_bandstructure import SiliconBandStructure
from src.silicon_upf import SiliconUPF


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
    with (pytest.warns(RuntimeWarning, match="bands did not reach"),
          pytest.warns(RuntimeWarning, match="SCF did not converge")):
        solver.run(max_iter=1, verbose=False)


def test_kpoint_driver_counts_bands_of_all_kpoints(monkeypatch):
    np.random.seed(0)
    lattice = Lattice.cubic(6.0)
    gvec = GVector(lattice, 2.0)
    vloc = np.zeros(GVector(lattice, 8.0).npw, dtype=complex)
    solver = KPointSCF(lattice, gvec, lattice.volume, 2, 2, vloc)
    solver.setup_kpoints(1, 1, 2, use_symmetry=False)
    assert solver.nk == 2
    # Leave one band short at the first k-point only.
    solve = solver._solve_eigenvalue
    monkeypatch.setattr(
        solver, "_solve_eigenvalue",
        lambda kdata: solve(kdata) - (kdata is solver.kpoints[0]))
    with (pytest.warns(RuntimeWarning, match="1 of 4 bands did not reach"),
          pytest.warns(RuntimeWarning, match="SCF did not converge")):
        solver.run(max_iter=1, verbose=False)


@pytest.mark.parametrize("cls", [SiliconBandStructure, SiliconUPF])
def test_band_structure_scripts_report_unconverged_bands(cls):
    np.random.seed(0)
    driver = cls(ecut=2.0, n_bands=5)
    driver.v_local_r = np.zeros(driver.fft_shape)
    with pytest.warns(RuntimeWarning, match="Band structure, all k-points"):
        driver.compute_bands(path_labels=["G", "X"], npts=2, max_iter=1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        driver.compute_bands(path_labels=["G", "X"], npts=2)
