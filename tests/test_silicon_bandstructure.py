import numpy as np

from src.gvector import GVector
from src.lattice import Lattice
from src.silicon_bandstructure import (
    SiliconBandStructure, compute_kpoint_kinetic_energies)


def test_silicon_band_kinetic_energies_include_half_factor_at_gamma_and_k():
    gvec = GVector(Lattice.cubic(10.0), 1.0)

    gamma_energies = compute_kpoint_kinetic_energies(np.zeros(3), gvec)
    first_shell = np.isclose(gamma_energies, 0.5 * (2 * np.pi / 10.0) ** 2)
    assert first_shell.sum() == 6
    np.testing.assert_allclose(gamma_energies[first_shell], 0.197392088, rtol=1e-8)

    k_cart = np.array([0.13, 0.07, 0.04])
    energies = compute_kpoint_kinetic_energies(k_cart, gvec)
    expected = 0.5 * np.sum((gvec.cart + k_cart) ** 2, axis=1)
    np.testing.assert_allclose(energies, expected)


def test_silicon_bandstructure_scf_converges():
    np.random.seed(42)
    solver = SiliconBandStructure()
    evals = np.sort(solver.run_scf(max_iter=60, tol=1e-4))

    assert solver.converged
    # Same model and settings as silicon_example.py.
    np.testing.assert_allclose(
        evals[[0, 1, 2, 3, 8]],
        [-0.498305, -0.043027, 0.008647, 0.090196, 0.094477], atol=2e-6)


def test_band_calculation_at_gamma_reproduces_the_scf_levels():
    np.random.seed(42)
    solver = SiliconBandStructure()
    evals = np.sort(solver.run_scf(max_iter=60, tol=1e-4))
    _, bands, _, _ = solver.compute_bands(path_labels=['G'])

    np.testing.assert_allclose(bands[0], evals, atol=2e-6)
