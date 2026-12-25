"""The silicon example must converge and keep the cubic symmetry of the crystal.

With integer occupations the fourth electron pair filled one state of a
threefold degenerate level. The density lost its symmetry and the SCF loop
never settled, whatever the mixing parameter.
"""
import numpy as np
import pytest

from src.silicon_example import SiliconSCF


@pytest.fixture(scope="module")
def converged_silicon():
    np.random.seed(42)
    solver = SiliconSCF()
    energy = solver.run(max_iter=60, tol=1e-4, verbose=False)
    return solver, energy


def test_silicon_example_converges(converged_silicon):
    solver, energy = converged_silicon

    assert solver.converged
    assert solver.density_residual < 1e-7  # default density_tol
    # Reference: seeds 0-7 and exact diagonalization agree to better than 1e-6.
    assert energy == pytest.approx(-0.506126, abs=2e-6)


def test_silicon_example_shares_electrons_within_degenerate_levels(converged_silicon):
    solver, _ = converged_silicon

    assert solver.occupations.sum() == pytest.approx(8.0, abs=1e-8)
    for level in (slice(3, 6), slice(6, 9)):
        # Limited by the eigensolver tolerance of 1e-8 Ha.
        assert np.ptp(solver.evals[level]) < 1e-6
        assert np.ptp(solver.occupations[level]) < 1e-4


def test_silicon_example_density_keeps_cubic_symmetry(converged_silicon):
    solver, _ = converged_silicon

    # Permuting the lattice vectors is a symmetry of the diamond cell.
    # Eigensolver noise is about 1e-6; integer occupations gave 3e-2 or more.
    for axes in ((1, 0, 2), (1, 2, 0)):
        np.testing.assert_allclose(
            np.transpose(solver.rho_r, axes), solver.rho_r, atol=1e-5)


def test_silicon_example_does_not_report_a_gap_for_a_partly_filled_level(
    converged_silicon, capsys
):
    solver, energy = converged_silicon
    solver._print_results(energy)
    output = capsys.readouterr().out

    assert "No band gap" in output
    assert "Band gap:" not in output
    assert "Fermi level:" in output
