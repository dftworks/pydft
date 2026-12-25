"""Graphene must converge; the nanotube must fill its levels in energy order."""
import numpy as np
import pytest

from src.cnt_example import CarbonNanotubeSCF
from src.graphene_example import GrapheneSCF


def test_graphene_example_converges():
    np.random.seed(42)
    solver = GrapheneSCF()
    energy = solver.run(max_iter=60, tol=1e-4, verbose=False)

    assert solver.converged
    assert solver.density_residual < 1e-7  # default density_tol
    # alpha=0.1 and alpha=0.2 agree to 1e-7 Ha.
    assert energy == pytest.approx(-2.092955, abs=2e-6)


@pytest.fixture
def small_tube():
    # (1,0) at a tiny cutoff: only the occupation logic is under test. The
    # full (4,0) run takes minutes.
    return CarbonNanotubeSCF(n=1, ecut=0.5, n_extra_bands=4)


def test_nanotube_fills_levels_in_energy_order(small_tube):
    # Bands 8 and 9 are stored out of order, as the band solver can do.
    small_tube.evals = np.array(
        [-.5, -.4, -.3, -.3, -.2, -.1, -.05, .001, -.001, .1, .2, .3])
    small_tube._update_occupations()

    occupations = small_tube.occupations
    assert occupations.sum() == pytest.approx(16.0, abs=1e-8)
    assert np.all(np.diff(occupations[np.argsort(small_tube.evals)]) <= 1e-12)
    assert small_tube.smearing_correction < 0


def test_nanotube_does_not_report_a_gap_for_partly_filled_levels(
    small_tube, capsys
):
    small_tube.evals = np.array(
        [-.5, -.4, -.3, -.3, -.2, -.1, -.05, .001, -.001, .1, .2, .3])
    small_tube._update_occupations()
    small_tube._print_results(-1.0)
    output = capsys.readouterr().out

    assert "No HOMO-LUMO gap" in output
    assert "gap:" not in output.replace("No HOMO-LUMO gap:", "")
