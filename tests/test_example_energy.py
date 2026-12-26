"""Example drivers must print the energy of their output orbitals.

The check is made after one SCF step, where the input and output densities
differ strongly. At convergence an inconsistent formula would pass unnoticed.
See pydft-book, Section "Which Density Belongs in an Unconverged Energy?".
"""
import numpy as np
import pytest

from src.cnt_example import CarbonNanotubeSCF
from src.graphene_example import GrapheneSCF
from src.hartree import compute_hartree_energy
from src.silicon_example import SiliconSCF
from src.silicon_upf import SiliconUPF
from src.xc import compute_xc_energy, lda_xc


@pytest.mark.parametrize(
    "make,run",
    [
        (lambda: SiliconSCF(ecut=2.0), "run"),
        (lambda: GrapheneSCF(ecut=2.0), "run"),
        (lambda: CarbonNanotubeSCF(n=1, ecut=0.5, n_extra_bands=4), "run"),
        (lambda: SiliconUPF(ecut=2.0), "run_scf"),
    ],
)
def test_first_iteration_energy_matches_input_potential_identity(make, run):
    np.random.seed(1)
    solver = make()
    with pytest.warns(RuntimeWarning, match="did not converge"):
        energy = getattr(solver, run)(max_iter=1)

    # The first input density is uniform: V_H = 0 and V_xc is a constant.
    # Removing that constant from the band sum leaves T + E_ext + E_nl of the
    # output orbitals, to which the output-density energies are added.
    vxc_in, _ = lda_xc(np.array([solver.n_electrons / solver.volume]))
    band_energy = np.sum(solver.occupations * solver.evals)
    _, exc = lda_xc(solver.rho_r)
    expected = (
        band_energy - solver.n_electrons * vxc_in[0]
        + compute_hartree_energy(
            solver.rho_g, solver.density_gvec.norms, solver.volume)
        + compute_xc_energy(solver.rho_r, exc, solver.volume, solver.n_fft)
        + getattr(solver, "smearing_correction", 0.0))
    if hasattr(solver, "ewald"):
        expected += solver.ewald.energy

    # An exact identity; the tolerance covers floating-point sums only.
    assert energy == pytest.approx(expected, abs=1e-9)
    assert solver.density_residual > 1e-3


def test_silicon_energy_error_is_second_order_in_the_density_residual():
    errors, residuals = [], []

    class Recorder(SiliconSCF):
        def _compute_total_energy(self):
            energy = super()._compute_total_energy()
            errors.append(energy)
            residuals.append(self.density_residual)
            return energy

    np.random.seed(42)
    solver = Recorder()
    final = solver.run(max_iter=60, tol=1e-4, verbose=False)

    assert solver.converged
    # Between steps 5 and 15 the residual falls about 50-fold. A second-order
    # error then falls about 2500-fold; a first-order one only 50-fold.
    residual_ratio = residuals[4] / residuals[14]
    error_ratio = abs(errors[4] - final) / abs(errors[14] - final)
    assert error_ratio > residual_ratio**1.7
