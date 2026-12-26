"""Symmetry operations, density symmetrization, and the k-dependent basis."""
import numpy as np
import pytest

from src.gvector import GVector
from src.kpoint_scf import KPointSCF
from src.lattice import Lattice
from src.symmetry import DensitySymmetrizer, find_symmetry_operations

DIAMOND = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]])


@pytest.mark.parametrize("lattice,positions,species,count", [
    (Lattice.fcc(10.0), DIAMOND, None, 48),           # diamond
    (Lattice.fcc(10.0), DIAMOND, ["Ga", "As"], 24),   # zincblende
    (Lattice.cubic(5.0), [[0.1, 0.2, 0.3]], None, 48),
])
def test_operation_counts_match_the_known_point_groups(
    lattice, positions, species, count
):
    assert len(find_symmetry_operations(lattice, positions, species)) == count


def test_symmetrizer_is_a_projection_that_keeps_the_charge():
    lattice = Lattice.fcc(10.0)
    gvec = GVector(lattice, 3.0)
    symmetrizer = DensitySymmetrizer(
        gvec, find_symmetry_operations(lattice, DIAMOND))
    rng = np.random.default_rng(1)
    rho = rng.normal(size=gvec.npw) + 1j * rng.normal(size=gvec.npw)

    once = symmetrizer.apply(rho)

    np.testing.assert_allclose(symmetrizer.apply(once), once, atol=1e-13)
    assert once[gvec.g0_index] == pytest.approx(rho[gvec.g0_index])
    # The (200) reflections are forbidden in diamond.
    forbidden = np.isclose(gvec.norms, 2 * 2 * np.pi / 10.0)
    assert forbidden.sum() == 6
    np.testing.assert_allclose(once[forbidden], 0, atol=1e-13)


def test_symmetrizer_keeps_a_density_that_is_already_symmetric():
    lattice = Lattice.fcc(10.0)
    gvec = GVector(lattice, 3.0)
    phases = np.exp(-2j * np.pi * gvec.miller @ DIAMOND.T).sum(axis=1)
    rho = np.exp(-gvec.norms**2) * phases  # one Gaussian on each atom
    symmetrizer = DensitySymmetrizer(
        gvec, find_symmetry_operations(lattice, DIAMOND))

    np.testing.assert_allclose(symmetrizer.apply(rho), rho, atol=1e-13)


def test_basis_at_k_follows_the_kinetic_energy_cutoff():
    lattice = Lattice.fcc(10.0)
    k = np.array([0.3, 0.1, 0.4]) @ lattice.reciprocal_vectors
    gvec = GVector(lattice, 3.0, k)
    everything = GVector(lattice, 12.0)

    assert np.all(gvec.get_kinetic_energies(k) < 3.0)
    assert gvec.npw == np.sum(everything.get_kinetic_energies(k) < 3.0)


def model_solver(**kwargs):
    lattice = Lattice.fcc(10.0)
    gvec = GVector(lattice, 1.5)
    phases = np.exp(-2j * np.pi * gvec.miller @ DIAMOND.T).sum(axis=1)
    vloc = -0.3 * np.exp(-gvec.norms**2 / 4) * phases
    return KPointSCF(lattice, gvec, lattice.volume, 8, 4, vloc, **kwargs)


def exact_eigenvalues(solver, k_frac):
    k_cart = np.asarray(k_frac) @ solver.b
    solver.kpoints = []
    gvec = GVector(solver.lattice, solver.gvec.ecut, k_cart)
    solver.hamiltonian.set_basis(gvec, k_cart)
    matrix = np.column_stack(
        [solver.hamiltonian.apply(c) for c in np.eye(gvec.npw, dtype=complex)])
    return np.linalg.eigvalsh(matrix)[:4]


def test_eigenvalues_agree_at_equivalent_k_points():
    solver = model_solver()
    solver.rho_r = np.full(solver.fft_shape, 8 / solver.volume)
    solver.rho_g = solver._r_to_g(solver.rho_r)
    solver._build_potential()

    reference = exact_eigenvalues(solver, [0.75, 0.25, 0.25])
    # k and k+G, then a cubic rotation of k.
    for k in ([-0.25, 0.25, 0.25], [0.25, 0.75, 0.25]):
        np.testing.assert_allclose(
            exact_eigenvalues(solver, k), reference, atol=1e-12)


def test_shifted_mesh_gives_a_symmetric_density():
    np.random.seed(3)
    solver = model_solver(atom_positions=DIAMOND)
    solver.setup_kpoints(2, 2, 2, shift=(1, 1, 1))
    with pytest.warns(RuntimeWarning, match="did not converge"):
        solver.run(max_iter=2, verbose=False, smearing="fixed")
    symmetric = solver.symmetrizer.apply(solver.rho_g)
    np.testing.assert_allclose(solver.rho_g, symmetric, atol=1e-13)
    assert solver.rho_r.mean() * solver.volume == pytest.approx(8, abs=1e-8)

    # The same step without symmetrization is visibly lopsided.
    raw = solver._r_to_g(solver._compute_density())
    assert np.abs(raw - solver.symmetrizer.apply(raw)).max() > 1e-4
