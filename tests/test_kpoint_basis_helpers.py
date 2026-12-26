"""Density, kinetic-energy and V_nl helpers with one basis per k-point."""
import numpy as np
import pytest

from src.density import compute_density
from src.gvector import GVector
from src.lattice import Lattice
from src.total_energy import compute_kinetic_energy


@pytest.fixture
def two_kpoints():
    """Normalized random orbitals at Gamma and at a k-point with another basis."""
    lattice = Lattice.fcc(8.0)
    gvecs = [GVector(lattice, 2.0),
             GVector(lattice, 2.0, 0.5 * lattice.reciprocal_vectors[0])]
    assert gvecs[0].npw != gvecs[1].npw
    rng = np.random.default_rng(3)
    evecs = []
    for gvec in gvecs:
        a = rng.normal(size=(gvec.npw, 2)) + 1j * rng.normal(size=(gvec.npw, 2))
        evecs.append(np.linalg.qr(a)[0])
    return lattice, gvecs, evecs, np.array([[2.0, 0.5], [2.0, 1.5]])


def test_density_and_kinetic_energy_equal_the_weighted_sum(two_kpoints):
    lattice, gvecs, evecs, occupations = two_kpoints
    shape = GVector(lattice, 8.0).get_fft_grid_size(factor=2)
    weights = np.array([0.25, 0.75])
    kg = [gvec.get_kinetic_energies(gvec.k_cart) for gvec in gvecs]

    rho = compute_density(evecs, occupations, gvecs, shape, lattice.volume, weights)
    kinetic = compute_kinetic_energy(evecs, occupations, kg, weights)

    expected = sum(
        w * compute_density(c, f, g, shape, lattice.volume)
        for w, c, f, g in zip(weights, evecs, occupations, gvecs))
    np.testing.assert_allclose(rho, expected, atol=1e-14)
    electrons = rho.sum() * lattice.volume / rho.size
    assert electrons == pytest.approx(weights @ occupations.sum(axis=1))
    assert kinetic == pytest.approx(sum(
        w * compute_kinetic_energy(c, f, t)
        for w, c, f, t in zip(weights, evecs, occupations, kg)))


def test_mismatched_bases_are_rejected(two_kpoints):
    lattice, gvecs, evecs, occupations = two_kpoints
    with pytest.raises(ValueError, match="1 GVectors for 2 k-points"):
        compute_density(evecs, occupations, gvecs[:1], (8, 8, 8), lattice.volume)
    with pytest.raises(ValueError, match="one array of length npw per k-point"):
        compute_kinetic_energy(evecs, occupations, np.ones(gvecs[0].npw))
    kg = [np.ones(gvec.npw) for gvec in gvecs]
    with pytest.raises(ValueError, match="same number of bands"):
        compute_kinetic_energy([evecs[0], evecs[1][:, :1]], occupations, kg)
    with pytest.raises(ValueError, match="kg must have shape"):
        compute_kinetic_energy(evecs[0], occupations[0], kg[0][:, None])
