"""Translated projectors and Fourier phases; see book UPF chapter."""
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from src.lattice import Lattice
from src.gvector import GVector
from src.upf_reader import UPFPseudopotential
from src.nonlocal_potential import NonlocalPotential, PseudopotentialSet
from src.crystal import Crystal
from src.kpoint_scf import KPointSCF


@pytest.fixture
def psp():
    return UPFPseudopotential(Path(__file__).resolve().parents[1]/'pot/Si-sr.upf')


def test_local_potential_is_centered_on_atom(psp):
    lattice = Lattice.cubic(8)
    g = GVector(lattice, 2)
    potential = NonlocalPotential(psp, [[.25, 0, 0]], g, lattice.volume)
    local_gvec = potential.local_gvec
    fft_shape = local_gvec.get_fft_grid_size(factor=2)
    v = np.fft.ifftn(
        local_gvec.map_to_fft_grid(potential.vloc_g, fft_shape)
    ).real
    assert np.unravel_index(v.argmin(), v.shape) == (fft_shape[0] // 4, 0, 0)


def test_local_potential_covers_density_sphere_and_matches_full_reference(psp):
    lattice = Lattice.cubic(8)
    orbital_gvec = GVector(lattice, 2)
    density_gvec = GVector(lattice, 4 * orbital_gvec.ecut)
    positions = [[.25, 0, 0]]

    potential = NonlocalPotential(psp, positions, orbital_gvec, lattice.volume)
    reference = NonlocalPotential(
        psp, positions, density_gvec, lattice.volume, local_gvec=density_gvec
    )

    assert potential.local_gvec.npw == density_gvec.npw
    np.testing.assert_allclose(potential.vloc_g, reference.vloc_g)
    high_modes = 0.5 * density_gvec.norms**2 >= orbital_gvec.ecut
    assert np.any(np.abs(potential.vloc_g[high_modes]) > 1e-12)

    fft_shape = density_gvec.get_fft_grid_size(factor=2)
    actual_r = np.fft.ifftn(
        density_gvec.map_to_fft_grid(potential.vloc_g, fft_shape)
    )
    reference_r = np.fft.ifftn(
        density_gvec.map_to_fft_grid(reference.vloc_g, fft_shape)
    )
    np.testing.assert_allclose(actual_r, reference_r)


def test_pseudopotential_set_extracts_requested_local_g_sphere(psp):
    lattice = Lattice.cubic(8)
    orbital_gvec = GVector(lattice, 2)
    density_gvec = GVector(lattice, 4 * orbital_gvec.ecut)
    crystal = SimpleNamespace(atoms=[SimpleNamespace(
        symbol="Si", position=np.array([.25, 0, 0])
    )])
    potentials = PseudopotentialSet()
    potentials.pseudopotentials["Si"] = psp
    potentials.setup_for_crystal(crystal, orbital_gvec, lattice.volume)

    local = next(iter(potentials.nonlocal_pots.values())).get_vloc_g()
    np.testing.assert_allclose(potentials.get_total_vloc_g(density_gvec), local)
    assert potentials.get_total_vloc_g(orbital_gvec).shape == (orbital_gvec.npw,)


def test_nonlocal_wrapper_translation_and_hermiticity(psp):
    lattice = Lattice.cubic(8)
    g = GVector(lattice, 1)
    origin = NonlocalPotential(psp, [[0, 0, 0]], g, lattice.volume)
    tau = np.array([.23, .17, .31])
    shifted = NonlocalPotential(psp, [tau], g, lattice.volume)
    k = np.array([.03, .07, .02])
    rng = np.random.default_rng(6)
    psi = rng.normal(size=g.npw)+1j*rng.normal(size=g.npw)
    phi = rng.normal(size=g.npw)+1j*rng.normal(size=g.npw)
    phase = np.exp(-1j*((g.cart+k) @ (tau @ lattice.vectors)))
    applied = origin.apply_vnl_k(psi, k)
    np.testing.assert_allclose(applied, origin.apply_vnl(psi, k_cart=k), atol=1e-12)
    np.testing.assert_allclose(shifted.apply_vnl_k(phase*psi, k), phase*applied,
                               atol=1e-12)  # Floating-point projector contractions.
    assert np.vdot(phi, applied) == pytest.approx(
        np.vdot(origin.apply_vnl_k(phi, k), psi), abs=1e-12)


def _run_two_atom_scf(lattice, vloc_g, nlpot, positions, species):
    np.random.seed(3)
    gvec = GVector(lattice, 2.0)
    solver = KPointSCF(lattice, gvec, lattice.volume, 8, 5, vloc_g, nlpot=nlpot,
                       atom_positions=positions, species=species)
    solver.setup_kpoints(2, 1, 1, shift=(1, 0, 0))
    with pytest.warns(RuntimeWarning, match="did not converge"):
        energy = solver.run(max_iter=3, verbose=False, smearing="fixed")
    return solver, energy


def test_kpoint_scf_accepts_a_pseudopotential_set(psp):
    """Two labels for the same element must reproduce the one-element run."""
    lattice = Lattice.fcc(10.26)
    positions = np.array([[0, 0, 0], [.25, .25, .25]])
    gvec = GVector(lattice, 2.0)
    density_gvec = GVector(lattice, 8.0)
    single = NonlocalPotential(psp, positions, gvec, lattice.volume)
    crystal = Crystal(lattice, [("A", positions[0], 4), ("B", positions[1], 4)])
    potentials = PseudopotentialSet()
    potentials.pseudopotentials.update(A=psp, B=psp)
    potentials.setup_for_crystal(crystal, gvec, lattice.volume)

    # The k-point basis differs from the Gamma-point one.
    _, reference = _run_two_atom_scf(
        lattice, single.get_vloc_g(), single, positions, ["A", "B"])
    solver, energy = _run_two_atom_scf(
        lattice, potentials.get_total_vloc_g(density_gvec), potentials,
        positions, crystal.get_symbols())

    assert solver.kpoints[0].npw != gvec.npw
    assert energy == pytest.approx(reference, abs=1e-10)


def test_pseudopotential_set_applies_each_element_at_its_own_atoms(psp):
    lattice = Lattice.fcc(10.26)
    positions = np.array([[0, 0, 0], [.25, .25, .25]])
    gvec = GVector(lattice, 2.0)
    other = UPFPseudopotential(
        Path(__file__).resolve().parents[1]/'pot/Si-sr.upf')
    other.dij = 0.5 * other.dij
    potentials = PseudopotentialSet()
    potentials.pseudopotentials.update(A=psp, B=other)
    potentials.setup_for_crystal(
        Crystal(lattice, [("A", positions[0], 4), ("B", positions[1], 4)]),
        gvec, lattice.volume)

    k = np.array([.2, .1, 0]) @ lattice.reciprocal_vectors
    gvec_k = GVector(lattice, 2.0, k)
    psi = np.random.default_rng(2).normal(size=gvec_k.npw).astype(complex)
    expected = sum(
        pot.apply_vnl(psi, pot.get_full_projectors(k, gvec_k))
        for pot in (NonlocalPotential(psp, positions[:1], gvec, lattice.volume),
                    NonlocalPotential(other, positions[1:], gvec, lattice.volume)))

    np.testing.assert_allclose(
        potentials.apply_vnl(psi, potentials.get_full_projectors(k, gvec_k)),
        expected, atol=1e-12)


def test_pseudopotential_set_without_species_is_an_error():
    with pytest.raises(RuntimeError, match="setup_for_crystal"):
        PseudopotentialSet().get_full_projectors(np.zeros(3))


def test_setting_up_a_second_crystal_drops_the_first(psp):
    lattice = Lattice.fcc(10.26)
    gvec = GVector(lattice, 1.0)
    atom_a = ("A", [0, 0, 0], 4)
    potentials = PseudopotentialSet()
    potentials.pseudopotentials.update(A=psp, B=psp)
    potentials.setup_for_crystal(
        Crystal(lattice, [atom_a, ("B", [.25, .25, .25], 4)]),
        gvec, lattice.volume)
    potentials.setup_for_crystal(
        Crystal(lattice, [atom_a]), gvec, lattice.volume)

    assert potentials.get_total_valence_electrons() == 4
    assert len(potentials.get_full_projectors(np.zeros(3))) == 8


def test_apply_vnl_k_uses_the_basis_of_the_kpoint(psp):
    lattice = Lattice.fcc(10.26)
    potential = NonlocalPotential(
        psp, [[0, 0, 0]], GVector(lattice, 1.0), lattice.volume)
    k = 0.5 * lattice.reciprocal_vectors[0]
    gvec = GVector(lattice, 1.0, k)
    assert gvec.npw != potential.gvec.npw
    psi = np.random.default_rng(2).normal(size=gvec.npw).astype(complex)

    np.testing.assert_allclose(
        potential.apply_vnl_k(psi, k, gvec),
        potential.apply_vnl(psi, potential.get_full_projectors(k, gvec)))
