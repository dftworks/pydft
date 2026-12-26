#!/usr/bin/env python3
"""
Carbon Nanotube (CNT) DFT Calculation Example

This script demonstrates a plane-wave DFT calculation for a (4,0) zigzag
carbon nanotube -- a 1D periodic material made by rolling up a graphene sheet.

The key computational idea:
- The nanotube axis is along z (periodic direction)
- Large vacuum in x and y prevents interaction between periodic images
- Gamma-only SCF; the Brillouin zone is not sampled along the tube axis

A (4,0) zigzag CNT is chosen as a small but representative tube
(16 atoms per unit cell, diameter ~ 3.1 Angstrom).

Nanotube classification:
- Zone folding: zigzag (n,0) is metallic if n is a multiple of 3, else
  semiconducting
- Zone folding ignores curvature. In very narrow tubes, (4,0) included,
  curvature closes the gap and LDA finds a metal
  (Gulseren, Yildirim and Ciraci, Phys. Rev. B 65, 153405 (2002))

Occupations:
Several levels lie within a few mHa of the Fermi level. Filling exactly 32
bands settles into a state whose highest filled level lies above empty ones.
Gaussian smearing fills the levels in energy order instead:

    f_i = erfc((eps_i - mu) / sigma),    sum_i f_i = 64
"""

import numpy as np
import sys
import os
import warnings

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.constants import HA_TO_EV, BOHR_TO_ANG, ANG_TO_BOHR, TWOPI
from src.lattice import Lattice
from src.crystal import Crystal
from src.gvector import GVector
from src.xc import lda_xc, compute_xc_energy
from src.hartree import compute_hartree_potential, compute_hartree_energy
from src.total_energy import compute_kinetic_energy
from src.smearing import create_smearing, find_fermi_level
from src.hamiltonian import Hamiltonian, g_to_r
from src.eigensolver import (
    PCGEigensolver, random_initial_guess, warn_unconverged_bands)
from src.mixing import LinearMixer
from src.pseudopotential import create_periodic_gaussian_model_potential


def create_cnt_crystal(n=4, m=0, vacuum=18.0):
    """
    Create the unit cell for an (n,m) carbon nanotube.

    The tube axis is along z. The translational period along z is T,
    and the tube is centred in a tetragonal box with vacuum in x and y.

    For a zigzag (n,0) tube:
        Diameter:  d = n * a_CC * sqrt(3) / pi
        Period:    T = 3 * a_CC
        Atoms per cell: 4*n  (four rings of n atoms)

    where a_CC = 1.42 Angstrom is the C-C bond length.

    Args:
        n, m: Chiral indices (only zigzag (n,0) is implemented)
        vacuum: Vacuum spacing in Bohr (applied in both x and y)

    Returns:
        Crystal object, translational period T in Bohr
    """
    if m != 0:
        raise NotImplementedError(
            "Only zigzag (n,0) nanotubes are implemented in this example.")

    a_cc_ang = 1.42  # C-C bond length in Angstrom
    a_cc = a_cc_ang * ANG_TO_BOHR

    # Tube diameter and translational period
    diameter = n * a_cc * np.sqrt(3.0) / np.pi
    T = 3.0 * a_cc  # translational period of a zigzag (n,0) tube

    # Tetragonal supercell: tube centred in the xy-plane
    box_xy = diameter + vacuum  # side length in x and y

    lattice = Lattice(np.array([
        [box_xy, 0.0, 0.0],
        [0.0, box_xy, 0.0],
        [0.0, 0.0, T],
    ]))

    crystal = Crystal(lattice)

    # Generate atom positions by rolling up the graphene strip.
    # A zigzag (n,0) tube has 4*n atoms per translational period T = 3*a_CC,
    # arranged in four rings of n atoms. Within one period the rings sit at
    #   z = 0,  a_CC/2,  3*a_CC/2,  2*a_CC
    # The z=0 and z=2*a_CC rings share the angular offset 0; the z=a_CC/2 and
    # z=3*a_CC/2 rings are rotated by half a step (pi/n). The vertical bonds
    # (z=a_CC/2 -> 3*a_CC/2, and z=2*a_CC -> 3*a_CC of the next period) and the
    # diagonal bonds together reproduce the honeycomb in the flat limit.
    radius = diameter / 2.0

    # (z offset in Bohr, angular offset in units of the n-fold step)
    rings = [
        (0.0,           0.0),
        (0.5 * a_cc,    0.5),
        (1.5 * a_cc,    0.5),
        (2.0 * a_cc,    0.0),
    ]

    for i in range(n):
        for z_off, phi_off in rings:
            theta = 2.0 * np.pi * (i + phi_off) / n
            x = radius * np.cos(theta) + box_xy / 2.0
            y = radius * np.sin(theta) + box_xy / 2.0
            frac = [x / box_xy, y / box_xy, z_off / T]
            crystal.add_atom('C', frac, zion=4)

    return crystal, T


def create_cnt_potential(lattice, crystal, fft_shape,
                         v_depth=1.2, r_c=1.2):
    """
    Create a model potential for the CNT atoms.

    Uses a Gaussian potential centred on each atom, consistent with
    the graphene and silicon examples.

    Args:
        lattice: Lattice object
        crystal: Crystal object with atom positions
        fft_shape: FFT grid shape
        v_depth: Depth of potential well (Hartree)
        r_c: Characteristic radius (Bohr)
    """
    return create_periodic_gaussian_model_potential(
        lattice, crystal.get_positions(), fft_shape, depth=v_depth, r_c=r_c)


class CarbonNanotubeSCF:
    """
    SCF solver for a carbon nanotube.

    This example highlights:
    - 1D periodic geometry (tube axis along z, vacuum in x and y)
    - Gamma-only SCF for a 1D-periodic system
    - More atoms per cell than silicon or graphene (4*n for a (n,0) tube)
    """

    def __init__(self, n=4, ecut=3.0, n_extra_bands=8):
        """
        Initialize CNT SCF calculation.

        Args:
            n: Chiral index for a (n,0) zigzag tube
            ecut: Energy cutoff in Hartree
            n_extra_bands: Bands beyond half the electron count. They hold
                the smeared tail of the occupations above the Fermi level.
        """
        print("=" * 60)
        print(f"Carbon Nanotube ({n},0) DFT Calculation (Educational)")
        print("=" * 60)

        # Create crystal structure
        self.crystal, self.T = create_cnt_crystal(n=n)
        self.lattice = self.crystal.lattice
        self.volume = self.lattice.volume
        self.natoms = self.crystal.natoms

        diameter_ang = (n * 1.42 * np.sqrt(3.0) / np.pi)

        print(f"\nNanotube: ({n},0) zigzag")
        print(f"Atoms per cell: {self.natoms}")
        print(f"Diameter: {diameter_ang:.3f} Ang")
        print(f"Period along axis: {self.T:.4f} Bohr "
              f"({self.T * BOHR_TO_ANG:.4f} Ang)")
        print(f"Cell volume: {self.volume:.4f} Bohr^3")

        # Number of electrons (4 valence per C)
        self.n_electrons = 4 * self.natoms
        n_occ = self.n_electrons // 2
        self.n_bands = n_occ + n_extra_bands

        # Parameters
        self.ecut = ecut

        # Generate G-vectors
        self.gvec = GVector(self.lattice, ecut)
        self.npw = self.gvec.npw

        # FFT grid
        self.density_gvec = GVector(self.lattice, 4 * self.gvec.ecut)
        self.fft_shape = self.density_gvec.get_fft_grid_size(factor=2)
        self.n_fft = np.prod(self.fft_shape)

        print(f"\nEnergy cutoff: {ecut:.1f} Ha ({ecut * HA_TO_EV:.1f} eV)")
        print(f"Plane waves: {self.npw}")
        print(f"FFT grid: {self.fft_shape}")
        print(f"Bands: {self.n_bands} ({n_occ} for the electrons + "
              f"{n_extra_bands} extra)")
        print(f"Electrons: {self.n_electrons}")

        print("Sampling: Gamma-only (1 k-point)")

        # External potential (model pseudopotential)
        print("\nBuilding model pseudopotential...")
        self.v_ext = create_cnt_potential(
            self.lattice, self.crystal, self.fft_shape)

        # Hamiltonian
        self.hamiltonian = Hamiltonian(self.gvec, self.volume, fft_shape=self.fft_shape)

        # Mixer - simple linear mixing. The CNT cell (many atoms, vacuum in
        # two directions) is the stiffest system in the examples; a small
        # alpha keeps the density update gentle enough to avoid sloshing.
        self.mixer = LinearMixer(alpha=0.07)

        # Fractional occupations (see the module docstring)
        self.smearing = create_smearing('gaussian', sigma=0.01)
        self.fermi_level = None
        self.smearing_correction = 0.0

        # Storage
        self.evecs = None
        self.evals = None
        self.rho_r = None
        self.rho_g = None
        self.occupations = None

    def run(self, max_iter=50, tol=1e-4, verbose=True, density_tol=1e-7):
        """
        Run SCF calculation.

        Returns:
            Electronic energy in the Gaussian model potential, in Hartree,
            including the smearing correction.
        """
        print("\n" + "-" * 60)
        print("Starting SCF iteration...")
        print("-" * 60)

        # Initialize density (uniform)
        rho_0 = self.n_electrons / self.volume
        self.rho_r = np.full(self.fft_shape, rho_0, dtype=float)
        self.rho_g = self._r_to_g_density(self.rho_r)

        # Initialize eigenvectors
        self.evecs = random_initial_guess(self.npw, self.n_bands)
        self.evals = np.zeros(self.n_bands)

        if (not isinstance(max_iter, (int, np.integer)) or max_iter < 1
                or not np.isfinite(tol) or tol <= 0
                or not np.isfinite(density_tol) or density_tol <= 0):
            raise ValueError("Use positive tolerances and integer max_iter >= 1.")

        # SCF loop
        energy_old = 0.0
        self.converged = False
        self.iterations = 0
        self.density_residual = np.inf

        if verbose:
            print(f"{'Iter':>4} {'E_model (Ha)':>16} {'dE (Ha)':>12} "
                  f"{'dE (eV)':>12}")
            print("-" * 50)

        for scf_iter in range(1, max_iter + 1):
            self._build_potential()

            eigensolver = PCGEigensolver(self.npw, self.n_bands)
            n_converged, _ = eigensolver.solve(
                ham_apply=self.hamiltonian.apply,
                ham_diag=self.hamiltonian.get_diagonal(),
                evecs=self.evecs,
                evals=self.evals,
                tol=1e-8,
                max_iter=200
            )
            self._update_occupations()

            rho_new = self._compute_density()
            rho_r_new = self._g_to_r_density(rho_new)
            rho_g_old = self.rho_g
            self.density_residual = np.sqrt(np.mean((rho_r_new - self.rho_r)**2))
            self.rho_g, self.rho_r = rho_new, rho_r_new
            self.iterations = scf_iter
            self._build_potential()

            # Evaluate energy for the output density, including the final iteration.
            energy = self._compute_total_energy()

            de = abs(energy - energy_old)

            if verbose:
                print(f"{scf_iter:4d} {energy:16.8f} {de:12.2e} "
                      f"{de * HA_TO_EV:12.2e}")

            if de < tol and self.density_residual < density_tol and scf_iter > 1:
                self.converged = True
                print("-" * 50)
                print(f"SCF CONVERGED in {scf_iter} iterations")
                break

            if scf_iter == max_iter:
                break

            rho_mixed = self.mixer.mix(rho_g_old, rho_new)
            self.rho_g = rho_mixed
            self.rho_r = self._g_to_r_density(self.rho_g)

            energy_old = energy

        warn_unconverged_bands(n_converged, self.n_bands, "Last SCF step")
        if not self.converged:
            print("-" * 50)
            print(f"SCF did not converge in {max_iter} iterations")
            warnings.warn(
                f"SCF did not converge after {self.iterations} iterations; "
                f"density residual={self.density_residual:.3g} e/Bohr^3",
                RuntimeWarning, stacklevel=2)

        self._print_results(energy)

        return energy

    def _update_occupations(self):
        """Find the Fermi level and the smeared occupation of each band."""
        self.fermi_level, self.occupations = find_fermi_level(
            self.evals, 1.0, self.n_electrons, self.smearing)
        # The factor 2 counts both spins.
        self.smearing_correction = 2.0 * np.sum(
            self.smearing.energy_correction(self.evals, self.fermi_level))

    def _r_to_g_density(self, rho_r):
        rho_fft = np.fft.fftn(rho_r) / self.n_fft
        return self.density_gvec.map_from_fft_grid(rho_fft)

    def _g_to_r_density(self, rho_g):
        rho_fft = self.density_gvec.map_to_fft_grid(rho_g, self.fft_shape)
        rho_r = np.fft.ifftn(rho_fft) * self.n_fft
        return np.real(rho_r)

    def _build_potential(self):
        v_hartree_g = compute_hartree_potential(self.rho_g, self.density_gvec.norms)
        v_hartree_fft = self.density_gvec.map_to_fft_grid(v_hartree_g, self.fft_shape)
        v_hartree_r = np.real(np.fft.ifftn(v_hartree_fft) * self.n_fft)

        rho_real = np.maximum(np.real(self.rho_r), 1e-20)
        v_xc_r, self._exc_r = lda_xc(rho_real)

        v_local_r = v_hartree_r + v_xc_r + self.v_ext

        self.hamiltonian.set_local_potential(v_local_r)

    def _compute_density(self):
        rho_r = np.zeros(self.fft_shape, dtype=float)

        for i in range(self.n_bands):
            if self.occupations[i] < 1e-10:
                continue
            psi_r = g_to_r(self.evecs[:, i], self.gvec,
                           self.fft_shape, self.volume)
            rho_r += self.occupations[i] * np.abs(psi_r)**2

        return self._r_to_g_density(rho_r)

    def _compute_total_energy(self):
        """Direct orbital energy: T + E_ext + E_H + E_xc + smearing.

        Every term uses the output orbitals and their density. Their
        eigenvalues belong to the input potential, so they must not be combined
        with output-density corrections. See pydft-book/totalenergy.tex.
        """
        e_kinetic = compute_kinetic_energy(
            self.evecs, self.occupations, self.hamiltonian.kg)
        e_external = np.sum(self.rho_r * self.v_ext) * self.volume / self.n_fft
        e_hartree = compute_hartree_energy(
            self.rho_g, self.density_gvec.norms, self.volume)

        rho_real = np.maximum(np.real(self.rho_r), 1e-20)
        e_xc = compute_xc_energy(rho_real, self._exc_r, self.volume, self.n_fft)

        return (e_kinetic + e_external + e_hartree + e_xc
                + self.smearing_correction)

    def _print_results(self, energy):
        print("\n" + "=" * 60)
        print("CALCULATION RESULTS")
        print("=" * 60)

        n_occ = self.n_electrons // 2

        print(f"\nMaterial: ({self.crystal.natoms // 4},0) Carbon Nanotube")
        print("Electronic energy in model potential: "
              f"{energy:.8f} Ha ({energy * HA_TO_EV:.6f} eV)")
        print("Electronic energy per atom (model potential): "
              f"{energy/self.natoms:.8f} Ha "
              f"({energy/self.natoms * HA_TO_EV:.6f} eV)")

        print(f"\nEigenvalues (Gamma point):")
        print(f"{'Band':>6} {'Energy (Ha)':>14} {'Energy (eV)':>14} "
              f"{'Occ':>8}")
        print("-" * 44)
        for i in range(self.n_bands):
            print(f"{i+1:6d} {self.evals[i]:14.6f} "
                  f"{self.evals[i]*HA_TO_EV:14.6f} "
                  f"{self.occupations[i]:8.2f}")

        if self.fermi_level is not None:
            print(f"\nFermi level: {self.fermi_level:.6f} Ha "
                  f"({self.fermi_level * HA_TO_EV:.6f} eV)")
            print(f"Smearing correction: {self.smearing_correction:.8f} Ha")

        # A gap exists only between completely filled and empty bands.
        partly_filled = (self.occupations > 0.01) & (self.occupations < 1.99)
        if np.any(partly_filled):
            print("\nNo HOMO-LUMO gap: levels at the Fermi level are partly "
                  "filled.")
        elif n_occ < self.n_bands:
            levels = np.sort(self.evals)
            gap = levels[n_occ] - levels[n_occ - 1]
            print(f"\nHOMO-LUMO gap: {gap:.4f} Ha ({gap * HA_TO_EV:.4f} eV)")

        print("=" * 60)


def main():
    """Run carbon nanotube calculation."""
    # Fixed seed for reproducible SCF output (see silicon example).
    np.random.seed(42)
    print("\n" + "#" * 60)
    print("# Educational Carbon Nanotube DFT Calculation")
    print("#" * 60)

    print("\nCarbon nanotube classification:")
    print("  Zone folding: metallic if (n - m) mod 3 = 0,")
    print("  otherwise semiconducting")
    print("  Very narrow tubes such as (4,0) are metallic anyway,")
    print("  because curvature closes the gap")
    print("  Zigzag tubes have m = 0")
    print("  Armchair tubes have n = m")

    # Create and run (4,0) zigzag CNT
    # Using lower ecut and fewer bands for speed (educational demo)
    cnt_scf = CarbonNanotubeSCF(
        n=4,
        ecut=3.0,              # Low cutoff for speed
        n_extra_bands=8        # Room for the smeared occupations
    )

    energy = cnt_scf.run(max_iter=180, tol=1e-4)

    print("\n" + "#" * 60)
    print("# Calculation Complete!")
    print("#" * 60 + "\n")

    return energy


if __name__ == "__main__":
    main()
