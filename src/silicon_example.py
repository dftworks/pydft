#!/usr/bin/env python3
"""
Silicon DFT Calculation Example

This script demonstrates a plane-wave DFT calculation for bulk silicon
in the diamond structure. Since this is an educational code without
full pseudopotential support, we use a simplified model potential.

The crystal structure is:
- Diamond structure (FCC lattice with 2-atom basis)
- Lattice constant: 5.43 Angstrom = 10.263 Bohr
- 8 valence electrons (4 per Si atom)

Why this example uses fractional occupations
--------------------------------------------
Real silicon fills four bands completely. The Gaussian wells used here do not
reproduce that. They are deepest at the nuclei, so they pull the s-like states
down and leave the p-like states high. At Gamma, three single levels lie
lowest. The fourth electron pair then falls into a threefold degenerate level.

Filling just one of those three states breaks the cubic symmetry of the
density. The level splits, the states swap places, and the SCF loop has no
steady solution, however small the mixing parameter. Gaussian smearing shares
the pair equally among the three states, which keeps the symmetry and gives
the loop a solution to converge to:

    f_i = erfc((eps_i - mu) / sigma),    sum_i f_i = 8

The model is therefore metallic at Gamma, unlike real silicon. Use
``silicon_upf.py`` for silicon with a real pseudopotential.
"""

import numpy as np
import sys
import os
import warnings

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.constants import HA_TO_EV, BOHR_TO_ANG, ANG_TO_BOHR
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


def create_silicon_crystal():
    """
    Create diamond silicon crystal structure.
    
    Diamond structure:
    - FCC lattice with 2-atom basis
    - Atom 1: (0, 0, 0)
    - Atom 2: (1/4, 1/4, 1/4)
    
    Returns:
        Crystal object, lattice constant in Bohr
    """
    # Silicon lattice constant
    a_ang = 5.43  # Angstrom
    a_bohr = a_ang * ANG_TO_BOHR  # Convert to Bohr
    
    # FCC primitive cell
    lattice = Lattice.fcc(a_bohr)
    
    # Create crystal
    crystal = Crystal(lattice)
    
    # Add two silicon atoms (diamond basis)
    # In FCC primitive cell, positions are:
    # Atom 1: (0, 0, 0)
    # Atom 2: (1/4, 1/4, 1/4) in conventional cell = (1/2, 1/2, 1/2) in primitive
    # Actually for FCC primitive: (0,0,0) and (1/4,1/4,1/4) in primitive coords
    crystal.add_atom('Si', [0.0, 0.0, 0.0], zion=4)
    crystal.add_atom('Si', [0.25, 0.25, 0.25], zion=4)
    
    return crystal, a_bohr


def create_silicon_potential(lattice, fft_shape, v_depth=1.0, r_c=1.5):
    """
    Create a simplified silicon-like potential.
    
    For educational purposes, we use a simple Gaussian model potential
    that is numerically stable and captures qualitative features.
    
    V(r) = -V_depth * exp(-r^2 / r_c^2) for each atom
    
    Args:
        lattice: Lattice object
        fft_shape: FFT grid shape
        v_depth: Depth of potential well (Hartree)
        r_c: Characteristic radius (Bohr)
    """
    atoms = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]])
    return create_periodic_gaussian_model_potential(
        lattice, atoms, fft_shape, depth=v_depth, r_c=r_c)


class SiliconSCF:
    """
    SCF solver for bulk silicon.
    """
    
    def __init__(self, ecut=5.0, n_bands=9):
        """
        Initialize silicon SCF calculation.
        
        Args:
            ecut: Energy cutoff in Hartree
            n_bands: Number of bands to compute. The default of 9 ends just
                above a threefold degenerate level. Cutting through a
                partly occupied level would break the crystal symmetry.
        """
        print("=" * 60)
        print("Silicon DFT Calculation (Educational)")
        print("=" * 60)
        
        # Create crystal structure
        self.crystal, self.a = create_silicon_crystal()
        self.lattice = self.crystal.lattice
        self.volume = self.lattice.volume
        
        print(f"\nCrystal: Diamond Silicon")
        print(f"Lattice constant: {self.a:.4f} Bohr ({self.a * BOHR_TO_ANG:.4f} Ang)")
        print(f"Primitive cell volume: {self.volume:.4f} Bohr^3")
        print(f"Atoms: {self.crystal.natoms}")
        
        # Number of electrons (4 valence per Si)
        self.n_electrons = 8
        if not isinstance(n_bands, (int, np.integer)) or n_bands < 1:
            raise ValueError("n_bands must be a positive integer.")
        if 2 * n_bands < self.n_electrons:
            raise ValueError(
                f"n_bands={n_bands} cannot hold {self.n_electrons} electrons; "
                f"at least {self.n_electrons // 2} bands are required.")
        
        # Parameters
        self.ecut = ecut
        self.n_bands = n_bands
        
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
        print(f"Bands: {n_bands}")
        print(f"Electrons: {self.n_electrons}")
        
        print("Sampling: Gamma-only (1 k-point)")
        
        # External potential (model pseudopotential)
        print("\nBuilding model pseudopotential...")
        self.v_ext = create_silicon_potential(self.lattice, self.fft_shape)
        
        # Hamiltonian
        self.hamiltonian = Hamiltonian(self.gvec, self.volume, fft_shape=self.fft_shape)
        
        # Eigensolver
        self.eigensolver = PCGEigensolver(self.npw, self.n_bands)
        
        # Mixer - simple linear mixing. Slower than Broyden/Pulay, but the
        # algorithm is one line and easy to reason about.
        self.mixer = LinearMixer(alpha=0.3)
        
        # Fractional occupations (see the module docstring).
        self.smearing = create_smearing('gaussian', sigma=0.01)
        self.fermi_level = None
        self.smearing_correction = 0.0
        
        # Storage used by the current single-k SCF path.
        self.evecs = None
        self.evals = None
        self.rho_r = None
        self.rho_g = None
        self.occupations = None
    
    def run(self, max_iter=50, tol=1e-6, verbose=True, density_tol=1e-7):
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
            print(f"{'Iter':>4} {'E_model (Ha)':>16} {'dE (Ha)':>12} {'dE (eV)':>12}")
            print("-" * 50)
        
        for scf_iter in range(1, max_iter + 1):
            # Build potentials
            self._build_potential()
            
            # Solve eigenvalue problem
            n_converged, _ = self.eigensolver.solve(
                ham_apply=self.hamiltonian.apply,
                ham_diag=self.hamiltonian.get_diagonal(),
                evecs=self.evecs,
                evals=self.evals,
                tol=1e-8,
                max_iter=200
            )
            self._update_occupations()
            
            # Compute the output density and residual before mixing.
            rho_new = self._compute_density()
            rho_r_new = self._g_to_r_density(rho_new)
            rho_g_old = self.rho_g
            self.density_residual = np.sqrt(np.mean((rho_r_new - self.rho_r)**2))
            self.rho_g, self.rho_r = rho_new, rho_r_new
            self.iterations = scf_iter
            self._build_potential()

            # Evaluate energy for the output density, including the final iteration.
            energy = self._compute_total_energy()
            
            # Check convergence
            de = abs(energy - energy_old)
            
            if verbose:
                print(f"{scf_iter:4d} {energy:16.8f} {de:12.2e} {de * HA_TO_EV:12.2e}")
            
            if de < tol and self.density_residual < density_tol and scf_iter > 1:
                self.converged = True
                print("-" * 50)
                print(f"SCF CONVERGED in {scf_iter} iterations")
                break

            if scf_iter == max_iter:
                break

            # Mix densities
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
        
        # Print final results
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
        """Transform density from real space to G-space."""
        rho_fft = np.fft.fftn(rho_r) / self.n_fft
        return self.density_gvec.map_from_fft_grid(rho_fft)
    
    def _g_to_r_density(self, rho_g):
        """Transform density from G-space to real space."""
        rho_fft = self.density_gvec.map_to_fft_grid(rho_g, self.fft_shape)
        rho_r = np.fft.ifftn(rho_fft) * self.n_fft
        return np.real(rho_r)
    
    def _build_potential(self):
        """Build effective potential."""
        # Hartree potential
        v_hartree_g = compute_hartree_potential(self.rho_g, self.density_gvec.norms)
        
        # Transform to real space
        v_hartree_fft = self.density_gvec.map_to_fft_grid(v_hartree_g, self.fft_shape)
        v_hartree_r = np.real(np.fft.ifftn(v_hartree_fft) * self.n_fft)
        
        # XC potential
        rho_real = np.maximum(np.real(self.rho_r), 1e-20)
        v_xc_r, self._exc_r = lda_xc(rho_real)
        
        # Total local potential
        v_local_r = v_hartree_r + v_xc_r + self.v_ext
        
        # Set in Hamiltonian
        self.hamiltonian.set_local_potential(v_local_r)
    
    def _compute_density(self):
        """Compute new density from wavefunctions."""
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
        """Print final calculation results."""
        print("\n" + "=" * 60)
        print("CALCULATION RESULTS")
        print("=" * 60)
        
        print("\nElectronic energy in model potential: "
              f"{energy:.8f} Ha ({energy * HA_TO_EV:.6f} eV)")
        
        print(f"\nEigenvalues (Gamma point):")
        print(f"{'Band':>6} {'Energy (Ha)':>14} {'Energy (eV)':>14} {'Occ':>8}")
        print("-" * 44)
        for i in range(self.n_bands):
            print(f"{i+1:6d} {self.evals[i]:14.6f} {self.evals[i]*HA_TO_EV:14.6f} "
                  f"{self.occupations[i]:8.2f}")
        
        if self.fermi_level is not None:
            print(f"\nFermi level: {self.fermi_level:.6f} Ha "
                  f"({self.fermi_level * HA_TO_EV:.6f} eV)")
            print(f"Smearing correction: {self.smearing_correction:.8f} Ha")
        
        # A gap exists only between completely filled and empty bands.
        n_occ = self.n_electrons // 2
        partly_filled = (self.occupations > 0.01) & (self.occupations < 1.99)
        if np.any(partly_filled):
            print("\nNo band gap: the highest occupied level is partly filled.")
            print("(The model potential is metallic at Gamma; real silicon is not.)")
        elif n_occ < self.n_bands:
            levels = np.sort(self.evals)
            gap = levels[n_occ] - levels[n_occ - 1]
            print(f"\nBand gap: {gap:.4f} Ha ({gap * HA_TO_EV:.4f} eV)")
            print("(Note: This is a Gamma-point gap with model potential)")
        
        print("=" * 60)


def main():
    """Run silicon calculation."""
    # Fixed seed so the random initial wavefunctions -- and hence the
    # SCF trajectory printed in the book -- are reproducible.
    np.random.seed(42)
    print("\n" + "#" * 60)
    print("# Educational Silicon DFT Calculation")
    print("#" * 60)
    
    # Create and run silicon SCF
    si_scf = SiliconSCF(
        ecut=5.0,        # Higher cutoff for accuracy
        n_bands=9        # Ends above a threefold degenerate level
    )
    
    # Use looser tolerance for educational demonstration
    energy = si_scf.run(max_iter=60, tol=1e-4)
    
    print("\n" + "#" * 60)
    print("# Calculation Complete!")
    print("#" * 60 + "\n")
    
    return energy


if __name__ == "__main__":
    main()
