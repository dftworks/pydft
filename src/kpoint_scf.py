#!/usr/bin/env python3
"""
K-point-sampled SCF solver for plane-wave DFT.

Compared with `scf.py` (Gamma-point only), this module makes three
periodic-system ingredients explicit:
1. Brillouin-zone integration through weighted k-points,
2. global occupation filling across all (k, band) states,
3. optional non-local pseudopotential projectors at each k-point.
"""

import numpy as np
from .constants import HA_TO_EV
from .gvector import GVector
import warnings
from .xc import lda_xc, compute_xc_energy, compute_xc_potential_energy
from .hartree import compute_hartree_potential, compute_hartree_energy
from .hamiltonian import Hamiltonian, g_to_r
from .eigensolver import (
    PCGEigensolver, random_initial_guess, warn_unconverged_bands)
from .mixing import LinearMixer
from .smearing import create_smearing, find_fermi_level
from .kpoints import _monkhorst_pack_fractional
from .symmetry import DensitySymmetrizer, find_symmetry_operations


def generate_monkhorst_pack(nk1, nk2, nk3, shift=(0.0, 0.0, 0.0)):
    """
    Generate Monkhorst-Pack k-point mesh.
    
    Args:
        nk1, nk2, nk3: Number of k-points along each reciprocal lattice direction
        shift: Optional grid shift per direction. A Rust/spglib-style convention
               is used here: 0.0 means Gamma-centered, 1.0 means half-grid shift.
        
    Returns:
        kpoints_frac: Array of fractional k-points (nk, 3)
        weights: Array of k-point weights (nk,)
    """
    return _monkhorst_pack_fractional((nk1, nk2, nk3), shift)


def reduce_kpoints_by_symmetry(kpoints_frac, weights, tol=1e-8):
    """
    Reduce k-points using time-reversal symmetry: k and -k are equivalent.
    
    This is a simple reduction; full space group symmetry would be more complete.
    
    Args:
        kpoints_frac: Fractional k-points
        weights: K-point weights
        tol: Tolerance for comparing k-points
        
    Returns:
        kpoints_reduced: Reduced k-point set
        weights_reduced: Updated weights
    """
    nk = len(kpoints_frac)
    used = np.zeros(nk, dtype=bool)
    kpoints_reduced = []
    weights_reduced = []
    
    for i in range(nk):
        if used[i]:
            continue
        
        k = kpoints_frac[i]
        w = weights[i]
        
        # Check if -k is in the set (and not the same as k)
        for j in range(i+1, nk):
            if used[j]:
                continue
            
            # Check if k[j] == -k[i] (mod 1)
            diff = kpoints_frac[j] + k
            diff = diff - np.round(diff)  # Bring to [-0.5, 0.5]
            
            if np.allclose(diff, 0, atol=tol):
                w += weights[j]
                used[j] = True
        
        kpoints_reduced.append(k)
        weights_reduced.append(w)
        used[i] = True
    
    return np.array(kpoints_reduced), np.array(weights_reduced)


class KPointData:
    """
    Stores data for a single k-point.
    
    Attributes:
        k_frac: Fractional coordinates
        k_cart: Cartesian coordinates
        weight: K-point weight
        evecs: Eigenvectors (npw, nbands)
        evals: Eigenvalues (nbands,)
        occupations: Band occupations (nbands,)
    """
    
    def __init__(self, k_frac, k_cart, weight, gvec, nbands):
        self.k_frac = np.array(k_frac)
        self.k_cart = np.array(k_cart)
        self.weight = weight
        self.gvec = gvec  # plane waves with 0.5*|k+G|^2 < ecut
        self.npw = gvec.npw
        self.nbands = nbands
        
        # Will be initialized during SCF
        self.evecs = None
        self.evals = None
        self.occupations = None
        
        # 0.5*|k+G|^2 kinetic energies
        self.kg_squared = None
        
        # Non-local projectors (precomputed for this k-point)
        self.full_projectors = None


class KPointSCF:
    """
    SCF solver with proper k-point sampling.
    
    This class handles:
    - Monkhorst-Pack k-point generation
    - Eigenvalue problems at each k-point
    - Density summation over k-points
    - Total energy with k-point integration
    """
    
    def __init__(self, lattice, gvec, volume, n_electrons, n_bands,
                 vloc_g, nlpot=None, ewald_energy=0.0,
                 atom_positions=None, species=None):
        """
        Initialize the k-point SCF solver.
        
        Args:
            lattice: Lattice object
            gvec: GVector object
            volume: Cell volume
            n_electrons: Number of electrons
            n_bands: Number of bands to compute
            vloc_g: Local potential in G-space (complex array)
            nlpot: NonlocalPotential, or PseudopotentialSet for several
                elements (optional)
            ewald_energy: Ion-ion energy
            atom_positions: Fractional positions (natoms, 3). When given, the
                density is symmetrized with the operations of the crystal.
                A shifted k-mesh needs this; see symmetry.py.
            species: One label per atom (default: all atoms alike)
        """
        self.lattice = lattice
        self.gvec = gvec
        self.volume = volume
        self.n_electrons = n_electrons
        self.n_bands = n_bands
        self.nlpot = nlpot
        self.ewald_energy = ewald_energy
        
        self.npw = gvec.npw
        if (not isinstance(n_bands, (int, np.integer)) or not 1 <= n_bands <= self.npw
                or not np.isfinite(n_electrons) or not 0 <= n_electrons <= 2*n_bands):
            raise ValueError("Require 1 <= n_bands <= npw and 0 <= n_electrons <= 2*n_bands.")
        self.density_gvec = GVector(lattice, 4 * gvec.ecut)
        self.fft_shape = self.density_gvec.get_fft_grid_size(factor=2)
        self.n_fft = np.prod(self.fft_shape)

        # Accept legacy orbital-sphere potentials by embedding their Miller
        # coefficients in the density sphere; new UPF paths supply the full
        # local-potential sphere directly.
        vloc_g = np.asarray(vloc_g, dtype=complex)
        if vloc_g.shape == (self.density_gvec.npw,):
            self.vloc_g = vloc_g.copy()
        elif vloc_g.shape == (self.gvec.npw,):
            self.vloc_g = np.zeros(self.density_gvec.npw, dtype=complex)
            density_index = {
                tuple(miller): i for i, miller in enumerate(self.density_gvec.miller)
            }
            for miller, value in zip(self.gvec.miller, vloc_g):
                self.vloc_g[density_index[tuple(miller)]] = value
        else:
            raise ValueError(
                "vloc_g must match either the orbital or density G-vector sphere."
            )
        
        # Crystal symmetry, used to symmetrize the density.
        self.symmetrizer = None
        if atom_positions is not None:
            self.symmetrizer = DensitySymmetrizer(
                self.density_gvec,
                find_symmetry_operations(lattice, atom_positions, species))
        
        # Reciprocal lattice vectors
        self.b = lattice.reciprocal_vectors
        
        # K-point data (each entry stores its own eigenpairs/occupations).
        self.kpoints = []
        self.nk = 0
        
        # Density
        self.rho_r = None
        self.rho_g = None
        
        # Potentials
        self.v_local_r = None
        self._v_hartree_r = None
        self._v_xc_r = None
        self._exc_r = None

        # Occupation metadata
        self.fermi_level = None
        self.smearing_name = None
        self.smearing = None
        self.energy_label = None
        self.internal_energy = None
        self.smearing_correction = 0.0
        self.free_energy = None
        self.total_energy = None
        
        # Hamiltonian template
        self.hamiltonian = Hamiltonian(gvec, volume, fft_shape=self.fft_shape)
    
    def setup_kpoints(self, nk1, nk2, nk3, shift=(0.0, 0.0, 0.0), 
                      use_symmetry=True):
        """
        Set up Monkhorst-Pack k-point mesh.
        
        Args:
            nk1, nk2, nk3: K-mesh dimensions
            shift: Grid shift
            use_symmetry: Whether to reduce by time-reversal symmetry
        """
        if any(not isinstance(n, (int, np.integer)) or n < 1 for n in (nk1, nk2, nk3)):
            raise ValueError("K-mesh dimensions must be positive integers.")
        # Step 1: build full Monkhorst-Pack mesh.
        kpoints_frac, weights = generate_monkhorst_pack(nk1, nk2, nk3, shift)
        
        # Step 2: optionally reduce using time-reversal symmetry (k <-> -k).
        if use_symmetry:
            kpoints_frac, weights = reduce_kpoints_by_symmetry(kpoints_frac, weights)
        
        self.nk = len(kpoints_frac)
        self.kpoints = []
        
        print(f"\nK-point mesh: {nk1}x{nk2}x{nk3}")
        print(f"Total k-points: {nk1*nk2*nk3}")
        print(f"Irreducible k-points: {self.nk}")
        
        for ik in range(self.nk):
            k_frac = kpoints_frac[ik]
            k_cart = k_frac[0]*self.b[0] + k_frac[1]*self.b[1] + k_frac[2]*self.b[2]
            
            # Each k-point has its own plane waves: 0.5*|k+G|^2 < ecut.
            gvec_k = GVector(self.lattice, self.gvec.ecut, k_cart)
            if gvec_k.npw < self.n_bands:
                raise ValueError(
                    f"K-point {k_frac} has only {gvec_k.npw} plane waves for "
                    f"{self.n_bands} bands; increase the cutoff.")
            kdata = KPointData(k_frac, k_cart, weights[ik], gvec_k, self.n_bands)
            
            # Kinetic diagonal 0.5*|k+G|^2 is k-dependent.
            kdata.kg_squared = gvec_k.get_kinetic_energies(k_cart)
            
            # Precompute non-local projectors for this k-point
            if self.nlpot is not None:
                kdata.full_projectors = self.nlpot.get_full_projectors(
                    k_cart, gvec_k)
            
            # Initialize eigenvectors
            kdata.evecs = random_initial_guess(kdata.npw, self.n_bands)
            kdata.evals = np.zeros(self.n_bands)
            
            self.kpoints.append(kdata)
    
    def _build_potential(self):
        """Build effective local potential from current density."""
        # Hartree: rho(G) -> V_H(G) -> V_H(r)
        v_hartree_g = compute_hartree_potential(self.rho_g, self.density_gvec.norms)
        v_hartree_fft = self.density_gvec.map_to_fft_grid(v_hartree_g, self.fft_shape)
        self._v_hartree_r = np.real(np.fft.ifftn(v_hartree_fft) * self.n_fft)
        
        # XC: local functional in real space.
        rho_real = np.maximum(np.real(self.rho_r), 1e-20)
        self._v_xc_r, self._exc_r = lda_xc(rho_real)
        
        # Local ionic pseudopotential is provided in reciprocal space.
        vloc_fft = self.density_gvec.map_to_fft_grid(self.vloc_g, self.fft_shape)
        vloc_r = np.real(np.fft.ifftn(vloc_fft) * self.n_fft)
        
        # Total local potential
        self.v_local_r = self._v_hartree_r + self._v_xc_r + vloc_r
        
        self.hamiltonian.set_local_potential(self.v_local_r)
    
    def _apply_hamiltonian(self, psi, kdata):
        """
        Apply Hamiltonian at a specific k-point.
        
        Args:
            psi: Wavefunction in G-space
            kdata: KPointData object
            
        Returns:
            H|psi> in G-space
        """
        # The basis and kinetic term depend on k; set them before applying H.
        self.hamiltonian.set_basis(kdata.gvec, kdata.k_cart)
        
        # Local part (kinetic + local potential)
        hpsi = self.hamiltonian.apply(psi)
        
        # Non-local part
        if self.nlpot is not None and kdata.full_projectors is not None:
            hpsi += self.nlpot.apply_vnl(psi, kdata.full_projectors)
        
        return hpsi
    
    def _solve_eigenvalue(self, kdata, tol=1e-7, max_iter=100):
        """
        Solve eigenvalue problem for a single k-point.
        
        Args:
            kdata: KPointData object
            tol: Convergence tolerance
            max_iter: Maximum iterations
        """
        # Kinetic diagonal used by both H apply and the preconditioner.
        self.hamiltonian.set_basis(kdata.gvec, kdata.k_cart)
        
        def ham_apply(psi):
            return self._apply_hamiltonian(psi, kdata)
        
        eigensolver = PCGEigensolver(kdata.npw, self.n_bands)
        n_converged, _ = eigensolver.solve(
            ham_apply=ham_apply,
            ham_diag=self.hamiltonian.get_diagonal(),
            evecs=kdata.evecs,
            evals=kdata.evals,
            tol=tol,
            max_iter=max_iter
        )
        return n_converged
    
    def _compute_density(self):
        """
        Compute electron density from wavefunctions at all k-points.
        
        rho(r) = sum_k w_k sum_n f_nk |psi_nk(r)|^2
        """
        rho_r_new = np.zeros(self.fft_shape, dtype=float)
        
        for kdata in self.kpoints:
            for n in range(self.n_bands):
                if abs(kdata.occupations[n]) < 1e-10:
                    continue
                
                psi_r = g_to_r(kdata.evecs[:, n], kdata.gvec, 
                              self.fft_shape, self.volume)
                rho_r_new += kdata.weight * kdata.occupations[n] * np.abs(psi_r)**2
        
        return rho_r_new
    
    def _sort_kpoint_eigensystems(self):
        """Sort eigenvalues (ascending) and reorder eigenvectors consistently."""
        for kdata in self.kpoints:
            order = np.argsort(kdata.evals)
            kdata.evals = kdata.evals[order]
            kdata.evecs = kdata.evecs[:, order]

    def _update_occupations(self, smearing='fd', temperature=300.0, sigma=0.01):
        """
        Update occupations by global Fermi-level filling over all k-points.

        This mirrors the Rust workflow more closely than fixed band-index filling and
        avoids locking in an incorrect excited-state occupancy pattern.
        """
        if self.nk == 0:
            raise RuntimeError("No k-points available to set occupations.")

        evals = np.array([kdata.evals for kdata in self.kpoints], dtype=float)
        weights = np.array([kdata.weight for kdata in self.kpoints], dtype=float)

        smearing_obj = create_smearing(smearing, temperature=temperature, sigma=sigma)
        fermi_level, occupations = find_fermi_level(
            eigenvalues=evals,
            weights=weights,
            n_electrons=self.n_electrons,
            smearing=smearing_obj,
            spin_factor=2.0,
        )

        for ik, kdata in enumerate(self.kpoints):
            kdata.occupations = occupations[ik]

        self.fermi_level = fermi_level
        self.smearing_name = smearing_obj.name
        self.smearing = smearing_obj
        if smearing_obj.name == "Fermi-Dirac":
            self.energy_label = "Helmholtz free energy"
        elif smearing_obj.name == "Fixed":
            self.energy_label = "Internal energy"
        else:
            self.energy_label = "Smearing-corrected energy"

    def _validate_total_charge(self, tol=1e-8):
        """Sanity-check that occupations reproduce the requested electron count."""
        n_from_occ = 0.0
        for kdata in self.kpoints:
            n_from_occ += kdata.weight * np.sum(kdata.occupations)

        if abs(n_from_occ - self.n_electrons) > tol:
            raise RuntimeError(
                f"Occupation mismatch: got {n_from_occ:.10f} electrons, "
                f"expected {self.n_electrons:.10f}"
            )
    
    def _compute_band_energy(self):
        """Compute total band energy sum_k w_k sum_n f_nk e_nk."""
        e_band = 0.0
        for kdata in self.kpoints:
            e_band += kdata.weight * np.sum(kdata.occupations * kdata.evals)
        return e_band
    
    def _compute_smearing_correction(self):
        """Integrate each scheme's energy correction over k and spin."""
        if self.smearing is None:
            return 0.0
        correction = 0.0
        for kdata in self.kpoints:
            per_spin = self.smearing.energy_correction(
                kdata.evals, self.fermi_level
            )
            correction += kdata.weight * 2.0 * np.sum(per_spin)
        return correction

    def _compute_total_energy(self):
        """Compute internal and smearing-corrected energies of output orbitals.

        E = T + E_local + E_nonlocal + E_H[rho] + E_xc[rho] + E_ion.
        Fermi-Dirac reports E-TS. Gaussian and Methfessel-Paxton report their
        smearing-corrected integration energy; fixed occupations report E.
        """
        e_kinetic = 0.0
        e_nonlocal = 0.0
        for kdata in self.kpoints:
            for n, occ in enumerate(kdata.occupations):
                psi = kdata.evecs[:, n]
                e_kinetic += kdata.weight * occ * np.dot(np.abs(psi)**2,
                                                        kdata.kg_squared)
                if self.nlpot is not None:
                    e_nonlocal += kdata.weight * occ * np.vdot(
                        psi, self.nlpot.apply_vnl(psi, kdata.full_projectors)).real
        vloc_fft = self.density_gvec.map_to_fft_grid(self.vloc_g, self.fft_shape)
        vloc_r = np.fft.ifftn(vloc_fft).real * self.n_fft
        e_local = np.sum(self.rho_r * vloc_r) * self.volume / self.n_fft
        e_hartree = compute_hartree_energy(self.rho_g, self.density_gvec.norms,
                                          self.volume)
        rho_real = np.maximum(self.rho_r.real, 1e-20)
        _, exc = lda_xc(rho_real)
        e_xc = compute_xc_energy(rho_real, exc, self.volume, self.n_fft)
        self.internal_energy = (
            e_kinetic + e_local + e_nonlocal + e_hartree + e_xc + self.ewald_energy
        )
        self.smearing_correction = self._compute_smearing_correction()
        self.total_energy = self.internal_energy + self.smearing_correction
        self.free_energy = (
            self.total_energy if self.energy_label == "Helmholtz free energy" else None
        )
        return self.total_energy

    def _r_to_g(self, arr_r):
        """Transform from real space to G-space."""
        arr_fft = np.fft.fftn(arr_r) / self.n_fft
        return self.density_gvec.map_from_fft_grid(arr_fft)
    
    def _g_to_r(self, arr_g):
        """Transform from G-space to real space."""
        arr_fft = self.density_gvec.map_to_fft_grid(arr_g, self.fft_shape)
        return np.real(np.fft.ifftn(arr_fft) * self.n_fft)
    
    def run(
        self,
        max_iter=60,
        tol=1e-6,
        mixing_alpha=0.2,
        verbose=True,
        smearing='fd',
        temperature=300.0,
        sigma=0.01,
        density_tol=1e-7,
    ):
        """
        Run SCF calculation with k-point sampling.
        
        Args:
            max_iter: Maximum SCF iterations
            tol: Energy convergence tolerance
            mixing_alpha: Density mixing parameter
            verbose: Print progress
            smearing: Occupation scheme ('fd', 'gaussian', 'mp', 'fixed', ...)
            temperature: Electronic temperature (K) used by FD smearing
            sigma: Smearing width (Ha) for Gaussian/MP schemes
            density_tol: RMS density residual tolerance (electrons/Bohr^3)
            
        Returns:
            Total energy in Hartree
        """
        if (not isinstance(max_iter, (int, np.integer)) or max_iter < 1
                or not np.isfinite(tol) or tol <= 0
                or not np.isfinite(density_tol) or density_tol <= 0
                or not np.isfinite(mixing_alpha) or not 0 < mixing_alpha <= 1):
            raise ValueError("Use positive tolerances, max_iter >= 1 and 0 < mixing_alpha <= 1.")
        self.converged = False
        self.iterations = 0
        self.density_residual = np.inf
        if self.nk == 0:
            raise RuntimeError("No k-points set up. Call setup_kpoints() first.")
        
        if verbose:
            print("\n" + "-" * 70)
            print("SCF Calculation with K-point Sampling")
            print("-" * 70)
            print(f"K-points: {self.nk}")
            print(f"Bands: {self.n_bands}")
            print(f"Electrons: {self.n_electrons}")
        
        # Phase 0: start from a neutral uniform density.
        rho_0 = self.n_electrons / self.volume
        self.rho_r = np.full(self.fft_shape, rho_0, dtype=float)
        self.rho_g = self._r_to_g(self.rho_r)
        
        # Set initial occupations from a global Fermi level.
        self._update_occupations(smearing=smearing, temperature=temperature, sigma=sigma)
        self._validate_total_charge()
        
        # Use linear mixing for predictable and easy-to-explain behavior.
        mixer = LinearMixer(alpha=mixing_alpha)
        
        energy_old = 0.0

        
        if verbose:
            print(f"\n{'Iter':>4} {'SCF objective (Ha)':>18} {'dE (Ha)':>12}")
            print("-" * 35)
        
        for scf_iter in range(1, max_iter + 1):
            # Phase 1: rho -> V_eff
            self._build_potential()
            
            # Phase 2: solve eigenproblem independently at each k-point.
            n_converged = sum(self._solve_eigenvalue(kdata)
                              for kdata in self.kpoints)

            # Phase 3: reorder bands and refill occupations globally.
            self._sort_kpoint_eigensystems()
            self._update_occupations(smearing=smearing, temperature=temperature, sigma=sigma)
            self._validate_total_charge()
            
            # Phase 4: orbitals -> rho_new
            rho_r_new = self._compute_density()
            rho_g_new = self._r_to_g(rho_r_new)
            if self.symmetrizer is not None:
                rho_g_new = self.symmetrizer.apply(rho_g_new)
                rho_r_new = self._g_to_r(rho_g_new)
            
            # Evaluate energy and retain a consistent output state, including
            # on iteration exhaustion. Mix only if another iteration follows.
            self.iterations = scf_iter
            self.density_residual = np.sqrt(np.mean((rho_r_new - self.rho_r)**2))
            rho_g_old = self.rho_g
            self.rho_g = rho_g_new
            self.rho_r = rho_r_new
            self._build_potential()
            
            e_total = self._compute_total_energy()
            
            de = abs(e_total - energy_old)
            
            if verbose:
                print(f"{scf_iter:4d} {e_total:14.8f} {de:12.2e}")
            
            # Check convergence
            if de < tol and self.density_residual < density_tol and scf_iter > 1:
                self.converged = True
                if verbose:
                    print("-" * 35)
                    print(f"SCF converged in {scf_iter} iterations")
                break
            
            if scf_iter == max_iter:
                break

            # Phase 5: mix and continue the fixed-point iteration.
            self.rho_g = mixer.mix(rho_g_old, rho_g_new)
            self.rho_r = self._g_to_r(self.rho_g)
            
            energy_old = e_total
        
        warn_unconverged_bands(n_converged, self.nk * self.n_bands,
                               "Last SCF step, all k-points")
        if not self.converged:
            warnings.warn(f"SCF did not converge after {self.iterations} iterations; "
                          f"density residual={self.density_residual:.3g} e/Bohr^3",
                          RuntimeWarning, stacklevel=2)
        self.total_energy = e_total
        return e_total
    
    def print_results(self):
        """Print SCF results and return a band gap in eV when one exists."""
        if self.total_energy is None:
            raise RuntimeError("SCF results are unavailable; call run() first.")

        print("\n" + "=" * 70)
        print("RESULTS")
        print("=" * 70)
        
        print(f"\n{self.energy_label}: {self.total_energy:.8f} Ha "
              f"({self.total_energy * HA_TO_EV:.6f} eV)")
        print(f"Internal energy: {self.internal_energy:.8f} Ha")
        print(f"Smearing correction: {self.smearing_correction:.8f} Ha")
        print(f"Ewald energy: {self.ewald_energy:.8f} Ha")
        if self.fermi_level is not None:
            print(f"Fermi level: {self.fermi_level:.8f} Ha "
                  f"({self.fermi_level * HA_TO_EV:.6f} eV)")
        if self.smearing_name is not None:
            print(f"Occupation scheme: {self.smearing_name}")
        
        print(f"\nEigenvalues at each k-point:")
        for ik, kdata in enumerate(self.kpoints):
            print(f"\n  K-point {ik+1}: ({kdata.k_frac[0]:.4f}, "
                  f"{kdata.k_frac[1]:.4f}, {kdata.k_frac[2]:.4f}), "
                  f"weight = {kdata.weight:.4f}")
            print(f"  {'Band':>6} {'E (Ha)':>12} {'E (eV)':>12} {'Occ':>6}")
            print("  " + "-" * 38)
            for n in range(min(8, self.n_bands)):
                print(f"  {n+1:6d} {kdata.evals[n]:12.6f} "
                      f"{kdata.evals[n]*HA_TO_EV:12.6f} "
                      f"{kdata.occupations[n]:6.2f}")
        
        # Find occupied and empty states from the computed occupations. Smearing
        # leaves a small tail in every band: with Fermi-Dirac filling at 300 K a
        # level 0.23 eV from mu is 1e-4 away from full or empty. Count a level
        # as partially occupied only when it is off by more than 1 percent.
        occupation_tol = 0.01 * 2.0
        occupied_energies = []
        empty_energies = []
        partially_occupied = False
        for kdata in self.kpoints:
            full = kdata.occupations >= 2.0 - occupation_tol
            empty = kdata.occupations <= occupation_tol
            partial = ~(full | empty)
            partially_occupied |= np.any(partial)
            occupied_energies.extend(kdata.evals[full])
            empty_energies.extend(kdata.evals[empty])

        gap = None
        if partially_occupied:
            print("\nBand gap not reported: partially occupied bands are present.")
        elif not occupied_energies:
            print("\nBand gap not reported: there are no occupied bands.")
        elif not empty_energies:
            print("\nBand gap not reported: there are no empty bands.")
        else:
            gap_ha = min(empty_energies) - max(occupied_energies)
            if gap_ha > 1e-10:
                gap = gap_ha * HA_TO_EV
                print(f"\nBand gap: {gap:.4f} eV")
            else:
                print("\nBand gap not reported: occupied and empty bands overlap or touch.")
        print("=" * 70)
        
        return gap
    
    def get_converged_potential(self):
        """Return the converged local potential in real space."""
        return self.v_local_r
