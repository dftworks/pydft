#!/usr/bin/env python3
"""
Non-local Pseudopotential Handling for Plane-Wave DFT.

This module provides classes to compute local and non-local pseudopotential
contributions in G-space from UPF files.

The Kleinman-Bylander separable form is used for the non-local potential:
    V_nl |psi> = sum_{lm} sum_atoms D_l |beta_lm> <beta_lm|psi>
    
where beta_lm(G) = beta_l(|k+G|) * Y_lm(k+G)
"""

import numpy as np
from .constants import TWOPI
from .real_spherical import real_spherical_harmonic
from .upf_reader import UPFPseudopotential
from .gvector import GVector


def compute_ylm_for_kg(l, m, kg_cart):
    """Compute real spherical harmonic Y_lm for an array of k+G vectors."""
    return real_spherical_harmonic(l, m, kg_cart[:, 0], kg_cart[:, 1], kg_cart[:, 2])




class NonlocalPotential:
    """
    Handles non-local pseudopotential calculations for a periodic system.
    
    The Kleinman-Bylander separable form factors the non-local potential
    into radial beta projectors and angular/structural parts:
    
        V_nl |psi> = sum_{atom} sum_{l,m} D_l |beta_lm> <beta_lm|psi>
    
    The pipeline from UPF data to a full projector ready for use is:
    
        1. ``_compute_beta_g(|k+G|)`` — Spherical Bessel transform of the
           radial beta_l(r) from the UPF file.  Produces beta_l(|k+G|),
           which depends only on the *magnitude* of k+G.
    
        2. ``get_full_projectors(k)`` — Multiplies the radial part by the
           real spherical harmonic Y_lm(k+G_hat) and the per-atom structure
           factor exp(-i G . tau_atom).  The result is the complete
           projector beta_lm(k+G) ready for inner products with psi(G).
    
    This class computes:
    - Local potential V_loc(G) from UPF data
    - Non-local projectors beta(|k+G|) in reciprocal space
    - Application of V_nl to wavefunctions
    
    Attributes:
        psp: UPFPseudopotential object with raw pseudopotential data
        atom_positions: Array of fractional atomic positions (natoms, 3)
        gvec: Orbital G-vector sphere for non-local projectors
        local_gvec: G-vector sphere for the local potential
        vloc_g: Local potential in G-space (complex array)
        beta_g: List of beta projectors at Gamma point
    """
    
    def __init__(self, psp, atom_positions, gvec, volume, local_gvec=None):
        """
        Initialize the non-local potential handler.
        
        Args:
            psp: UPFPseudopotential object
            atom_positions: Fractional atomic positions (natoms, 3)
            gvec: GVector object
            volume: Cell volume in Bohr^3
            local_gvec: Optional GVector for V_loc; defaults to the density
                sphere with cutoff ``4 * gvec.ecut``.
        """
        self._validate_supported_upf_data(psp)
        self.psp = psp
        self.atom_positions = np.asarray(atom_positions)
        self.gvec = gvec
        self.local_gvec = (GVector(gvec.lattice, 4 * gvec.ecut)
                           if local_gvec is None else local_gvec)
        self.volume = volume
        self.npw = gvec.npw
        
        # Compute V_loc(G) with structure factors
        self.vloc_g = self._compute_vloc_g()
        
        # Compute beta projectors at Gamma point
        self.beta_g = self._compute_beta_g(gvec.norms)

    @staticmethod
    def _validate_supported_upf_data(psp):
        """Reject UPF features that this implementation cannot apply exactly."""
        pseudo_type = getattr(psp, "pseudo_type", "")
        # 'SL' (semilocal) files are norm-conserving too. Files without a type
        # are judged by their flags alone.
        if (pseudo_type not in ("", "NC", "SL")
                or getattr(psp, "is_ultrasoft", False)
                or getattr(psp, "is_paw", False)
                or getattr(psp, "is_coulomb", False)):
            raise NotImplementedError(
                f"UPF pseudopotential type {pseudo_type or 'unspecified'!r} is "
                "not supported; only norm-conserving files are. Ultrasoft and "
                "PAW files need an overlap operator and augmentation charges, "
                "and bare Coulomb files have no tabulated potential.")
        if getattr(psp, "has_so", False):
            raise NotImplementedError(
                "UPF spin-orbit projectors (has_so) are not supported; "
                "use a scalar-relativistic file.")
        if getattr(psp, "has_nlcc", False):
            raise NotImplementedError(
                "UPF non-linear core correction (PP_NLCC) is not supported; "
                "the core charge is not included in the XC density.")

        dij = np.asarray(getattr(psp, "dij", np.empty((0, 0))))
        if dij.size == 0 or dij.ndim != 2:
            return
        diagonal = np.diag(np.diag(dij))
        if not np.allclose(dij, diagonal, rtol=1e-10, atol=1e-12):
            raise NotImplementedError(
                "UPF off-diagonal PP_DIJ elements are not supported; "
                "the non-local operator currently applies only diagonal D_ii.")
        
    def _compute_vloc_g(self):
        """
        Compute local potential in G-space from UPF.
        
        Returns:
            Complex array of V_loc(G) values with structure factors
        """
        # The local potential must include Fourier modes up to the density
        # cutoff so multiplication by V_loc has all G-G' components.
        gvec = self.local_gvec
        g_unique = np.unique(np.round(gvec.norms, decimals=8))
        
        # Compute V_loc for each shell
        vloc_shells = self.psp.get_vloc_g(g_unique, self.volume)
        
        # Map shells to G-vectors
        vloc_g = np.zeros(gvec.npw, dtype=complex)
        
        # Create shell index map
        shell_map = {round(g, 8): i for i, g in enumerate(g_unique)}
        
        # Structure factor for each atom
        for atom_pos in self.atom_positions:
            for ig in range(gvec.npw):
                m = gvec.miller[ig]
                g_norm = round(gvec.norms[ig], 8)
                shell_idx = shell_map.get(g_norm, 0)
                
                # Forward Fourier coefficient of V(r-tau): exp(-i G . tau).
                phase = TWOPI * (m[0]*atom_pos[0] + m[1]*atom_pos[1] + m[2]*atom_pos[2])
                sfact = np.exp(-1j * phase)
                
                vloc_g[ig] += vloc_shells[shell_idx] * sfact
        
        return vloc_g
    
    def _compute_beta_g(self, kg_norms):
        """
        Compute beta projectors in reciprocal space.
        
        Args:
            kg_norms: |k+G| values (array of length npw)
            
        Returns:
            List of beta projector arrays
        """
        return self.psp.get_beta_kg(kg_norms, self.volume)
    
    def get_vloc_g(self):
        """Get the local potential in G-space."""
        return self.vloc_g
    
    def compute_structure_factor_phases(self, atom_pos, gvec=None):
        """
        Compute structure factor phases for a single atom.
        
        Args:
            atom_pos: Fractional position of atom (3,)
            gvec: GVector object (default: the Gamma-point sphere)
            
        Returns:
            Complex array of phases exp(-i G . tau)
        """
        gvec = self.gvec if gvec is None else gvec
        phases = np.zeros(gvec.npw, dtype=complex)
        for ig in range(gvec.npw):
            m = gvec.miller[ig]
            phase = TWOPI * (m[0]*atom_pos[0] + m[1]*atom_pos[1] + m[2]*atom_pos[2])
            phases[ig] = np.exp(-1j * phase)
        return phases
    
    def get_full_projectors(self, k_cart, gvec=None):
        """
        Precompute all beta_lm(k+G) * structure_factor(G) projectors for a k-point.
        
        Args:
            k_cart: k-vector in Cartesian coordinates (3,)
            gvec: GVector object holding the plane waves of this k-point
                (default: the Gamma-point sphere)
            
        Returns:
            List of tuples (projector_g, d_ii) for all lm and all atoms.
        """
        gvec = self.gvec if gvec is None else gvec
        beta_radial, kg_cart = self.get_beta_kg(k_cart, gvec)
        
        full_projectors = []
        
        for atom_pos in self.atom_positions:
            phases = self.compute_structure_factor_phases(atom_pos, gvec)
            tau_cart = atom_pos @ gvec.lattice.vectors
            phases *= np.exp(-1j * np.dot(k_cart, tau_cart))
            
            for ibeta in range(self.psp.nbeta):
                l = self.psp.lbeta[ibeta]
                d_ii = self.psp.get_dfact(ibeta)
                beta_r = beta_radial[ibeta]
                
                for m in range(-l, l + 1):
                    # Compute Y_lm for all G at once
                    ylm = compute_ylm_for_kg(l, m, kg_cart)
                    
                    # beta_lm(G) = beta_l(|k+G|) * Y_lm(k+G)
                    # Include structure factor phase
                    proj_g = (-1j)**l * beta_r * ylm * phases
                    
                    full_projectors.append((proj_g, d_ii))
                    
        return full_projectors

    def apply_vnl(self, psi_g, full_projectors=None, k_cart=None, gvec=None):
        """
        Apply non-local potential using (optionally) precomputed projectors.

        Without them, ``k_cart`` (default: Gamma) and ``gvec`` (default: the
        Gamma-point sphere) select the projectors to compute.
        """
        if full_projectors is None:
            if k_cart is None:
                k_cart = np.zeros(3)
            full_projectors = self.get_full_projectors(k_cart, gvec)
            
        vnl_psi = np.zeros_like(psi_g)
        
        for proj_g, d_ii in full_projectors:
            # <beta_lm|psi>
            proj = np.sum(np.conj(proj_g) * psi_g)
            # |beta_lm> D <beta_lm|psi>
            vnl_psi += d_ii * proj * proj_g
        
        return vnl_psi
    
    def get_beta_kg(self, k_cart, gvec=None):
        """
        Compute beta projectors for a specific k-point.
        
        Args:
            k_cart: k-vector in Cartesian coordinates (3,)
            gvec: GVector object (default: the Gamma-point sphere)
            
        Returns:
            Tuple of (beta_kg, kg_cart):
                beta_kg: List of beta projector arrays (radial part)
                kg_cart: Array of k+G Cartesian vectors (npw, 3)
        """
        # Compute k+G for all G-vectors
        gvec = self.gvec if gvec is None else gvec
        kg_cart = gvec.cart + np.asarray(k_cart)
        kg_norms = np.linalg.norm(kg_cart, axis=1)
        
        beta_kg = self._compute_beta_g(kg_norms)
        return beta_kg, kg_cart
    
    def apply_vnl_k(self, psi_g, k_cart, gvec=None):
        """
        Apply non-local potential at a specific k-point.
        
        Args:
            psi_g: Wavefunction in G-space
            k_cart: k-vector in Cartesian coordinates
            gvec: GVector object holding the plane waves of this k-point
                (default: the Gamma-point sphere)
            
        Returns:
            V_nl |psi> in G-space
        """
        return self.apply_vnl(psi_g, k_cart=k_cart, gvec=gvec)
    
    @property
    def zion(self):
        """Ionic charge (valence electrons per atom)."""
        return self.psp.zion
    
    @property
    def nbeta(self):
        """Number of beta projectors."""
        return self.psp.nbeta
    
    def display(self):
        """Display pseudopotential information."""
        self.psp.display()


class PseudopotentialSet:
    """
    Manages pseudopotentials for multiple atomic species.
    
    This class handles systems with multiple elements, each having
    its own pseudopotential file. The non-local operator is the sum over
    elements, V_nl = sum_s V_nl^s, so its projector list is the elements'
    lists joined together.
    
    After ``setup_for_crystal`` the set can be passed to ``KPointSCF`` as
    ``nlpot``, like a single ``NonlocalPotential``. The matching local
    potential is ``get_total_vloc_g(density_gvec)``.
    """
    
    def __init__(self):
        """Initialize empty pseudopotential set."""
        self.pseudopotentials = {}  # element -> UPFPseudopotential
        self.nonlocal_pots = {}     # element -> NonlocalPotential
    
    def add_species(self, element, upf_path):
        """
        Add a pseudopotential for an element.
        
        Args:
            element: Element symbol (e.g., 'Si', 'O')
            upf_path: Path to UPF file
        """
        self.pseudopotentials[element] = UPFPseudopotential(upf_path)
    
    def setup_for_crystal(self, crystal, gvec, volume, local_gvec=None):
        """
        Set up non-local potentials for all species in a crystal.
        
        Args:
            crystal: Crystal object with atom information
            gvec: GVector object
            volume: Cell volume
            local_gvec: Optional GVector for local-potential Fourier modes
        """
        # Group atoms by element
        atoms_by_element = {}
        for atom in crystal.atoms:
            if atom.symbol not in atoms_by_element:
                atoms_by_element[atom.symbol] = []
            atoms_by_element[atom.symbol].append(atom.position)
        
        # Create NonlocalPotential for each element, dropping those of any
        # crystal set up earlier.
        self.nonlocal_pots = {}
        for element, positions in atoms_by_element.items():
            if element not in self.pseudopotentials:
                raise ValueError(f"No pseudopotential loaded for element {element}")
            
            self.nonlocal_pots[element] = NonlocalPotential(
                psp=self.pseudopotentials[element],
                atom_positions=np.array(positions),
                gvec=gvec,
                volume=volume,
                local_gvec=local_gvec,
            )
    
    def get_total_vloc_g(self, gvec):
        """
        Get total local potential from all atoms.
        
        Returns:
            Complex array of V_loc(G)
        """
        vloc_total = np.zeros(gvec.npw, dtype=complex)
        for nlpot in self.nonlocal_pots.values():
            local_index = {
                tuple(miller): i
                for i, miller in enumerate(nlpot.local_gvec.miller)
            }
            try:
                source_indices = [local_index[tuple(miller)] for miller in gvec.miller]
            except KeyError as error:
                raise ValueError(
                    "Requested G-vector is outside the local-potential sphere."
                ) from error
            vloc_total += nlpot.get_vloc_g()[source_indices]
        return vloc_total
    
    def get_all_full_projectors(self, k_cart, gvec=None):
        """
        Precompute all projectors for all species for a k-point.
        
        Args:
            k_cart: k-vector in Cartesian coordinates (3,)
            gvec: GVector object holding the plane waves of this k-point
                (default: the Gamma-point sphere)
        """
        if not self.nonlocal_pots:
            raise RuntimeError("No species set up; call setup_for_crystal() first.")
        all_projectors = []
        for nlpot in self.nonlocal_pots.values():
            all_projectors.extend(nlpot.get_full_projectors(k_cart, gvec))
        return all_projectors

    def apply_vnl_all(self, psi_g, full_projectors=None, k_cart=None, gvec=None):
        """
        Apply non-local potential from all atoms.

        Without precomputed projectors, ``k_cart`` (default: Gamma) and
        ``gvec`` (default: the Gamma-point sphere) select those to compute.
        """
        if full_projectors is None:
            # Fallback to computing on the fly or using k_cart
            if k_cart is None:
                k_cart = np.zeros(3)
            full_projectors = self.get_all_full_projectors(k_cart, gvec)
            
        vnl_psi = np.zeros_like(psi_g)
        
        for proj_g, d_ii in full_projectors:
            proj = np.sum(np.conj(proj_g) * psi_g)
            vnl_psi += d_ii * proj * proj_g
            
        return vnl_psi
    
    # Same names as in NonlocalPotential, so KPointSCF can use either class.
    get_full_projectors = get_all_full_projectors
    apply_vnl = apply_vnl_all
    
    def get_total_valence_electrons(self):
        """Get total number of valence electrons."""
        total = 0
        for element, nlpot in self.nonlocal_pots.items():
            natoms = len(nlpot.atom_positions)
            total += nlpot.zion * natoms
        return int(total)
