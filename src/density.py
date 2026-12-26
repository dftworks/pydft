"""
Electron Density Computation.

Computes the electron density from Kohn-Sham wavefunctions,
including support for k-point sampling and spin polarization.

The density is:
    rho(r) = sum_{n,k} w_k * f_{n,k} * |psi_{n,k}(r)|^2

where w_k are k-point weights and f_{n,k} are occupation numbers.
"""

import numpy as np
from .hamiltonian import g_to_r


def compute_density(evecs, occupations, gvector, fft_shape, volume, 
                    k_weights=1.0):
    """
    Compute electron density from wavefunctions.
    
    Args:
        evecs: Wavefunctions in G-space, shape (npw, nbands) or 
               (nk, npw, nbands) for multiple k-points. When each k-point has
               its own plane waves, a list of nk arrays (npw_k, nbands)
        occupations: Occupation numbers, shape (nbands,) or (nk, nbands)
        gvector: GVector object, or a list with one GVector per k-point
        fft_shape: FFT grid shape (n1, n2, n3)
        volume: Cell volume
        k_weights: K-point weights, scalar or array of shape (nk,)
    
    Notes:
        Occupations are expected in the "spin-paired" convention used elsewhere
        in this codebase (0..2 per spatial orbital for FD/fixed filling).
        Methfessel-Paxton weights may lie outside this interval and must retain
        their signs so that the weighted electron count is preserved.

    Returns:
        rho_r: Electron density in real space, shape fft_shape
    """
    occupations = np.asarray(occupations)
    if isinstance(evecs, (list, tuple)):
        evecs = [np.asarray(evecs_k) for evecs_k in evecs]
        if (not evecs or any(evecs_k.ndim != 2 for evecs_k in evecs)
                or len({evecs_k.shape[1] for evecs_k in evecs}) != 1):
            raise ValueError(
                "A list of evecs needs one (npw_k, nbands) array per k-point."
            )
        single_k = False
    else:
        evecs = np.asarray(evecs)
        if evecs.ndim not in (2, 3):
            raise ValueError(
                f"evecs must have ndim 2 or 3, got shape {evecs.shape}"
            )
        single_k = evecs.ndim == 2

    rho_r = np.zeros(fft_shape, dtype=float)
    
    # Handle single k-point case
    if single_k:
        if occupations.ndim != 1:
            raise ValueError(
                "For single-k input, occupations must have shape (nbands,)."
            )
        nbands = evecs.shape[1]
        if occupations.shape[0] != nbands:
            raise ValueError(
                f"Occupation size mismatch: {occupations.shape[0]} vs nbands={nbands}."
            )
        
        for iband in range(nbands):
            if abs(occupations[iband]) < 1e-10:
                continue
            
            # psi(G) -> psi(r), then accumulate f_n |psi_n(r)|^2.
            psi_r = g_to_r(evecs[:, iband], gvector, fft_shape, volume)
            
            # Add to density
            rho_r += occupations[iband] * np.abs(psi_r)**2
    
    else:
        # Multiple k-points
        nk = len(evecs)
        nbands = evecs[0].shape[1]
        gvectors = (list(gvector) if isinstance(gvector, (list, tuple))
                    else [gvector] * nk)
        if len(gvectors) != nk:
            raise ValueError(f"Got {len(gvectors)} GVectors for {nk} k-points.")
        if occupations.ndim == 2 and occupations.shape != (nk, nbands):
            raise ValueError(
                "For multi-k input, occupations must be (nk, nbands) "
                f"or (nbands,); got {occupations.shape}."
            )
        if occupations.ndim == 1 and occupations.shape[0] != nbands:
            raise ValueError(
                f"Occupation size mismatch: {occupations.shape[0]} vs nbands={nbands}."
            )
        
        if np.isscalar(k_weights):
            # Scalar weights are interpreted as "equal total weight".
            k_weights = np.ones(nk) * k_weights / nk
        else:
            k_weights = np.asarray(k_weights)
            if k_weights.shape != (nk,):
                raise ValueError(
                    f"k_weights must have shape ({nk},), got {k_weights.shape}."
                )
        
        for ik in range(nk):
            for iband in range(nbands):
                occ = occupations[ik, iband] if occupations.ndim > 1 else occupations[iband]
                
                if abs(occ) < 1e-10:
                    continue
                
                # Weighted k-point contribution: w_k f_nk |psi_nk(r)|^2.
                psi_r = g_to_r(evecs[ik][:, iband], gvectors[ik], fft_shape, volume)
                
                # Add to density with k-weight
                rho_r += k_weights[ik] * occ * np.abs(psi_r)**2
    
    return rho_r


def compute_density_g(rho_r, gvector, fft_shape):
    """
    Transform density from real space to G-space.
    
    Args:
        rho_r: Density in real space
        gvector: GVector object
        fft_shape: FFT grid shape
    
    Returns:
        rho_g: Density in G-space (complex array)
    """
    n_fft = np.prod(fft_shape)
    
    # FFT
    rho_fft = np.fft.fftn(rho_r) / n_fft
    
    # Map to G-vector list
    rho_g = gvector.map_from_fft_grid(rho_fft)
    
    return rho_g


def initial_density_uniform(n_electrons, volume, fft_shape):
    """
    Create uniform initial density.
    
    Args:
        n_electrons: Number of electrons
        volume: Cell volume
        fft_shape: FFT grid shape
    
    Returns:
        rho_r: Uniform density in real space
    """
    rho_0 = n_electrons / volume
    return np.full(fft_shape, rho_0, dtype=float)


def initial_density_atomic(
    atom_species, atom_positions, gvector, fft_shape, volume, sigma=1.0
):
    """
    Create initial density from atomic superposition.
    
    This is a simplified version using Gaussian atom densities.
    
    Args:
        atom_species: List of AtomicSpecies
        atom_positions: Fractional coordinates
        gvector: GVector object
        fft_shape: FFT grid shape
        volume: Cell volume
        sigma: Cartesian Gaussian width in Bohr
    
    Returns:
        rho_r: Atomic superposition density in real space
    """
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma must be finite and positive.")
    lattice = getattr(gvector, "lattice", None)
    if lattice is None:
        raise ValueError("gvector must provide the lattice for Cartesian distances.")

    fft_shape = tuple(fft_shape)
    if (len(fft_shape) != 3 or any(
            not isinstance(n, (int, np.integer)) or n < 1 for n in fft_shape)):
        raise ValueError("fft_shape must contain three positive integer dimensions.")
    atom_positions = np.asarray(atom_positions, dtype=float)
    if atom_positions.shape != (len(atom_species), 3):
        raise ValueError("atom_positions must have shape (number of species, 3).")

    rho_r = np.zeros(fft_shape, dtype=float)

    # Fractional grid, transformed using the full lattice metric below.
    fractional_axes = [np.arange(n, dtype=float) / n for n in fft_shape]
    grid_frac = np.stack(
        np.meshgrid(*fractional_axes, indexing="ij"), axis=-1)
    normalization = (2 * np.pi * sigma**2)**(-1.5)
    
    # For each atom, add Gaussian charge distribution
    for sp, pos in zip(atom_species, atom_positions):
        dfrac = grid_frac - pos
        dfrac -= np.round(dfrac)
        dcart = dfrac @ lattice.vectors
        r2 = np.sum(dcart**2, axis=-1)
        rho_r += sp.zion * normalization * np.exp(-r2 / (2 * sigma**2))
    
    # Normalize to total electrons
    total = np.sum(rho_r) * volume / np.prod(fft_shape)
    n_electrons = sum(sp.zion for sp in atom_species)
    
    if total > 1e-10:
        rho_r *= n_electrons / total
    
    return rho_r


def compute_density_gradient(rho_r, gvector, fft_shape, lattice):
    """
    Compute gradient of density (for GGA functionals).
    
    Args:
        rho_r: Density in real space
        gvector: GVector object
        fft_shape: FFT grid shape
        lattice: Lattice object
    
    Returns:
        grad_rho: Gradient components (3, n1, n2, n3)
        grad_rho_mag: |grad(rho)|, shape (n1, n2, n3)
    """
    rho_r = np.asarray(rho_r, dtype=float)
    if rho_r.shape != tuple(fft_shape):
        raise ValueError("rho_r shape must match fft_shape.")
    # Differentiate every density mode on the FFT grid, not just orbital G's.
    # NumPy's inverse FFT supplies the 1/N missing from an explicit inverse sum.
    indices = np.meshgrid(*(np.fft.fftfreq(n) * n for n in fft_shape),
                          indexing='ij')
    rho_fft = np.fft.fftn(rho_r)
    grad_rho = np.empty((3,) + tuple(fft_shape))
    for d in range(3):
        gd = sum(indices[i] * lattice.reciprocal_vectors[i, d]
                 for i in range(3))
        grad_rho[d] = np.fft.ifftn(1j * gd * rho_fft).real

    # Magnitude
    grad_rho_mag = np.sqrt(np.sum(grad_rho**2, axis=0))
    
    return grad_rho, grad_rho_mag


def integrate_density(rho_r, volume, fft_shape):
    """
    Integrate density to get total electrons.
    
    Args:
        rho_r: Density in real space
        volume: Cell volume
        fft_shape: FFT grid shape
    
    Returns:
        Total number of electrons
    """
    dr = volume / np.prod(fft_shape)
    return np.sum(rho_r) * dr


def check_charge_neutrality(rho_r, n_electrons, volume, fft_shape, tol=0.01):
    """
    Check if integrated density matches expected electron count.
    
    Args:
        rho_r: Density in real space
        n_electrons: Expected number of electrons
        volume: Cell volume
        fft_shape: FFT grid shape
        tol: Tolerance for charge mismatch
    
    Returns:
        is_neutral: True if charge matches
        n_computed: Computed number of electrons
    """
    n_computed = integrate_density(rho_r, volume, fft_shape)
    is_neutral = abs(n_computed - n_electrons) < tol
    
    return is_neutral, n_computed
