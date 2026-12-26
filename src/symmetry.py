"""
Crystal symmetry and density symmetrization.

A symmetry operation {W|w} maps fractional coordinates as x -> W x + w. It is a
symmetry of the crystal when W keeps all lengths, W^T M W = M with the metric
M_ij = a_i . a_j, and every atom lands on an atom of the same species.

Why the density needs it
------------------------
The k-points of a mesh need not have the symmetry of the crystal. In the
primitive FCC cell, a mesh shifted by half a step holds only some members of
each family of equivalent k-points. The energies are unaffected, because
equivalent k-points have equal eigenvalues, but the summed density comes out
too low in symmetry. Averaging over the N operations restores the missing
members:

    rho_sym(x) = (1/N) sum_{W,w} rho(W x + w).

With rho(x) = sum_m rho_m exp(2 pi i m.x), each operation sends the Fourier
coefficient m to W^T m with a phase:

    rho_sym(W^T m) += (1/N) rho_m exp(2 pi i m.w).

CROSS-REFERENCE:
See `pydft-book`, Chapter "Density and Sampling", Section "Brillouin-Zone
Sampling" (`ksampling.tex`).
"""

import itertools

import numpy as np

from .constants import TWOPI


def find_symmetry_operations(lattice, atom_positions, species=None, tol=1e-6):
    """
    Find the symmetry operations of a crystal.

    Rotations are searched among integer matrices with entries -1, 0, 1. This
    covers every symmetry of a lattice given by reduced (shortest) vectors.
    For other cells some operations may be missed, but none is invented.

    Args:
        lattice: Lattice object
        atom_positions: Fractional positions, shape (natoms, 3)
        species: One label per atom (default: all atoms alike)
        tol: Tolerance on fractional positions and relative lengths

    Returns:
        List of (W, w): integer (3, 3) rotation and fractional translation
    """
    positions = np.asarray(atom_positions, dtype=float)
    if positions.ndim != 2 or positions.shape[1] != 3 or len(positions) == 0:
        raise ValueError("atom_positions must have shape (natoms, 3).")
    labels = [0] * len(positions) if species is None else list(species)
    if len(labels) != len(positions):
        raise ValueError("Give one species label per atom.")

    metric = lattice.vectors @ lattice.vectors.T
    candidates = np.array(list(itertools.product((-1, 0, 1), repeat=9)))
    candidates = candidates.reshape(-1, 3, 3)
    transformed = np.einsum('nji,jk,nkl->nil', candidates, metric, candidates)
    keeps_lengths = np.all(
        np.abs(transformed - metric) < tol * np.abs(metric).max(), axis=(1, 2))

    operations = []
    for rotation in candidates[keeps_lengths]:
        rotated = positions @ rotation.T
        # The first atom must land on some atom of its own species.
        for target, label in zip(positions, labels):
            if label != labels[0]:
                continue
            translation = (target - rotated[0]) % 1.0
            if _maps_crystal_to_itself(
                    rotated + translation, positions, labels, tol):
                operations.append((rotation, translation))
    return operations


def _maps_crystal_to_itself(images, positions, labels, tol):
    """Check that every image coincides with an atom of the same species."""
    for image, label in zip(images, labels):
        offsets = positions - image
        offsets -= np.round(offsets)
        matches = np.all(np.abs(offsets) < tol, axis=1)
        if not any(match and other == label
                   for match, other in zip(matches, labels)):
            return False
    return True


class DensitySymmetrizer:
    """Average a density in G-space over the symmetry operations of a crystal."""

    def __init__(self, gvec, operations):
        """
        Args:
            gvec: GVector object of the density
            operations: List of (W, w) from find_symmetry_operations
        """
        if not operations:
            raise ValueError("At least one symmetry operation is required.")
        self.npw = gvec.npw
        self.n_operations = len(operations)
        index = {tuple(m): i for i, m in enumerate(gvec.miller)}

        self._maps = []
        for rotation, translation in operations:
            targets = np.array(
                [index.get(tuple(m), -1) for m in gvec.miller @ rotation])
            # Rounding can split a shell that sits exactly on the cutoff.
            # The density vanishes there, so those members are skipped.
            source = np.flatnonzero(targets >= 0)
            phase = np.exp(1j * TWOPI * (gvec.miller[source] @ translation))
            self._maps.append((source, targets[source], phase))

    def apply(self, rho_g):
        """Return the symmetrized Fourier coefficients of the density."""
        rho_g = np.asarray(rho_g)
        if rho_g.shape != (self.npw,):
            raise ValueError("rho_g must match the density G-vector sphere.")
        result = np.zeros(self.npw, dtype=complex)
        for source, target, phase in self._maps:
            result[target] += rho_g[source] * phase
        return result / self.n_operations
