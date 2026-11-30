"""Build the problem definition shared by every experiment script."""

from __future__ import annotations

from dataclasses import dataclass, field

import ffsim
import numpy as np
import numpy.linalg as LA
from pyscf import scf, tools

from core.circuits import cholesky_decomposition, extract_hamiltonian


def scf_from_fcidump(path: str):
    """Read an FCIDUMP file and converge a Newton RHF reference."""
    mf = tools.fcidump.to_scf(path)
    mf = scf.newton(mf)
    mf.kernel()
    return mf


def k_schedule(norb: int, k_vals, *, n: int = 11, floor: float = 0.001):
    """Noise strengths ``k`` for sweeps.

    Adds ``n`` values chosen so that the fraction of strings left unchanged by a
    per-bit flip probability ``k`` spans ``[floor, 1]``, merged with ``k_vals``.
    """
    max_k = floor ** (1 / (2 * norb))
    k_inset = 1 - np.linspace(1, max_k, n)
    return np.unique(np.concatenate([k_inset, k_vals]))


@dataclass
class Problem:
    """Everything the experiment scripts need to know about one Hamiltonian.

    ``H`` is the double-factorized Hamiltonian dict from ``circuits``. ``H`` is also
    given ``occ_exact``, ``or_list`` and ``base_occs`` because the recovery and
    energy routines read them from there.
    """

    H: dict
    norb: int
    nele: tuple[int, int]
    or_list: list[np.ndarray]
    base_occs: list[list[int]]
    occ_exact: list[np.ndarray] = field(default_factory=list)

    @property
    def target_ele(self) -> int:
        """Total electron count a valid bitstring must have."""
        nele = self.nele
        return int(nele) * 2 if isinstance(nele, (int, np.integer)) else int(sum(nele))


def exact_occupations(norb, base_occs, or_list) -> list[np.ndarray]:
    """Ideal (noise-free) orbital occupations for every rotation."""
    occ_exact = []
    for R in or_list:
        rdm1 = ffsim.slater_determinant_rdms(norb, base_occs, orbital_rotation=R)
        # Real portion of the diagonal, alpha then beta
        occ_exact.append(np.concatenate([np.diag(rdm1[0]), np.diag(rdm1[1])]))
    return occ_exact


def build_problem(
    mf, *, active_space=None, mo_coeff=None, maxfields: int = 1000, tol: float = 1e-5
) -> Problem:
    """Extract, double-factorize and set up rotations for a mean-field object.

    ``mo_coeff``: if given, rotations are ``inv(R) @ mo_coeff`` (full-space FCIDUMP
    workflow); otherwise they are ``inv(R)`` (active-space/molden workflow).
    """
    H = extract_hamiltonian(mf, active_space=active_space)
    H = cholesky_decomposition(H, maxfields, tol)
    norb, nele = H["norb"], H["nele"]

    or_list = [LA.inv(R) for R in [H["U0"]] + H["Ug"]]
    if mo_coeff is not None:
        or_list = [np.dot(R, mo_coeff) for R in or_list]
    base_occs = [list(range(nele[0])), list(range(nele[1]))]

    prob = Problem(H, norb, nele, or_list, base_occs)
    prob.occ_exact = exact_occupations(norb, base_occs, or_list)
    H["occ_exact"] = prob.occ_exact
    H["or_list"] = or_list
    H["base_occs"] = base_occs
    return prob
