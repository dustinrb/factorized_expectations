"""Loaders for the three molecules studied in the paper.

Each loader returns a :class:`System`: the double-factorized :class:`~core.problem.Problem`
plus the reference energies needed by the plots. Input files are looked up in
``data_dir`` (the repository's ``data/`` by default, see the scripts' ``--data-dir``).

=========  ======================  ===========  ====================================
System     Active space            Input        Notes
=========  ======================  ===========  ====================================
water      (10e, 7o), STO-3G       FCIDUMP      full-space RHF from the integrals
stilbene   (14e, 14o), singlet     molden       frozen orbitals; HF and CASCI energy
fe4s4      (54e, 36o)              FCIDUMP      full-space RHF from the integrals
=========  ======================  ===========  ====================================
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pyscf import fci, mcscf, scf
from pyscf.tools import molden

from core.problem import Problem, build_problem, scf_from_fcidump


@dataclass
class System:
    """A molecule ready for experiments."""

    name: str
    problem: Problem
    mf: object
    e_hf: float  # RHF energy of the (active-space) reference state
    e_cas: float | None = (
        None  # exact energy within the active space (FCI/CASCI), if affordable
    )


def water(
    data_dir: str | Path = "data", fcidump: str = "water_STO-3G.FCIDUMP"
) -> System:
    mf = scf_from_fcidump(str(Path(data_dir) / fcidump))
    problem = build_problem(mf, mo_coeff=mf.mo_coeff)
    e_fci = fci.FCI(mf).kernel()[0]  # exact ground state (7 orbitals: instantaneous)
    return System("water", problem, mf, mf.e_tot, e_fci)


def fe4s4(data_dir: str | Path = "data", fcidump: str = "fe4s4") -> System:
    mf = scf_from_fcidump(str(Path(data_dir) / fcidump))
    problem = build_problem(mf, mo_coeff=mf.mo_coeff)
    return System("fe4s4", problem, mf, mf.e_tot)


def stilbene(
    data_dir: str | Path = "data",
    *,
    angle: str = "090",
    spin: str = "sing",
    space: str = "1414",
    molden_dir: str = "stilbene",
) -> System:
    """Stilbene at a given torsion angle using frozen CASSCF orbitals from a molden file."""
    active_orbs = range(41, 55) if space == "1414" else range(43, 53)
    path = Path(data_dir) / molden_dir / f"stil_{angle}_14_{spin}.molden"

    mol, _, mo_coeff, _, _, _ = molden.load(str(path))
    if spin == "trip":
        mol.spin = 2  # alpha - beta

    # Rewrite the occupations to a single (restricted) reference determinant
    mo_occ = np.zeros(mo_coeff.shape[0])
    mo_occ[range(mol.nelec[0])] += 1.0
    mo_occ[range(mol.nelec[1])] += 1.0

    # HF energy for the frozen orbitals
    mf = scf.RHF(mol)
    e_hf = mf.energy_tot(dm=mf.make_rdm1(mo_coeff, mo_occ))
    mf.e_tot = e_hf
    mf.mo_occ = mo_occ
    mf.mo_coeff = mo_coeff.copy()

    # CASCI over the full active space = exact reference within the space
    mc = mcscf.CASCI(mf, len(active_orbs), len(active_orbs))
    mc.mo_coeff = mo_coeff.copy()
    mc.kernel(mo_coeff=mo_coeff)

    problem = build_problem(mf, active_space=active_orbs)
    return System(f"stilbene_{spin}_{angle}_{space}", problem, mf, e_hf, mc.e_tot)
