"""Stilbene (14e, 14o, singlet, 90 deg): data for Figs. 1d and SI Figs. S1-S2.

Runs
----
1. ``sing_090_1414``  noise-free Slater-determinant samples (also the cov/overlap reference)
2.                    QPU job on ibm_boston, raw / post-selected / recovered
3.                    model noise (``readout``, ``valid``) swept over ``k``

Usage:  python stilbene.py [--no-hardware] [--n-samples 1e6] [--outdir results]
"""

import numpy as np

from core import experiment as exp
from core.circuits import optimal_shot_allocation
from core.problem import k_schedule
from core.results import ResultLogger
from core.systems import stilbene

SAMPLER = "sing_090_1414"
args = exp.parse_args(__doc__, n_samples=1e6, prefix="_stilbene")

# ----- problem: frozen CASSCF orbitals -> double factorization
system = stilbene(args.data_dir, angle="090", spin="sing", space="1414")
problem = system.problem
H, norb, nele = problem.H, problem.norb, problem.nele
k_vals = k_schedule(norb, np.linspace(0, 1, num=11))

S, info = optimal_shot_allocation(
    H, target_precision=None, target_samples=args.n_samples
)
print("N orb:", norb, " N elec:", nele, " # circuits:", H["ng"] + 1)

# ----- outputs (reference energies go in the same file as the estimates)
log = ResultLogger(args.prefix, header_norb=norb, n_terms=len(S), outdir=args.outdir)
log.set_problem(problem, S)
log.log_energy_reference(SAMPLER + "_CAS", system.e_cas)
log.log_energy_reference(SAMPLER + "_HF", system.e_hf)
log.log_exact_occs(sampler=SAMPLER + "_exact", k=90)

# ----- 1. noise-free reference
reference = exp.cached_slater_samples(
    f"{args.cache_dir}/{SAMPLER}_n{int(args.n_samples)}.npz",
    norb,
    nele,
    problem.or_list,
    S,
)
log.set_reference(reference)

# ----- 2. hardware
if not args.no_hardware:
    exp.run_hardware(
        log,
        problem,
        f"_hardware_diamond_n{int(args.n_samples)}",
        S,
        exp.get_backend(),
        sampler=SAMPLER,
        noise=f"_hardware_diamond_n{int(args.n_samples)}",
        ffsim_pre_init=True,
        dynamical_decoupling=True,
    )

# ----- 3. model noise
exp.noise_sweep(log, problem, reference, SAMPLER, k_vals)

log.flush()
