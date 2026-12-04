"""[4Fe-4S] (54e, 36o): data for Figs. 1e and SI Figs. S1-S2.

Runs
----
1. ``simulated_ref``  noise-free Slater-determinant samples (cov/overlap reference)
2. ``hardware``       QPU job on ibm_boston, raw / post-selected / recovered
3. ``simulated``      model noise (``readout``, ``valid``) swept over ``k``

Usage:  python fe4s4.py [--no-hardware] [--n-samples 1e7] [--outdir results]
"""

import numpy as np

from core import experiment as exp
from core.circuits import optimal_shot_allocation
from core.problem import k_schedule
from core.results import ResultLogger
from core.systems import fe4s4

HARDWARE_SHOTS = int(4e6)  # QPU budget (about 20 minutes of device time)
args = exp.parse_args(__doc__, n_samples=1e7, prefix="_fe4s4")

# ----- problem: RHF -> double factorization -> orbital rotations
system = fe4s4(args.data_dir)
problem = system.problem
H, norb, nele = problem.H, problem.norb, problem.nele
k_vals = k_schedule(norb, np.linspace(0, 1, num=11))

S, info = optimal_shot_allocation(
    H, target_precision=None, target_samples=args.n_samples
)
print("N orb:", norb, " N elec:", nele, " # circuits:", H["ng"] + 1)

# ----- outputs
log = ResultLogger(args.prefix, header_norb=norb, n_terms=len(S), outdir=args.outdir)
log.set_problem(problem, S)
log.log_exact_occs()
log.log_energy_reference("fe4s4_HF", system.e_hf)

# ----- 1. noise-free reference
reference = exp.cached_slater_samples(
    f"{args.cache_dir}/fe4s4_n{int(args.n_samples)}.npz", norb, nele, problem.or_list, S
)
log.set_reference(reference)
log.record(reference, sampler="simulated_ref")

# ----- 2. hardware (smaller shot budget than the reference)
if not args.no_hardware:
    S_hw, _ = optimal_shot_allocation(
        H, target_precision=None, target_samples=HARDWARE_SHOTS
    )
    job = f"fe4s4_ibm_boston_hardware_diamond_n{HARDWARE_SHOTS}"
    exp.run_hardware(
        log,
        problem,
        job,
        S_hw,
        exp.get_backend(),
        sampler="hardware",
        noise=job,
        ffsim_pre_init=True,
        dynamical_decoupling=True,
    )

# ----- 3. model noise
exp.noise_sweep(log, problem, reference, "simulated", k_vals)

log.flush()
