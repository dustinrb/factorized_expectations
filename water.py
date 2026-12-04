"""Water (10e, 7o, STO-3G): data for Figs. 1c, 2, 3 and SI Figs. S1-S2.

Runs
----
1. ``sampler_high``           noise-free reference samples (also the cov/overlap reference)
2. ``hardware_agg_diamond``   QPU job on ibm_boston, raw / post-selected / recovered
3. ``simulated``              model noise (``readout``, ``valid``) swept over ``k``
4. ``simulator_noop``, ``simulator``, ``simulator_pre_init``
                              depolarizing noise per CZ gate for three compilations
                              (no optimization / low / high). This is slow: run it on a
                              cluster with ``--aer-job`` (see slurm/water_aer.slurm), then
                              run the script once more to collect the cached samples.

Usage:  python water.py [--no-hardware] [--no-aer] [--n-samples 1e6] [--outdir results]

First run with hardware enabled submits the QPU job and stops; run again after it finishes.
"""

import numpy as np

from core import experiment as exp
from core.circuits import optimal_shot_allocation, recompute_hf_energy
from core.problem import k_schedule
from core.results import ResultLogger
from core.sampling import sample_simulator
from core.systems import water

AER_K = np.linspace(0.0, 0.15, 16)  # depolarizing strength per CZ gate


def _extra_args(p):
    p.add_argument(
        "--no-aer",
        action="store_true",
        help="skip the circuit-level noise sweep (slow: 3 compilations x 16 noise levels)",
    )
    p.add_argument(
        "--aer-job",
        type=int,
        metavar="N",
        help="only simulate case N of the Aer sweep and cache it, then exit "
        "(for cluster job arrays; cases are numbered 0..%d)"
        % (len(exp.aer_cases(AER_K)) - 1),
    )


args = exp.parse_args(
    __doc__,
    n_samples=1e6,
    prefix="_water",
    extra=_extra_args,
)

# ----- problem: RHF -> double factorization -> orbital rotations
system = water(args.data_dir)
problem = system.problem
H, norb, nele = problem.H, problem.norb, problem.nele
k_vals = k_schedule(norb, np.linspace(0, 1, num=11))

# Sanity check: the factorized Hamiltonian reproduces the HF energy
print("HF energy (RHF):                 %.12f" % system.e_hf)
print(
    "HF energy (factorized, mcd=T):   %.12f"
    % recompute_hf_energy(H, system.mf, mcd=True)
)
print("# circuits:", H["ng"] + 1)

# ----- shot allocation over the Hamiltonian terms
S, info = optimal_shot_allocation(
    H, target_precision=None, target_samples=args.n_samples
)

# ----- cluster mode: simulate a single Aer case and cache it
if args.aer_job is not None:
    sampler, k = exp.aer_cases(AER_K)[args.aer_job]
    print(f"Aer case {args.aer_job}: {sampler}, k = {k:.4f}")
    exp.sample_aer_case(problem, S, sampler, k, cache_dir=args.cache_dir)
    raise SystemExit(0)

# ----- outputs
log = ResultLogger(args.prefix, header_norb=norb, n_terms=len(S), outdir=args.outdir)
log.set_problem(problem, S)
log.log_exact_occs()
log.log_energy_reference("water_HF", system.e_hf)
log.log_energy_reference("water_FCI", system.e_cas)

# ----- 1. noise-free reference
reference = sample_simulator(norb, nele, problem.or_list, S, rng=args.seed)
log.set_reference(reference)
log.record(reference, sampler="sampler_high")

# ----- 2. hardware
if not args.no_hardware:
    exp.run_hardware(
        log,
        problem,
        f"water_10e-5_diamond_n{args.n_samples}",
        S,
        exp.get_backend(),
        sampler="hardware_agg_diamond",
        noise=None,
        ffsim_pre_init=True,
        dynamical_decoupling=True,
    )

# ----- 3. model noise
simulated = sample_simulator(norb, nele, problem.or_list, S, rng=args.seed + 1)
exp.noise_sweep(log, problem, simulated, "simulated", k_vals)

# ----- 4. circuit-level depolarizing noise, three compilations
if not args.no_aer:
    exp.aer_noise_sweep(log, problem, S, AER_K, cache_dir=args.cache_dir)

log.flush()
