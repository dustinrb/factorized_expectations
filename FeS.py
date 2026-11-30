from itertools import product

import numpy as np
from pathlib import Path
from qiskit.primitives import BitArray
from qiskit_ibm_runtime.qiskit_runtime_service import QiskitRuntimeService

from circuits import optimal_shot_allocation
from core.problem import build_problem, k_schedule, scf_from_fcidump
from core.results import ResultLogger
from noise_models import apply_readout_noise, apply_depolarizing_noise, apply_vaild_noise
from recovery import postselect, recovery
from recovery import recover_configurations_fulqrum as frc
from sampling import sample_slater, sample_hardware

FCIDUMP_PATH = (
    "/Users/dustinrb/Documents/Research/projects/Dustin_H_measurement/fcidump/"
)

n_samples = 1e7
k_vals = np.linspace(0, 1, num=11)
file_prefix = "_Fe4S4_hardware"
file_prefix = "_Fe4S4_hardware_diamond"
# integrals_file = "fe4s4_high_spin"
# cache_file = "Fe4S4HSSamples.npz"
integrals_file = "fe4s4"
cache_file = "Fe4S4Samples.npz"

# ----- read FCIDUMP, perform RHF, and build the double-factorized problem

mf_as = scf_from_fcidump(integrals_file)
problem = build_problem(mf_as, mo_coeff=mf_as.mo_coeff)
H, norb, nele, or_list = problem.H, problem.norb, problem.nele, problem.or_list

k_vals_new = k_schedule(norb, k_vals)
print("k =", k_vals_new)

# Count the number of circuites
print("# circuites:", H["ng"] + 1)

# ----- shot allocation

S, info = optimal_shot_allocation(H, target_precision=None, target_samples=n_samples)
for k in info.keys():
    print(k, info[k])

print("N orb:", norb)
print("N elec:", nele)

# ----- result logging (all CSV files live in the ResultLogger)

log = ResultLogger(file_prefix, header_norb=norb, n_terms=len(S))
log.set_problem(problem, S)
log.log_exact_occs()
record = log.record

# Now play with the bitstrings!
# ...
if Path(cache_file).exists():
    print("Using cached bitstrings")
    bs_data = np.load(cache_file)

    samples = []
    for i in range(len(S)):
        samples.append(BitArray.from_bool_array(bs_data[f"arr_{i}"]))
else:
    print("Sampling bitstrings and storing them in", cache_file)
    samples = sample_slater(norb, nele, or_list, S)

    np.savez(cache_file, *[s.to_bool_array() for s in samples], S=S)

# Reference distribution for the cov/overlap columns
log.set_reference(samples)

print("-"*20)
record(samples, "simulated_ref")
print("-"*20)

# Create noise models
noise_models = [
    ("valid", lambda s, k: apply_vaild_noise(s, k, norb, nele)),
    (None, lambda s, k: s),
    ("readout", lambda s, k: apply_readout_noise(s, k)),
    # ("depolarizing", lambda s, k: apply_depolarizing_noise(s, k)),
]

# Create recovery functions
rec_methods = [
    (None, lambda s: s),  # Noop
    ("recovery", lambda s: recovery(s, H, recovery_fn=frc)),
    ("postselect", lambda s: postselect(s, H)),
    # ("irecovery", lambda s: recovery(s, H, recovery_fn=rci)),
]

############ HARDWARE CALCULATIONS ###############
# Handle hardware job. For now, let's just do one.
hardware_samples = int(4.0000000000000005e6) # Take ~20 min of time
S_hardware, info_hardware = optimal_shot_allocation(
    H,
    target_precision=None,
    target_samples=hardware_samples
)
backend_name = "ibm_boston"
service = QiskitRuntimeService()
backend = service.backend(backend_name)
job_names = [
    integrals_file + "_" + backend_name + f"_hardware_n{int(hardware_samples)}",
    integrals_file + "_" + backend_name + f"_hardware_diamond_n{int(hardware_samples)}",
]
job_opts = [
    dict(),
    dict(ffsim_pre_init=True, dynamical_decoupling=True),
]
for job_name, opts in zip(job_names, job_opts):
    try:
        hardware_samples = sample_hardware(
            job_name,
            norb,
            nele,
            or_list,
            S_hardware,
            backend=backend,
            **opts
        )
    except Exception as e:
        print(e)
        continue

    record(
        hardware_samples,
        sampler="hardware",
        noise=job_name,
        k=0.0,
    )
    post_samples = postselect(hardware_samples, H)
    record(
        post_samples,
        sampler="hardware",
        noise=job_name,
        correction="postselect",
        k=0.0,
    )
    rec_samples = recovery(hardware_samples, H, recovery_fn=frc)
    record(
        rec_samples,
        sampler="hardware",
        noise=job_name,
        correction="recovery",
        k=0.0,
    )

############ SIMULATOR CALCULATIONS ###############
sim_sample = samples

for (noise, noise_fn), k in product(noise_models,  k_vals_new):

    noisy_samples = noise_fn(sim_sample, k)

    for (rec_name, rec_fn) in rec_methods:
        if noise is None:
            continue
        if noise == "valid" and rec_name is not None:
            continue
        # Add some exceptions to speed things up
        rec_samples = rec_fn(noisy_samples)
        record(rec_samples, sampler="simulated", correction=rec_name, noise=noise, k=k)

# terms, E = calculate_energy(H, norb, apply_depolarizing_noise(samples, 0.1))
# print(E[0], "+/-", E[1])
