from copy import deepcopy
from itertools import product
from pathlib import Path
import functools

import numpy as np
from qiskit.primitives import BitArray
from qiskit_ibm_runtime import QiskitRuntimeService

from qiskit_aer import AerSimulator
from qiskit_aer import noise as aer_noise

from circuits import (
    make_circuit,
    one_norm,
    optimal_shot_allocation,
    recompute_hf_energy,
)
from core.problem import build_problem, k_schedule, scf_from_fcidump
from core.results import ResultLogger
from noise_models import (
    apply_depolarizing_noise,
    apply_readout_noise,
    apply_vaild_noise,
)
from recovery import extraferm_postselect, postselect, recovery
from recovery import recover_configurations_fulqrum as frc
from sampling import sample_hardware, sample_simulator
from recovery_stats import guessing_game

n_samples = 1e6
k_vals = np.linspace(0, 1, num=11)
samplers = ["random_flips", "simulator", "valid_noise"]
# file_prefix = "_SIMULATOR_COV"
# file_prefix = "_HARDWARE_DIAMOND"
file_prefix = "_SS"
integrals_file = "water_STO-3G.FCIDUMP"

# ----- read FCIDUMP, perform RHF, and build the double-factorized problem

mf_as = scf_from_fcidump(integrals_file)
problem = build_problem(mf_as, mo_coeff=mf_as.mo_coeff)
H, norb, nele, or_list = problem.H, problem.norb, problem.nele, problem.or_list

k_vals_new = k_schedule(norb, k_vals)

E = recompute_hf_energy(H, mf_as, mcd=False)
print("Recomputed HF energy, mcd=F, %.12f " % E)
E = recompute_hf_energy(H, mf_as, mcd=True)
print("Recomputed HF energy, mcd=T, %.12f " % E)

# ----- estimate shots needed for mHa precision

S, info = optimal_shot_allocation(H, target_precision=1e-3, target_samples=None)
for k in info.keys():
    print(k, info[k])

S, info = optimal_shot_allocation(H, target_precision=None, target_samples=1e5)
for k in info.keys():
    print(k, info[k])

# Count the number of circuites
print("# circuites:", H["ng"] + 1)

S, info = optimal_shot_allocation(H, target_precision=None, target_samples=n_samples)

# Before we begin let's calculate the maximum STD we can expect.
var_max = np.zeros(len(S))  # Do it term by term. Add together at the end
var_max[0] = 4 * one_norm(H["eta"]) ** 2  # eq. 5
for i, xi in enumerate(H["xi"], start=1):
    var_max[i] = 16 * one_norm(xi) ** 4  # eq. 6
std_max = np.sqrt(var_max[0] + 0.5 * np.sum(var_max[1:]))
print("MAX STD =", std_max)

# ----- result logging (all CSV files live in the ResultLogger)

log = ResultLogger(file_prefix, header_norb=norb, n_terms=len(S), shannon=True, counts=True)
log.set_problem(problem, S)
log.log_exact_occs()
record = log.record


@functools.cache
def _vN_entropy(rot_idx: int, k: float, noise: str) -> float:

    if noise not in sim_noise_models_dict:
        return 0.0

    # these are defined after this functionns
    global sim_noise_models
    global or_list
    backend = AerSimulator(
        method='density_matrix',
        noise_model=sim_noise_models_dict[noise](k)
    )
    circ = make_circuit(norb, nele, slater_rotation=or_list[rot_idx])
    circ.remove_final_measurements()

    from qiskit import QuantumCircuit, QuantumRegister
    from qiskit import generate_preset_pass_manager
    import qiskit_aer.library
    from qiskit import quantum_info

    reg = QuantumRegister(norb, name="q")
    circ_new = QuantumCircuit(reg)

    pm = generate_preset_pass_manager(backend=backend)
    circ_isa: QuantumCircuit = pm.run(circ)

    alpha_q = set(range(7))
    beta_q = set(range(7, 14))
    for p in circ_isa:
        qidx = [i._index for i in p.qubits]
        if beta_q.intersection(set(qidx)):
            if alpha_q.intersection(qidx):
                raise Exception("Mixing of alpha-beta rotations")
            continue
        circ_new.append(p.operation, qidx)
    qiskit_aer.library.save_density_matrix(circ_new)
    qiskit_aer.library.save_density_matrix(circ_isa)

    res = backend.run(circ_new).result()
    dm = res.data()["density_matrix"]
    vN_entropy = quantum_info.entropy(dm)
    return vN_entropy

log.entropy_fn = _vN_entropy

def ef_recovery(samples, H, thresh):
    rec = recovery(samples, H, recovery_fn=frc)
    return extraferm_postselect(rec, H, thresh=thresh)

def get_noise_model(
    depolarizing_error: float = 0.0,
    amplitude_damping_error: float = 0.0,
    readout_error: float = 0.0,
) -> aer_noise.NoiseModel:
    basis_gates = ["id", "rz", "sx", "cz"]
    noise_model = aer_noise.NoiseModel(basis_gates=basis_gates)

    if depolarizing_error:
        noise_model.add_all_qubit_quantum_error(
            aer_noise.depolarizing_error(depolarizing_error, 2), "cz"
        )

    if amplitude_damping_error:
        noise_model.add_all_qubit_quantum_error(
            aer_noise.amplitude_damping_error(amplitude_damping_error).tensor(
                aer_noise.amplitude_damping_error(amplitude_damping_error)
            ),
            "cz",
        )

    if readout_error:
        noise_model.add_all_qubit_readout_error(
            aer_noise.ReadoutError(
                [
                    [1 - readout_error, readout_error],
                    [readout_error, 1 - readout_error],
                ]
            )
        )

    return noise_model

sim_noise_models = [
    ("sim_dep", lambda k: get_noise_model(depolarizing_error=k)),
    # ("sim_amp", lambda k: get_noise_model(amplitude_damping_error=k)),
    ("sim_read", lambda k: get_noise_model(readout_error=k)),
]
sim_noise_models_dict = {k: v for k, v in sim_noise_models}

# Create noise models
noise_models = [
    (None, lambda s, k: s),
    ("readout", lambda s, k: apply_readout_noise(s, k)),
    ("depolarizing", lambda s, k: apply_depolarizing_noise(s, k)),
    ("valid", lambda s, k: apply_vaild_noise(s, k, norb, nele)),
]

# Create recovery functions
rec_methods = [
    (None, lambda s: s),  # Noop
    ("postselect", lambda s: postselect(s, H)),
    ("recovery", lambda s: recovery(s, H, recovery_fn=frc)),
    # ("extraferm_-1", lambda s: ef_recovery(s, H, -1)),
    # ("extraferm_-2", lambda s: ef_recovery(s, H, -2)),
    # ("extraferm_-3", lambda s: ef_recovery(s, H, -3)),
    # ("extraferm_-4", lambda s: ef_recovery(s, H, -4)),
    # ("extraferm_-5", lambda s: ef_recovery(s, H, -5)),
    # ("extraferm_-6", lambda s: ef_recovery(s, H, -6)),
    # ("irecovery", lambda s: recovery(s, H, recovery_fn=rci)),
]

# =====================================================================
# Do a reference noise-free calcualtion with many samples
# =====================================================================
# S_ref, _ = optimal_shot_allocation(H, target_precision=None, target_samples=1e7)
S_ref, _ = optimal_shot_allocation(H, target_precision=None, target_samples=n_samples)
sim_sample = sample_simulator(norb, nele, or_list, S_ref)

# Reference distribution for the cov/overlap columns
log.set_reference(sim_sample)
# print(guessing_game(sim_sample, H))
record(sim_sample, sampler="sampler_high")

# =====================================================================
# Configure IBM services
# =====================================================================
service = QiskitRuntimeService()

backend = service.least_busy(
    operational=True,
    simulator=False,
    min_num_qubits=127,
    filters=lambda x: x.configuration().processor_type["family"] == "Heron",
)

# =====================================================================
# Do run (new) hardware jobs!
# =====================================================================

backend = service.backend("ibm_boston")

# job_name = f"water_10e-5_DD_n{n_samples}"
# try:
#     samples = sample_hardware(job_name, norb, nele, or_list, S, backend=backend, ffsim_pre_init=True, dynamical_decoupling=True)
# except Exception as e:
#     print(e)
#     pass
# else:
#     print(f"Analyzing {job_name}:")
#     for rec_name, rec_fn in rec_methods:
#         record(rec_fn(samples), sampler="hardware_agg_brick", correction=rec_name)


# Brickwork circuit with a diamond configuraiton
job_name = f"water_10e-5_diamond_n{n_samples}"
try:
    samples = sample_hardware(job_name, norb, nele, or_list, S, backend=backend, ffsim_pre_init=True, dynamical_decoupling=True)
except Exception as e:
    print(e)
    pass
else:
    print(f"Analyzing {job_name}:")
    for rec_name, rec_fn in rec_methods:
        record(rec_fn(samples), sampler="hardware_agg_diamond", correction=rec_name)


# Brickwork circuit with a brickwork circuit with minor optimization
job_name = f"water_10e-5_brick_n{n_samples}"
try:
    samples = sample_hardware(job_name, norb, nele, or_list, S, backend=backend, ffsim_pre_init=False, dynamical_decoupling=False)
except Exception as e:
    print(e)
    pass
else:
    print(f"Analyzing {job_name}:")
    for rec_name, rec_fn in rec_methods:
        record(rec_fn(samples), sampler="hardware_agg_brick", correction=rec_name)

# Brickwork circuit with a consistent number of givens rotations per circuit
job_name = f"water_10e-5_noop_n{n_samples}"
try:
    samples = sample_hardware(job_name, norb, nele, or_list, S, backend=backend, ffsim_pre_init=False, dynamical_decoupling=False, opt_givens=False, optimization_level=1, disable_InverseCancellation=True)
except Exception as e:
    print(e)
    pass
else:
    print(f"Analyzing {job_name}:")
    for rec_name, rec_fn in rec_methods:
        record(rec_fn(samples), sampler="hardware_agg_noop", correction=rec_name)

# =====================================================================
# Test on IBM Fez (higher error rate)
# =====================================================================

# agg_sample = []
# job_names = [f"water_10e-5--fez-{i}" for i in range(10)]
# # job_names += ["test_run", "workload_run"]
# for jn in job_names:
#     # samples = sample_hardware(jn, norb, nele, or_list, S, backend=backend)
#     try:
#         samples = sample_hardware(jn, norb, nele, or_list, S, backend=backend)
#     except:
#         continue

#     # Aggregate the samples for one final analysis
#     for i, s in enumerate(samples):
#         try:
#             agg_sample[i] = BitArray.concatenate_shots([agg_sample[i], s])
#         except IndexError:
#             agg_sample.append(deepcopy(s))

#     print(f"Analyzing {jn}:")
#     for rec_name, rec_fn in rec_methods:
#         record(rec_fn(samples), sampler="hardware_fez", correction=rec_name)


# # Do an aggregate one-shot
# for rec_name, rec_fn in rec_methods:
#     record(rec_fn(agg_sample), sampler="hardware_fez_agg", correction=rec_name)

# # =====================================================================
# # Use a weighted noise fraction
# # =====================================================================
# weighted_k = []
# base_k = 0.1
# for i in np.linspace(-base_k, 2 * base_k, 16):
#     weighted_k.append([base_k] + [base_k + i] * H["ng"])

# sim_sample = sample_simulator(norb, nele, or_list, S)

# for (noise, noise_fn), (rec_name, rec_fn), k in product(
#     noise_models, rec_methods, weighted_k
# ):
#     if noise is None:
#         continue
#     if rec_name is not None and rec_name.startswith("extra"):
#         continue
#     if noise == "valid" and rec_name in ["postselect", "recovery", "irecovery"]:
#         continue
#     # Add some exceptions to speed things up
#     noisy_samples = noise_fn(sim_sample, k)
#     rec_samples = rec_fn(noisy_samples)
#     record(rec_samples, sampler="mixed_k", correction=rec_name, noise=noise, k=k)

# =====================================================================
# Weighted noise sampling
# =====================================================================

from keff import k_eff, k_eff_interp
sim_sample = sample_simulator(norb, nele, or_list, S)

for (noise, noise_fn), (rec_name, rec_fn), k_vals in product(
    noise_models, rec_methods, k_eff_interp
):
    k = k_vals[1:]
    k_ss = k_vals[0]

    if noise is None:
        continue
    if rec_name is not None and rec_name.startswith("extra"):
        continue
    if rec_name == "recovery":
        continue
    if noise != "readout":
        continue
    if noise == "valid" and rec_name in ["postselect", "recovery", "irecovery"]:
        continue
    # Add some exceptions to speed things up
    noisy_samples = noise_fn(sim_sample, k)
    rec_samples = rec_fn(noisy_samples)
    record(rec_samples, sampler="mixed_k", correction=rec_name, noise=noise, k=k_ss)

# =====================================================================
# Provide empty bit strings. See what we get
# =====================================================================
void_sample = []
for _S in S:
    nsamp = max(int(_S), 1000)
    _samples = np.zeros((int(nsamp), norb * 2), dtype=bool)
    void_sample.append(BitArray.from_bool_array(_samples))


for rec_name, rec_fn in rec_methods:
    record(rec_fn(void_sample), sampler="void", correction=rec_name)


# =====================================================================
# Provide some simulated samples and do the product of noise/recovery
# =====================================================================
sim_sample = sample_simulator(norb, nele, or_list, S)
for (noise, noise_fn), (rec_name, rec_fn), k in product(
    noise_models, rec_methods, k_vals_new
):
    # Add some exceptions to speed things up
    if noise is None and k != 0.0:
        continue
    if noise == "valid" and rec_name in ["postselect", "recovery", "irecovery"]:
        continue
    noisy_samples = noise_fn(sim_sample, k)
    rec_samples = rec_fn(noisy_samples)
    record(rec_samples, sampler="simulated", correction=rec_name, noise=noise, k=k)

    # if isinstance(rec_samples[0], BitArray):
    #     samps = []
    #     for samp in noisy_samples:
    #         bs, prob = sqd_counts.bit_array_to_arrays(samp)
    #         samps.append((bs, prob, samp.num_shots))

    #     record(rec_samples, sampler="simulated2", correction=rec_name, noise=noise, k=k)

# =====================================================================
# Do simulated noise models
# =====================================================================

# Do smaller steps. We don't care about completely noisey results
hardware_k_vals = np.linspace(0.0, 0.20, 21)

# Sample with transpilation default
for (noise, noise_fn), k in product(sim_noise_models, hardware_k_vals):
    samples_filename = "strings_" + noise + "k" + str(k) + "_o0.npz"

    samples_path = Path(samples_filename)
    if samples_path.exists():
        _data = np.load(samples_path.name, allow_pickle=True)
        samples = [_data[f"arr_{i}"].item() for i in range(len(_data["S"]))]
    else:
        print(f"Didn't find strings file {samples_filename}")
        print("NOOOOO! We aren't rerunning simulations.")
        continue # DEBUG: Prevent data overwrite
        backend = AerSimulator(noise_model=noise_fn(k))
        samples = sample_hardware("SIMULATED", norb, nele, or_list, S, backend=backend)

        # Dump bitstrings to the disk so we don't have to re-run this
        np.savez(samples_filename, *samples, S=S, meta=dict(norb=norb, nele=nele, k=k))

    # Recover the strings!
    for rec_name, rec_fn in rec_methods:
        rec_samples = rec_fn(samples)
        record(rec_samples, sampler="simulator", correction=rec_name, noise=noise, k=k)


for (noise, noise_fn), k in product(sim_noise_models, hardware_k_vals):
    samples_filename = "strings_" + noise + "k" + str(k) + "_noop.npz"

    samples_path = Path(samples_filename)
    if samples_path.exists():
        _data = np.load(samples_path.name, allow_pickle=True)
        samples = [_data[f"arr_{i}"].item() for i in range(len(_data["S"]))]
    else:
        print(f"Didn't find strings file {samples_filename}")
        print("NOOOOO! We aren't rerunning simulations.")
        backend = AerSimulator(noise_model=noise_fn(k))
        samples = sample_hardware("SIMULATED", norb, nele, or_list, S, backend=backend, optimization_level=0, opt_givens=False)

        # Dump bitstrings to the disk so we don't have to re-run this
        np.savez(samples_filename, *samples, S=S, meta=dict(norb=norb, nele=nele, k=k))

    # Recover the strings!
    for rec_name, rec_fn in rec_methods:
        rec_samples = rec_fn(samples)
        record(rec_samples, sampler="simulator_noop", correction=rec_name, noise=noise, k=k)


for (noise, noise_fn), k in product(sim_noise_models, hardware_k_vals):
    samples_filename = "strings_" + noise + "k" + str(k) + "_ffsimPRE_INIT.npz"

    samples_path = Path(samples_filename)
    if samples_path.exists():
        _data = np.load(samples_path.name, allow_pickle=True)
        samples = [_data[f"arr_{i}"].item() for i in range(len(_data["S"]))]
    else:
        print(f"Didn't find strings file {samples_filename}")
        print("NOOOOO! We aren't rerunning simulations.")
        exit()
        backend = AerSimulator(noise_model=noise_fn(k))
        samples = sample_hardware("SIMULATED", norb, nele, or_list, S, backend=backend, optimization_level=0)

        # Dump bitstrings to the disk so we don't have to re-run this
        np.savez(samples_filename, *samples, S=S, meta=dict(norb=norb, nele=nele, k=k))

    # Recover the strings!
    for rec_name, rec_fn in rec_methods:
        rec_samples = rec_fn(samples)
        record(rec_samples, sampler="simulator_pre_init", correction=rec_name, noise=noise, k=k)

exit()

# =====================================================================
# Sample at various levels of optimization
# =====================================================================

service = QiskitRuntimeService()

backend = service.backend("ibm_fez")

for opt_level in range(4):
    agg_sample = []
    job_names = [f"water_10e-5--fezO{opt_level}-{i}" for i in range(10)]
    # job_names += ["test_run", "workload_run"]
    for jn in job_names:
        print(f"Submitting {jn}:")
        try:
            samples = sample_hardware(
                jn,
                norb,
                nele,
                or_list,
                S,
                backend=backend,
                optimization_level=opt_level,
            )
        except:
            continue

        # Aggregate the samples for one final analysis
        for i, s in enumerate(samples):
            try:
                agg_sample[i] = BitArray.concatenate_shots([agg_sample[i], s])
            except IndexError:
                agg_sample.append(deepcopy(s))

        print(f"Analyzing {jn}:")
        for rec_name, rec_fn in rec_methods:
            record(
                rec_fn(samples),
                sampler=f"hardware_fezO{opt_level}",
                correction=rec_name,
            )

    # Do an aggregate one-shot
    for rec_name, rec_fn in rec_methods:
        record(
            rec_fn(agg_sample),
            sampler=f"hardware_fezO{opt_level}_agg",
            correction=rec_name,
        )
