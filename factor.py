from collections import defaultdict
from copy import deepcopy
from itertools import product
from pathlib import Path

import ffsim
import numpy as np
import numpy.linalg as LA
import numpy.typing as npt
from pyscf import scf, tools
from qiskit.primitives import BitArray
from qiskit_ibm_runtime import QiskitRuntimeService
import functools

from qiskit_aer import AerSimulator
from qiskit_aer import noise as aer_noise


from circuits import calculate_energy, one_norm, make_circuit
from local_subs import (
    cholesky_decomposition,
    extract_hamiltonian,
    optimal_shot_allocation,
    recompute_hf_energy,
)
from noise_models import (
    apply_depolarizing_noise,
    apply_readout_noise,
    apply_vaild_noise,
)
from recovery import extraferm_postselect, postselect, recovery
from recovery import recover_configurations_fulqrum as frc
from sampling import sample_hardware, sample_simulator
from recovery_stats import guessing_game

FCIDUMP_PATH = (
    "/Users/dustinrb/Documents/Research/projects/Dustin_H_measurement/fcidump/"
)

n_samples = 1e6
k_vals = np.linspace(0, 1, num=11)
samplers = ["hardware", "random_flips", "simulator", "valid_noise"]
samplers = ["random_flips", "simulator", "valid_noise"]
file_prefix = "_guessing_game"
integrals_file = "water_STO-3G.FCIDUMP"

# Open files!

# ----- read FCIDUMP and perform RHF calculation

mf_as = tools.fcidump.to_scf("water_STO-3G.FCIDUMP")
# mf_as = tools.fcidump.to_scf(FCIDUMP_PATH + "n2_6-31g_10e16o_d-1.00.fcidump")
mf_as = scf.newton(mf_as)
mf_as.kernel()

# ----- Run a CISD calculation for reference
# cc = fci.FCI(mf_as)
# print('E(FCI) = %.12f' % cc.kernel()[0])
## E(FCI) = -108.839016327723

# ----- DF of the Hamiltonian

H = extract_hamiltonian(mf_as)


# from pyscf import fci
# H = cholesky_decomposition(H, 1000, 1e-5)
# A = H['h0e']
# L = H['h2e']
# T = H['h1e'] + 0.5*np.einsum('pqg,qrg->pr',L,L)
# V = np.einsum('prg,qsg->prqs',L,L)
# e, fcivec = fci.direct_spin1.kernel(T, V, H['norb'], H['nele'], verbose=5)
# print(e+A)
# exit()

H = cholesky_decomposition(H, 1000, 1e-5)
norb = H["norb"]
nele = H["nele"]
H["occ_exact"] = []

norb = H["norb"]
nela = H["nele"][0]
or_list = [H["U0"]] + H["Ug"]
or_list = [np.dot(LA.inv(R), mf_as.mo_coeff) for R in or_list]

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

# ----- draw samples (from slater) and estimate


S, info = optimal_shot_allocation(H, target_precision=None, target_samples=n_samples)

# Before we begin let's calculate the maximum STD we can expect.
var_max = np.zeros(len(S))  # Do it term by term. Add together at the end

var_max[0] = 4 * one_norm(H["eta"]) ** 2  # eq. 5
for i, xi in enumerate(H["xi"], start=1):
    var_max[i] = 16 * one_norm(xi) ** 4  # eq. 6

std_max = np.sqrt(var_max[0] + 0.5 * np.sum(var_max[1:]))
print("MAX STD =", std_max)

# Calculate the ideal orbital occs for each rotation
occ_file = open(f"avg_occs{file_prefix}.csv", "w")
base_occs = [list(range(nele[0])), list(range(nele[1]))]
print(
    "sampler",
    "noise",
    "correction",
    "k",
    "rotation",
    "too_small",
    "too_big",
    "nshots",
    *[str(i + 1) for i in range(norb * 2)],
    sep=",",
    file=occ_file,
)

post_file = open(f"post_error{file_prefix}.csv", "w")
print(
    "sampler",
    "noise",
    "correction",
    "k",
    "rotation",
    "error",
    "freq",
    sep=",",
    file=post_file,
)

for i, R in enumerate(or_list):
    rdm1 = ffsim.slater_determinant_rdms(norb, base_occs, orbital_rotation=R)

    # Return only the real portion of the diagonal
    occs = np.concatenate([np.diag(rdm1[0]), np.diag(rdm1[1])])
    H["occ_exact"].append(occs)  # Flip to put in qubit ordering. Save for later
    print("exact", None, None, 0, i, 0.0, 0.0, 0.0, *occs, sep=",", file=occ_file)
H["or_list"] = or_list


def record_occs(
    samples: list[BitArray] | list[tuple],
    sampler: str,
    k: float = 0.0,
    noise: str | None = None,
    correction: str | None = None,
    target_ele: int = 10,  # This should not be hardcoded :shrug:
    print_res: bool = True,
):
    # NOTE: Copied from above. Make fn!!!
    # Now let's analyze our average occs
    for i, bits in enumerate(samples):
        if isinstance(bits, BitArray):
            nshots = bits.num_shots
            freq = None
            bits = bits.to_bool_array()
            occs = (bits).sum(axis=0) / nshots

            nele = bits.sum(axis=1)
            too_small = (nele < target_ele).sum() / nshots
            too_big = (nele > target_ele).sum() / nshots
        else:
            nshots = bits[2]
            freq = bits[1]
            bits = bits[0]
            occs = (bits * freq[:, np.newaxis]).sum(axis=0)

            nele = bits.sum(axis=1)
            too_small = ((nele < target_ele) * freq).sum()
            too_big = ((nele > target_ele) * freq).sum()

        record_post_error(
            bits,
            nshots,
            i,
            freq,
            sampler=sampler,
            k=k,
            noise=noise,
            correction=correction,
        )
        occs = np.flip(occs)  # Flip to non-hardware order
        print(
            sampler,
            noise,
            correction,
            k,
            i,
            too_small,
            too_big,
            nshots,
            *occs,
            sep=",",
            file=occ_file,
        )



def record_post_error(
    bits,
    nshots: int,
    rotation: int,
    freq=None,
    sampler=None,
    k: float = 0.0,
    noise: str | None = None,
    correction: str | None = None,
    target_ele: int = 10,  # This should not be hardcoded :shrug:
):
    nele = bits.sum(axis=1)
    ele_error = nele - target_ele
    # Best effort integer conversion lol
    ele_error = np.rint(ele_error).astype(int)

    # The weigting making this difficult lol. Not the most efficient but it should work
    counts = defaultdict(int)
    if freq is None:
        for e in ele_error:
            counts[e] += 1 / nshots
    else:
        for e, w in zip(ele_error, freq):
            counts[e] += w

    # Calculate the von Neumon entropy for the circuit


    for e, w in counts.items():
        print(
            sampler,
            noise,
            correction,
            k,
            rotation,
            e,
            w,
            sep=",",
            file=post_file,
        )


# Configure the logging file
samples_file = open(f"noisey_samples{file_prefix}.csv", "w")
print(
    "sampler",
    "noise",
    "correction",
    "k",
    "actual_samples",
    "E",
    "E_std",
    "body1",
    "body2",
    sep=",",
    file=samples_file,
)


def record_energy(
    samples: list[BitArray] | list[tuple],
    sampler: str,
    k: float = 0.0,
    noise: str | None = None,
    correction: str | None = None,
    print_res: bool = True,
):
    """
    Given a set of samples, calculate the energy and record to the CSV file
    """
    terms, E = calculate_energy(H, norb, samples)
    body_1 = terms[0, 0]
    body_2 = terms[1:, 0].sum()

    # Get number of samples
    if isinstance(samples[0], BitArray):
        nsamples = np.sum([s.num_shots for s in samples])
    else:
        nsamples = np.sum([s[2] for s in samples])

    record_terms(terms, nsamples, sampler, k, noise, correction)

    print(
        sampler,
        noise,
        correction,
        k,
        nsamples,
        E[0],
        E[1],
        body_1,
        body_2,
        sep=",",
        file=samples_file,
    )

    if print_res:
        print(
            f"Settings:\n  sampler: {sampler}\n  noise: {noise}\n  correction: {correction}\n  k: {k}"
        )
        print(f"E = {E[0]: .5f} +/- {E[1]:.5f}")
        print("#Samples:", nsamples)
        print("terms:")
        print("  1-body:", body_1)
        print("  2-body:", body_2)
        print()


# Configure the term contribution logging
terms_file = open(f"terms{file_prefix}.csv", "w")
print(
    "sampler",
    "noise",
    "correction",
    "k",
    "actual_samples",
    *[f"t{i + 1}" for i in range(len(S))],
    *[f"t{i + 1}_std" for i in range(len(S))],
    sep=",",
    file=terms_file,
)


def record_terms(
    terms: npt.NDArray[float],
    nsamples: int,
    sampler: str,
    k: float = 0.0,
    noise: str | None = None,
    correction: str | None = None,
):
    """
    Given a set of samples, calculate the energy and record to the CSV file
    """
    print(
        sampler,
        noise,
        correction,
        k,
        nsamples,
        *terms[:, 0],
        *terms[:, 1],
        sep=",",
        file=terms_file,
    )

# Configure the term contribution logging
actual_counts_file = open(f"counts{file_prefix}.csv", "w")
print(
    "sampler",
    "noise",
    "correction",
    "k",
    "rot",
    "S",
    "n_samples",
    "entropy_vN",
    "entropy_shan",
    sep=",",
    file=actual_counts_file,
)

def _get_sample_counts(sample: BitArray | tuple) -> int:
    if isinstance(sample, BitArray):
        return sample.num_shots
    else:
        # Last should be the total number of shots
        return sample[-1]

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

def _shannon_entropy(shots):
    from qiskit import quantum_info
    if isinstance(shots, BitArray):
        samples = shots.to_bool_array()
    else:
        # Last should be the total number of shots
        samples = shots[0]

    _, counts = np.unique(samples, axis=0, return_counts=True)
    return quantum_info.shannon_entropy(counts / counts.sum())

# Configure the term contribution logging
COV_REFERENCE = None
cov_file = open(f"cov{file_prefix}.csv", "w")
print(
    "sampler",
    "noise",
    "correction",
    "k",
    "rot",
    "nsamples",
    "corr",
    "dcorr",
    sep=",",
    file=cov_file,
)

def get_freqs() -> dict[str, float]:


def record_cov(
    samples,
    sampler: str,
    k: float = 0.0,
    noise: str | None = None,
    correction: str | None = None,
):
    """
    Record deviations from the ideal correlation matrix
    """
    for ridx, samp in enumerate(samples):
        ref_cov = COV_REFERENCE[ridx]
        if isinstance(samp, BitArray):
            cov = np.cov(samp.to_bool_array().T)
            n_samples = samp.num_shots
        else:
            weights = np.rint(samp[1] * samp[2])
            n_samples = weights.sum()
            if n_samples > 1:
                cov = np.cov(samp[0].T, fweights=weights)


        if n_samples <= 1:
            print(
                sampler,
                noise,
                correction,
                k,
                ridx,
                n_samples,
                np.nan,
                np.nan,
                sep=",",
                file=cov_file,
                flush=True
            )
            continue

        print(
            sampler,
            noise,
            correction,
            k,
            ridx,
            n_samples,
            np.abs(cov).sum(),
            np.abs(cov - ref_cov).sum(),
            sep=",",
            file=cov_file,
            flush=True
        )
        if ridx == 0:
            print(
                "COV_DIFFERENCE",
                np.abs(cov - ref_cov).sum(),
                flush=True
            )

def record_actual_counts(
    samples: list[BitArray] | list[tuple],
    sampler: str,
    k: float = 0.0,
    noise: str | None = None,
    correction: str | None = None,
    print_res: bool = True,
):
    """
    Given a set of samples, calculate the energy and record to the CSV file
    """
    importance = S / S.sum()
    for ridx, sample in enumerate(samples):

        print(
            sampler,
            noise,
            correction,
            k,
            ridx,
            importance[ridx],
            _get_sample_counts(sample),
            _vN_entropy(ridx, k, noise),
            _shannon_entropy(sample),
            sep=",",
            file=actual_counts_file,
        )


def record(*args, **kwargs):
    if "k" in kwargs and isinstance(kwargs["k"], list):
        k = kwargs["k"]
        kwargs["k"] = k[1] - k[0]
    record_energy(*args, **kwargs)
    record_occs(*args, **kwargs)
    record_actual_counts(*args, **kwargs)
    record_cov(*args, **kwargs)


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
    ("sim_amp", lambda k: get_noise_model(amplitude_damping_error=k)),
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
    ("extraferm_-1", lambda s: ef_recovery(s, H, -1)),
    ("extraferm_-2", lambda s: ef_recovery(s, H, -2)),
    ("extraferm_-3", lambda s: ef_recovery(s, H, -3)),
    ("extraferm_-4", lambda s: ef_recovery(s, H, -4)),
    ("extraferm_-5", lambda s: ef_recovery(s, H, -5)),
    ("extraferm_-6", lambda s: ef_recovery(s, H, -6)),
    # ("irecovery", lambda s: recovery(s, H, recovery_fn=rci)),
]

# =====================================================================
# Do a reference noise-free calcualtion with many samples
# =====================================================================
S_ref, _ = optimal_shot_allocation(H, target_precision=None, target_samples=1e7)
S_ref, _ = optimal_shot_allocation(H, target_precision=None, target_samples=1e4)
sim_sample = sample_simulator(norb, nele, or_list, S_ref)

# Calculate a reference covariance
COV_REFERENCE = []
FREQ_REFERENCE = []
for samp in sim_sample:
    # Generate the A and B matrix
    bits = samp.to_bool_array()
    COV_REFERENCE.append(np.cov(bits.T))
    _freq = samp.get_counts()
    for k in _freq.keys():
        _freq[k] = _freq[k] / samp.num_shots
    FREQ_REFERENCE.append(_freq)

breakpoint()
exit()
print(guessing_game(sim_sample, H))
exit()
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
# Test on IBM Fez (higher error rate)
# =====================================================================

agg_sample = []
job_names = [f"water_10e-5--fez-{i}" for i in range(10)]
# job_names += ["test_run", "workload_run"]
for jn in job_names:
    # samples = sample_hardware(jn, norb, nele, or_list, S, backend=backend)
    try:
        samples = sample_hardware(jn, norb, nele, or_list, S, backend=backend)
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
        record(rec_fn(samples), sampler="hardware_fez", correction=rec_name)


# Do an aggregate one-shot
for rec_name, rec_fn in rec_methods:
    record(rec_fn(agg_sample), sampler="hardware_fez_agg", correction=rec_name)

# =====================================================================
# Use a weighted noise fraction
# =====================================================================
weighted_k = []
base_k = 0.1
for i in np.linspace(-base_k, 2 * base_k, 16):
    weighted_k.append([base_k] + [base_k + i] * H["ng"])

sim_sample = sample_simulator(norb, nele, or_list, S)

for (noise, noise_fn), (rec_name, rec_fn), k in product(
    noise_models, rec_methods, weighted_k
):
    if noise is None:
        continue
    if rec_name is not None and rec_name.startswith("extra"):
        continue
    if noise == "valid" and rec_name in ["postselect", "recovery", "irecovery"]:
        continue
    # Add some exceptions to speed things up
    noisy_samples = noise_fn(sim_sample, k)
    rec_samples = rec_fn(noisy_samples)
    record(rec_samples, sampler="mixed_k", correction=rec_name, noise=noise, k=k)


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
    noise_models, rec_methods, k_vals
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
# Do run hardware jobs!
# =====================================================================

agg_sample = []
job_names = [f"water_10e-5-{i}" for i in range(10)]
# job_names += ["test_run", "workload_run"]
for jn in job_names:
    try:
        samples = sample_hardware(jn, norb, nele, or_list, S, backend=backend)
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
        record(rec_fn(samples), sampler="hardware", correction=rec_name)


# Do an aggregate one-shot
for rec_name, rec_fn in rec_methods:
    record(rec_fn(agg_sample), sampler="hardware_agg", correction=rec_name)


# =====================================================================
# Do simulated noise models
# =====================================================================

# Do smaller steps. We don't care about completely noisey results
hardware_k_vals = np.linspace(0.0, 0.20, 21)

for (noise, noise_fn), k in product(sim_noise_models, hardware_k_vals):
    samples_filename = "strings_" + noise + "k" + str(k) + ".npz"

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
