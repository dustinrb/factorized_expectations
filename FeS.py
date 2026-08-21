from qiskit_ibm_runtime.qiskit_runtime_service import QiskitRuntimeService
from itertools import product
from sampling import sample_slater, sample_hardware
from noise_models import apply_readout_noise, apply_depolarizing_noise, apply_vaild_noise
import ffsim
from circuits import extract_hamiltonian, optimal_shot_allocation, cholesky_decomposition, calculate_energy
import numpy as np
import numpy.typing as npt
import numpy.linalg as LA
from pyscf import tools, scf
from qiskit.primitives import BitArray
from recovery import postselect, recovery
from pathlib import Path
from recovery import recover_configurations_fulqrum as frc
from collections import defaultdict

FCIDUMP_PATH = (
    "/Users/dustinrb/Documents/Research/projects/Dustin_H_measurement/fcidump/"
)

n_samples = 1e7
k_vals = np.linspace(0, 1, num=11)
file_prefix = "_Fe4S4_hardware"
# integrals_file = "fe4s4_high_spin"
# cache_file = "Fe4S4HSSamples.npz"
integrals_file = "fe4s4"
cache_file = "Fe4S4Samples.npz"

# Open files!

# ----- read FCIDUMP and perform RHF calculation

mf_as = tools.fcidump.to_scf(integrals_file)
# mf_as = tools.fcidump.to_scf(FCIDUMP_PATH + "n2_6-31g_10e16o_d-1.00.fcidump")
mf_as = scf.newton(mf_as)
mf_as.kernel()

# ----- DF of the Hamiltonian

H = extract_hamiltonian(mf_as)
H = cholesky_decomposition(H, 1000, 1e-5)
norb = H["norb"]
nele = H["nele"]
nela = H["nele"][0]
or_list = [H["U0"]] + H["Ug"]
H["occ_exact"] = []

or_list = [np.dot(LA.inv(R), mf_as.mo_coeff) for R in or_list]
base_occs = [list(range(nele[0])), list(range(nele[1]))]


# E = recompute_hf_energy(H, mf_as, mcd=False)
# print("Recomputed HF energy, mcd=F, %.12f " % E)
# E = recompute_hf_energy(H, mf_as, mcd=True)
# print("Recomputed HF energy, mcd=T, %.12f " % E)

# Count the number of circuites
print("# circuites:", H["ng"] + 1)

# ----- draw samples (from slater) and estimate
S, info = optimal_shot_allocation(H, target_precision=None, target_samples=n_samples)

for k in info.keys():
    print(k, info[k])

print("N orb:", norb)
print("N elec:", nele)


# Calculate the ideal orbital occs for each rotation
occ_file = open(f"avg_occs{file_prefix}.csv", "w")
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

        record_post_error(bits, nshots, i, freq, sampler=sampler, k=k, noise=noise, correction=correction)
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
    freq = None,
    sampler=None,
    k: float = 0.0,
    noise: str | None = None,
    correction: str | None = None,
    target_ele: int = 10,  # This should not be hardcoded :shrug:
):
    nele = bits.sum(axis=1)
    ele_error = nele - target_ele
    # Best effor integer conversion lol
    ele_error = np.rint(ele_error).astype(int)

    # The weigting making this difficult lol. Not the most efficient but it should work
    counts = defaultdict(int)
    if freq is None:
        for (e) in ele_error:
            counts[e] += 1 / nshots
    else:
        for (e, w) in zip(ele_error, freq):
            counts[e] += w

    # assert np.abs(sum(counts.values()) - 1.0) < 1e-3

    for (e, w) in counts.items():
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
        flush=True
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
        print(flush=True)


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
    terms: npt.NDArray[np.float64],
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
            print("NSAMPLES:", n_samples, flush=True)


def record(*args, **kwargs):
    if "k" in kwargs and isinstance(kwargs["k"], list):
        k =  kwargs["k"]
        kwargs["k"] = k[1] - k[0]
    record_energy(*args, **kwargs)
    record_occs(*args, **kwargs)
    record_cov(*args, **kwargs)


norb = H["norb"]
nela = H["nele"][0]
or_list = [H["U0"]] + H["Ug"]
or_list = [np.dot(LA.inv(R), mf_as.mo_coeff) for R in or_list]

# Create noise models
noise_models = [
    (None, lambda s, k: s),
    ("readout", lambda s, k: apply_readout_noise(s, k)),
    ("depolarizing", lambda s, k: apply_depolarizing_noise(s, k)),
    ("valid", lambda s, k: apply_vaild_noise(s, k, norb, nele)),
]


print("N orb:", norb)
print("N elec:", nele)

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

# Calculate a reference covariance
COV_REFERENCE = []
for samp in samples:
    # Generate the A and B matrix
    bits = samp.to_bool_array()
    COV_REFERENCE.append(np.cov(bits.T))

print("-"*20)
record(samples, "simulated_ref")
print("-"*20)

# Create noise models
noise_models = [
    ("readout", lambda s, k: apply_readout_noise(s, k)),
    (None, lambda s, k: s),
    ("depolarizing", lambda s, k: apply_depolarizing_noise(s, k)),
    ("valid", lambda s, k: apply_vaild_noise(s, k, norb, nele)),
]

# Create recovery functions
rec_methods = [
    ("recovery", lambda s: recovery(s, H, recovery_fn=frc)),
    (None, lambda s: s),  # Noop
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
job_name = integrals_file + "_" + backend_name + f"_hardware_n{int(hardware_samples)}"
hardware_samples = sample_hardware(
    job_name,
    norb,
    nele,
    or_list,
    S_hardware,
    backend=backend,
)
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

for (noise, noise_fn), k in product(noise_models,  k_vals):

    noisy_samples = noise_fn(sim_sample, k)

    for (rec_name, rec_fn) in rec_methods:
        if noise is None:
            continue
        if noise == "valid" and rec_name in ["postselect", "recovery", "irecovery"]:
            continue
        # Add some exceptions to speed things up
        rec_samples = rec_fn(noisy_samples)
        record(rec_samples, sampler="simulated", correction=rec_name, noise=noise, k=k)

# terms, E = calculate_energy(H, norb, apply_depolarizing_noise(samples, 0.1))
# print(E[0], "+/-", E[1])
