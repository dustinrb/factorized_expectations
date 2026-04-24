from noise_models import apply_readout_noise, apply_depolarizing_noise, apply_vaild_noise
from sampling import sample_hardware, sample_simulator
import numpy as np
from pyscf import gto, scf, mcscf, ao2mo, tools, fci, cc, mp, ci
from local_subs import (
    extract_hamiltonian,
    cholesky_decomposition,
    recompute_hf_energy,
    optimal_shot_allocation,
)
from circuits import calculate_energy, calculate_energy_ref, one_norm
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from itertools import product
from qiskit.primitives import BitArray
import ffsim
import qiskit_addon_sqd.counts as sqd_counts
import qiskit_addon_sqd.configuration_recovery as sqd_recovery
from recovery import recovery, postselect
import numpy.linalg as LA
from recovery import recover_configurations_individal as rci
from qiskit_ibm_runtime import QiskitRuntimeService

FCIDUMP_PATH = (
    "/Users/dustinrb/Documents/Research/projects/Dustin_H_measurement/fcidump/"
)

n_samples = 1e5
k_vals = np.linspace(0, 1, num=11)
samplers = ["hardware", "random_flips", "simulator", "valid_noise"]
samplers = ["random_flips", "simulator", "valid_noise"]
file_prefix = "_DEV"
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
H = cholesky_decomposition(H, 1000, 1e-5)
norb = H["norb"]
nele = H["nele"]
H["occ_exact"] = []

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
var_max = np.zeros(len(S)) # Do it term by term. Add together at the end

var_max[0] = 4 * one_norm(H["eta"]) ** 2 # eq. 5
for i, xi in enumerate(H["xi"], start=1):
    var_max[i] = 16 * one_norm(xi) ** 4 # eq. 6

std_max = np.sqrt(var_max[0] + 0.5 * np.sum(var_max[1:]))
print("MAX STD =", std_max)

# Calculate the ideal orbital occs for each rotation
occ_file = open(f"avg_occs{file_prefix}.csv", "w")
base_occs = [list(range(nele[0])), list(range(nele[1]))]
print("sampler", "noise", "correction", "k", "rotation", *[str(i + 1) for i in range(norb*2)], sep=",", file=occ_file)

for i, R in enumerate([H["U0"]] + H["Ug"]):
    rdm1_HF = ffsim.slater_determinant_rdms(norb, base_occs)
    rdm1 = ffsim.slater_determinant_rdms(
        norb,
        base_occs,
        orbital_rotation=R.T.conj()
    )

    # Return only the real portion of the diagonal
    occs = np.concatenate([np.diag(rdm1[0]), np.diag(rdm1[1])])
    H["occ_exact"].append(occs) # Flip to put in qubit ordering. Save for later
    print("exact", None, None, 0, i, *occs, sep=",", file=occ_file)

def record_occs(    
    samples: list[BitArray] | list[tuple],
    sampler: str,
    k: float = 0.0,
    noise: str | None = None,
    correction: str | None = None,
    print_res:bool = True,
):
    # NOTE: Copied from above. Make fn!!!
    # Now let's analyze our average occs
    for i, bits in enumerate(samples):
        if isinstance(bits, BitArray):
            nshots = bits.num_shots
            bits = bits.to_bool_array()
            occs = (bits).sum(axis=0) / nshots
        else:
            nshots = bits[2]
            freq = bits[1]
            bits = bits[0]
            occs = (bits * freq[:, np.newaxis]).sum(axis=0)
        occs = np.flip(occs) # Flip to non-hardware order
        print(sampler, noise, correction, k, i, *occs, sep=",", file=occ_file)

# Configure the logging file
samples_file = open(f"noisey_samples{file_prefix}.csv", "w")
print("sampler", "noise", "correction", "k", "actual_samples", "E", "E_std", "body1", "body2", sep=",", file=samples_file)

def record_energy(
    samples: list[BitArray] | list[tuple],
    sampler: str,
    k: float = 0.0,
    noise: str | None = None,
    correction: str | None = None,
    print_res:bool = True,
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

    print(sampler, noise, correction, k, nsamples, E[0], E[1], body_1, body_2, sep=",", file=samples_file)

    if print_res:
        print(f"Settings:\n  sampler: {sampler}\n  noise: {noise}\n  correction: {correction}\n  k: {k}")
        print(f"E = {E[0]: .5f} +/- {E[1]:.5f}")
        print("#Samples:", nsamples)
        print("terms:")
        print("  1-body:", body_1)
        print("  2-body:", body_2)
        print()


def record(*args, **kwargs):
    record_energy(*args, **kwargs)
    record_occs(*args, **kwargs)
    
norb = H["norb"]
nela = H["nele"][0]
or_list = [H["U0"]] + H["Ug"]
or_list = [np.dot(LA.inv(R), mf_as.mo_coeff) for R in or_list]

# Create noise models
noise_models = [
    (None, lambda s,k: s),
    ('readout', lambda s,k: apply_readout_noise(s, k)),
    ('depolarizing', lambda s,k: apply_depolarizing_noise(s, k)),
    ('valid', lambda s,k: apply_vaild_noise(s, k, norb, nele)),
]

# Create recovery functions
rec_methods = [
    (None, lambda s: s), # Noop
    ('postselect', lambda s: postselect(s, H)),
    ('recovery', lambda s: recovery(s, H)),
    ('irecovery', lambda s: recovery(s, H, recovery_fn=rci)),
]


void_sample = []
for _S in S:
    nsamp = max(int(_S), 1000)
    _samples = np.zeros((int(nsamp), norb*2), dtype=bool)
    void_sample.append(BitArray.from_bool_array(_samples))


# sim_sample = sample_simulator(norb, nele, or_list, S)
# noise_sample = apply_readout_noise(sim_sample, 0.8)
# rec_sample = recovery(noise_sample, H, recovery_fn=rci)
# sim2_sample = recovery(sim_sample, H, recovery_fn=rci)
# post_sample = postselect(sim_sample, H)

# sim = sim_sample[0].to_bool_array()
# sim2 = sim2_sample[0][0] * sim2_sample[0][1][:, np.newaxis]
# rec = rec_sample[0][0] * rec_sample[0][1][:, np.newaxis]
# post = post_sample[0].to_bool_array()

# sim = sim.sum(axis=0) / sim.sum()
# sim2 = sim2.sum(axis=0) / sim2.sum()
# rec = rec.sum(axis=0) / rec.sum()
# post = post.sum(axis=0) / post.sum()

# record(sim_sample, sampler="raw")
# record(sim2_sample, sampler="rec")
# record(post_sample, sampler="post")

# breakpoint()
# 1
# exit()

# =====================================================================
# Provide empty bit strings. See what we get
# =====================================================================
for rec_name, rec_fn in rec_methods:
    record(rec_fn(void_sample), sampler="void", correction=rec_name)


# =====================================================================
# Provide some simulated samples and do the product of noise/recovery
# =====================================================================
sim_sample = sample_simulator(norb, nele, or_list, S)
for ((noise, noise_fn), (rec_name, rec_fn), k) in product(noise_models, rec_methods, k_vals):
    # Add some exceptions to speed things up
    if rec_methods is None and k != 0.0:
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
service = QiskitRuntimeService()

backend = service.least_busy(
    operational=True,
    simulator=False,
    min_num_qubits=127,
    filters=lambda x: x.configuration().processor_type["family"] == "Heron",
)

job_names = [f"water_10e-5-{i}" for i in range(10)]
# job_names += ["test_run", "workload_run"]
for jn in job_names:
    try:
        samples = sample_hardware(
            jn, norb, nele, or_list, S, backend=backend
        )
    except:
        continue

    print(f"Analyzing {jn}:")
    for rec_name, rec_fn in rec_methods:
        record(rec_fn(samples), sampler="hardware", correction=rec_name)

