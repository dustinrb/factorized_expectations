from sampling import sample_hardware, sample_simulator
import numpy as np
from pyscf import gto, scf, mcscf, ao2mo, tools, fci, cc, mp, ci
from local_subs import (
    extract_hamiltonian,
    cholesky_decomposition,
    recompute_hf_energy,
    optimal_shot_allocation,
)
from circuits import calculate_energy
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from itertools import product
from qiskit.primitives import BitArray
import ffsim
import qiskit_addon_sqd.counts as sqd_counts
import qiskit_addon_sqd.configuration_recovery as sqd_recovery
from recovery import recovery, postselect
import numpy.linalg as LA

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
samples_file = open(f"noisey_samples{file_prefix}.csv", "w")
occ_file = open(f"avg_occs{file_prefix}.csv", "w")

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


# HARDWARE TESTING VALUES!!!
# k_vals = [0.0]
# samplers = ["hardware"]
# samples_file = open("noisey_samples_sim_noise.csv", "w")

print("samples", "sampler", "post", "k", "actual_samples", "E", "E_std", sep=",", file=samples_file)

# Calculate the ideal distributions for each rotation
norb = H["norb"]
nele = H["nele"]
H["occ_exact"] = []
base_occs = [list(range(nele[0])), list(range(nele[1]))]
print("samples", "sampler", "post", "k", "actual_samples", "rotation",*[str(i + 1) for i in range(norb*2)], sep=",", file=occ_file)

for i, R in enumerate([H["U0"]] + H["Ug"]):
    rdm1_HF = ffsim.slater_determinant_rdms(norb, base_occs)
    rdm1 = ffsim.slater_determinant_rdms(
        norb,
        base_occs,
        orbital_rotation=R.T.conj()
    )

    # Return only the real portion of the diagonal
    occs = np.concatenate([np.diag(rdm1[0]), np.diag(rdm1[1])])
    # H["occ_exact"].append(np.flip(occs)) # Flip to put in qubit ordering. Save for later
    H["occ_exact"].append(occs) # Flip to put in qubit ordering. Save for later
    print(0, "exact", False, 0, 0, i, *occs, sep=",", file=occ_file)


for (post, k, sampler) in product([True, False], k_vals, samplers):

    if sampler == "valid_noise" and post:
        continue

    if sampler == "hardware" and k != 0.0:
        continue

    print(f"Running {sampler}{'+post' if post else ''} with k={k: .2f}")
    
    norb = H["norb"]
    nela = H["nele"][0]
    or_list = [H["U0"]] + H["Ug"]
    or_list = [np.dot(LA.inv(R), mf_as.mo_coeff) for R in or_list]

    # samples = sample_simulator(
    #     norb, nele, or_list, S
    # )
    # samples = sample_hardware(
    #     "workload_run", norb, nele, or_list, S
    # )
    # samples = sample_hardware(
    #     "test_run", norb, nele, or_list, S
    # )
    #
    #
    from qiskit_ibm_runtime import QiskitRuntimeService
    service = QiskitRuntimeService()

    backend = service.least_busy(
        operational=True,
        simulator=False,
        min_num_qubits=127,
        filters=lambda x: x.configuration().processor_type["family"] == "Heron",
    )

    job_names = [f"water_10e-5-{i}" for i in range(10)]
    for jn in job_names:
        try:
            samples = sample_hardware(
                jn, norb, nele, or_list, S, backend=backend
            )
        except:
            continue

        print(f"Analyzing {jn}:")

        terms, E = calculate_energy(H, norb, samples)
        print(f"    E(post) = {E[0]: .5f} +/- {E[1]:.5f}")

        terms, E = calculate_energy(H, norb, postselect(samples, H))
        print(f"    E(post) = {E[0]: .5f} +/- {E[1]:.5f}")

        terms, E = calculate_energy(H, norb, recovery(samples, H))
        print(f"    E(rec) = {E[0]: .5f} +/- {E[1]:.5f}")

    exit()

        

    print("Samples added. Appying noise")

    from datetime import datetime
    now = datetime.now

    s = now()
    # red_noise = noise.apply_readout_noise(samples, 0.8)
    # print(f"Redout: {now() - s} s"); s = now()
    # samples = red_noise

    # dep_noise = noise.apply_depolarizing_noise(samples, 0.8)
    # print(f"Depolarizing: {now() - s} s"); s = now()
    # val_noise = noise.apply_vaild_noise(samples, 0.8, norb, nele)
    # 
    # print(f"Valid: {now() - s} s"); s = now()
    # fli_noise = noise.apply_flip_noise(samples, 0.8)
    # samples = fli_noise
    # 
    # print(f"Flip: {now() - s} s"); s = now()
    # wei_noise = noise.apply_weighted_noise(samples, 1.0, H)
    # print(f"Weighted: {now() - s} s"); s = now()
    # samples = wei_noise
    
    # samples = []
    # for _S in S:
    #     nsamp = max(int(_S), 1000)
    #     _samples = np.zeros((int(nsamp), norb*2), dtype=bool)
    #     samples.append(BitArray.from_bool_array(_samples))

    # Test mitigation methods

    # Actually test the
    from qiskit_addon_sqd.counts import bit_array_to_arrays

    def to_tuple(*args):
        return args

    sample_tups = [
        to_tuple(*bit_array_to_arrays(s), s.num_shots)
        for s in samples
    ]

    # Actually test the
    terms, E = calculate_energy(H, norb, samples)
    print(f"E(raw) = {E[0]: .5f} +/- {E[1]:.5f}")

    terms, E = calculate_energy(H, norb, sample_tups)
    print(f"E(raw) = {E[0]: .5f} +/- {E[1]:.5f}")

    break

    terms, E = calculate_energy(H, norb, postselect(samples, H))
    print(f"E(post) = {E[0]: .5f} +/- {E[1]:.5f}")

    terms, E = calculate_energy(H, norb, recovery(samples, H))
    print(f"E(rec) = {E[0]: .5f} +/- {E[1]:.5f}")

    # ============= DEBUGGING
    # recoveries = np.zeros((500, 2))
    # for i in range(recoveries.shape[0]):
    #     terms, E = calculate_energy(H, norb, recovery(samples, H))
    #     recoveries[i, :] = E
    #     print(f"({i}) E(rec) = {E[0]: .5f} +/- {E[1]:.5f}")

    # E_mean = np.mean(recoveries[:, 0])
    # E_std = np.sqrt(np.sum(recoveries[:, 1]**2))

    # print("E_conf:", E_mean)
    # print("E_std", E_std)

    # samples = postselect(red_noise, H)
    # samples = recovery(red_noise, H)
    break

    ### DEBUG ======================== NOT RUNNING FURTHER
    actual_samples = sum(map(lambda x: x.num_shots, samples))
    print(n_samples, sampler, post, k, actual_samples, energy_estimate[0], energy_estimate[1], sep=",", file=samples_file)

    breakpoint()

    # Now let's analyze our average occs
    for i, bits in enumerate(samples):
        occs = bits.to_bool_array().sum(axis=0) / bits.num_shots
        occs = np.flip(occs)
        print(n_samples, sampler, post, k, actual_samples, i, *occs, sep=",", file=occ_file)

    # Now, lets try again but with recovery configurations!
    # Only if we don't do post selection. TODO: Break this out :)
    if post:
        continue
    if sampler == "simulator":
        method_name = "sim_recovery"
    elif sampler == "random_flips":
        method_name = "flip_recovery"
    elif sampler == "hardware":
        method_name = "hardware_recovery"
    else:
        continue

    samples_recovered = []
    for i, bits in enumerate(samples):

        bit_array, probs = sqd_counts.bit_array_to_arrays(bits)
        rec_bits, rec_probs = sqd_recovery.recover_configurations(
            bit_array,
            probs,
            (H["occ_exact"][i][:norb], H["occ_exact"][i][norb:]),
            H["nele"][0],
            H["nele"][1],
        )

        def bool_to_str(ba):
            return "".join([str(int(b)) for b in ba])

        # I'm feeling lazy. Lets do this and save a weighted rewrite for later
        total = 1 / np.min(rec_probs)

        assert np.all(np.sum(rec_bits[:, norb:], axis=1) == 5)
        assert np.all(np.sum(rec_bits[:, :norb], axis=1)[:norb] == 5)

        rec_bit_strs = [bool_to_str(bs) for bs in rec_bits]
        rec_bit_counts = (rec_probs * total).astype(int)
        _bits = BitArray.from_counts(
            {b: c for b, c in zip(rec_bit_strs, rec_bit_counts)},
            norb * 2
        )
        samples_recovered.append(_bits)

    # TODO: Write a version of this which can accept weighted bitstrings
    actual_samples = sum(map(lambda x: x.num_shots, samples_recovered))

    from datetime import datetime
    s = datetime.now()
    
    terms_rec, E_rec = calculate_energy(H, H["norb"], samples_recovered)
    # DEBUG
    print(datetime.now() - s); s = datetime.now()
    print("   ", E_rec)

    _, E_ref = calculate_energy_ref(H, H["norb"], [r.get_bitstrings() for r in samples_recovered])
    print(datetime.now() - s); s = datetime.now()
    print("   ", E_ref)

    print(n_samples, method_name, post, k, actual_samples, E_rec[0], E_rec[1], sep=",", file=samples_file)

    # NOTE: Copied from above. Make fn!!!
    # Now let's analyze our average occs
    for i, bits in enumerate(samples_recovered):
        occs = bits.to_bool_array().sum(axis=0) / bits.num_shots
        occs = np.flip(occs)
        print(n_samples, method_name, post, k, actual_samples, i, *occs, sep=",", file=occ_file)
