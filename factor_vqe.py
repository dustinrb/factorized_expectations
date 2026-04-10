import numpy as np
from pyscf import gto, scf, mcscf, ao2mo, tools, fci, cc, mp, ci
from local_subs import (
    extract_hamiltonian,
    cholesky_decomposition,
    recompute_hf_energy,
    optimal_shot_allocation,
    sample,
)
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from itertools import product

FCIDUMP_PATH = (
    "/Users/dustinrb/Documents/Research/projects/Dustin_H_measurement/fcidump/"
)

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
n_samples = 1e5
k_vals = np.linspace(0, 1, num=11)
postselect = [True, False]
samplers = ["simulator", "valid_noise"]

S, info = optimal_shot_allocation(H, target_precision=None, target_samples=n_samples)

print("samples", "sampler", "post", "k", "actual_samples", "E", "E_std", sep=",")

for (post, k, sampler) in product(postselect, k_vals, samplers):

    if sampler == "valid_noise" and post:
        continue

    samples, terms, energy_estimate = sample(
        H,
        S,
        mf_as.mo_coeff,
        # sampler="density_matrix"
        sampler=sampler,
        global_depolarizing=k,
        recovery_strategy=post
    )
    actual_samples = sum(map(len, samples))
    print(n_samples, sampler, post, k, actual_samples, energy_estimate[0], energy_estimate[1], sep=",")
