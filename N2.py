from itertools import product
from sampling import sample_simulator, sample_hardware, sample_slater, random_valid_samples, random_samples
from noise_models import apply_readout_noise, apply_depolarizing_noise, apply_vaild_noise
import ffsim
from qiskit_ibm_runtime import QiskitRuntimeService
from circuits import extract_hamiltonian, recompute_hf_energy, optimal_shot_allocation, cholesky_decomposition, one_norm, calculate_energy
import numpy as np
import numpy.typing as npt
import numpy.linalg as LA
from pyscf import tools, scf, mcscf, gto
from qiskit.primitives import BitArray
from copy import deepcopy
from scipy.stats import multivariate_normal
from recovery import postselect, recovery
from pathlib import Path
from recovery import recover_configurations_individal as rci, recover_configurations_fulqrum as frc
from collections import defaultdict
from pyscf.tools import fcidump

n_samples = 1e6
k_vals = np.linspace(0, 1, num=11)
file_prefix = "_N2"
norb = 16
exact_E = []

# ----- read FCIDUMP and perform RHF calculation
bond_length = np.linspace(0.7, 3.00, 24)
file_name = "n2_6-31g_10e16o_d-{:.2f}.fcidump"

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


def record(*args, **kwargs):
    if "k" in kwargs and isinstance(kwargs["k"], list):
        k =  kwargs["k"]
        kwargs["k"] = k[1] - k[0]
    record_energy(*args, **kwargs)
    record_occs(*args, **kwargs)

# Create recovery functions
def rec(s):
    return recovery(s, H, recovery_fn=frc)

for NNR in bond_length:
    # NNR = 1.1
    integrals_file = file_name.format(NNR)
    mff = tools.fcidump.to_scf(integrals_file)
    mff = scf.newton(mff)
    mff.kernel()
    Hfuck = extract_hamiltonian(mff)
    Hfuck = cholesky_decomposition(Hfuck, 1000, 1e-7)

    mol = gto.M(
        atom="""
        N 0 0 0
        N {} 0 0
        """.format(NNR),
        symmetry=True,
        basis="6-31g",
    )
    scf.hf_symm.SymAdaptedRHF
    mf_as = scf.RHF(mol).newton()
    mf_as.run()

    exact_E.append(mf_as.e_tot)

    # Create active space
    mc = mcscf.CASCI(mf_as, 16, (5, 5), ncore=2)
    # Hmf = extract_hamiltonian(mc)
    # Hmf = cholesky_decomposition(Hmf, 1000, 1e-7)

    # tools.fcidump.from_mcscf(mc, "fcidump/FUCK")
    # dam = tools.fcidump.to_scf("FUCK")
    # dam = scf.newton(dam)
    # dam.kernel()
    # Hdam = extract_hamiltonian(dam)
    # Hdam = cholesky_decomposition(Hdam, 1000, 1e-7)
    # mc = dam

    H = extract_hamiltonian(mc)
    H = cholesky_decomposition(H, 1000, 1e-7)

    norb = H["norb"]
    nele = H["nele"]
    H["occ_exact"] = []
    or_list = [H["U0"]] + H["Ug"]
    # or_list = [np.dot(LA.inv(R), mc.mo_coeff[2:, 2:]) for R in or_list]
    or_list = [np.dot(LA.inv(R), np.eye(R.shape[0])) for R in or_list]
    # or_list = [np.dot(LA.inv(R), mc.mo_coeff) for R in or_list]
    base_occs = [list(range(nele[0])), list(range(nele[1]))]

    print(f"R: {NNR}")
    print("N orb:", norb)
    print("N elec:", nele)
    print("# circuites:", H["ng"] + 1)

    S, info = optimal_shot_allocation(H, target_precision=None, target_samples=n_samples)

    for i, R in enumerate(or_list):
        rdm1 = ffsim.slater_determinant_rdms(norb, base_occs, orbital_rotation=R)

        # Return only the real portion of the diagonal
        occs = np.concatenate([np.diag(rdm1[0]), np.diag(rdm1[1])])
        H["occ_exact"].append(occs)  # Flip to put in qubit ordering. Save for later
        print(f"exact", None, None, NNR, i, 0.0, 0.0, 0.0, *occs, sep=",", file=occ_file)

    true_samples = sample_slater(norb, nele, or_list, S)
    record(true_samples, sampler="simulated", k=NNR)

    samples = random_valid_samples(norb, nele, S)
    record(samples, sampler="simulated", noise="valid", k=NNR)

    rec_samples = recovery(random_samples(norb, S), H, recovery_fn=frc)
    record(rec_samples, sampler="simulated", correction="recovery", noise="random", k=NNR)

print("R:", [float(r) for r in bond_length])
print("Exact E:", [float(e) for e in exact_E])
