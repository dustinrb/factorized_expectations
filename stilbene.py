from collections import defaultdict
from itertools import product

import ffsim
import numpy as np
import numpy.linalg as LA
from pyscf import mcscf, scf
from pyscf.tools import molden
from qiskit.primitives import BitArray

from circuits import (
    calculate_energy,
    cholesky_decomposition,
    extract_hamiltonian,
    optimal_shot_allocation,
)
from recovery import recover_configurations_fulqrum as frc
from recovery import recovery
from sampling import (
    random_samples,
    random_valid_samples,
    sample_slater,
)

n_samples = 1e5
norb = 14
file_prefix = "_stilbene"
exact_E = []

# ----- read FCIDUMP and perform RHF calculation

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
    # Best effor integer conversion lol
    ele_error = np.rint(ele_error).astype(int)

    # The weigting making this difficult lol. Not the most efficient but it should work
    counts = defaultdict(int)
    if freq is None:
        for e in ele_error:
            counts[e] += 1 / nshots
    else:
        for e, w in zip(ele_error, freq):
            counts[e] += w

    # assert np.abs(sum(counts.values()) - 1.0) < 1e-3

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
        flush=True,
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
        k = kwargs["k"]
        kwargs["k"] = k[1] - k[0]
    record_energy(*args, **kwargs)
    record_occs(*args, **kwargs)


# Create recovery functions
def rec(s):
    return recovery(s, H, recovery_fn=frc)


angles = [
    "001",
    "010",
    "020",
    "030",
    "040",
    "050",
    "060",
    "070",
    "080",
    "090",
    "100",
    "110",
    "120",
    "130",
    "140",
    "150",
    "160",
    "170",
    "180",
]
spin_mult = ["sing", "trip"]
active_space = ["1010", "1414"]

# for (smult, angle) in product(["sing"], angles[9:]):
# for smult, angle in product(["trip"], ["180"]):
for space, smult, angle in product(active_space, spin_mult, ["180", "090"]):

    print("==============", space, smult, angle, "==============")

    # Harcode the orbital selections
    if space == "1414":
        active_orbs = range(41,55)
    else: # 1010
        active_orbs = range(43,53)

    # Paper used the same orbitals
    filename = f"stil_{angle}_14_{smult}.molden"
    path = f"stilbene/Stilbene1414/CAS_Orbs/{filename}"
    sampler_name = f"{smult}_{angle}_{space}"

    # Load the molden file
    (mol, mo_energy, mo_coeff, mo_occ, irrep, spins) = molden.load(path)
    if smult == "trip":
        mol.spin = 2 # alpha - beta

    # rewrite the mo-occs to not be multi reference
    mo_occ = np.zeros(mo_coeff.shape[0])
    mo_occ[range(mol.nelec[0])] += 1.0
    mo_occ[range(mol.nelec[1])] += 1.0

    # Calculate the HF energy for frozen orbitals
    mf = scf.RHF(mol)
    dm = mf.make_rdm1(mo_coeff, mo_occ)
    energy = mf.energy_tot(dm=dm)
    print("HF ENERGY:", energy)
    exact_E.append(energy)

    mf.e_tot = energy
    mf.mo_occ = mo_occ
    mf.mo_coeff = mo_coeff.copy()

    H = extract_hamiltonian(mf, active_space=active_orbs)
    H = cholesky_decomposition(H, 1000, 1e-5)

    norb = H["norb"]
    nele = H["nele"]
    H["occ_exact"] = []
    or_list = [H["U0"]] + H["Ug"]
    or_list = [LA.inv(R) for R in or_list]
    base_occs = [list(range(nele[0])), list(range(nele[1]))]

    print(f"Angle: {angle}")
    print("N orb:", norb)
    print("N elec:", nele)
    print("# circuites:", H["ng"] + 1)

    S, info = optimal_shot_allocation(
        H, target_precision=None, target_samples=n_samples
    )

    for i, R in enumerate(or_list):
        rdm1 = ffsim.slater_determinant_rdms(norb, base_occs, orbital_rotation=R)

        # Return only the real portion of the diagonal
        occs = np.concatenate([np.diag(rdm1[0]), np.diag(rdm1[1])])
        H["occ_exact"].append(occs)  # Flip to put in qubit ordering. Save for later
        print(
            sampler_name + "_exact",
            None,
            None,
            int(angle),
            i,
            0.0,
            0.0,
            0.0,
            *occs,
            sep=",",
            file=occ_file,
        )

    # In this case, the true samples are our
    true_samples = sample_slater(norb, nele, or_list, S)
    record(true_samples, sampler=sampler_name, noise=None, k=0.0)
    record(true_samples, sampler=sampler_name, noise="valid", k=0.0)
    record(true_samples, sampler=sampler_name, noise="random", correction="recovery", k=0.0)

    samples = random_valid_samples(norb, nele, S)
    record(samples, sampler=sampler_name, noise="valid", k=1.0)

    rec_samples = recovery(random_samples(norb, S), H, recovery_fn=frc)
    record(
        rec_samples,
        sampler=sampler_name,
        correction="recovery",
        noise="random",
        k=1.0,
    )

print("Exact E:", [float(e) for e in exact_E])
