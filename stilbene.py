from recovery_stats import guessing_game
from pathlib import Path
from collections import defaultdict
from itertools import product
from datetime import datetime

import ffsim
import numpy as np
import numpy.linalg as LA
from pyscf import mcscf, scf
from pyscf.tools import molden
from qiskit.primitives import BitArray
from qiskit_ibm_runtime import QiskitRuntimeService

from circuits import (
    calculate_energy,
    cholesky_decomposition,
    extract_hamiltonian,
    optimal_shot_allocation,
)
from noise_models import (
    apply_depolarizing_noise,
    apply_readout_noise,
    apply_vaild_noise,
)
from recovery import extraferm_postselect, postselect, recovery, extraferm_probs, extraferm_prob_replace
from recovery import recover_configurations_fulqrum as frc
from sampling import (
    random_samples,
    random_valid_samples,
    sample_slater, sample_hardware,
)

k_vals = np.linspace(0, 1, num=11)
tau_vals = [-4, -5, -6, -7, -8, -9, -10, -11, -12]
n_samples = 1e6
norb = 14
file_prefix = "_stilbene_guessing_game"
# file_prefix = "_stilbene_CAS"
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

# Configure the term contribution logging
terms_file = open(f"terms{file_prefix}.csv", "w")
print(
    "sampler",
    "noise",
    "correction",
    "k",
    "actual_samples",
    *[f"t{i + 1}" for i in range(61)],
    *[f"t{i + 1}_std" for i in range(61)],
    sep=",",
    file=terms_file,
)

import numpy.typing as npt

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
        k = kwargs["k"]
        kwargs["k"] = k[1] - k[0]
    record_energy(*args, **kwargs)
    record_occs(*args, **kwargs)
    record_cov(*args, **kwargs)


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
angles = ["090", "180"]

# Just enough data for the paper lol
spin_mult = ["sing"]
active_space = ["1414"]
angles = ["090"]

# spin_mult = ["sing"]
# active_space = ["1010"]
# angles = ["090"]
# trajectory_count = 50

# for (smult, angle) in product(["sing"], angles[9:]):
# for smult, angle in product(["trip"], ["180"]):
for space, smult, angle in product(active_space, spin_mult, angles):
    print("==============", space, smult, angle, "==============")

    # Harcode the orbital selections
    if space == "1414":
        active_orbs = range(41, 55)
    else:  # 1010
        active_orbs = range(43, 53)

    # Paper used the same orbitals
    filename = f"stil_{angle}_14_{smult}.molden"
    path = f"stilbene/Stilbene1414/CAS_Orbs/{filename}"
    sampler_name = f"{smult}_{angle}_{space}"

    # Load the molden file
    (mol, mo_energy, mo_coeff, mo_occ, irrep, spins) = molden.load(path)
    if smult == "trip":
        mol.spin = 2  # alpha - beta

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

    mc = mcscf.CASCI(mf, len(active_orbs), len(active_orbs))
    mc.mo_coeff = mo_coeff.copy()
    mc.kernel(mo_coeff=mo_coeff)

    print(
        sampler_name + "_CAS",
        None,
        None,
        0.0,
        0.0,
        mc.e_tot,
        0.0,
        0.0,
        0.0,
        sep=",",
        file=samples_file,
        flush=True,
    )
    H = extract_hamiltonian(mf, active_space=active_orbs)
    H = cholesky_decomposition(H, 1000, 1e-5)

    # L = H['h2e']
    # A = H['h0e']
    # T = H['h1e'] + 0.5*np.einsum('pqg,qrg->pr',L,L)
    # V = np.einsum('prg,qsg->prqs',L,L)
    # from pyscf import fci
    # e, fcivec = fci.direct_spin1.kernel(T, V, H['norb'], H['nele'], verbose=5)
    # print(e+A)

    norb = H["norb"]
    nele = H["nele"]
    H["occ_exact"] = []
    or_list = [H["U0"]] + H["Ug"]
    or_list = [LA.inv(R) for R in or_list]
    base_occs = [list(range(nele[0])), list(range(nele[1]))]
    H["or_list"] = or_list
    H["base_occs"] = base_occs

    print(f"Angle: {angle}")
    print("N orb:", norb)
    print("N elec:", nele)
    print("# circuites:", H["ng"] + 1)

    S, info = optimal_shot_allocation(
        H, target_precision=None, target_samples=n_samples
    )

    print(len(S))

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

    # Create noise models
    noise_models = [
        (None, lambda s, k: s),
        ("readout", lambda s, k: apply_readout_noise(s, k)),
        ("depolarizing", lambda s, k: apply_depolarizing_noise(s, k)),
        ("valid", lambda s, k: apply_vaild_noise(s, k, norb, nele)),
    ]

    # In this case, the true samples are our
    cache_file = Path(sampler_name + f"_n{int(n_samples)}.npz")
    if cache_file.exists():
        print("Using cached bitstrings in", cache_file)
        bs_data = np.load(cache_file)

        true_samples = []
        for i in range(len(S)):
            true_samples.append(BitArray.from_bool_array(bs_data[f"arr_{i}"]))
    else:
        print("Sampling new bitstrings and storing them in", cache_file.name)
        s = datetime.now()
        true_samples = sample_slater(norb, nele, or_list, S)
        sample_time = datetime.now() - s
        print("Sampling time:", sample_time)

        np.savez(cache_file, *[s.to_bool_array() for s in true_samples], S=S, sample_time=sample_time.total_seconds())

    # Calculate a reference covariance
    COV_REFERENCE = []
    for samp in true_samples:
        # Generate the A and B matrix
        bits = samp.to_bool_array()
        COV_REFERENCE.append(np.cov(bits.T))
    print(guessing_game(true_samples, H))
    exit()


    # Record the HF energy
    print(
        sampler_name + "_HF",
        None,
        None,
        0.0,
        0.0,
        energy,
        0.0,
        0.0,
        0.0,
        sep=",",
        file=samples_file,
        flush=True,
    )

    # Handle hardware job. For now, let's just do one.
    if sampler_name == "sing_090_1414":
        service = QiskitRuntimeService()
        backend = service.backend("ibm_boston")
        job_name = sampler_name + f"_hardware_n{int(n_samples)}"
        hardware_samples = sample_hardware(
            job_name,
            norb,
            nele,
            or_list,
            S,
            backend=backend,
        )
        record(
            hardware_samples,
            sampler=sampler_name,
            noise=job_name,
            k=0.0,
        )
        post_samples = postselect(hardware_samples, H)
        record(
            post_samples,
            sampler=sampler_name,
            noise=job_name,
            correction="postselect",
            k=0.0,
        )
        rec_samples = recovery(hardware_samples, H, recovery_fn=frc)
        record(
            rec_samples,
            sampler=sampler_name,
            noise=job_name,
            correction="recovery",
            k=0.0,
        )

    for noise, noise_fn in noise_models:
        for k in k_vals:
            noisy_samples = noise_fn(true_samples, k)
            record(
                noisy_samples,
                sampler=sampler_name,
                noise=noise,
                k=k,
            )

            if noise is None:
                continue

            # Postselection
            post_samples = postselect(noisy_samples, H)
            record(
                post_samples,
                sampler=sampler_name,
                noise=noise,
                correction="postselect",
                k=k,
            )
            del post_samples

            # Recovery
            rec_samples = recovery(noisy_samples, H, recovery_fn=frc)
            record(
                rec_samples,
                sampler=sampler_name,
                correction="recovery",
                noise=noise,
                k=k,
            )

            # ExtraFerm
            # num_trajectories = [None, 50, 100, 200, 1000]
            num_trajectories = [None]
            for n_traj in num_trajectories:
                # Skip the 14,14 orbitals. Too costly!
                if norb !=14 and n_traj is not None:
                    continue

                s = datetime.now()
                if n_traj is None:
                    extra_stem = "extraferm"
                else:
                    extra_stem = f"extraferm_tr{n_traj}"
                probs = extraferm_probs(
                    rec_samples,
                    H,
                    # Should add an exact version
                    trajectory_count=n_traj,
                )
                print(extra_stem)
                print("ExtraFerm time:", datetime.now() - s)
                print("ExtraFerm unique:", len(probs))
                print("ExtraFerm samples:", n_traj)

                for t in tau_vals:
                    ef_samples = extraferm_postselect(rec_samples, H, thresh=t, probs=probs)
                    record(
                        ef_samples,
                        sampler=sampler_name,
                        correction=f"{extra_stem}_{t}",
                        noise=noise,
                        k=k,
                    )

                ef_samples = extraferm_prob_replace(rec_samples, H, probs=probs)
                record(
                    ef_samples,
                    sampler=sampler_name,
                    correction=f"{extra_stem}_replace",
                    noise=noise,
                    k=k,
                )
