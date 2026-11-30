from pathlib import Path
from itertools import product
from datetime import datetime

import numpy as np
import numpy.linalg as LA
from pyscf import mcscf, scf
from pyscf.tools import molden
from qiskit.primitives import BitArray
from qiskit_ibm_runtime import QiskitRuntimeService

from circuits import optimal_shot_allocation
from core.problem import build_problem, k_schedule
from core.results import ResultLogger
from noise_models import (
    apply_depolarizing_noise,
    apply_readout_noise,
    apply_vaild_noise,
)
from recovery import extraferm_postselect, postselect, recovery, extraferm_probs, extraferm_prob_replace
from recovery import recover_configurations_fulqrum as frc
from stat_recovery import recover_configurations as src
from sampling import (
    sample_slater, sample_hardware,
)

k_vals = np.linspace(0, 1, num=11)
tau_vals = [-4, -5, -6, -7, -8, -9, -10, -11, -12]
n_samples = 1e6
header_norb = 14  # Largest active space; sets the occupation-file header width
file_prefix = "_stilbene_STAT_NORM"
file_prefix = "_stilbene_DIAMOND"
# file_prefix = "_stilbene_CAS"
exact_E = []

# All CSV outputs are owned by the logger
log = ResultLogger(file_prefix, header_norb=header_norb, n_terms=61)
record = log.record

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
active_space = ["1010", "1414"]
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

    log.log_energy_reference(sampler_name + "_CAS", mc.e_tot)
    problem = build_problem(mf, active_space=active_orbs)
    H, norb, nele, or_list = problem.H, problem.norb, problem.nele, problem.or_list

    # L = H['h2e']
    # A = H['h0e']
    # T = H['h1e'] + 0.5*np.einsum('pqg,qrg->pr',L,L)
    # V = np.einsum('prg,qsg->prqs',L,L)
    # from pyscf import fci
    # e, fcivec = fci.direct_spin1.kernel(T, V, H['norb'], H['nele'], verbose=5)
    # print(e+A)

    k_vals_new = k_schedule(norb, k_vals)
    print("k =", k_vals_new)

    print(f"Angle: {angle}")
    print("N orb:", norb)
    print("N elec:", nele)
    print("# circuites:", H["ng"] + 1)

    S, info = optimal_shot_allocation(
        H, target_precision=None, target_samples=n_samples
    )

    print(len(S))

    log.set_problem(problem, S)
    log.log_exact_occs(sampler=sampler_name + "_exact", k=int(angle))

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
    log.set_reference(true_samples)

    # Record the HF energy
    log.log_energy_reference(sampler_name + "_HF", energy)

    # Handle hardware job. For now, let's just do one.
    if sampler_name == "sing_090_1414":
        service = QiskitRuntimeService()
        backend = service.backend("ibm_boston")
        job_names = [
            # f"_hardware_n{int(n_samples)}",
            f"_hardware_diamond_n{int(n_samples)}",
            f"_hardware_brick_{int(n_samples)}"
        ]
        job_opts = [
            # dict(),
            dict(ffsim_pre_init=True, dynamical_decoupling=True),
            dict(ffsim_pre_init=False, dynamical_decoupling=False),
        ]
        # job_name = sampler_name + f"_hardware_n{int(n_samples)}"
        for job_name, sample_opts in zip(job_names, job_opts):
            try:
                hardware_samples = sample_hardware(
                    job_name,
                    norb,
                    nele,
                    or_list,
                    S,
                    backend=backend,
                    **sample_opts
                )
            except Exception as e:
                print(e)
                continue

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

            # rec_samples = recovery(hardware_samples, H, recovery_fn=src)
            # record(
            #     rec_samples,
            #     sampler=sampler_name,
            #     noise=job_name,
            #     correction="stat_recovery",
            #     k=0.0,
            # )
    exit() # DEBUG

    for noise, noise_fn in noise_models:
        for k in k_vals_new:
            if noise is None:
                if k == 0.0:
                    record(
                        true_samples,
                        sampler=sampler_name,
                        noise=noise,
                        k=k,
                    )
                continue

            noisy_samples = noise_fn(true_samples, k)
            record(
                noisy_samples,
                sampler=sampler_name,
                noise=noise,
                k=k,
            )


            if noise == "valid":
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

            rec_samples = recovery(noisy_samples, H, recovery_fn=src)
            record(
                rec_samples,
                sampler=sampler_name,
                correction="stat_recovery",
                noise=noise,
                k=k,
            )

            # ExtraFerm
            num_trajectories = [None, 50, 100, 200, 1000]
            num_trajectories = [None]
            num_trajectories = [] # Disable extraferm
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
