from turtle import back
from typing import Literal

import ffsim
import numpy as np
import qiskit_addon_sqd as sqd
from ffsim.states.bitstring import BitstringType
from pyscf import ao2mo, cc, ci, fci, gto, mcscf, mp, scf, tools
from qiskit.primitives import BitArray
from qiskit_ibm_runtime.qiskit_runtime_service import QiskitRuntimeService
from scipy import linalg as LA
from qiskit.circuit import QuantumCircuit, QuantumRegister


def extract_hamiltonian(mf_as):
    h0e = mf_as.mol.energy_nuc()
    h1e = mf_as.get_hcore()
    h2e = ao2mo.restore(1, mf_as._eri, h1e.shape[0])
    norb = h1e.shape[0]
    nele = (
        (mf_as.mol.nelectron + mf_as.mol.spin) // 2,
        (mf_as.mol.nelectron - mf_as.mol.spin) // 2,
    )
    return {"h0e": h0e, "h1e": h1e, "h2e": h2e, "norb": norb, "nele": nele}


def cholesky_eri(eri, maxfields, tol):
    nbasis = eri.shape[0]
    L = np.zeros((nbasis**2, maxfields))
    ng = 0
    eri = eri.reshape((nbasis**2, nbasis**2))
    Dmax = np.diag(eri).copy()

    while True:
        nu_max = np.argmax(Dmax)
        vmax = Dmax[nu_max]
        if vmax < tol:
            break
        else:
            L[:, ng] = eri[:, nu_max]
            if ng > 0:
                L[:, ng] -= np.dot(L[:, 0:ng], (L.T)[0:ng, nu_max])
            L[:, ng] /= np.sqrt(vmax)
            for mu in range(nbasis**2):
                Dmax[mu] -= L[mu, ng] ** 2
        ng += 1
    return L[:, :ng].reshape((nbasis, nbasis, ng)), ng


def cholesky_decomposition(H, maxfields, tol):
    L, ng = cholesky_eri(H["h2e"], maxfields, tol)
    H["h1e"] = H["h1e"] - 0.5 * np.einsum("pqg,qrg->pr", L, L)
    H["h2e"] = L
    H["ng"] = ng
    H["eta"] = LA.eigh(H["h1e"])[0]
    H["U0"] = LA.eigh(H["h1e"])[1]
    H["xi"] = []
    H["Ug"] = []
    for g in range(ng):
        H["xi"].append(LA.eigh(H["h2e"][:, :, g])[0])
        H["Ug"].append(LA.eigh(H["h2e"][:, :, g])[1])
    return H


def recompute_hf_energy(H, mf_as, mcd):
    if mcd:
        r = mf_as.make_rdm1() / 2.0
        U0 = H["U0"]
        r0 = np.dot(U0.T, np.dot(r, U0))
        E = H["h0e"] + 2.0 * np.einsum("p,pp->", H["eta"], r0)
        for xg, Ug in zip(H["xi"], H["Ug"]):
            rg = np.dot(Ug.T, np.dot(r, Ug))
            jg = np.eye(H["norb"]) - rg
            E += 0.5 * (
                4 * np.einsum("p,q,pp,qq->", xg, xg, rg, rg)
                + 2 * np.einsum("p,q,pq,qp->", xg, xg, rg, jg)
            )
        return E
    else:
        r = mf_as.make_rdm1() / 2.0
        j = np.eye(H["norb"]) - r
        w = np.einsum("prg,qsg->prqs", H["h2e"], H["h2e"])
        E = (
            H["h0e"]
            + 2.0 * np.einsum("pr,pr->", H["h1e"], r)
            + 0.5
            * (
                4 * np.einsum("prqs,pr,qs->", w, r, r)
                + 2 * np.einsum("prqs,ps,qr->", w, r, j)
            )
        )
        print("0b contribution ", H["h0e"])
        print("1b contribution ", 2.0 * np.einsum("pr,pr->", H["h1e"], r))
        print(
            "2b contribution ",
            0.5
            * (
                4 * np.einsum("prqs,pr,qs->", w, r, r)
                + 2 * np.einsum("prqs,ps,qr->", w, r, j)
            ),
        )
        return E


def one_norm(v):
    return sum(np.abs(v))


def optimal_shot_allocation(H, target_precision=None, target_samples=None):
    w = np.zeros(H["ng"] + 1)
    w[0] = 2.0 * one_norm(H["eta"])
    w[1:] = [2.0 * one_norm(H["xi"][g]) ** 2 for g in range(H["ng"])]
    wtot = sum(w)
    if target_precision is not None:
        Stot = wtot**2 / target_precision**2
        S = w * Stot / wtot
        return S, {
            "n_terms": len(w),
            "total_shots": Stot,
            "precision": target_precision,
            "total_time [h] ": Stot * 1e-6 / 3600.0,
        }
    if target_samples is not None:
        S = w * target_samples / wtot
        prec = wtot / np.sqrt(target_samples)
        return S, {
            "n_terms": len(w),
            "total_shots": target_samples,
            "precision": prec,
            "total_time [h] ": target_samples * 1e-6 / 3600.0,
        }


def make_circuit(norb, nele: int | tuple[int, int], *, slater_rotation=None, orbital_rotation=None, measure=False):
    """
    Create cir
    """
    if isinstance(nele, int):
        occupied_orbitals = (list(range(nele)), list(range(nele)))
    else:
        occupied_orbitals = (list(range(nele[0])), list(range(nele[1])))

    qubits = QuantumRegister(2 * norb, name="q")
    circuit = QuantumCircuit(qubits)
    circuit.append(
        ffsim.qiskit.PrepareSlaterDeterminantJW(
            norb, occupied_orbitals, orbital_rotation=slater_rotation
        ),
        qubits,
    )

    if orbital_rotation is not None:
        circuit.append(ffsim.qiskit.OrbitalRotationJW(norb, orbital_rotation), qubits)
    if measure:
        circuit.measure_all()
    return circuit


def dump_circuit(num_qubits, circuit, filename):
    from qiskit.providers.fake_provider import GenericBackendV2
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

    backend = GenericBackendV2(
        num_qubits, basis_gates=["cp", "xx_plus_yy", "p", "x", "u"]
    )
    pass_manager = generate_preset_pass_manager(optimization_level=1, backend=backend)
    pass_manager.pre_init = ffsim.qiskit.PRE_INIT
    transpiled = pass_manager.run(circuit)
    print(transpiled.count_ops())
    with open(filename, "wb") as fd:
        qpy.dump(transpiled, fd)


def mask(v):
    return np.array(list(v)) == "1"


def sample_dm(
    norb, nela, or_list, S, bitstring_type=BitstringType.STRING, rng=None
) -> list[list[str]]:
    """Sample from reconstructed density matrices"""
    dm_list = [np.einsum("pi,ri->pr", R[:, :nela], R[:, :nela]) for R in or_list]
    for i in range(len(dm_list)):
        dm_i = dm_list[i]
        # avoid underflow
        dm_i += 1e-14 * np.eye(norb)
        dm_list[i] = dm_i
    samples_a = [
        ffsim.sample_slater_determinant(
            dm,
            norb,
            nela,
            shots=max(int(Si) + 1, 10),
            bitstring_type=bitstring_type,
            seed=rng,
        )
        for (dm, Si) in zip(dm_list, S)
    ]
    # New syntax
    # ffsim.sample_slater( norb, occupied_orbitals, orbital_rotation, shots=10_000, seed=rng )
    samples_b = [
        ffsim.sample_slater_determinant(
            dm,
            norb,
            nela,
            shots=max(int(Si) + 1, 10),
            bitstring_type=bitstring_type,
            seed=rng,
        )
        for (dm, Si) in zip(dm_list, S)
    ]
    samples = [
        [sa + sb for (sa, sb) in zip(samples_a[i], samples_b[i])]
        for i in range(len(samples_a))
    ]

    return samples


def post_select(norb, nela, bitstrings) -> BitArray:
    bools = bitstrings.to_bool_array()
    alpha_post = np.sum(bools[:, 0:norb], axis=1) == nela
    beta_post = np.sum(bools[:, norb : norb * 2], axis=1) == nela
    post_selection = alpha_post & beta_post
    bitstrings = BitArray.from_bool_array(bools[post_selection, :])
    return bitstrings


def sample_simulator(
    norb,
    nela,
    or_list,
    S,
    global_depolarizing=0.0,
    rng=None,
    do_postselect=False,
    backend=None,
) -> list[BitArray]:
    # from qiskit_ibm_runtime.fake_provider import FakeFez
    # from qiskit_aer import AerSimulator
    # from qiskit_aer.primitives import SamplerV2 as Sampler

    # device_backend = FakeFez()
    # sim_fez = AerSimulator.from_backend(device_backend)

    # sampler = Sampler.from_backend(device_backend)
    qc_list = [make_circuit(norb, nela, orbital_rotation=R, measure=True) for R in or_list]

    jobs = []
    if backend is None:
        sampler = ffsim.qiskit.FfsimSampler(
            norb=norb,
            nelec=(nela, nela),  # Does not work for open shell calcs
            global_depolarizing=global_depolarizing,
            seed=rng,
        )

        # Skip transpilation
        # for rot, n_shots in zip(qc_list, S):
        #     jobs.append(sampler.run([rot], shots=max(int(n_shots) + 1, 1000)))
        pubs = [
            (c, None, max(int(s) + 1, 1000)) # Ah! Figured out why I'm getting better convergence 
            for c, s in zip(qc_list, S)
        ]
        job = sampler.run(pubs)
    elif backend == "submit":
        raise Exception("TESTING! Do not want to submit again!") # DEBUG!!!
        from qiskit import QuantumCircuit
        from qiskit.transpiler import generate_preset_pass_manager
        from qiskit_ibm_runtime import QiskitRuntimeService, Sampler, Batch
        service = QiskitRuntimeService()
        backend = service.least_busy(
            operational=True,
            simulator=False,
            min_num_qubits=127,
            filters=lambda x: x.configuration().processor_type["family"] == "Heron",
        )
        pm = generate_preset_pass_manager(backend=backend)
        qc_list = pm.run(qc_list)
        pubs = [
            (c, None, max(int(s) + 1, 1000)) # Ah! Figured out why I'm getting better convergence 
            for c, s in zip(qc_list, S)
        ]

        job = sampler.run(pubs)

        # Submit as a batch
        # with Batch(backend=backend) as batch:
        #     session_ID = batch.session_id
        #     sampler = Sampler()
        #     for rot, n_shots in zip(qc_list, S):
        #         # alpha
        #         jobs.append()
                
        print(f"Run again but set backend to \"{session_id}\" after jobs have finished")
        raise Exception("Jobs have been submitted! Just wait for them to finish")
    else:
        # Assume the backend is a session ID
        from qiskit_ibm_runtime import QiskitRuntimeService, Sampler, Batch
        service = QiskitRuntimeService()
        job = service.job(backend) # This is a kludge
        if not job.done():
            raise Exception("All jobs have not completed")

        assert len(jobs.result()) == len(qc_list)

    samples = []
    for pub in job.result():
        bitstrings: BitArray = pub.data.meas
        # Do postselection
        if do_postselect:
            bitstrings = post_select(norb, nela, bitstrings)
        samples.append(bitstrings)

    # for job in jobs:
    #     bitstrings: BitArray = job.result()[0].data.meas

    #     # Do postselection
    #     if do_postselect:
    #         bitstrings = post_select(norb, nela, bitstrings)
    #     samples.append(bitstrings)

    return samples


def sample_readout_noise(
    norb, nela, or_list, S, global_depolarizing=0.0, rng=None, do_postselect=False
) -> list[BitArray]:

    # Start with noise-free bitstrings
    samples = sample_simulator(
        norb, nela, or_list, S, global_depolarizing=0.0, rng=rng, do_postselect=False
    )

    for i in range(len(samples)):
        sample = samples[i]
        bools = sample.to_bool_array()

        mask = np.random.rand(*bools.shape) < global_depolarizing
        n_mask = np.sum(mask)
        if n_mask != 0:
            rand_vals = np.random.rand(n_mask) < 0.5
            bools[mask] = rand_vals

        # Repack into bit array
        sample = BitArray.from_bool_array(bools)

        # Do optional post selection
        if do_postselect:
            sample = post_select(norb, nela, sample)

        samples[i] = sample

    return samples


def _valid_random(n, norb, nela, rng=None):
    choices = np.zeros(norb, dtype=bool)
    choices[0:nela] = True
    assert np.sum(choices) == nela

    samples = np.zeros((n, norb), dtype=bool)
    for i in range(samples.shape[0]):
        samples[i, :] = np.random.choice(choices, size=norb, replace=False)
    return samples


def sample_valid(
    norb,
    nela,
    or_list,
    S,
    rng=None,
    global_depolarizing=0.0,
) -> list[BitArray]:
    if global_depolarizing == 1.0:
        S_err = S
        S_true = None
    else:
        S_err = global_depolarizing * S
        S_true = (1.0 - global_depolarizing) * S

    samples: list[BitArray] = []
    if global_depolarizing != 0.0:
        for Si in S_err:
            Si = max(int(Si) + 1, 10)
            samples_a = _valid_random(Si, norb, nela, rng=rng)
            samples_b = _valid_random(Si, norb, nela, rng=rng)
            # Round about way to make strings, but easier than coding it myself
            bit_array = BitArray.from_bool_array(
                np.concatenate([samples_a, samples_b], axis=1)
            )
            samples.append(bit_array)
    else:
        for _ in S:
            samples.append(None)

    if S_true is not None:
        true_samples = sample_simulator(
            norb,
            nela,
            or_list,
            S_true,
            global_depolarizing=0.0,
            rng=rng,
            do_postselect=False,
        )

        for i in range(len(samples)):
            if samples[i] is None:
                samples[i] = true_samples[i]
            else:
                samples[i] = BitArray.concatenate_shots([samples[i], true_samples[i]])

    return samples


def calculate_energy_ref(H, norb, samples: list[list[str]]):
    """Sum samples and calculate the energy

    This is the reference implementation provided by Mario
    """
    terms = np.zeros((len(samples), 2))
    eta = H["eta"]
    xi = H["xi"]
    for k in range(len(samples)):
        bts = [
            (np.frombuffer(s.encode(), dtype=np.uint8) - ord("0")).astype(float)
            for s in samples[k]
        ]
        if k == 0:
            vec = eta
        else:
            vec = xi[k - 1]
        term_samples = [
            sum(vec * si[:norb][::-1]) + sum(vec * si[norb:][::-1]) for si in bts
        ]  # samples[k]]
        term_samples = np.asarray(term_samples)
        if k != 0:
            term_samples = term_samples**2
        terms[k, :] = (
            np.mean(term_samples),
            np.std(term_samples) ** 2 / (len(samples[k]) - 1),
        )
    E = np.zeros(2)
    E[0] = H["h0e"]
    # print("0b contribution ", H["h0e"])
    for k in range(len(samples)):
        if k == 0:
            pref = 1.0
        else:
            pref = 0.5
        E[0] += pref * terms[k, 0]
        E[1] += pref * pref * terms[k, 1]
        if k == 0:
            pass
            # print(
            #     "1b contribution %.12f +/- %.12f " % (terms[k, 0], np.sqrt(terms[k, 1]))
            # )  # ",terms[k,:])
    E[1] = np.sqrt(E[1])
    # print("Energy estimate %.12f +/- %.12f " % (E[0], E[1]))
    return terms, E


def calculate_energy(H, norb, samples: list[BitArray]):
    # Terms provide mean and STD of data
    terms = np.zeros((len(samples), 2))

    eta = H["eta"]
    xi = H["xi"]

    for k in range(len(samples)):
        bits = samples[k].to_bool_array()
        bits = np.flip(bits, axis=1)  # Convert from hardware ordering
        bits = bits.astype(float)

        # Select the correct coef matrices
        if k == 0:
            vec = eta
        else:
            vec = xi[k - 1]

        vec = np.concatenate([vec, vec])
        term_samples = vec @ bits.T

        if k != 0:
            term_samples = term_samples**2
        terms[k, :] = (
            np.mean(term_samples),
            np.std(term_samples) ** 2 / (samples[k].num_shots - 1),
        )

    E = np.zeros(2)
    E[0] = H["h0e"]
    # print("0b contribution ", H["h0e"])

    # Add one-body terms
    E += terms[0, :]

    # Add two-body terms
    E[0] += np.sum(0.5 * terms[1:, 0])
    E[1] += np.sum(0.25 * terms[1:, 1])
    E[1] = np.sqrt(E[1])

    return terms, E


def sample(
    H,
    S,
    C,
    global_depolarizing: float = 0.0,
    sampler: Literal["density_matrix", "simulator", "valid_noise"] = "simulator",
    recovery_strategy=None,
    rng=np.random.default_rng(1924),
):

    norb = H["norb"]
    nela = H["nele"][0]
    or_list = [H["U0"]] + H["Ug"]
    or_list = [np.dot(LA.inv(R), C) for R in or_list]

    # or_list = [np.dot(R,C) for R in or_list]
    # or_list = [LA.inv(np.dot(LA.inv(R),C)) for R in or_list]

    if sampler == "simulator":
        samples = sample_simulator(
            norb,
            nela,
            or_list,
            S,
            global_depolarizing=global_depolarizing,
            do_postselect=recovery_strategy,
            rng=rng,
        )
    elif sampler == "hardware":
        samples = sample_simulator(
            norb,
            nela,
            or_list,
            S,
            global_depolarizing=global_depolarizing,
            do_postselect=recovery_strategy,
            backend="b63fb421-50b9-4f01-b69f-8a3bcfbe919a",
            rng=rng,
        )
    elif sampler == "valid_noise":
        samples = sample_valid(
            norb,
            nela,
            or_list,
            S,
            global_depolarizing=global_depolarizing,
            rng=rng,
        )
    elif sampler == "random_flips":
        # First gather noise-free samplse
        samples = sample_readout_noise(
            norb,
            nela,
            or_list,
            S,
            global_depolarizing=global_depolarizing,
            do_postselect=recovery_strategy,
            rng=rng,
        )
    else:
        # Sample via density matrices
        if global_depolarizing != 0.0:
            print(
                "global_depolarizing != 0.0; using density matrix sampling so samples will be drawn from a noiseless distribution"
            )
        if recovery_strategy is not None:
            print("Doing no recovery with with density matrix sampler.")
        samples = sample_dm(norb, nela, or_list, S, rng=rng)

    terms, E = calculate_energy(H, norb, samples)
    return samples, terms, E
