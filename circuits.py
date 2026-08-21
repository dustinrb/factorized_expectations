import logging

import ffsim
import numpy as np
from ffsim.states.bitstring import BitstringType
from pyscf import ao2mo
from qiskit.circuit import QuantumCircuit, QuantumRegister
from qiskit.primitives import BitArray
from scipy import linalg as LA

log = logging.getLogger(__name__)

def extract_hamiltonian(mf_as, *, active_space=None):
    if active_space is None:
        h0e = mf_as.mol.energy_nuc()
        h1e = mf_as.get_hcore()
        h2e = ao2mo.restore(1, mf_as._eri, h1e.shape[0])
        norb = h1e.shape[0]
        nele = (
            (mf_as.mol.nelectron + mf_as.mol.spin) // 2,
            (mf_as.mol.nelectron - mf_as.mol.spin) // 2,
        )
    else:
        mol_data = ffsim.MolecularData.from_scf(mf_as, active_space=active_space)
        fH = mol_data.hamiltonian
        nele = mol_data.nelec
        h0e = fH.constant
        h1e = fH.one_body_tensor
        h2e = fH.two_body_tensor
        norb = len(active_space)
        nele = nele

        # DEBUGGING CODE
        linop = ffsim.linear_operator(fH, norb=norb, nelec=nele)
        vec = ffsim.hartree_fock_state(norb, nele)
        exact_energy = np.vdot(vec, linop @ vec).real
        print("HF Check:", exact_energy)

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
    # print("++++++++++++++++++++++++++++++++++ ONE NORM")
    # print(w.tolist())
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


def make_circuit(
    norb,
    nele: int | tuple[int, int],
    *,
    slater_rotation=None,
    orbital_rotation=None,
    measure=False,
):
    """
    Create cir
    """
    if isinstance(nele, int):
        occupied_orbitals = (list(range(nele)), list(range(nele)))
    else:
        occupied_orbitals = (list(range(nele[0])), list(range(nele[1])))

    qubits = QuantumRegister(2 * norb, name="q")
    circuit = QuantumCircuit(qubits)
    # Decouple with Prepaire HR then ORJW

    # circuit.append(
    #     ffsim.qiskit.PrepareSlaterDeterminantJW(
    #         norb, occupied_orbitals, orbital_rotation=slater_rotation
    #     ),
    #     qubits,
    # )
    circuit.append(
        ffsim.qiskit.PrepareHartreeFockJW(norb, nele),
        qubits,
    )
    if slater_rotation is not None:
        circuit.append(
            ffsim.qiskit.OrbitalRotationJW(norb, slater_rotation),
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


def _energy_BitArray(vec, sample, *, square=False):
    if sample.num_shots <= 1:
        return np.nan, np.nan
    bits = sample.to_bool_array()
    bits = np.flip(bits, axis=1)  # Convert from hardware ordering
    bits = bits.astype(float)

    term_samples = vec @ bits.T
    if square:
        term_samples = term_samples**2

    E = np.mean(term_samples)
    # E_std = np.std(term_samples) ** 2 / (sample.num_shots - 1)
    E_var = np.std(term_samples) ** 2  # / (sample.num_shots - 1)
    uncertanty2 = E_var / sample.num_shots
    return E, uncertanty2


def _energy_freq(vec, bits, w, counts, *, square=False):
    if counts <= 1:
        return np.nan, np.nan
    bits = np.flip(bits, axis=1)  # Convert from hardware ordering
    bits = bits.astype(float)

    term_samples = vec @ bits.T
    if square:
        term_samples = term_samples**2
    E = np.average(term_samples, weights=w)

    # Manually implement std
    E_var = np.average((term_samples - E) ** 2, weights=w)
    uncertanty2 = E_var / counts
    # E_std /= (counts - 1)
    return E, uncertanty2


def calculate_energy(H, _norb, samples: list[BitArray] | list[tuple]):
    # Terms provide mean and STD of data
    terms = np.zeros((len(samples), 2))

    eta = H["eta"]
    xi = H["xi"]

    vecs = [eta] + xi

    for k in range(len(samples)):
        sample = samples[k]
        vec = vecs[k]
        vec = np.concatenate([vec, vec])
        square = k != 0

        if isinstance(sample, BitArray):
            terms[k, :] = _energy_BitArray(vec, sample, square=square)
        elif isinstance(sample, tuple):
            terms[k, :] = _energy_freq(vec, *sample, square=square)
        else:
            raise Exception("Unknown sample type")

    # print(terms)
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
