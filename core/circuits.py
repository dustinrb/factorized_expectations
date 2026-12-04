import logging

import ffsim
import h5py
import numpy as np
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


def make_unoptimized_circuit(
    norb,
    nele: int | tuple[int, int],
    *,
    orbital_rotation=None,
    measure=False,
):
    """
    Create a circuit which is unoptimized
    """
    qubits = QuantumRegister(2 * norb, name="q")
    circuit = QuantumCircuit(qubits)
    # Decouple with Prepaire HR then ORJW

    circuit.append(
        ffsim.qiskit.PrepareHartreeFockJW(norb, nele),
        qubits,
    )
    if orbital_rotation is not None:
        givens = ffsim.GivensAnsatzOp.from_orbital_rotation(orbital_rotation)
        circuit.append(ffsim.qiskit.GivensAnsatzOpJW(givens), qubits)
    if measure:
        circuit.measure_all()
    return circuit


def mask(v):
    return np.array(list(v)) == "1"


DO_2B = 0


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
    return (E, uncertanty2), term_samples


def _energy_freq(vec, bits, w, counts, *, square=False):
    if counts <= 1:
        return np.nan, np.nan
    bits = np.flip(bits, axis=1)  # Convert from hardware ordering
    bits = bits.astype(float)

    term_samples = vec @ bits.T
    if square:
        term_samples = term_samples**2
    E = np.average(term_samples, weights=w)

    # Manually implement var
    E_var = np.average((term_samples - E) ** 2, weights=w)
    uncertanty2 = E_var / counts
    # E_std /= (counts - 1)
    return (E, uncertanty2), term_samples


def calculate_energy(
    H, _norb, samples: list[BitArray] | list[tuple], terms_file=None, group=""
):
    # Terms provide mean and STD of data
    terms = np.zeros((len(samples), 2))

    eta = H["eta"]
    xi = H["xi"]

    vecs = [eta] + xi

    if terms_file:
        tf = h5py.File(terms_file, "a")

        # Check that group doesn't already exist. Ignore if it does
        if group in tf:
            tf.close()
            tf = None
    else:
        tf = None

    for k in range(len(samples)):
        sample = samples[k]
        vec = vecs[k]
        vec = np.concatenate([vec, vec])
        square = k != 0

        if isinstance(sample, BitArray):
            terms[k, :], term_samples = _energy_BitArray(vec, sample, square=square)
            if tf:
                tf[group + f"/terms/f_{k}"] = term_samples
        elif isinstance(sample, tuple):
            terms[k, :], term_samples = _energy_freq(vec, *sample, square=square)
            if tf:
                tf[group + f"/terms/f_{k}"] = term_samples
                tf[group + f"/terms/w_{k}"] = sample[1]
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

    if tf:
        tf[group + "/contributions"] = terms
        tf[group + "/E"] = E
        if isinstance(samples[0], BitArray):
            tf[group + "/S"] = [n.num_shots for n in samples]
        else:
            tf[group + "/S"] = [n[2] for n in samples]
        tf.close()
    return terms, E
