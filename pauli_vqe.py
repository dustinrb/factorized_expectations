from local_subs import *
import ffsim
import numpy as np

FCIDUMP_PATH = (
    "/Users/dustinrb/Documents/Research/projects/Dustin_H_measurement/fcidump"
)

# ----- read FCIDUMP and perform RHF calculation

norb = 16
nelec = (5, 5)
mf_as = tools.fcidump.to_scf(FCIDUMP_PATH + "/n2_6-31g_10e16o_d-1.00.fcidump")
mf_as = scf.newton(mf_as)
mf_as.kernel()

# Import molecular data and create JW-encoded SparsPauliOp
h1e = mf_as.get_hcore()
h2e = ao2mo.restore(1, mf_as._eri, h1e.shape[0])

H_mol = ffsim.MolecularHamiltonian(h1e, h2e)

# Convert to fermi operator
H_ferm = ffsim.fermion_operator(H_mol)
print("# Fermi Ops:", len(H_ferm))

H_ferm.simplify()
print("# Simplified Fermi Ops:", len(H_ferm))

# Convert to qiskit SparsePauliOp
H_JW = ffsim.qiskit.jordan_wigner(H_ferm, norb)
print("# Pauli Strings:", len(H_JW))

H_JW = H_JW.group_commuting()
print("# Pauli Groups:", len(H_JW))

# Print some group statistics
group_lengths = np.array([len(g) for g in H_JW])
print("  Largest:", np.max(group_lengths))
print("  Smallest:", np.min(group_lengths))
print("  Median:", np.median(group_lengths))
print("  Standard Deviation:", np.std(group_lengths))

# Ok, now let's build an estimator and see how it runs!
from qiskit_ibm_runtime import QiskitRuntimeService, EstimatorV2 as Estimator

estimator = Estimator()
