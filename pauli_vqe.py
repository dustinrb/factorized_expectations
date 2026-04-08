from qiskit.visualization.pass_manager_visualization import pass_manager_drawer
import pyscf
from local_subs import *
import ffsim
import numpy as np
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_nature.units import DistanceUnit
from qiskit_nature.second_q.drivers import PySCFDriver

FCIDUMP_PATH = (
    "/Users/dustinrb/Documents/Research/projects/Dustin_H_measurement/fcidump"
)


# # Build N2 molecule
# mol = pyscf.gto.Mole()
# mol.build(
#     atom=[["N", (0, 0, 0)], ["N", (1.0, 0, 0)]],
#     basis="sto-6g",
#     symmetry="Dooh",
# )

# # Define active space
# n_frozen = pyscf.data.elements.chemcore(mol)
# active_space = range(n_frozen, mol.nao_nr())

# # Get molecular data and Hamiltonian
# scf = pyscf.scf.RHF(mol).run()
# mol_data = ffsim.MolecularData.from_scf(scf, active_space=active_space)
# norb, nelec = mol_data.norb, mol_data.nelec
# mol_hamiltonian = mol_data.hamiltonian
# H_mol = mol_hamiltonian

# print(f"norb = {norb}")
# print(f"nelec = {nelec}")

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

H_JW_grouped = H_JW.group_commuting(qubit_wise=True)
# assert H_JW == sum(H_JW_grouped), "Decomps are not equal"
print("# Pauli Groups:", len(H_JW_grouped))

# Print some group statistics
group_lengths = np.array([len(g) for g in H_JW_grouped])
print("  Largest:", np.max(group_lengths))
print("  Smallest:", np.min(group_lengths))
print("  Median:", np.median(group_lengths))
print("  Standard Deviation:", np.std(group_lengths))

# Ok, now let's build an estimator and see how it runs!
from qiskit_aer.primitives import EstimatorV2 as Estimator


estimator = Estimator()
backend = estimator._backend
pass_manager = generate_preset_pass_manager(optimization_level=3, backend=estimator._backend)
pass_manager.pre_init = ffsim.qiskit.PRE_INIT

circ = make_circuit(norb, nelec[0])  # Create generic circuit
circ_isa = pass_manager.run(circ)

pubs = [(circ_isa, g, [], 0.1) for g in H_JW]
job = estimator.run(pubs)
res = job.result

# I don't think I can call this directly
# estimator._create_measurement_circuits

# Now to try the super special factorized approach with factorizations :)
