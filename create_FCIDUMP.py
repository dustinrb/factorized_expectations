from pyscf import gto, scf, tools

water = gto.M(
    atom="""
    O          0.00000        0.00000        0.11779
    H          0.00000        0.75545       -0.47116
    H          0.00000       -0.75545       -0.47116
    """,
    basis="STO-3G",
    charge=0,
    symmetry=False,
)

mf = scf.RHF(water)
mf.kernel()
# SCF Energy = -74.9631463874825

tools.fcidump.from_scf(mf, f"water_{water.basis}.FCIDUMP")
