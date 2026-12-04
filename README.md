# Circuit-dependent noise induces a non-variational bias in energy estimation on quantum computers

Code that generates the data and figures of the paper (Broderick *et al.*). It estimates the
energy of a double-factorized Hamiltonian over the RHF state from measured bitstrings, for
water (10e, 7o), stilbene (14e, 14o) and [4Fe-4S] (54e, 36o), with and without noise and with
post-selection and configuration recovery.

## Layout

| Path | Purpose |
|---|---|
| `water.py`, `stilbene.py`, `fe4s4.py` | one script per molecule; each writes CSVs to `results/` |
| `gate_counts.py` | two-qubit gate counts of the QPU circuits (SI table) |
| `plots/make_figures.jl` | Julia script that builds all figures from `data/` (or any results directory) |
| `core/` | library: `problem` (Hamiltonian and rotations), `systems` (molecules), `experiment` (noise sweeps, hardware jobs), `results` (CSV logging), `metrics`, plus `circuits`, `sampling`, `noise_models`, `recovery` |
| `data/` | molecular inputs (FCIDUMP / molden) |
| `slurm/water_aer.slurm` | cluster job array for the circuit-noise simulations |

## Install

```bash
pip install -r requirements.txt
julia --project=plots -e 'using Pkg; Pkg.instantiate()'
```

## Reproduce

Run everything from the repository root.

```bash
python water.py --no-hardware --no-aer   # model-noise data only (minutes)
python stilbene.py --no-hardware
python fe4s4.py --no-hardware
julia --project=plots plots/make_figures.jl data figures
```

`--n-samples` sets the shot budget (paper: 1e6 for water and stilbene, 1e7 for [4Fe-4S]
reference samples). All simulated samplers are seeded (`--seed`). Use single-threaded BLAS
(`OMP_NUM_THREADS=1`) for bit-for-bit repeatable runs: rounding noise in degenerate
eigenvectors otherwise changes the orbital rotations between runs.

### QPU data (Fig. 1)
Without `--no-hardware` the scripts submit the circuits to `ibm_boston` and need IBM Quantum
credentials. The first run submits the job and records its id in `<job name>.id`; re-run the
same command once the job has finished to collect and analyse it. The bitstrings are not
distributed: sample your own. Then run `python gate_counts.py` to extract the circuit sizes
(SI table, Fig. 3b).

### Circuit-level noise (Fig. 3)
Simulating depolarizing noise for the three compilations (no / low / high optimization) at 16
noise strengths is 48 independent noisy-simulator runs and is meant for a cluster:

```bash
sbatch slurm/water_aer.slurm          # edit account, partition and environment first
python water.py --no-hardware         # then collect the cached samples into results/
```

## Figures

| Figure | File | Data |
|---|---|---|
| Fig. 1c-e | `fig1_hardware.pdf` | QPU runs (panels a-b are drawings) |
| Fig. 2 | `fig2_interpolation.pdf` | water: noise-free reference and QPU |
| Fig. 3 | `fig3_compilation.pdf` | water circuit-noise sweep, `gate_counts.csv` |
| SI Fig. S1 | `models.pdf` | model-noise sweeps, all molecules |
| SI Fig. S2 | `term_analysis.pdf` | one-/two-body errors under model noise |

## Notes
- Configuration recovery uses [`fulqrum`](requirements.txt) when installed (as for the paper),
  otherwise the `qiskit-addon-sqd` implementation; both implement the same algorithm.
- Output CSV columns are `sampler, noise, correction, k, ...`; correction `None` is the raw
  data, `postselect` keeps strings with the right particle number, `recovery` is configuration
  recovery.

## Authorship
The code was written by a human. Cleanup was done with the help of Claude Sonnet 5.5 (`claude-sonnet-5-5`).
