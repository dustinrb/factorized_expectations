"""Run logic shared by the molecule scripts.

* ``cached_slater_samples``  noise-free reference samples, cached on disk
* ``noise_sweep``            inject model noise at several strengths ``k`` and apply corrections
* ``run_hardware``           record a QPU job raw / post-selected / configuration-recovered
* ``aer_noise_sweep``        compare compilation strategies under circuit-level depolarizing noise

Corrections are named ``None`` (raw), ``"postselect"`` and ``"recovery"`` in the CSVs.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from qiskit.primitives import BitArray

from core import recovery as _recovery
from core.noise_models import apply_readout_noise, apply_vaild_noise
from core.sampling import JobNotFinished, sample_hardware, sample_slater


# --------------------------------------------------------------------------- recovery
def default_recovery_fn():
    """Configuration-recovery implementation.

    ``fulqrum`` (fast, used for the paper's large systems) when installed, otherwise the
    reference implementation from ``qiskit-addon-sqd``. Both implement the same algorithm.
    """
    if _recovery.frc is not None:
        return _recovery.recover_configurations_fulqrum
    return _recovery.recover_configurations


def corrections(H, names=(None, "postselect", "recovery")):
    """``[(name, fn)]``: functions mapping raw samples to corrected samples."""
    table = {
        None: lambda s: s,
        "postselect": lambda s: _recovery.postselect(s, H),
        "recovery": lambda s: _recovery.recovery(
            s, H, recovery_fn=default_recovery_fn()
        ),
    }
    return [(n, table[n]) for n in names]


# ------------------------------------------------------------------------ noise models
def model_noise(norb, nele):
    """Noise models acting on bitstrings: ``{name: fn(samples, k)}``.

    ``readout``  flip each bit with probability ``k``.
    ``valid``    replace a fraction ``k`` of strings with random strings of the right
                 particle number (noise that post-selection cannot detect).
    """
    return {
        "readout": lambda s, k: apply_readout_noise(s, k),
        "valid": lambda s, k: apply_vaild_noise(s, k, norb, nele),
    }


# ------------------------------------------------------------------------- reference
def cached_slater_samples(cache_file, norb, nele, or_list, S):
    """Sample every rotated Slater determinant, or load the samples cached on disk."""
    cache_file = Path(cache_file)
    if cache_file.exists():
        print("Using cached bitstrings in", cache_file)
        data = np.load(cache_file)
        return [BitArray.from_bool_array(data[f"arr_{i}"]) for i in range(len(S))]

    print("Sampling bitstrings and storing them in", cache_file)
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    samples = sample_slater(norb, nele, or_list, S)
    np.savez(cache_file, *[s.to_bool_array() for s in samples], S=S)
    return samples


# --------------------------------------------------------------------------- sweeps
def noise_sweep(log, problem, samples, sampler, k_vals, *, noise=("readout", "valid")):
    """Record ``samples`` under model noise for each ``k`` and each correction.

    The noiseless samples are recorded once (``noise=None``) with all corrections.
    ``valid`` noise is recorded raw only, since post-selection cannot remove it by
    construction.
    """
    models = model_noise(problem.norb, problem.nele)
    cors = corrections(problem.H)

    for rec_name, rec_fn in cors:
        log.record(
            rec_fn(samples), sampler=sampler, correction=rec_name, noise=None, k=0.0
        )

    for name in noise:
        for k in k_vals:
            noisy = models[name](samples, k)
            for rec_name, rec_fn in cors:
                if name == "valid" and rec_name is not None:
                    continue
                log.record(
                    rec_fn(noisy), sampler=sampler, correction=rec_name, noise=name, k=k
                )


def run_hardware(log, problem, job_name, S, backend, *, sampler, noise, **options):
    """Fetch (or submit) a QPU job and record it raw, post-selected and recovered.

    ``options`` are forwarded to :func:`sampling.sample_hardware` (compilation strategy).
    Returns the raw samples, or ``None`` if the job could not be obtained.
    """
    try:
        raw = sample_hardware(
            job_name,
            problem.norb,
            problem.nele,
            problem.or_list,
            S,
            backend=backend,
            **options,
        )
    except JobNotFinished:
        # First call submits the job and records its id in ``<job_name>.id``
        print(
            f"Hardware job {job_name} submitted. Re-run this script once it has finished."
        )
        return None
    except Exception as e:  # missing credentials, unfinished or failed job
        print(f"Skipping hardware job {job_name}: {e}")
        return None

    for rec_name, rec_fn in corrections(problem.H):
        log.record(
            rec_fn(raw), sampler=sampler, noise=noise, correction=rec_name, k=0.0
        )
    return raw


# ------------------------------------------------------- circuit-level depolarizing noise
def aer_depolarizing_model(k: float):
    """Depolarizing error of strength ``k`` on every two-qubit (CZ) gate."""
    from qiskit_aer import noise as aer_noise

    model = aer_noise.NoiseModel(basis_gates=["id", "rz", "sx", "cz"])
    if k:
        model.add_all_qubit_quantum_error(aer_noise.depolarizing_error(k, 2), "cz")
    return model


# Compilation strategies compared in the paper (options of sampling.sample_hardware)
COMPILATIONS = {
    # No optimization: every Givens rotation kept, 2M(M-1) CZ gates per circuit.
    # Level 1 + disabled inverse cancellation is needed to retain the full brickwork.
    "simulator_noop": dict(
        optimization_level=1, opt_givens=False, disable_InverseCancellation=True
    ),
    # Low: Givens rotations with zero angle are removed
    "simulator": dict(ffsim_pre_init=False),
    # High: ffsim pre-init merges the rotations into the diamond layout
    "simulator_pre_init": dict(ffsim_pre_init=True),
}


def aer_cases(k_vals, compilations=COMPILATIONS):
    """All ``(sampler, k)`` pairs of the Aer sweep, in a fixed order (index = job id)."""
    return [(name, k) for name in compilations for k in k_vals]


def _aer_cache_path(cache_dir, sampler, k):
    return Path(cache_dir) / f"aer_dep_{sampler}_k{k:.4f}.npz"


def sample_aer_case(
    problem, S, sampler, k, *, cache_dir="cache", compilations=COMPILATIONS
):
    """Sample one compilation at one noise strength, or load it from the cache.

    Each case is independent, so the sweep can be spread over a cluster job array
    (see ``slurm/water_aer.slurm``) before the recording pass collects the cache.
    """
    from qiskit_aer import AerSimulator

    cache = _aer_cache_path(cache_dir, sampler, k)
    if cache.exists():
        data = np.load(cache)
        # A cache made with a different shot allocation is stale
        if np.array_equal(data["S"], S):
            return [BitArray.from_bool_array(data[f"arr_{i}"]) for i in range(len(S))]
        print(f"Ignoring stale cache {cache} (different shot allocation)")

    backend = AerSimulator(noise_model=aer_depolarizing_model(k))
    samples = sample_hardware(
        "SIMULATED",
        problem.norb,
        problem.nele,
        problem.or_list,
        S,
        backend=backend,
        **compilations[sampler],
    )
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, *[s.to_bool_array() for s in samples], S=S)
    return samples


def aer_noise_sweep(
    log, problem, S, k_vals, *, cache_dir="cache", compilations=COMPILATIONS
):
    """Record every compilation strategy under depolarizing noise ``k`` (Aer simulator).

    Samples missing from ``cache_dir`` are simulated here (slow); on a cluster, fill the
    cache first with :func:`sample_aer_case`.
    """
    cors = corrections(problem.H)
    for sampler, k in aer_cases(k_vals, compilations):
        samples = sample_aer_case(
            problem, S, sampler, k, cache_dir=cache_dir, compilations=compilations
        )
        for rec_name, rec_fn in cors:
            log.record(
                rec_fn(samples),
                sampler=sampler,
                noise="sim_dep",
                correction=rec_name,
                k=k,
            )


# ------------------------------------------------------------------------------- CLI
def parse_args(description: str, *, n_samples: float, prefix: str, extra=None):
    """Command-line options common to every molecule script.

    ``extra(parser)`` may add script-specific options."""
    import argparse

    p = argparse.ArgumentParser(description=description)
    p.add_argument(
        "--n-samples",
        type=float,
        default=n_samples,
        help="total shot budget for the reference samples (default: %(default).0e)",
    )
    p.add_argument("--prefix", default=prefix, help="suffix of the output CSV names")
    p.add_argument("--outdir", default="results", help="directory for the CSV files")
    p.add_argument(
        "--data-dir", default="data", help="directory holding the molecular inputs"
    )
    p.add_argument(
        "--cache-dir", default="cache", help="directory for cached bitstrings"
    )
    p.add_argument(
        "--no-hardware",
        action="store_true",
        help="skip the QPU job (needs IBM credentials or a cached job id)",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=0,
        help="seed for the simulated samplers and the injected noise",
    )
    if extra is not None:
        extra(p)
    args = p.parse_args()
    # The noise models draw from NumPy's global generator
    np.random.seed(args.seed)
    return args


def get_backend(name: str = "ibm_boston"):
    """IBM backend handle, or ``None`` if the runtime service is unavailable."""
    try:
        from qiskit_ibm_runtime import QiskitRuntimeService

        return QiskitRuntimeService().backend(name)
    except Exception as e:
        print(f"IBM backend {name} unavailable: {e}")
        return None
