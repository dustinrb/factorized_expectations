"""Pure functions that turn samples into statistics. No file I/O, no globals.

A *sample* is either a ``qiskit.primitives.BitArray`` (raw shots) or a tuple
``(bitstrings, frequencies, total_shots)`` (unique strings with weights, as produced
by the recovery routines).
"""

from __future__ import annotations

import numpy as np
from qiskit.primitives import BitArray


def unpack_sample(sample: BitArray | tuple):
    """Return ``(bits, freq, nshots)``.

    ``bits`` is a boolean array (shots x qubits; unique strings for tuple samples),
    ``freq`` is ``None`` for raw shots or the per-string weights for tuple samples.
    """
    if isinstance(sample, BitArray):
        return sample.to_bool_array(), None, sample.num_shots
    return sample[0], sample[1], sample[2]


def sample_counts(sample: BitArray | tuple) -> int:
    """Total number of shots represented by a sample."""
    if isinstance(sample, BitArray):
        return sample.num_shots
    return sample[-1]


def total_shots(samples: list) -> int:
    """Total number of shots over all circuits."""
    return np.sum([sample_counts(s) for s in samples])


def occupations(sample: BitArray | tuple) -> np.ndarray:
    """Average occupation of every qubit (hardware qubit ordering)."""
    bits, freq, nshots = unpack_sample(sample)
    if freq is None:
        return bits.sum(axis=0) / nshots
    return (bits * freq[:, np.newaxis]).sum(axis=0)


def electron_count_stats(sample: BitArray | tuple, target_ele: int):
    """Fraction of weight with too few / too many electrons vs ``target_ele``."""
    bits, freq, nshots = unpack_sample(sample)
    nele = bits.sum(axis=1)
    if freq is None:
        return (nele < target_ele).sum() / nshots, (nele > target_ele).sum() / nshots
    return ((nele < target_ele) * freq).sum(), ((nele > target_ele) * freq).sum()


def electron_count_error(sample: BitArray | tuple, target_ele: int) -> dict[int, float]:
    """Distribution of (electron count - target_ele) -> probability weight."""
    bits, freq, nshots = unpack_sample(sample)
    # Best effort integer conversion
    err = np.rint(bits.sum(axis=1) - target_ele).astype(int)
    counts: dict[int, float] = {}
    if freq is None:
        for e in err:
            counts[e] = counts.get(e, 0) + 1 / nshots
    else:
        for e, w in zip(err, freq):
            counts[e] = counts.get(e, 0) + w
    return counts


def covariance(sample: BitArray | tuple):
    """Return ``(cov, n_samples)``; ``cov`` is ``None`` if fewer than 2 shots."""
    if isinstance(sample, BitArray):
        return np.cov(sample.to_bool_array().T), sample.num_shots
    weights = np.rint(sample[1] * sample[2])
    n_samples = weights.sum()
    if n_samples > 1:
        return np.cov(sample[0].T, fweights=weights), n_samples
    return None, n_samples


def bitstring_to_freq(samples: list[BitArray] | list[tuple]) -> list[dict[str, float]]:
    """Convert each sample to a ``{bitstring: probability}`` dictionary."""
    freqs = []
    for sample in samples:
        if isinstance(sample, BitArray):
            _freq = sample.get_counts()
            for k in _freq.keys():
                _freq[k] = _freq[k] / sample.num_shots
            freqs.append(_freq)
        else:
            strings = sample[0]
            probabilities = sample[1]
            _freq = {
                "".join(["1" if b else "0" for b in s]): f
                for s, f in zip(strings, probabilities)
            }
            freqs.append(_freq)
    return freqs


def calculate_overlaps(freq_a: dict[str, float], freq_b: dict[str, float]) -> float:
    """Overlap sum_x min(p_a(x), p_b(x)) of two distributions."""
    keys = freq_a.keys() if len(freq_a) < len(freq_b) else freq_b.keys()
    overlaps = 0.0
    for k in keys:
        overlaps += min(freq_a.get(k, 0.0), freq_b.get(k, 0.0))
    return overlaps


def reference_stats(samples: list[BitArray]):
    """Reference ``(cov_list, freq_list)`` from (noise-free) raw-shot samples."""
    freq_ref = bitstring_to_freq(samples)
    cov_ref = [np.cov(s.to_bool_array().T) for s in samples]
    return cov_ref, freq_ref


def shannon_entropy(sample: BitArray | tuple) -> float:
    """Shannon entropy of the empirical bitstring distribution of a sample."""
    from qiskit import quantum_info

    if isinstance(sample, BitArray):
        bits = sample.to_bool_array()
    else:
        bits = sample[0]
    _, counts = np.unique(bits, axis=0, return_counts=True)
    return quantum_info.shannon_entropy(counts / counts.sum())
