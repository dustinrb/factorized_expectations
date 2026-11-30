from typing import Sequence
from copy import deepcopy

import numpy as np
from qiskit.primitives import BitArray

SampleList = list[BitArray]
NoiseFraction = float | Sequence[float]

# def copy_and_trim(old_samples: BitArray | list[BitArray], k: float=1.0) -> ilst[BitArray]:
#     """
#     Copies a set of samples (BitArrays) and trims them as needed
#     """
#     if isinstance(BitArray, old_samples):
#         old_samples = [old_samples]
#     samples = deepcopy(old_samples)
#     return samples
#
#
def normalize_k(k: NoiseFraction, samples: list) -> Sequence[float]:
    """Creates a proper noise factore matrix"""
    if isinstance(k, (int, float)):
        return [k]*len(samples)

    # Validate if we are given an array
    assert len(k) == len(samples)
    return k


def noise_mask(sample: BitArray, k: float):
    """Determine which shots will be replaced with noise"""
    # First calculate how many
    nrandom = sample.num_shots * k
    nrandom = np.ceil(nrandom) if np.random.rand() < k else np.floor(nrandom)
    nrandom = int(np.rint(nrandom))
    assert nrandom <= sample.num_shots
    assert (k != 1.0) or (nrandom == sample.num_shots), f"k==1 but we keep {nrandom}/{sample.num_shots}"

    mask = np.random.choice(
        range(0, sample.num_shots),
        nrandom,
        replace=False
    )
    return nrandom, mask


def apply_readout_noise(
    samples: SampleList,
    _k_vals: NoiseFraction,
    rng=None,
) -> list[BitArray]:
    """Apply bitflip noise to a sample of bitstrings"""

    # Create a copy
    samples = deepcopy(samples)
    k_vals = normalize_k(_k_vals, samples)

    # Start with noise-free bitstrings
    for i in range(len(samples)):
        sample = samples[i]
        k = k_vals[i]

        bools = sample.to_bool_array()

        mask = np.random.rand(*bools.shape) < k
        n_mask = np.sum(mask)
        if n_mask != 0:
            rand_vals = np.random.rand(n_mask) < 0.5
            bools[mask] = rand_vals

        # Repack into bit array
        sample = BitArray.from_bool_array(bools)
        samples[i] = sample

    return samples


def _valid_random(n, norb, nela, rng=None):
    choices = np.zeros(norb, dtype=bool)
    choices[0:nela] = True
    assert np.sum(choices) == nela

    samples = np.zeros((n, norb), dtype=bool)
    # This loop is SLOW!
    # from datetime import datetime
    # now = datetime.now
    # s = now()
    for i in range(samples.shape[0]):
        samples[i, :] = np.random.choice(choices, size=norb, replace=False)
    # print(f"    loop: {- (s - (s := now()))} s")
    return samples


def apply_vaild_noise(
    samples: SampleList,
    _k_vals: float,
    norb: int,
    nele: tuple[int, int],
):
    """Generate number and spin conserving noisy samples"""
    samples = deepcopy(samples)
    k_vals = normalize_k(_k_vals, samples)

    # Fill with Nones if no probs provided
    for i in range(len(samples)):
        sample = samples[i]
        k = k_vals[i]

        # Stochastically round the number of shots
        nrandom, mask = noise_mask(sample, k)

        # Generate random noise
        samples_a = _valid_random(nrandom, norb, nele[0])
        samples_b = _valid_random(nrandom, norb, nele[1])
        # Flip order as is done in the rest of qiskit
        noisy_bits = np.concatenate([samples_b, samples_a], axis=1)

        # Overwrite a selection of rows!
        bits = sample.to_bool_array()
        bits[mask, :] = noisy_bits

        samples[i] = BitArray.from_bool_array(bits)

    return samples


