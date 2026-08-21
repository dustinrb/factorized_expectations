"""Module for checking the performance of a set of bitstrings"""
from copy import deepcopy
from collections import defaultdict
from qiskit_addon_sqd.configuration_recovery import _bipartite_bitstring_correcting

from qiskit_addon_sqd.counts import bit_array_to_arrays as ba_to_arrays

import numpy as np
from collections.abc import Sequence
import warnings

def guessing_game(samples, H):
    """Run SQD-style recovery configurations"""
    # Convenience function for handling
    norb = H["norb"]
    nea, neb = H["nele"]
    occs = H["occ_exact"]

    samples = deepcopy(samples)

    # Let's do some probabilistic filtering
    stats = np.zeros([len(samples), 4])
    from tqdm import tqdm
    for i in tqdm(range(len(samples))):
        bit_array, probs = ba_to_arrays(samples[i])
        # Guess on a per-sample basis
        results, uniform_filling = _guessing_game(
            bit_array, probs, (occs[i][:norb], occs[i][norb:]), nea, neb
        )
        stats[i, 0:3] = results
        stats[i, 3] = uniform_filling

    return stats


def _guessing_game(
    bitstring_matrix: np.ndarray,
    probabilities: Sequence[float] | np.ndarray,
    avg_occupancies: tuple[np.ndarray, np.ndarray],
    num_elec_a: int,
    num_elec_b: int,
    n_reps=1000,
    rand_seed: np.random.Generator | int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """A guessing game in which we see how accurate configuration recovery algorithms are"""
    rng = np.random.default_rng(rand_seed)

    occ_dims = len(np.array(avg_occupancies).shape)
    if occ_dims == 1:
        warnings.warn(
            "Passing avg_occupancies as a 1D array is deprecated. Pass a length-2 tuple containing the spin-up and spin-down occupancies respectively.",
            DeprecationWarning,
            stacklevel=2,
        )
        norb = bitstring_matrix.shape[1] // 2
        avg_occupancies = (np.flip(avg_occupancies[norb:]), np.flip(avg_occupancies[:norb]))

    if num_elec_a < 0 or num_elec_b < 0:
        raise ValueError("The numbers of electrons must be specified as non-negative integers.")

    occs_array = np.flip(avg_occupancies).flatten()
    # Store wins and losses depdning on occupancy
    wins = np.zeros([bitstring_matrix.shape[0], 3])

    from tqdm import tqdm
    for j, (bitstring, freq) in tqdm(enumerate(zip(bitstring_matrix, probabilities)), total=bitstring_matrix.shape[0]):
        samples_true = 0
        samples_false = 0
        ref_bitstring = bitstring.copy()
        for i in range(bitstring.size):
            # Flip one bit
            if bitstring[i]:
                bitstring[i] = False
                stats_i = 0
                samples_true += n_reps
            else:
                bitstring[i] = True
                stats_i = 1
                samples_false += n_reps

            for _ in range(n_reps):
                bs_corrected = _bipartite_bitstring_correcting(
                    bitstring,
                    occs_array,
                    num_elec_a,
                    num_elec_b,
                    rng=rng,
                )
                if np.all(bs_corrected == ref_bitstring):
                    wins[j, stats_i] += 1
            # Restore bitstring state
            bitstring = ref_bitstring.copy()
        wins[j, 2] = (wins[j, 0] + wins[j, 1]) / (samples_true + samples_true)
        wins[j, 0] /= samples_true
        wins[j, 1] /= samples_false

    return wins.T @ probabilities, np.sum(occs_array**2)
