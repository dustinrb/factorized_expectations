"""Module for checking the performance of a set of bitstrings"""
from itertools import combinations
from copy import deepcopy
from qiskit_addon_sqd.configuration_recovery import _bipartite_bitstring_correcting, _p_flip_1_to_0, _p_flip_0_to_1

from qiskit_addon_sqd.counts import bit_array_to_arrays as ba_to_arrays

import numpy as np
from collections.abc import Sequence
import warnings

def guessing_game(samples, H, n_reps=1000):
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
            bit_array, probs, (occs[i][:norb], occs[i][norb:]), nea, neb, n_reps=n_reps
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

    pair_probs = bit_pair_probabilities(bitstring_matrix, probabilities)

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
                # print("ERROR =", i)
                # print("FREQ = ", freq)
                bs_corrected = _freq_bipartite_bitstring_correcting(
                    bitstring,
                    occs_array,
                    pair_probs,
                    num_elec_a,
                    num_elec_b,
                    rng=rng,
                    guess=i,
                    raw=bitstring_matrix,
                    rf=probabilities
                )
                # bs_corrected = _bipartite_bitstring_correcting(
                #     bitstring,
                #     occs_array,
                #     num_elec_a,
                #     num_elec_b,
                #     rng=rng,
                # )
                if np.all(bs_corrected == ref_bitstring):
                    wins[j, stats_i] += 1
            # Restore bitstring state
            bitstring = ref_bitstring.copy()
        wins[j, 2] = (wins[j, 0] + wins[j, 1]) / (samples_true + samples_true)
        wins[j, 0] /= samples_true
        wins[j, 1] /= samples_false

    return wins.T @ probabilities, np.sum(occs_array**2)


def _freq_bipartite_bitstring_correcting(
    bit_array: np.ndarray,
    avg_occupancies: np.ndarray,
    pair_probs: tuple[np.ndarray, np.ndarray],
    hamming_right: int,
    hamming_left: int,
    rng: np.random.Generator,
    guess:int = 0,
    raw:int = 0,
    rf:int = 0,
) -> np.ndarray:
    """Use occupancy information and target hamming weight to correct a bitstring.

    Args:
        bit_array: A 1D array of ``bool`` representations of bit values
        avg_occupancies: A 1D array containing the mean occupancy of each orbital.
        hamming_right: The target hamming weight used for the right half of the bitstring
        hamming_left: The target hamming weight used for the left half of the bitstring
        rng: A random number generator

    Returns:
        A corrected bitstring

    """
    # This function must not mutate the input arrays.
    bit_array = bit_array.copy()

    # The number of bits should be even
    num_bits = bit_array.shape[0]
    partition_size = num_bits // 2

    # Get the probability of flipping each bit, separated into LEFT and RIGHT subsystems,
    # based on the avg occupancy of each bit and the target hamming weight
    probs_left = np.zeros(partition_size)
    probs_right = np.zeros(partition_size)
    for i in range(partition_size):
        if bit_array[i]:
            probs_left[i] = _p_flip_1_to_0(hamming_left / partition_size, avg_occupancies[i], 0.01)
        else:
            probs_left[i] = _p_flip_0_to_1(hamming_left / partition_size, avg_occupancies[i], 0.01)

        if bit_array[i + partition_size]:
            probs_right[i] = _p_flip_1_to_0(
                hamming_right / partition_size, avg_occupancies[i + partition_size], 0.01
            )
        else:
            probs_right[i] = _p_flip_0_to_1(
                hamming_right / partition_size, avg_occupancies[i + partition_size], 0.01
            )

    probs_left_vote = np.ones(partition_size)
    probs_right_vote = np.ones(partition_size)
    # This is a democracy. We vote based on what everyone else thinks is the right answer.
    # Democracy is SLOW
    for i in range(partition_size):
        if bit_array[i]:
            probs_left_vote[i] *= _p_flip_vote(pair_probs[0], i, 0, bit_array[:partition_size])
            # probs_left_vote[i] *= _p_flip_vote(freq_data, i, 0, bit_array)
        else:
            probs_left_vote[i] *= _p_flip_vote(pair_probs[0], i, 1, bit_array[:partition_size])
            # probs_left_vote[i] *= _p_flip_vote(freq_data, i, 1, bit_array)

        if bit_array[i + partition_size]:
            probs_right_vote[i] *= _p_flip_vote(pair_probs[1], i, 0, bit_array[partition_size:])
            # probs_right_vote[i] *= _p_flip_vote(freq_data, i, 0, bit_array)
        else:
            probs_right_vote[i] *= _p_flip_vote(pair_probs[1], i, 1, bit_array[partition_size:])
            # probs_right_vote[i] *= _p_flip_vote(freq_data, i, 1, bit_array)
    probs_left_vote = np.minimum(1, np.maximum(0, probs_left_vote))
    probs_right_vote = np.minimum(1, np.maximum(0, probs_right_vote))


    probs_vote = np.concatenate([probs_left_vote * probs_left, probs_right_vote * probs_right])
    probs_vote = np.concatenate([probs_left_vote, probs_right_vote])
    if np.argmax(probs_vote) != guess:
        print(np.argmax(probs_vote), "should be", guess)
        import matplotlib.pyplot as plt
        fig, (ax1, ax2, ax3, ax4) = plt.subplots(4, 1)
        # plt.bar(range(2*len(probs_left)), np.concatenate([probs_left_vote, probs_right_vote]))
        ax1.scatter(range(avg_occupancies.size), avg_occupancies)
        ax1.scatter([guess], [0], c="red")

        ax2.bar(range(2*len(probs_left)), probs_vote)
        ax2.scatter([guess], [0], c="red")

        ax3.bar(range(2*len(probs_left)), np.concatenate([probs_left, probs_right]))
        ax3.scatter([guess], [0], c="red")

        ax4.bar(range(2*len(probs_left)), np.concatenate([probs_left * probs_left_vote, probs_right * probs_right_vote]))
        ax4.scatter([guess], [0], c="red")
        plt.show()
        # breakpoint()
        1

    probs_left *= probs_left_vote
    probs_right *= probs_right_vote

    # probs_left = probs_left_vote
    # probs_right = probs_right_vote

    if np.any(np.isnan(probs_left)) or np.any(np.isnan(probs_right)):
        breakpoint()

    # Force probabilities to be beween 0 and 1, which can fail due to floating point precision
    probs_left = np.minimum(1, np.maximum(0, probs_left))
    probs_right = np.minimum(1, np.maximum(0, probs_right))

    ######################## Handle LEFT bits ########################
    if np.any(probs_left):
        # Normalize
        probs_left /= np.sum(probs_left)

        # Get difference between # of 1s and expected # of 1s in LEFT bits
        n_left = np.sum(bit_array[:partition_size])
        n_diff = n_left - hamming_left

        # Too many electrons in LEFT bits
        if n_diff > 0:
            indices_occupied = np.where(bit_array[:partition_size])[0]
            # Get the probabilities that each 1 should be flipped to 0
            p_choice = probs_left[bit_array[:partition_size]] / np.sum(
                probs_left[bit_array[:partition_size]]
            )
            # Correct the hamming by probabilistically flipping some bits to flip to 0
            indices_to_flip = rng.choice(
                indices_occupied, size=round(n_diff), replace=False, p=p_choice
            )
            bit_array[:partition_size][indices_to_flip] = False

        # too few electrons in LEFT bits
        if n_diff < 0:
            indices_empty = np.where(np.logical_not(bit_array[:partition_size]))[0]
            # Get the probabilities that each 0 should be flipped to 1
            p_choice = probs_left[np.logical_not(bit_array[:partition_size])] / np.sum(
                probs_left[np.logical_not(bit_array[:partition_size])]
            )
            # Correct the hamming by probabilistically flipping some bits to flip to 1
            indices_to_flip = rng.choice(
                indices_empty, size=round(np.abs(n_diff)), replace=False, p=p_choice
            )
            bit_array[:partition_size][indices_to_flip] = np.logical_not(
                bit_array[:partition_size][indices_to_flip]
            )

    ######################## Handle RIGHT bits ########################
    if np.any(probs_right):
        # Normalize
        probs_right /= np.sum(probs_right)

        # Get difference between # of 1s and expected # of 1s in RIGHT bits
        n_right = np.sum(bit_array[partition_size:])
        n_diff = n_right - hamming_right

        # too many electrons in RIGHT bits
        if n_diff > 0:
            indices_occupied = np.where(bit_array[partition_size:])[0]
            # Get the probabilities that each 1 should be flipped to 0
            p_choice = probs_right[bit_array[partition_size:]] / np.sum(
                probs_right[bit_array[partition_size:]]
            )
            # Correct the hamming by probabilistically flipping some bits to flip to 0
            indices_to_flip = rng.choice(
                indices_occupied, size=round(n_diff), replace=False, p=p_choice
            )
            bit_array[partition_size:][indices_to_flip] = np.logical_not(
                bit_array[partition_size:][indices_to_flip]
            )

        # too few electrons in RIGHT bits
        if n_diff < 0:
            indices_empty = np.where(np.logical_not(bit_array[partition_size:]))[0]
            # Get the probabilities that each 1 should be flipped to 0
            p_choice = probs_right[np.logical_not(bit_array[partition_size:])] / np.sum(
                probs_right[np.logical_not(bit_array[partition_size:])]
            )
            # Correct the hamming by probabilistically flipping some bits to flip to 1
            indices_to_flip = rng.choice(
                indices_empty, size=round(np.abs(n_diff)), replace=False, p=p_choice
            )
            bit_array[partition_size:][indices_to_flip] = np.logical_not(
                bit_array[partition_size:][indices_to_flip]
            )

    return bit_array


def bit_pair_probabilities(bit_array: np.ndarray, freq: np.ndarray, min=0.01) -> tuple[np.ndarray, np.ndarray]:
    nbits = bit_array.shape[1] // 2
    freq_left = np.zeros([2, 2, nbits, nbits])
    freq_right = np.zeros([2, 2, nbits, nbits])

    # Calculate outcomes
    # Probably a better way to store these
    # 00
    # 01
    # 10
    # 11
    for bits, f in zip(bit_array, freq):
        for i, j in combinations(range(nbits), 2):
            freq_left[int(bits[i]), int(bits[j]), i, j] += f
            freq_left[int(bits[i]), int(bits[j]), j, i] += f
            freq_right[int(bits[i + nbits]), int(bits[j + nbits]), i, j] += f
            freq_right[int(bits[i + nbits]), int(bits[j + nbits]), j, i] += f

    # Normalize on the avg. occs
    avg_occs = np.average(bit_array, weights=freq, axis=0)
    for i, j in combinations(range(nbits), 2):
        pa = avg_occs[i]
        pb = avg_occs[j]

        pa_00 = np.maximum((1-pa) * (1-pb), min)
        freq_left[0, 0, i, j] /= pa_00
        freq_left[0, 0, j, i] /= pa_00

        pa_01 = np.maximum((1-pa) * pb, min)
        freq_left[0, 1, i, j] /= pa_01
        freq_left[0, 1, j, i] /= pa_01

        pa_10 = np.maximum(pa * (1-pb), min)
        freq_left[1, 0, i, j] /= pa_10
        freq_left[1, 0, j, i] /= pa_10

        pa_11 = np.maximum(pa * pb, min)
        freq_left[1, 1, i, j] /= pa_11
        freq_left[1, 1, j, i] /= pa_11

        # Now do the right side
        pa = avg_occs[i + nbits]
        pb = avg_occs[j + nbits]
        pa_00 = np.maximum((1-pa) * (1-pb), min)
        freq_right[0, 0, i, j] /= pa_00
        freq_right[0, 0, j, i] /= pa_00

        pa_01 = np.maximum((1-pa) * pb, min)
        freq_right[0, 1, i, j] /= pa_01
        freq_right[0, 1, j, i] /= pa_01

        pa_10 = np.maximum(pa * (1-pb), min)
        freq_right[1, 0, i, j] /= pa_10
        freq_right[1, 0, j, i] /= pa_10

        pa_11 = np.maximum(pa * pb, min)
        freq_right[1, 1, i, j] /= pa_11
        freq_right[1, 1, j, i] /= pa_11

    freq_left[freq_left < min] = min
    freq_right[freq_right < min] = min

    np.fill_diagonal(freq_left[0,0,:,:], 1.0)
    np.fill_diagonal(freq_left[0,1,:,:], 1.0)
    np.fill_diagonal(freq_left[1,0,:,:], 1.0)
    np.fill_diagonal(freq_left[1,1,:,:], 1.0)

    np.fill_diagonal(freq_right[0,0,:,:], 1.0)
    np.fill_diagonal(freq_right[0,1,:,:], 1.0)
    np.fill_diagonal(freq_right[1,0,:,:], 1.0)
    np.fill_diagonal(freq_right[1,1,:,:], 1.0)

    # scale = 0.5
    # freq_left *= scale
    # freq_right *= scale

    return freq_left, freq_right

def _p_flip_vote(pair_freq, i, target, bit_array):
    votes = 1.0
    freq = pair_freq[:, :, i, :]
    print(freq)
    for j, b in enumerate(bit_array):
        if i < j:
            votes *= freq[int(target), int(b), j]
        else:
            votes *= freq[int(b), int(target), j]

    return votes
