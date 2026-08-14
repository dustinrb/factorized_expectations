"""Methods for recovering signal from the noise!"""
from pathlib import Path
from extraferm.utils import generic_to_compatible

from collections import defaultdict
from copy import deepcopy
from typing import Any, Sequence, cast
import ffsim

import numpy as np
from numpy.typing import NDArray
from qiskit.primitives import BitArray
from qiskit_addon_sqd.configuration_recovery import (
    _bipartite_bitstring_correcting,
    recover_configurations,
)
from qiskit_addon_sqd.counts import bit_array_to_arrays as ba_to_arrays
import extraferm
from datetime import datetime

from circuits import make_circuit


try:
    from fulqrum.core.sqd import recover_configurations as frc
except ImportError:
    frc = None


def recover_configurations_individal(
    bitstring_matrix: np.ndarray,
    probabilities: Sequence[float] | np.ndarray,
    avg_occupancies: tuple[np.ndarray, np.ndarray],
    num_elec_a: int,
    num_elec_b: int,
    num_shots: int,
    rand_seed: np.random.Generator | int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Refine bitstrings based on average orbital occupancy and a target hamming weight.

    Lifted from SQD Addon

    Args:
        bitstring_matrix: A 2D array of ``bool`` representations of bit
            values such that each row represents a single bitstring
        probabilities: A 1D array specifying a probability distribution over the bitstrings
        avg_occupancies: A length-2 tuple of arrays holding the mean occupancy of the spin-up
            and spin-down orbitals, respectively. The occupancies should be formatted as:
            ``(array([occ_a_0, ..., occ_a_N]), array([occ_b_0, ..., occ_b_N]))``
        num_elec_a: The number of spin-up electrons in the system.
        num_elec_b: The number of spin-down electrons in the system.
        rand_seed: A seed for controlling randomness

    Returns:
        A refined bitstring matrix and an updated probability array.

    References:
        [1]: J. Robledo-Moreno, et al., `Chemistry Beyond Exact Solutions on a Quantum-Centric Supercomputer <https://arxiv.org/abs/2405.05068>`_,
             arXiv:2405.05068 [quant-ph].
    """
    rng = np.random.default_rng(rand_seed)
    if num_elec_a < 0 or num_elec_b < 0:
        raise ValueError(
            "The numbers of electrons must be specified as non-negative integers."
        )

    corrected_dict: defaultdict[str, float] = defaultdict(float)

    occs_array = np.flip(avg_occupancies).flatten()
    norb = bitstring_matrix.shape[1] // 2

    # Don't trust that freq is normalized...
    probabilities = probabilities / np.sum(probabilities)

    for bitstring, freq in zip(bitstring_matrix, probabilities):
        n_recovery = max(int(np.rint(freq * num_shots)), 1)

        # Only recover strings which are incorrect
        if (
            bitstring[:norb].sum() == num_elec_a
            and bitstring[norb:].sum() == num_elec_b
        ):
            bs_str = "".join("1" if bit else "0" for bit in bitstring)
            corrected_dict[bs_str] += n_recovery
            continue

        # Do one recovery loop for each missmatched
        for _ in range(n_recovery):
            # Check hamming weight, save some time
            bs_corrected = _bipartite_bitstring_correcting(
                bitstring,
                occs_array,
                num_elec_a,
                num_elec_b,
                rng=rng,
            )
            bs_str = "".join("1" if bit else "0" for bit in bs_corrected)
            corrected_dict[bs_str] += 1.0
    bs_mat_out = np.array([[bit == "1" for bit in bs] for bs in corrected_dict])
    freqs_out = np.array([f for f in corrected_dict.values()])
    freqs_out = np.abs(freqs_out) / np.sum(np.abs(freqs_out))

    return bs_mat_out, freqs_out


def recover_configurations_fulqrum(
    bit_array, probs, occs: tuple[Sequence[int], Sequence[int]], nea, neb, *extra_args
):
    """
    Normalize the call signature for the fulqrum recovery configuration method
    """

    if frc is None:
        raise Exception("Please install fulqrum to use this method.")
    bit_strs = ["".join("1" if i else "0" for i in row) for row in bit_array]
    rec_bits, rec_probs = frc(
        # bit_array,
        bit_strs,
        probs,
        occs[0],
        occs[1],  # DEBUG Fulqrum
        nea,
        neb,
        *extra_args,
    )

    if isinstance(rec_bits[0], str):
        bit_array = np.zeros((len(rec_bits), len(rec_bits[0])))
        for k, bs in enumerate(rec_bits):
            bit_array[k, :] = [int(j) for j in bs]

        rec_bits = bit_array

    # Let's make sure that we are in the right
    return rec_bits.astype(int), rec_probs


def bool_to_str(ba):
    return "".join([str(int(b)) for b in ba])


def arrays_to_bs(bit_array, prob, size_est: int, *, count_fix_cylces=10) -> BitArray:
    """Converts a bit array and probability to a finite number of samples"""
    rec_bit_counts = prob * size_est

    # Check for problems
    for _ in range(count_fix_cylces):
        if rec_bit_counts.sum() > size_est:
            break  # Will throw an exception later

        remainder = rec_bit_counts % 1.0
        suspect_mask = (remainder < 0.98) & (remainder > 1e-5)

        if np.any(suspect_mask):
            print("THIS SHOULD NEVER HAPPEN")
            rec_bit_counts /= remainder[suspect_mask].min()
        else:
            break

    int_counts = np.zeros(rec_bit_counts.shape, dtype=int)
    np.rint(rec_bit_counts, out=int_counts, casting="unsafe")
    rec_bit_strs = [bool_to_str(bs) for bs in bit_array]

    assert int_counts.sum() <= size_est, "There are more samples after corrections"

    # BUG: This will throw in error if all the strings are post-selected away
    _bits = BitArray.from_counts(
        {b: c for b, c in zip(rec_bit_strs, int_counts)}, bit_array.shape[1]
    )

    # Last sanity check, integer conversion...
    assert np.allclose(np.sort(ba_to_arrays(_bits)[1]), np.sort(prob))

    return _bits


def _post_select(norb, nele, bitstrings) -> BitArray:
    bools = bitstrings.to_bool_array()
    alpha_post = np.sum(bools[:, norb:], axis=1) == nele[0]
    beta_post = np.sum(bools[:, :norb], axis=1) == nele[1]
    post_selection = alpha_post & beta_post
    bitstrings = BitArray.from_bool_array(bools[post_selection, :])
    return bitstrings


def postselect(samples, H):
    """
    Run postselection on a new batch of samples
    """
    norb = H["norb"]
    nea, neb = H["nele"]

    samples = deepcopy(samples)

    for i in range(len(samples)):
        bit_array, probs = ba_to_arrays(samples[i])
        # rec_bits, rec_probs = post_lr(
        #     bit_array, probs, hamming_left=nea, hamming_right=neb
        # )
        # new_sample = arrays_to_bs(rec_bits, rec_probs, samples[i].num_shots)
        samples[i] = _post_select(norb, H["nele"], samples[i])

    return samples


def recovery(samples, H, *, recovery_fn=recover_configurations):
    """Run SQD-style recovery configurations"""
    # Convenience function for handling
    norb = H["norb"]
    nea, neb = H["nele"]
    occs = H["occ_exact"]

    samples = deepcopy(samples)

    # Let's do some probabilistic filtering
    for i in range(len(samples)):
        data = samples[i].to_bool_array()
        cov = np.cov(data.T).shape
        mean = data.mean(axis=0)

        # I don't love this but...
        if recovery_fn is recover_configurations:
            extra_args = []
        else:
            extra_args = [samples[i].num_shots]

        bit_array, probs = ba_to_arrays(samples[i])
        rec_bits, rec_probs = recovery_fn(
            bit_array, probs, (occs[i][:norb], occs[i][norb:]), nea, neb, *extra_args
        )

        # Let's make sure that we are in the right
        samples[i] = (rec_bits, rec_probs, samples[i].num_shots)

    return samples


def extraferm_probs(
    samples: list[tuple[NDArray, NDArray, int]],
    H: dict[str, Any],
    cache_file: str | None = None,
    **options
):
    """Post selects on the probability calculated with ExtraFerm"""
    if isinstance(samples[0], BitArray):
        raise ValueError("Cannot handle BitArrays. Perhaps call `recovery` first?")

    if "or_list" not in H:
        raise ValueError("Hamiltonian dict does not have key `or_list`")

    # Try to read from cache
    if cache_file is not None and Path(cache_file).exists():
        cache_data = np.load(cache_file)
        if "traj_count" in cache_data:
            if cache_data["traj_count"].item() == options.get("trajectory_count", -1):
                breakpoint()
                return [cache_data[f"probs_{i}"] for i in range(len(samples))]
        write_cache = True
    else:
        write_cache = False

    or_list = H["or_list"]
    norb = H['norb']
    nele = H['nele']

    sample_probs = []
    prob_times = []

    for i, rot in enumerate(or_list):
        circ = make_circuit(norb, nele, slater_rotation=rot)
        strs, ps, nshots = samples[i]

        int_strs = ffsim.states.bitstring.convert_bitstring_type(
            strs,
            input_type=ffsim.BitstringType.BIT_ARRAY,
            output_type=ffsim.BitstringType.INT,
            length=2 * norb
        )

        s = datetime.now()
        probs = extraferm.outcome_probabilities(
            circuit=generic_to_compatible(circ),
            outcome_states=int_strs,
            **options
        )
        s = datetime.now() - s
        sample_probs.append(probs)
        prob_times.append(s.total_seconds())

    if write_cache:
        cache_data = dict(cache_data)
        cache_data.update({f"probs_{i}": sample_probs[i] for i in range(len(sample_probs))})
        cache_data["traj_count"] = options.get("trajectory_count", None)
        cache_data["prob_times"] = np.array(prob_times)
        np.savez(cache_file, **cache_data)

    return sample_probs

def extraferm_postselect(
    samples: list[tuple[NDArray, NDArray, int]],
    H: dict[str, Any],
    *,
    thresh=-4,
    probs: None | list[NDArray[np.float64]]=None,
    **ef_options,
):
    if isinstance(samples[0], BitArray):
        raise ValueError("Cannot handle BitArrays. Perhaps call `recovery` first?")
    extra_samples: list[tuple[NDArray, NDArray, int]] = []

    if probs is None:
        probs = extraferm_probs(samples, H, **ef_options)

    for s, p in zip(samples, probs):
        strs, ps, nshots = s
        # TODO: Figure out how many samples to take for larger circuits
        log_probs = np.log10(p)

        # Filter out low-probability bitstrings
        filter_idx = log_probs >= thresh
        strs_new = strs[filter_idx]
        ps_new = ps[filter_idx]

        # Renormalize!
        N_ps = ps_new.sum()
        n_shots_new = nshots * N_ps
        ps_new /= N_ps
        extra_samples.append((strs_new, ps_new, n_shots_new))

    return extra_samples

def extraferm_prob_replace(
    samples: list[tuple[NDArray, NDArray, int]],
    H: dict[str, Any],
    *,
    probs: None | list[NDArray[np.float64]]=None,
    **ef_options,
):
    if isinstance(samples[0], BitArray):
        raise ValueError("Cannot handle BitArrays. Perhaps call `recovery` first?")
    extra_samples: list[tuple[NDArray, NDArray, int]] = []

    if probs is None:
        probs = extraferm_probs(samples, H, **ef_options)

    # Simply reweight the probabilities to a new value
    for s, p in zip(samples, probs):
        strs, ps, nshots = s
        ps_new = p / p.sum()
        extra_samples.append((strs, ps_new, nshots))

    return extra_samples
