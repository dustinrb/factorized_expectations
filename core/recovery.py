"""Methods for recovering signal from the noise!"""

from collections.abc import Sequence
from copy import deepcopy

import numpy as np
from qiskit.primitives import BitArray
from qiskit_addon_sqd.configuration_recovery import recover_configurations
from qiskit_addon_sqd.counts import bit_array_to_arrays as ba_to_arrays

try:
    from fulqrum.core.sqd import recover_configurations as frc
except ImportError:
    frc = None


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
        bit_array = np.zeros((len(rec_bits), len(rec_bits[0])), dtype=np.bool)
        for k, bs in enumerate(rec_bits):
            bit_array[k, :] = [j == "1" for j in bs]
        rec_bits = bit_array

    # Let's make sure that we are in the right
    return rec_bits, rec_probs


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
