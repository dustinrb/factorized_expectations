"""Methods for recovering signal from the noise!"""

from copy import deepcopy
from qiskit_addon_sqd.subsampling import postselect_by_hamming_right_and_left as post_lr
from qiskit_addon_sqd.counts import bit_array_to_arrays as ba_to_arrays
from qiskit_addon_sqd.configuration_recovery import recover_configurations
from qiskit.primitives import BitArray
import numpy as np

def bool_to_str(ba):
    return "".join([str(int(b)) for b in ba])

def arrays_to_bs(bit_array, prob):
    """Converts a bit array and probability to a finite number of samples"""
    # I'm feeling lazy. Lets do this and save a weighted rewrite for later
    total = 1 / np.min(prob)

    rec_bit_strs = [bool_to_str(bs) for bs in bit_array]
    rec_bit_counts = (prob * total).astype(int)

    # BUG: This will throw in error if all the strings are post-selected away
    _bits = BitArray.from_counts(
        {b: c for b, c in zip(rec_bit_strs, rec_bit_counts)},
        bit_array.shape[1]
    )
    return _bits


def postselect(samples, H):
    """
    Run postselection on a new batch of samples
    """
    norb = H["norb"]
    nea, neb = H["nele"]

    samples = deepcopy(samples)

    for i in range(len(samples)):
        bit_array, probs = ba_to_arrays(samples[i])
        rec_bits, rec_probs = post_lr(
            bit_array, probs, hamming_left=nea, hamming_right=neb
        )
        samples[i] = arrays_to_bs(rec_bits, rec_probs)

    return samples

        
def recovery(samples, H):
    """Run SQD-style recovery configurations"""
    # Convenience function for handling
    norb = H["norb"]
    nea, neb = H["nele"]
    occs = H["occ_exact"]

    samples = deepcopy(samples)

    for i in range(len(samples)):
        bit_array, probs = ba_to_arrays(samples[i])
        rec_bits, rec_probs = recover_configurations(
            bit_array,
            probs,
            (occs[i][:norb], occs[i][norb:]),
            nea,
            neb,
        )
        samples[i] = arrays_to_bs(rec_bits, rec_probs)

    return samples
