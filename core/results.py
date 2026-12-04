"""CSV result logging shared by the experiment scripts.

``ResultLogger`` owns the output files::

    avg_occs{prefix}.csv        per-rotation average orbital occupations
    post_error{prefix}.csv      distribution of electron-number error
    noisey_samples{prefix}.csv  energy estimate per run
    terms{prefix}.csv           (header only; per-term data lives in cov file)
    cov{prefix}.csv             covariance / overlap / occupation deviation per rotation
    counts{prefix}.csv          optional: shots and entropies per rotation

All files share the leading columns ``sampler, noise, correction, k``.

Typical use::

    log = ResultLogger("_water", header_norb=7, n_terms=len(S))
    log.set_problem(problem, S)
    log.log_exact_occs()
    log.set_reference(reference_samples)
    log.record(samples, sampler="simulated", noise="readout", k=0.1)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from core import metrics
from core.circuits import calculate_energy

_KEY = ("sampler", "noise", "correction", "k")


class ResultLogger:
    def __init__(
        self,
        prefix: str,
        *,
        header_norb: int,
        n_terms: int,
        shannon: bool = False,
        counts: bool = False,
        outdir: str = ".",
    ):
        """
        Parameters
        ----------
        prefix        File-name suffix, e.g. ``"_SS"``.
        header_norb   Orbital count used for the occupation-file header.
        n_terms       Number of energy terms (sets the ``terms`` header width).
        shannon       Add a Shannon-entropy column to the cov file.
        counts        Also write ``counts{prefix}.csv`` (needs ``entropy_fn``).
        outdir        Directory for the CSV files (created if missing).
        """
        self.prefix = prefix
        self.outdir = Path(outdir)
        self.outdir.mkdir(parents=True, exist_ok=True)
        self.shannon = shannon
        self.problem = None
        self.S = None
        self.cov_reference = None
        self.freq_reference = None
        self.entropy_fn = None  # optional (rotation, k, noise) -> von Neumann entropy

        self.occ_file = self._open(
            "avg_occs",
            [
                *_KEY,
                "rotation",
                "too_small",
                "too_big",
                "nshots",
                *[str(i + 1) for i in range(header_norb * 2)],
            ],
        )
        self.post_file = self._open("post_error", [*_KEY, "rotation", "error", "freq"])
        self.samples_file = self._open(
            "noisey_samples",
            [*_KEY[:3], "k", "actual_samples", "E", "E_std", "body1", "body2"],
        )
        self.terms_file = self._open(
            "terms",
            [
                *_KEY[:3],
                "k",
                "actual_samples",
                *[f"t{i + 1}" for i in range(n_terms)],
                *[f"t{i + 1}_std" for i in range(n_terms)],
            ],
        )
        cov_cols = [
            *_KEY,
            "rot",
            "nsamples",
            "corr",
            "dcorr",
            "overlap",
            "term",
            "term_std",
            "occ_dev",
            "occ_spread",
        ]
        if shannon:
            cov_cols.append("shannon_entropy")
        self.cov_file = self._open("cov", cov_cols)
        self.counts_file = None
        if counts:
            self.counts_file = self._open(
                "counts", [*_KEY, "rot", "S", "n_samples", "entropy_vN", "entropy_shan"]
            )

    # ------------------------------------------------------------------ setup
    def _open(self, stem: str, columns: list[str]):
        f = open(self.outdir / f"{stem}{self.prefix}.csv", "w")
        print(*columns, sep=",", file=f)
        return f

    def set_problem(self, problem, S=None):
        """Bind the Hamiltonian the following records refer to (may change per molecule)."""
        self.problem = problem
        self.S = S

    def set_reference(self, samples):
        """Set the noise-free reference distribution used for cov/overlap columns."""
        self.cov_reference, self.freq_reference = metrics.reference_stats(samples)

    def flush(self):
        for f in (
            self.occ_file,
            self.post_file,
            self.samples_file,
            self.terms_file,
            self.cov_file,
            self.counts_file,
        ):
            if f is not None:
                f.flush()

    # ----------------------------------------------------------------- records
    def log_exact_occs(self, sampler: str = "exact", k=0):
        """Write the ideal occupations of every rotation to the occupation file."""
        for i, occs in enumerate(self.problem.occ_exact):
            print(
                sampler,
                None,
                None,
                k,
                i,
                0.0,
                0.0,
                0.0,
                *occs,
                sep=",",
                file=self.occ_file,
            )

    def log_energy_reference(self, sampler: str, energy: float):
        """Write a single reference energy (HF, CASCI, ...) to the samples file."""
        print(
            sampler,
            None,
            None,
            0.0,
            0.0,
            energy,
            0.0,
            0.0,
            0.0,
            sep=",",
            file=self.samples_file,
            flush=True,
        )

    def record(
        self, samples, sampler: str, k=0.0, noise=None, correction=None, print_res=True
    ):
        """Record energy, occupations (and counts if enabled) for one set of samples."""
        if isinstance(k, list):  # per-circuit noise strengths -> record the first step
            k = k[1] - k[0]
        self.record_energy(samples, sampler, k, noise, correction, print_res)
        self.record_occs(samples, sampler, k, noise, correction)
        if self.counts_file is not None:
            self.record_counts(samples, sampler, k, noise, correction)

    def record_occs(self, samples, sampler, k=0.0, noise=None, correction=None):
        target_ele = self.problem.target_ele
        for i, samp in enumerate(samples):
            bits, freq, nshots = metrics.unpack_sample(samp)
            occs = metrics.occupations(samp)
            too_small, too_big = metrics.electron_count_stats(samp, target_ele)
            self.record_post_error(samp, i, sampler, k, noise, correction)
            occs = np.flip(occs)  # Flip to non-hardware order
            print(
                sampler,
                noise,
                correction,
                k,
                i,
                too_small,
                too_big,
                nshots,
                *occs,
                sep=",",
                file=self.occ_file,
            )

    def record_post_error(
        self, samp, rotation, sampler, k=0.0, noise=None, correction=None
    ):
        for e, w in metrics.electron_count_error(samp, self.problem.target_ele).items():
            print(
                sampler,
                noise,
                correction,
                k,
                rotation,
                e,
                w,
                sep=",",
                file=self.post_file,
            )

    def record_energy(
        self, samples, sampler, k=0.0, noise=None, correction=None, print_res=True
    ):
        """Calculate the energy and record it (plus per-rotation statistics)."""
        problem = self.problem
        terms, E = calculate_energy(problem.H, problem.norb, samples)
        body_1 = terms[0, 0]
        body_2 = terms[1:, 0].sum()
        nsamples = metrics.total_shots(samples)

        self.record_terms(samples, terms, sampler, k, noise, correction)

        print(
            sampler,
            noise,
            correction,
            k,
            nsamples,
            E[0],
            E[1],
            body_1,
            body_2,
            sep=",",
            file=self.samples_file,
            flush=True,
        )

        if print_res:
            print(
                f"Settings:\n  sampler: {sampler}\n  noise: {noise}\n  correction: {correction}\n  k: {k}"
            )
            print(f"E = {E[0]: .5f} +/- {E[1]:.5f}")
            print("#Samples:", nsamples)
            print("terms:")
            print("  1-body:", body_1)
            print("  2-body:", body_2)
            print(flush=True)

    def record_terms(self, samples, terms, sampler, k=0.0, noise=None, correction=None):
        """Per-rotation covariance, overlap, occupation deviation and energy term."""
        problem = self.problem
        freqs = metrics.bitstring_to_freq(samples)

        for ridx, samp in enumerate(samples):
            ref_cov = self.cov_reference[ridx]
            cov, n_samples = metrics.covariance(samp)
            occs = metrics.occupations(samp)

            term = terms[ridx, 0]
            term_std = terms[ridx, 1]
            overlap = metrics.calculate_overlaps(self.freq_reference[ridx], freqs[ridx])

            occ_dev = sum((np.flip(problem.occ_exact[ridx]) - occs) ** 2)
            occ_spread = sum(problem.occ_exact[ridx] ** 2)
            extra = [metrics.shannon_entropy(samp)] if self.shannon else []

            if n_samples <= 1:
                print(
                    sampler,
                    noise,
                    correction,
                    k,
                    ridx,
                    n_samples,
                    np.nan,
                    np.nan,
                    overlap,
                    term,
                    term_std,
                    occ_dev,
                    occ_spread,
                    *extra,
                    sep=",",
                    file=self.cov_file,
                    flush=True,
                )
                continue

            print(
                sampler,
                noise,
                correction,
                k,
                ridx,
                n_samples,
                np.abs(cov).sum(),
                np.abs(cov - ref_cov).sum(),
                overlap,
                term,
                term_std,
                occ_dev,
                occ_spread,
                *extra,
                sep=",",
                file=self.cov_file,
                flush=True,
            )
            if ridx == 0:
                print("COV_DIFFERENCE", np.abs(cov - ref_cov).sum(), flush=True)

    def record_counts(self, samples, sampler, k=0.0, noise=None, correction=None):
        """Shots and entropies per rotation. Needs ``S`` and optionally ``entropy_fn``."""
        importance = self.S / self.S.sum()
        for ridx, sample in enumerate(samples):
            vn = self.entropy_fn(ridx, k, noise) if self.entropy_fn else np.nan
            print(
                sampler,
                noise,
                correction,
                k,
                ridx,
                importance[ridx],
                metrics.sample_counts(sample),
                vn,
                metrics.shannon_entropy(sample),
                sep=",",
                file=self.counts_file,
            )
