"""Shared building blocks for the resource-estimation experiment scripts.

Modules
-------
metrics     Pure functions that turn samples into statistics (no I/O).
problem     Builds a ``Problem`` (Hamiltonian + orbital rotations + exact occupations).
results     ``ResultLogger``: owns the CSV outputs and the record_* routines.
experiment  Noise/recovery registries, sample caching, and hardware-job helpers.

Scripts such as ``factor.py``, ``stilbene.py`` and ``FeS.py`` should only contain
what is specific to their molecule: integrals, active space, and which
noise/recovery/hardware runs to perform.
"""
