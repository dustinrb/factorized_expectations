"""Methods for sampling from simulated and real hardware"""
from qiskit_ibm_runtime.batch import Batch

from pathlib import Path

import ffsim
import qiskit
from qiskit.primitives import BitArray
from qiskit.transpiler import generate_preset_pass_manager
from qiskit_aer import AerSimulator
from qiskit_aer.primitives import SamplerV2 as AerSampler
from qiskit_ibm_runtime import QiskitRuntimeService, Sampler
import numpy as np

from local_subs import make_circuit


class JobNotFinished(Exception): ...

def sample_simulator(
    norb,
    nele,
    or_list,  # Orbital lists
    S,
    *,
    rng=None,
    default_shots=1000,
) -> list[BitArray]:
    qc_list = [
        make_circuit(norb, nele, orbital_rotation=R, measure=True) for R in or_list
    ]

    jobs = []
    sampler = ffsim.qiskit.FfsimSampler(
        norb=norb,
        nelec=nele,  # Does not work for open shell calcs
        seed=rng,
    )

    pubs = [
        (
            c,
            None,
            max(int(s) + 1, default_shots),
        )  # Ah! Figured out why I'm getting better convergence
        for c, s in zip(qc_list, S)
    ]
    job = sampler.run(pubs)

    samples = []
    for pub in job.result():
        bitstrings: BitArray = pub.data.meas
        samples.append(bitstrings)

    return samples


def sample_slater(
    norb,
    nele,
    or_list,
    S,
    *,
    rng=None,
    default_shots=1000
):
    if isinstance(nele, int):
        occupied_orbitals = (list(range(nele)), list(range(nele)))
    else:
        occupied_orbitals = (list(range(nele[0])), list(range(nele[1])))

    samples = []
    for i, (Si, rot) in enumerate(zip(S, or_list)):
        nshots = max(int(Si) + 1, default_shots)
        samp = ffsim.sample_slater(norb, occupied_orbitals, rot, shots=nshots, bitstring_type=ffsim.BitstringType.BIT_ARRAY)
        samples.append(BitArray.from_bool_array(samp))
    return samples


def sample_hardware(
    job_name: str,
    norb,
    nele,
    or_list,
    S,
    *,
    default_shots=1000,
    backend=None,
    optimization_level=2,
    DD=0,
) -> list[BitArray]:

    # Get the job ID from disk
    id_file = Path(f"./{job_name}.id")

    # Re-use the backend service if available
    if backend is not None and hasattr(backend, "service"):
        service = backend.service
    elif job_name.startswith("SIMULAT"):
        service = None
    else:
        service = QiskitRuntimeService()

    if id_file.exists():
        # Run in read mode
        JOB_ID = id_file.read_text().strip()

        # Handle the case where we submitted a workload
        if "-" in JOB_ID:
            print("This is depricated. You really shoudn't be here...")
            jobs = service.jobs(session_id=JOB_ID, limit=len(S))
            jobs.sort(key=lambda l: l.creation_date)

            # Hack this together...
            class DummyJob:
                """Dummy class to normalize the data return"""

                def __init__(self, jobs):
                    self.jobs = jobs

                def result(self):
                    return [job.result()[0] for job in jobs]

                def done(self):
                    return all([j.done() for j in self.jobs])

            job = DummyJob(jobs)

        else:
            job = service.job(JOB_ID)

        if not job.done():
            raise Exception("All jobs have not completed")

        assert len(job.result()) == len(or_list), (
            "The number of rotations does not match the number of quantum results"
        )
    else:
        # Run in submit mode
        if backend is None:
            backend = service.least_busy(
                operational=True,
                simulator=False,
                min_num_qubits=127,
                filters=lambda x: x.configuration().processor_type["family"] == "Heron",
            )

        qc_list = [
            make_circuit(norb, nele, orbital_rotation=R, measure=True) for R in or_list
        ]

        # Check if we are running in batch mode
        if isinstance(backend, Batch):
            hw_backend = backend._backend
        else:
            hw_backend = backend
        pm = generate_preset_pass_manager(
            backend=hw_backend, optimization_level=optimization_level
        )
        qc_list: list[qiskit.QuantumCircuit] = pm.run(qc_list)

        # Do a dynamic decoupling-like procedure to extend circuite length
        if DD:
            for circ in qc_list:
                # Save measurement info so we can reconstruct it later
                q_measure = [g.qubits[0]._index for g in circ if g.name == "measure"]
                c_measure = [g.clbits[0]._index for g in circ if g.name == "measure"]
                cr = qiskit.ClassicalRegister(len(c_measure), name="meas")

                circ.remove_final_measurements(inplace=True)

                # Select unique qubits (with gates)
                active_qubits = set()
                for op in circ.data:
                    active_qubits.update(op.qubits)

                circ.barrier()

                # Apply to each qubit
                for q in active_qubits:
                    for _ in range(DD):
                        circ.x(q)
                        circ.x(q)
                circ.add_register(cr)
                circ.barrier()
                circ.measure(q_measure, c_measure)

        pubs = [
            (
                c,
                None,
                max(int(s) + 1, default_shots),
            )  # Ah! Figured out why I'm getting better convergence
            for c, s in zip(qc_list, S)
        ]

        if isinstance(backend, AerSimulator):
            sampler = AerSampler.from_backend(backend)
        else:
            sampler = Sampler(backend)

        job = sampler.run(pubs)
        if job_name.startswith("SIMULAT"):
            job.result()
        if not job.done():  # Allow simulated backends.
            with id_file.open("w") as f:
                f.write(job.job_id())
            print(f"Job ID: {job.job_id()}")
            print("Run again after jobs have finished.")
            raise JobNotFinished("Jobs have been submitted! Just wait for them to finish")

    # Collect BitArrays
    samples = []
    for pub in job.result():
        bitstrings: BitArray = pub.data.meas
        samples.append(bitstrings)

    return samples

def random_samples(
    norb: int,
    S,
    *,
    rng=None,
    default_shots=1000,
):
    samples = []
    for i, Si in enumerate(S):
        nshots = max(int(Si) + 1, default_shots)
        sample = np.random.choice([True, False], (nshots, norb * 2))
        samples.append(BitArray.from_bool_array(sample))

    return samples

def random_valid_samples(
    norb: int,
    nele: tuple[int, int],
    S: list[int],
    *,
    rng=None,
    default_shots=1000,
) -> list[BitArray]:
    a_choices = np.zeros(norb, dtype=bool)
    a_choices[0:nele[0]] = True

    b_choices = np.zeros(norb, dtype=bool)
    b_choices[0:nele[1]] = True

    samples = []

    for i, Si in enumerate(S):
        nshots = max(int(Si) + 1, default_shots)
        sample = np.zeros((nshots, norb * 2), dtype=np.bool)


        for r in range(nshots):
            sample[r, :norb] = np.random.choice(a_choices, size=norb, replace=False)
            sample[r, norb:] = np.random.choice(b_choices, size=norb, replace=False)

        samples.append(BitArray.from_bool_array(sample))

    return samples
