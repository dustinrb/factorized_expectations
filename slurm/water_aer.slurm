#!/bin/bash
# Circuit-level (Aer) noise sweep for water: 3 compilations x 16 noise strengths = 48 cases.
# Each array task simulates one case and caches its bitstrings in ./cache.
# Afterwards run  `python water.py --no-hardware`  once to record every cached case.
#
# Edit the placeholders below for your cluster.
#SBATCH --account=<account>
#SBATCH --partition=<partition>
#SBATCH --array=0-47
#SBATCH --cpus-per-task=4
#SBATCH --mem=32GB
#SBATCH --time=12:00:00
#SBATCH --job-name=water-aer

source <path/to/your/venv>/bin/activate   # environment with the packages from requirements
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

python water.py --no-hardware --aer-job "$SLURM_ARRAY_TASK_ID" --cache-dir cache
