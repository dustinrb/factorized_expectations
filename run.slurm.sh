#!/bin/bash
#SBATCH --account=pi-lgagliardi
#SBATCH --qos=lgagliardi
#SBATCH --partition=lgagliardi-amd
#SBATCH --mem=130GB
#SBATCH -n 64
#SBATCH -N 1
#SBATCH --time=48:00:00

# For some reason this script is requesting 8 nodes

# Load imports
source $HOME/.bashrc

module purge
module restore qiskit-gpu
conda activate qiskit-gpu

echo "RUNNING WITH PYTHON: $(which python)"
echo "WORKING DIR: $(pwd)"
echo "NODES: $SLURM_NNODES"
echo "TASK: $SLURM_NTASKS"
echo "TASKS PER NODE: $SLURM_NTASKS_PER_NODE"
echo ""

# Disable progres bars
export TQDM_DISABLE=1

echo "Starting pipeline..."
python ./dimer1.py

echo "\nDONE!"
