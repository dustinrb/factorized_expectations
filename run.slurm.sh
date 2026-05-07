#!/bin/bash
#SBATCH --account=pi-lgagliardi
#SBATCH --qos=lgagliardi
#SBATCH --partition=lgagliardi-amd
#SBATCH --mem=24GB
#SBATCH -n 23
#SBATCH -N 1
#SBATCH --time=08:00:00

# For some reason this script is requesting 8 nodes

# Load imports
source $HOME/.bashrc

module restore # Assume that miniconda is in the path
source $HOME/.shared_mrh.sh
source $HOME/project/vqe/mol/bin/activate


echo "RUNNING WITH PYTHON: $(which python)"
echo "WORKING DIR: $(pwd)"
echo "NODES: $SLURM_NNODES"
echo "TASK: $SLURM_NTASKS"
echo "TASKS PER NODE: $SLURM_NTASKS_PER_NODE"
echo ""

# Disable progres bars

uv run python factor.py

echo "\nDONE!"
