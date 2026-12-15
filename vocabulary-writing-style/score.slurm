#!/bin/bash
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=2gb
#SBATCH --time=01:00:00
#SBATCH -A csds438 -p markov_cpu
#SBATCH -o logs/score-%j.out

module purge
module load Python/3.13.5-GCCcore-14.3.0
module load OpenMPI/5.0.8-GCC-14.3.0
source ~/csds438/hpdcvenv/bin/activate
export OMP_NUM_THREADS=1
cd ~/csds438/hpdc

NPARTS=${NPARTS:-0}
TAG=${TAG:-run_${SLURM_NTASKS}}
echo "Nodes: $SLURM_JOB_NODELIST  Ranks: $SLURM_NTASKS  Parts: $NPARTS"
mpirun -n $SLURM_NTASKS python score_mpi.py --nparts $NPARTS --tag $TAG --out results/$TAG
