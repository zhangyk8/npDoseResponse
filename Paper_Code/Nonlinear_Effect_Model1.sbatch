#!/bin/bash
#SBATCH --job-name nonlin_eff       # Set a name for your job. This is especially useful if you have multiple jobs queued.
#SBATCH --partition medium         # Slurm partition to use
#SBATCH --array=1-1000               # How many tasks in the array
#SBATCH --time 0-23:10             # Wall time limit in D-HH:MM
#SBATCH --mem-per-cpu=1500           # Memory limit for each tasks (in MB)
#SBATCH -o out/nonlin_eff_%j.out        # File to which STDOUT will be written
#SBATCH -e out/nonlin_eff_%j.err        # File to which STDERR will be written
#SBATCH --mail-type=ALL            # Type of email notification- NONE,BEGIN,END,FAIL,ALL
#SBATCH --mail-user=yikun@uw.edu  # Email to which notifications will be sent

module load Python
# Use one thread per task for NumPy/BLAS to avoid oversubscribing the allocated CPU
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
source ../yikun_venv/bin/activate
i=${SLURM_ARRAY_TASK_ID}
python ./Nonlinear_Effect_Model1.py ${i}

