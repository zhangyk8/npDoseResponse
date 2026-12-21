#!/bin/bash
#SBATCH --job-name coverage       # Set a name for your job. This is especially useful if you have multiple jobs queued.
#SBATCH --partition medium         # Slurm partition to use
#SBATCH --array=1-500               # How many tasks in the array (Monte Carlo replicates)
#SBATCH --time 5-11:10             # Wall time limit in D-HH:MM (with B=1000, about 1.2/4/13 hours per (model, n) for n=500/1000/2000, i.e., about 55 hours for all nine settings; twice the times measured with B=500)
#SBATCH --mem-per-cpu=3000           # Memory limit for each tasks (in MB)
#SBATCH -o out/coverage_%j.out        # File to which STDOUT will be written
#SBATCH -e out/coverage_%j.err        # File to which STDERR will be written
#SBATCH --mail-type=ALL            # Type of email notification- NONE,BEGIN,END,FAIL,ALL
#SBATCH --mail-user=yikun@uw.edu  # Email to which notifications will be sent

# A single array job for all (model, n) settings: array task i runs Monte Carlo replicate i
# for every model in MODELS and every sample size in NS (the cheaper sample sizes first).
# Settings whose output for replicate i already exists in Results_New are skipped, so the
# same command can be used to resubmit failed or timed-out tasks. By default, all nine
# settings are run:
#   sbatch Coverage_Study.sbatch
# A subset can be run by overriding MODELS and/or NS (and the time limit), e.g.,
#   sbatch --time=0-23:10 --export=ALL,MODELS=single_sine Coverage_Study.sbatch
#   sbatch --array=17,42 --export=ALL,MODELS="band_quad band_sine",NS=2000 Coverage_Study.sbatch
MODELS=${MODELS:-"band_quad band_sine single_sine"}
NS=${NS:-"500 1000 2000"}

module load Python
# Use one thread per task for NumPy/BLAS to avoid oversubscribing the allocated CPU
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
source ../yikun_venv/bin/activate
i=${SLURM_ARRAY_TASK_ID}
status=0
for n in ${NS}; do
    for model in ${MODELS}; do
        if [ -f ./Results_New/Coverage_${model}_n${n}_${i}.dat ]; then
            echo "Replicate ${i}, ${model}, n=${n}: output exists; skipped."
            continue
        fi
        # A failure in one setting does not stop the remaining settings
        python ./Coverage_Study.py ${i} ${model} ${n} || status=1
    done
done
exit ${status}
