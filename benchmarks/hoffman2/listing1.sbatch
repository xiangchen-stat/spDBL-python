#!/bin/bash
#SBATCH --job-name=spdbl-py-list1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/listing1-%j.log

# Run from a dedicated shared working directory containing input/ and wheels/.
set -eo pipefail
module load python/3.12.13
set -u
umask 077
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PIP_DISABLE_PIP_VERSION_CHECK=1
export XDG_CACHE_HOME="$PWD/cache"
export CMDSTAN="$PWD/cmdstan-2.40.0"
mkdir -p "$XDG_CACHE_HOME" reports checkpoints tmp
export TMPDIR="$PWD/tmp"
printf 'Job %s on %s, %s CPUs, started %s\n' "$SLURM_JOB_ID" "$(hostname)" "$SLURM_CPUS_PER_TASK" "$(date -u)"
sha256sum input/spdbl-*.whl input/listing1.py input/cmdstan-2.40.0.tar.gz
if [[ ! -x venv/bin/python ]]; then
    python3 -m venv venv
fi
venv/bin/python -m pip install --no-index --find-links=wheels input/spdbl-*.whl cmdstanpy==1.3.2 numpy==2.4.6 scipy==1.17.1
if [[ ! -f "$CMDSTAN/makefile" ]]; then
    tar xzf input/cmdstan-2.40.0.tar.gz
fi
make -C "$CMDSTAN" -j4 build >"logs/cmdstan-build-$SLURM_JOB_ID.log" 2>&1
venv/bin/python -m pip freeze >"reports/packages-$SLURM_JOB_ID.txt"
venv/bin/python input/listing1.py --profile manuscript --workers "$SLURM_CPUS_PER_TASK" \
    --checkpoint-dir checkpoints --output reports/manuscript.json
printf 'Finished %s\n' "$(date -u)"
