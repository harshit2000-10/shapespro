#!/bin/bash
#SBATCH -J ss_hfss
#SBATCH -p hm
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -t 1-00:00:00
#SBATCH -o ss_hfss_%j.out
# All ShapeSpro jobs of the HFSS comparison. Restartable: submit it again and finished jobs are skipped.
cd "$SLURM_SUBMIT_DIR"
source ./env_cluster.sh
NC=${SLURM_CPUS_ON_NODE:-48}
python check_env.py || exit 1
python run_all.py --procs 4 --threads $((NC / 4))
python run_all.py --big --threads $NC "$@"                # sbatch run.slurm --gyroid adds the whole gyroid sample
python run_all.py --list
bash pack_results.sh
