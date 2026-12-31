#!/bin/bash
# The same without SLURM (a workstation):  bash run_local.sh
cd "$(dirname "$0")"
NC=$(lscpu -p=core,socket | grep -v '^#' | sort -u | wc -l)          # physical cores
python check_env.py || exit 1
P=$(( NC >= 16 ? 4 : 1 ))
python run_all.py --procs $P --threads $((NC / P))
python run_all.py --big --threads $NC "$@"
python run_all.py --list
bash pack_results.sh
