#!/bin/bash
#SBATCH --job-name=T7-A
#SBATCH --partition=gpua800,aiaca800
#SBATCH --qos=1a800
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=T7A_%j.out
#SBATCH --error=T7A_%j.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
bash run.sh T7-A
