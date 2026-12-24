#!/usr/bin/env bash
#SBATCH --job-name=fft_s12
#SBATCH --partition=gpua800
#SBATCH --qos=1a800
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --output=fft_s12_%j.out
#SBATCH --error=fft_s12_%j.err

# From the repository root: sbatch --array=1-2%1 slurm/s12.sbatch
# Or submit just one: sbatch slurm/s12.sbatch S1 (or S2, cache3).
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
test -f run.sh || { echo 'Submit from the repository root' >&2; exit 2; }
mode="${1:-S${SLURM_ARRAY_TASK_ID:-}}"
case "$mode" in
    S1|S2|cache3) ;;
    *) echo 'Expected S1, S2 or cache3, or use --array=1-2%1' >&2; exit 2 ;;
esac

# Prefer an explicit environment, then the local moeclip installation, then PATH.
env_dir="${MOECLIP_ENV:-$HOME/miniconda3/envs/moeclip}"
if [[ -n "${MOECLIP_ENV:-}" || -x "$env_dir/bin/python" ]]; then
    test -x "$env_dir/bin/python" || { echo "Missing $env_dir/bin/python" >&2; exit 2; }
    export PATH="$env_dir/bin:$PATH"
fi
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export TMPDIR="$(mktemp -d /tmp/moe.XXXXXXXX)"
trap 'rmdir "$TMPDIR" 2>/dev/null || true' EXIT
if [[ -z "${MOE_DATA:-}" && ! -d data && -d "$HOME/datasets/VisA_20220922" ]]; then
    export MOE_DATA="$HOME/datasets"
fi
# Reuse both historical caches on the original cluster without changing either.
dual="$HOME/moeclip-attention/cache/frequency_views/b05eaff78eb5db9a"
four="$HOME/moeclip-fft/cache/fourband_005_010_020/bece866ffc41da3b"
if [[ "$mode" != cache3 && -z "${THREEBAND_CACHE:-}${FOURBAND_CACHE:-}${FREQUENCY_CACHE:-}" &&
      ! -d cache/threeband_005_010 && -d "$dual" && -d "$four" ]]; then
    export FREQUENCY_CACHE="$dual" FOURBAND_CACHE="$four"
fi
echo "mode=$mode job=${SLURM_JOB_ID:-local} data=${MOE_DATA:-data}"
python -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"; print(torch.cuda.get_device_name(0))'
if [[ "$mode" != cache3 ]]; then
    python tests/check_s12.py --cache
fi
bash run.sh "$mode"
