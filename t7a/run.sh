#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export MOE_SRC="$PWD" PRIOR=none BANK_K=8 PRIOR_WEIGHT=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export MOE_DATA="$(realpath -m "${MOE_DATA:-data}")"
cache="$(realpath -m "${FREQUENCY_CACHE:-cache/frequency_views}")"
export BANK_RUN="T7-A_${SLURM_JOB_ID:-$(date +%Y%m%d_%H%M%S)}_$$"
export ATTR_ROOT="$PWD/ckpt/$BANK_RUN"
mkdir -p ckpt result_sheets
mkdir "$ATTR_ROOT"
work="$ATTR_ROOT/source"
if [[ ${1:-} == check ]]; then
    export T7A_SMOKE_DIR="$ATTR_ROOT"
    python t7a/manual.py --smoke
    python t7a/make_train.py "$work"
    cd "$work"
    python train.py --help >/dev/null
    python test.py --help >/dev/null
    exit
fi
python t7a/manual.py
python t7a/make_train.py "$work"
ln -s "$PWD/result_sheets" "$work/result_sheets"
if [[ -f .moe-server ]]; then ln -s "$PWD/.moe-server" "$work/.moe-server"; fi
cd "$work"
save="$ATTR_ROOT/train_VisA_test_MVTec"
mkdir "$save"
epochs="${EPOCHS:-20}"
opts=(--direct_beta --dynamic_text --routing_type text_mlp --router_hidden_dim 256
    --frequency_cache "$cache" --attention_mass_threshold 1.0
    --model_name ViT-L-14-336 --img_size 518 --moe_r 8 --moe_lora_alpha 16
    --moe_num_experts 2 --moe_top_k 2 --moe_layers 5,11,17,23 --image_adapt_weight 0.1
    --seg_proj_sharing_strategy shared --seed "${SEED:-111}" --save_path "$save")
python -u train.py "${opts[@]}" --semantic_weight 0 --train_lora_a --dataset VisA --training_mode full_shot \
    --image_batch_size "${TRAIN_BATCH_SIZE:-2}" --epoch "$epochs" --lr 0.00005 --balance_loss_lambda 0 --etf_loss_lambda 0
for ((i=1;i<=epochs;i++)); do test -s "$save/moe_epoch_$i.pth"; done
python -u test.py "${opts[@]}" --dataset MVTec --batch_size "${TEST_BATCH_SIZE:-8}"
test "$(grep -c 'final results:' "$save/test.log")" = "$epochs"
echo "T7-A COMPLETE $save"
