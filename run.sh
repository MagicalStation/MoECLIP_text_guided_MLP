#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
frequency_cache="${FREQUENCY_CACHE:-$PWD/cache/frequency_views}"
epochs="${EPOCHS:-20}"
seed="${SEED:-111}"
train_batch="${TRAIN_BATCH_SIZE:-2}"
test_batch="${TEST_BATCH_SIZE:-8}"
three_cache="${THREEBAND_CACHE:-$PWD/cache/threeband_005_010}"
experts=2
route=(--dynamic_text --routing_type text_mlp --router_hidden_dim 256)
balance="${BALANCE_LOSS_LAMBDA:-0.0}"
case "${1:-}" in
 check) sha256sum -c weight.sha256; python check_data.py; python tests/check_text_router.py; exit ;;
 cache) python tools/cache_frequency_features.py --output "$frequency_cache" --batch-size 2; exit ;;
 cache3) python tools/cache_fourband_features.py --three-band --output "$three_cache" --batch-size 2; exit ;;
 S1|S2)
    weight=0
    balance=0
    experts=3
    if [[ "$1" == S2 ]]; then experts=4; fi
    route=(--routing_type attention --frequency_setting "$1")
    if [[ -n "${FOURBAND_CACHE:-}" ]]; then
        [[ -z "${THREEBAND_CACHE:-}" ]] || { echo 'Choose native or joined cache, not both' >&2; exit 2; }
        route+=(--fourband_cache "$FOURBAND_CACHE")
    else
        frequency_cache="$three_cache"
    fi
    ;;
 T7-A) exec bash t7a/run.sh ;;
 T4) weight=0 ;;
 T2) weight=0 ;;
 T3) weight=0.1 ;;
 *) echo 'Usage: bash run.sh check|cache|cache3|S1|S2|T2|T3|T4|T7-A'; exit 2 ;;
esac
for value in "$epochs" "$train_batch" "$test_batch"; do
    [[ "$value" =~ ^[1-9][0-9]*$ ]] || { echo "Invalid positive integer $value" >&2; exit 2; }
done
save_root="$PWD/ckpt/${1}_seed${seed}_$(date +%Y%m%d_%H%M%S)_${SLURM_JOB_ID:-$$}"
model_args=("${route[@]}" --frequency_cache "$frequency_cache" --attention_mass_threshold 1.0 --model_name ViT-L-14-336 --img_size 518
    --moe_r 8 --moe_lora_alpha 16 --moe_num_experts "$experts" --moe_top_k "$experts"
    --moe_layers 5,11,17,23 --image_adapt_weight 0.1
    --seg_proj_sharing_strategy shared --seed "$seed")

if [[ "$1" == T4 ]]; then model_args+=(--direct_beta); fi
source_dataset=VisA
target_dataset=MVTec
save_path="$save_root/train_${source_dataset}_test_${target_dataset}"
mkdir -p "$save_path"
# Fresh directory: do not accidentally resume an earlier partial run.
test ! -e "$save_path/moe_last.pth"
printf 'TRAIN_START %s -> %s %s\n' "$source_dataset" "$target_dataset" "$(date -Iseconds)"
python -u train.py --semantic_weight "$weight" --train_lora_a "${model_args[@]}" \
    --dataset "$source_dataset" --training_mode full_shot \
    --image_batch_size "$train_batch" --epoch "$epochs" --lr 0.00005 \
    --balance_loss_lambda "$balance" --etf_loss_lambda 0.0 \
    --save_path "$save_path"
for ((epoch=1; epoch<=epochs; epoch++)); do
    test -s "$save_path/moe_epoch_${epoch}.pth"
done
printf 'TEST_START %s -> %s %s\n' "$source_dataset" "$target_dataset" "$(date -Iseconds)"
python -u test.py "${model_args[@]}" \
    --dataset "$target_dataset" --batch_size "$test_batch" \
    --save_path "$save_path"
completed=$(grep -c 'final results:' "$save_path/test.log" || true)
[[ "$completed" -eq "$epochs" ]] || { printf 'Expected %s checkpoint evaluations, got %s\n' "$epochs" "$completed" >&2; exit 1; }
