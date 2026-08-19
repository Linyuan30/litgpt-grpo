#!/usr/bin/env bash
# 把 litgpt-grpo 训练产出的 lit_model.pth 转成 HuggingFace 格式，
# 然后用主线评估脚本跑 GSM8K/MATH pass@k 评估。
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LITGPT_ROOT="/home/hadoop-risk-control-algo/dolphinfs_ssd_hadoop-risk-control-algo/oyyx/litgpt"
TRAIN_ROOT="/home/hadoop-risk-control-algo/dolphinfs_ssd_hadoop-risk-control-algo/oyyx/train"

CKPT_SRC="${REPO_ROOT}/checkpoints/sft_coldstart_qwen3-0.6b-instruct"   # 含 model_config.yaml + tokenizer
LIT_CKPT="${REPO_ROOT}/out/grpo/gsm8k_qwen3_0.6b_instruct/final"        # 含 lit_model.pth
HF_CKPT="${REPO_ROOT}/out/grpo/gsm8k_qwen3_0.6b_instruct/final_hf"      # 转换目标

# ---- Step 1: 准备转换目录 ----
echo "[1/3] 准备转换目录: ${HF_CKPT}"
mkdir -p "${HF_CKPT}"
# 复制 tokenizer / model_config / generation_config 等（除 lit_model.pth / model.safetensors）
for f in "${CKPT_SRC}"/*; do
    fname="$(basename "$f")"
    if [[ "$fname" != "lit_model.pth" && "$fname" != "model.safetensors" ]]; then
        cp -f "$f" "${HF_CKPT}/"
    fi
done
# 把训练后的 lit_model.pth 复制到转换目录
cp -f "${LIT_CKPT}/lit_model.pth" "${HF_CKPT}/lit_model.pth"

# ---- Step 2: lit → HuggingFace 格式转换 ----
echo "[2/3] 转换 lit_model.pth → HuggingFace safetensors..."
PYTHONPATH="${LITGPT_ROOT}" python -c "
from pathlib import Path
from litgpt.scripts.convert_lit_checkpoint import convert_lit_checkpoint
convert_lit_checkpoint(
    checkpoint_dir=Path('${HF_CKPT}'),
    output_dir=Path('${HF_CKPT}'),
)
print('转换完成')
"

# ---- Step 3: 评估 ----
echo "[3/3] 开始评估 GSM8K + MATH pass@1/4/8..."
cd "${TRAIN_ROOT}"
CUDA_VISIBLE_DEVICES=1 python eval/eval_pass_at_k.py \
    --model_path "${HF_CKPT}" \
    --test_parquet data/processed/gsm8k/test.parquet data/processed/math/test.parquet \
    --k_list 1,4,8 \
    --max_samples 500 \
    --output_path "${REPO_ROOT}/out/grpo/gsm8k_qwen3_0.6b_instruct/eval_result.json"

echo "评估完成，结果保存到: ${REPO_ROOT}/out/grpo/gsm8k_qwen3_0.6b_instruct/eval_result.json"
