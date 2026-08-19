#!/usr/bin/env bash
# 启动 GRPO 训练。
#
# 用法：
#   bash scripts/run_grpo.sh [config 文件路径，默认 configs/gsm8k_qwen3_0.6b.yaml]
#
# 前置条件：
#   1. 已执行 `bash scripts/prepare_data.sh` 准备好训练数据
#   2. 已安装 [train] extra 依赖：pip install -e ".[train]"
#   3. config 文件里的 checkpoint_dir 指向一个有效的 litgpt checkpoint 目录
#      （需包含 lit_model.pth / model_config.yaml / tokenizer 文件，
#       见 大纲.md 关键决策：直接加载主线 SFT 冷启动权重）
#
# 多卡说明：
#   当 config 文件里 devices > 1 时，脚本自动切换为 torchrun --nproc_per_node=<devices>
#   启动 DDP 训练（不用 FSDP，详见 grpo.py 注释）。
#   devices=1 时退回到普通 python 单进程启动（无需 torchrun）。

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

CONFIG_PATH="${1:-${PROJECT_ROOT}/configs/gsm8k_qwen3_0.6b.yaml}"

if [ ! -f "${CONFIG_PATH}" ]; then
  echo "错误：找不到配置文件：${CONFIG_PATH}" >&2
  exit 1
fi

# 从 yaml 里读取 devices 字段（纯 shell awk 解析，不依赖 python/yq）
# 支持格式：`devices: 8` 或 `devices: "8"` 或 `devices: auto`
# 若解析失败或值非纯数字，则退回到 1
DEVICES=$(awk '/^devices:/ { gsub(/[^0-9]/, "", $2); print ($2+0 > 0) ? $2+0 : 1 }' "${CONFIG_PATH}")
DEVICES="${DEVICES:-1}"

echo "使用配置文件启动 GRPO 训练：${CONFIG_PATH}"
echo "设备数量：${DEVICES}"
cd "${PROJECT_ROOT}"

if [ "${DEVICES}" -gt 1 ]; then
  echo "多卡 DDP 模式：torchrun --nproc_per_node=${DEVICES}"
  torchrun \
    --nproc_per_node="${DEVICES}" \
    --master_addr="127.0.0.1" \
    --master_port="29500" \
    -m litgpt_grpo.grpo --config "${CONFIG_PATH}"
else
  echo "单卡模式：python -m litgpt_grpo.grpo"
  python -m litgpt_grpo.grpo --config "${CONFIG_PATH}"
fi
