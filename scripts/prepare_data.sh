#!/usr/bin/env bash
# 数据准备脚本：把主线项目已处理好的 GSM8K 数据软链接到本项目 data/ 目录下，
# 不重复拷贝/转换数据（大纲.md 1.3 节「与主线项目的资产复用」）。
#
# 用法：
#   bash scripts/prepare_data.sh [主线项目 train/ 目录路径]
# 默认假设 litgpt-grpo/ 和 train/ 是同级目录（即都在 oyyx/ 下）。

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

MAIN_TRAIN_DIR_RAW="${1:-${PROJECT_ROOT}/../train}"

if [ ! -d "${MAIN_TRAIN_DIR_RAW}" ]; then
  echo "错误：找不到主线项目 train/ 目录：${MAIN_TRAIN_DIR_RAW}" >&2
  echo "用法：bash scripts/prepare_data.sh <主线项目 train/ 目录路径>" >&2
  exit 1
fi

# 转成绝对路径，避免软链接目标被解析成相对于 data/ 目录的错误路径
MAIN_TRAIN_DIR="$(cd "${MAIN_TRAIN_DIR_RAW}" && pwd)"

GSM8K_DIR="${MAIN_TRAIN_DIR}/data/processed/gsm8k"
if [ ! -f "${GSM8K_DIR}/train.parquet" ]; then
  echo "错误：找不到 ${GSM8K_DIR}/train.parquet，请确认主线项目已完成数据预处理" >&2
  exit 1
fi

DATA_DIR="${PROJECT_ROOT}/data"
mkdir -p "${DATA_DIR}"

echo "软链接 GSM8K 训练/测试数据到 ${DATA_DIR} ..."
ln -sfn "${GSM8K_DIR}/train.parquet" "${DATA_DIR}/gsm8k_train.parquet"
ln -sfn "${GSM8K_DIR}/test.parquet" "${DATA_DIR}/gsm8k_test.parquet"

echo "完成。数据文件："
ls -la "${DATA_DIR}"

echo ""
echo "v0 POC 阶段建议先用小规模子集验证训练循环（大纲.md 第3节）："
echo "  python -c \"import pandas as pd; df = pd.read_parquet('${DATA_DIR}/gsm8k_train.parquet'); df.sample(200, random_state=0).to_parquet('${DATA_DIR}/gsm8k_train_poc.parquet')\""
