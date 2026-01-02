#!/bin/bash
# scripts/download_assets.sh

set -e
echo ">>> Downloading assets..."

# 1. 下载依赖库
mkdir -p assets/libraries
pip download unsloth transformers==4.56.2 -d assets/libraries

# 2. 下载模型
mkdir -p assets/models

MODELS=(
    "unsloth/phi-4-unsloth-bnb-4bit"
    "unsloth/Qwen3-14B-unsloth-bnb-4bit"
    "unsloth/Qwen3-8B-unsloth-bnb-4bit"
    "unsloth/Qwen2.5-7B-Instruct-bnb-4bit"
)

for model in "${MODELS[@]}"; do
    huggingface-cli download "$model" --local-dir "assets/models/$(basename "$model")"
done

echo ">>> Done. Upload 'assets' to Kaggle."
