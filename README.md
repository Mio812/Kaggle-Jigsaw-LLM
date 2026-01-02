# Jigsaw - Agile Community Rules Classification

![Python](https://img.shields.io/badge/Python-3.10-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red)
![Transformers](https://img.shields.io/badge/HuggingFace-Transformers-yellow)
![License](https://img.shields.io/badge/License-MIT-green)

> **Kaggle Competition Solution (AUC: 0.929)**
> Detecting rule violations in Reddit comments using Large Language Models (LLMs) with LoRA fine-tuning and 4-bit quantization.

## Overview

This project provides a comprehensive solution for the [Jigsaw Agile Community Rules Classification](https://www.kaggle.com/competitions/jigsaw-agile-community-rules) challenge. The goal is to classify whether a comment violates a specific subreddit rule, requiring the model to generalize to **unseen rules** (Zero-shot/Few-shot scenario).

Instead of traditional BERT-based classification, this solution leverages the semantic understanding capabilities of **LLMs (Qwen2.5 & Phi-4)**.

## Key Features

*   **LLM Fine-tuning**: Efficiently fine-tuned 14B-parameter models on consumer GPUs using **LoRA (Low-Rank Adaptation)** and **4-bit Quantization (QLoRA)**.
*   **Novel Inference Strategy**: Implemented **Next-token Logits Extraction** (checking probability of "Yes"/"No" tokens) instead of unstable text generation. This directly optimizes the AUC metric.
*   **Engineering Excellence**: Refactored experimental notebooks into modular **Python scripts** (`src/train.py`) supporting CLI arguments for automated pipelines.
*   **Offline Deployment**: Designed an automated asset preparation pipeline to support air-gapped (offline) inference environments required by Kaggle.

## Project Structure

```text
.
├── src/
│   └── train.py            # Main training & inference script (Modularized)
├── scripts/
│   └── download_assets.sh  # Script to download models & libs for offline usage
├── notebook/
│   └── 4-llms-ensemble.ipynb  # Original experimental analysis & EDA
├── requirements.txt        # Python dependencies
└── README.md               # Project documentation
