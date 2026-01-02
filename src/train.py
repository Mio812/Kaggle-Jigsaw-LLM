import os
import sys
import math
import random
import json
import argparse
from dataclasses import dataclass
from typing import List, Dict, Tuple
from datetime import datetime
import re

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

import torch
from torch.utils.data import Dataset as TorchDataset
from datasets import Dataset as HFDataset

from unsloth import FastLanguageModel
from trl import SFTTrainer, SFTConfig
from peft import LoraConfig
from unsloth.chat_templates import train_on_responses_only

# =====================================================================
# 工具函数与配置
# =====================================================================

def seed_torch(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True

def init_logger(log_file='train.log'):
    from logging import getLogger, INFO, FileHandler, Formatter, StreamHandler
    logger = getLogger(__name__)
    logger.setLevel(INFO)
    handler1 = StreamHandler()
    handler2 = FileHandler(filename=log_file)
    formatter = Formatter("%(message)s")
    handler1.setFormatter(formatter)
    handler2.setFormatter(formatter)
    logger.addHandler(handler1)
    logger.addHandler(handler2)
    logger.propagate = False
    return logger

IS_KAGGLE_ENV = sum(['KAGGLE' in k for k in os.environ]) > 0
suffix = datetime.now().strftime("%Y%m%d%H%M%S")[-10:]

MODEL_CONFIGS = {
    'phi4': {
        'name': 'Phi-4 14B', 'model_id': '01',
        'base_model_path': 'phi4-14b/phi-4-unsloth-bnb-4bit',
        'seed': 204, 'lora_r': 16, 'lora_alpha': 32, 'lora_dropout': 0.05,
        'per_device_train_batch_size': 4, 'gradient_accumulation_steps': 4,
    },
    'qwen3-14b': {
        'name': 'Qwen3-14B', 'model_id': '02',
        'base_model_path': 'qwen3-14b/qwen3-14b-unsloth-bnb-4bit',
        'seed': 100, 'lora_r': 32, 'lora_alpha': 64, 'lora_dropout': 0.0,
        'per_device_train_batch_size': 4, 'gradient_accumulation_steps': 4,
    },
    'qwen3-8b': {
        'name': 'Qwen3-8B', 'model_id': '03',
        'base_model_path': 'qwen3-8b/qwen3-8b-unsloth-bnb-4bit',
        'seed': 150, 'lora_r': 32, 'lora_alpha': 64, 'lora_dropout': 0.0,
        'per_device_train_batch_size': 8, 'gradient_accumulation_steps': 2,
    },
    'qwen2.5-7b': {
        'name': 'Qwen2.5-7B', 'model_id': '04',
        'base_model_path': 'qwen25-7b/qwen25-7b-instruct-bnb-4bit',
        'seed': 252, 'lora_r': 16, 'lora_alpha': 32, 'lora_dropout': 0.0,
        'per_device_train_batch_size': 8, 'gradient_accumulation_steps': 2,
    },
}

class CFG:
    input_dir = "./input" if not IS_KAGGLE_ENV else "/kaggle/input"
    comp_dir = f"{input_dir}/jigsaw-agile-community-rules"
    output_dir = f"./output/train_{suffix}" if not IS_KAGGLE_ENV else "/kaggle/working"
    
    max_seq_len = 256
    lr = 2e-4
    epochs = 1
    eval_strategy = "epoch"
    save_strategy = "epoch"
    val_ratio = 0.0
    fp16 = True
    bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
    
    do_train = True
    do_predict = True
    
    prompt_variants = [
        "You are given a Reddit comment and a moderation rule. Classify if the comment violates the rule. Only respond Yes/No.",
        "Given a Reddit comment and a specific rule from the subreddit, decide if the comment breaks the rule. Only answer Yes or No.",
        "Decide if the Reddit comment violates the rule. Reply strictly with Yes or No.",
    ]
    pid = 2
    dd_method = "no_subreddit"
    judge_words = "Violation:"
    positive, negative = "Yes", "No"
    max_upsample_ratio = 2.0
    
    @classmethod
    def update_from_model_config(cls, model_key: str):
        config = MODEL_CONFIGS[model_key]
        cls.model_name = config['name']
        cls.model_id = config['model_id']
        cls.base_model_path = f"{cls.input_dir}/{config['base_model_path']}"
        cls.seed = config['seed']
        cls.lora_r = config['lora_r']
        cls.lora_alpha = config['lora_alpha']
        cls.lora_dropout = config['lora_dropout']
        cls.per_device_train_batch_size = config['per_device_train_batch_size']
        cls.gradient_accumulation_steps = config['gradient_accumulation_steps']

# =====================================================================
# 数据处理
# =====================================================================

def load_and_expand() -> Tuple[pd.DataFrame, pd.DataFrame]:
    train_dataset = pd.read_csv(f"{CFG.comp_dir}/train.csv")
    test_dataset = pd.read_csv(f"{CFG.comp_dir}/test.csv")
    
    # 提取示例数据进行扩充
    merged = [train_dataset[["body", "rule", "subreddit", "rule_violation"]]]
    for v_type, label in [("positive", 1), ("negative", 0)]:
        for i in [1, 2]:
            sub = test_dataset[["rule", "subreddit"]].copy()
            sub["body"] = test_dataset[f"{v_type}_example_{i}"]
            sub["rule_violation"] = label
            merged.append(sub)
    
    df = pd.concat(merged, axis=0, ignore_index=True)
    df = df.dropna(subset=["body"]).assign(
        body=lambda x: x["body"].astype(str),
        rule=lambda x: x["rule"].fillna("").astype(str),
        subreddit=lambda x: x["subreddit"].fillna("").astype(str),
        rule_violation=lambda x: x["rule_violation"].fillna(0).astype(int)
    )
    
    # 冲突标签处理（少数服从多数）
    df["_b"], df["_r"] = df["body"].str.strip(), df["rule"].str.strip()
    stats = df.groupby(["_b", "_r"])["rule_violation"].agg(["mean", "count"]).reset_index()
    stats["majority"] = (stats["mean"] >= 0.5).astype(int)
    df = df.merge(stats[["_b", "_r", "majority"]], on=["_b", "_r"], how="left")
    df["rule_violation"] = df["majority"]
    
    # 去重
    dd_cols = ["_b", "_r", "rule_violation"] if CFG.dd_method == "no_subreddit" else ["_b", "_r", "subreddit", "rule_violation"]
    df = df.drop_duplicates(subset=dd_cols).drop(columns=["_b", "_r", "majority"])
    
    # 按规则平衡上采样
    target_max = int(df["rule"].value_counts().max() * CFG.max_upsample_ratio)
    upsampled = [g.sample(n=max(len(g), target_max), replace=True, random_state=CFG.seed) for _, g in df.groupby("rule")]
    df = pd.concat(upsampled).sample(frac=1, random_state=CFG.seed).reset_index(drop=True)
    df["label_str"] = df["rule_violation"].map({0: CFG.negative, 1: CFG.positive})
    
    return df, test_dataset

def build_hf_dataset(df: pd.DataFrame, tokenizer, system_prompt: str):
    conversations = []
    for _, row in df.iterrows():
        conversations.append([
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Rule: {row['rule']}\nComment: {row['body']}"},
            {"role": "assistant", "content": row["label_str"]},
        ])
    
    ds = HFDataset.from_dict({"conversations": conversations})
    return ds.map(lambda x: {"text": tokenizer.apply_chat_template(x["conversations"], tokenize=False)})

# =====================================================================
# 训练与推理核心
# =====================================================================

def train_one_system_prompt(train_df, val_df, system_prompt, LOGGER):
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=CFG.base_model_path, max_seq_length=CFG.max_seq_len, load_in_4bit=True
    )
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token
    
    model = FastLanguageModel.get_peft_model(
        model, r=CFG.lora_r, lora_alpha=CFG.lora_alpha, lora_dropout=CFG.lora_dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )
    
    trainer = SFTTrainer(
        model=model, tokenizer=tokenizer,
        train_dataset=build_hf_dataset(train_df, tokenizer, system_prompt),
        eval_dataset=build_hf_dataset(val_df, tokenizer, system_prompt) if len(val_df) > 0 else None,
        args=SFTConfig(
            output_dir=CFG.output_dir, per_device_train_batch_size=CFG.per_device_train_batch_size,
            gradient_accumulation_steps=CFG.gradient_accumulation_steps, num_train_epochs=CFG.epochs,
            learning_rate=CFG.lr, bf16=CFG.bf16, fp16=CFG.fp16 and not CFG.bf16,
            optim="paged_adamw_8bit", lr_scheduler_type="cosine", weight_decay=0.01,
            max_seq_length=CFG.max_seq_len, dataset_text_field="text",
            save_strategy=CFG.save_strategy, eval_strategy=CFG.eval_strategy if len(val_df) > 0 else "no",
        ),
    )
    trainer = train_on_responses_only(
        trainer, instruction_part="<|start_header_id|>user<|end_header_id|>",
        response_part="<|start_header_id|>assistant<|end_header_id|>"
    )
    
    if CFG.do_train: trainer.train()
    return model, tokenizer

def yes_prob_from_next_token_logits(df, tokenizer, model, system_prompt):
    model.eval()
    yes_id = tokenizer.encode("Yes", add_special_tokens=False)[0]
    no_id = tokenizer.encode("No", add_special_tokens=False)[0]
    
    texts = []
    for _, row in df.iterrows():
        texts.append(tokenizer.apply_chat_template([
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Rule: {row['rule']}\nComment: {row['body']}"}
        ], tokenize=False, add_generation_prompt=True))
    
    probs = []
    bs = CFG.per_device_train_batch_size
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            inputs = tokenizer(texts[i:i+bs], return_tensors="pt", padding=True, truncation=True, max_length=CFG.max_seq_len).to(model.device)
            logits = model(**inputs).logits
            last_logits = logits[range(len(inputs.input_ids)), inputs.attention_mask.sum(1)-1, :]
            
            p = torch.softmax(last_logits[:, [yes_id, no_id]], dim=-1)[:, 0]
            probs.extend(p.cpu().numpy())
    return np.array(probs)

# =====================================================================
# 主逻辑
# =====================================================================

def train_single_model(model_key):
    CFG.update_from_model_config(model_key)
    os.makedirs(CFG.output_dir, exist_ok=True)
    seed_torch(CFG.seed)
    LOGGER = init_logger(f"{CFG.output_dir}/{model_key}_train.log")
    
    train_df, test_df = load_and_expand()
    model, tokenizer = train_one_system_prompt(train_df, pd.DataFrame(), CFG.prompt_variants[CFG.pid], LOGGER)
    
    if CFG.do_predict:
        probs = yes_prob_from_next_token_logits(test_df, tokenizer, model, CFG.prompt_variants[CFG.pid])
        out_f = f"{CFG.output_dir}/submission{CFG.model_id}.csv"
        pd.DataFrame({"row_id": test_df["row_id"], "rule_violation": probs}).to_csv(out_f, index=False)
        return out_f

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='all', choices=['phi4', 'qwen3-14b', 'qwen3-8b', 'qwen2.5-7b', 'all'])
    parser.add_argument('--ensemble-only', action='store_true')
    args = parser.parse_args()

    if args.ensemble_only:
        files = [f"{CFG.output_dir}/submission0{i}.csv" for i in range(1, 5)]
        dfs = [pd.read_csv(f) for f in files if os.path.exists(f)]
        ens = pd.DataFrame({"row_id": dfs[0]["row_id"], "rule_violation": np.mean([d["rule_violation"] for d in dfs], axis=0)})
        ens.to_csv(f"{CFG.output_dir}/submission.csv", index=False)
    elif args.model == 'all':
        outputs = [train_single_model(k) for k in ['phi4', 'qwen3-14b', 'qwen3-8b', 'qwen2.5-7b']]
        dfs = [pd.read_csv(f) for f in outputs]
        pd.DataFrame({"row_id": dfs[0]["row_id"], "rule_violation": np.mean([d["rule_violation"] for d in dfs], axis=0)}).to_csv(f"{CFG.output_dir}/submission.csv", index=False)
    else:
        train_single_model(args.model)

if __name__ == "__main__":
    main()
