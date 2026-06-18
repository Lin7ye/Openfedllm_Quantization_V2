"""
FedQAT-Math V2: Centralized SFT with GADBA + VAFA + AQC.

This script implements the refactored V2 pipeline:
1. GADBA: Gradient-Aware Dynamic Bit Allocation (LoRA-only)
2. VAFA: Variance-Aware Federated Aggregation
3. AQC: Adaptive Quantization Curriculum

Ablation configs (set via --v2_ablation):
  A0: Full Precision LoRA (no QAT)
  A1: Static 8-bit
  A2: Static 4-bit
  A3: GADBA only
  A4: VAFA only
  A5: AQC only
  A6: GADBA + VAFA
  A7: GADBA + VAFA + AQC (full V2)
"""

import copy
import os
import json
import math
import torch
from tqdm import tqdm
import numpy as np

from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, TrainerCallback
from trl import SFTTrainer, DataCollatorForCompletionOnlyLM
from peft import get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict, LoraConfig, TaskType

from federated_learning.qat_utils_v2 import (
    GADBA, VAFA, AQC,
    apply_qat_to_model, remove_qat_from_model, compute_model_quantization_noise,
)
from utils import *
from federated_learning import get_clients_this_round, split_dataset, get_dataset_this_round


class GradientCaptureCallback(TrainerCallback):
    """Captures gradient Frobenius norms after backward pass, before optimizer step."""

    def __init__(self):
        self.grad_norms = {}  # {param_name: ||grad||_F^2}

    def on_substep_end(self, args, state, control, model=None, **kwargs):
        """Called after backward, before optimizer step. Gradients are available."""
        if model is None:
            return
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if 'lora_A' in name or 'lora_B' in name:
                if param.grad is not None:
                    self.grad_norms[name] = param.grad.data.float().norm().item() ** 2


def cosine_learning_rate(round_idx, total_rounds, base_lr, min_lr=1e-6):
    return min_lr + 0.5 * (base_lr - min_lr) * (1 + math.cos(math.pi * round_idx / total_rounds))


# ===== Parse args manually (avoids config.py conflicts with V1) =====
import sys
import argparse

parser = argparse.ArgumentParser()
# Model
parser.add_argument('--model_name_or_path', type=str, default='/home/lingqing/tan/Qwen2.5-Math-7B')
parser.add_argument('--local_data_dir', type=str, default='data/')
parser.add_argument('--dataset_sample', type=int, default=10000)
parser.add_argument('--seq_length', type=int, default=8192)
parser.add_argument('--learning_rate', type=float, default=2e-5)
parser.add_argument('--batch_size', type=int, default=1)
parser.add_argument('--gradient_accumulation_steps', type=int, default=16)
parser.add_argument('--max_steps', type=int, default=3)
parser.add_argument('--peft_lora_r', type=int, default=8)
parser.add_argument('--peft_lora_alpha', type=int, default=16)
parser.add_argument('--seed', type=int, default=2025)
parser.add_argument('--template', type=str, default='alpaca')
parser.add_argument('--output_dir', type=str, default='output/phase2_v2')
# FL
parser.add_argument('--fed_alg', type=str, default='fedavg')
parser.add_argument('--num_rounds', type=int, default=100)
parser.add_argument('--num_clients', type=int, default=4)
parser.add_argument('--sample_clients', type=int, default=4)
parser.add_argument('--split_strategy', type=str, default='dirichlet_alpha=0.5')
parser.add_argument('--save_model_freq', type=int, default=50)
# V2 ablation
parser.add_argument('--v2_ablation', type=str, default='A7',
                    choices=['A0','A1','A2','A3','A4','A5','A6','A7'],
                    help='Ablation config')
parser.add_argument('--v2_gadba_ema', type=float, default=0.9)
parser.add_argument('--v2_vafa_tau', type=float, default=1.0)
parser.add_argument('--v2_vafa_wmin', type=float, default=0.05)
parser.add_argument('--v2_aqc_ema', type=float, default=0.9)
parser.add_argument('--v2_aqc_bmin', type=int, default=4)
parser.add_argument('--v2_aqc_bmax', type=int, default=8)

args = parser.parse_args()

# ===== Ablation config flags =====
ABLATION = args.v2_ablation
USE_QAT = ABLATION not in ['A0']
USE_GADBA = ABLATION in ['A3', 'A6', 'A7']
USE_VAFA = ABLATION in ['A4', 'A6', 'A7']
USE_AQC = ABLATION in ['A5', 'A7']
STATIC_BITS = None
if ABLATION == 'A1':
    STATIC_BITS = 8
elif ABLATION == 'A2':
    STATIC_BITS = 4

print(f"[V2] Ablation: {ABLATION}")
print(f"[V2] GADBA={USE_GADBA}, VAFA={USE_VAFA}, AQC={USE_AQC}, Static={STATIC_BITS}")

# ===== Setup =====
os.makedirs(args.output_dir, exist_ok=True)
with open(os.path.join(args.output_dir, 'v2_config.json'), 'w') as f:
    json.dump(vars(args), f, indent=2)

# ===== Model =====
peft_config = LoraConfig(
    r=args.peft_lora_r, lora_alpha=args.peft_lora_alpha, lora_dropout=0.05,
    bias='none', task_type=TaskType.CAUSAL_LM,
    target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'],
)

model = AutoModelForCausalLM.from_pretrained(
    args.model_name_or_path, device_map='auto', torch_dtype=torch.bfloat16,
    trust_remote_code=False)
model = get_peft_model(model, peft_config)
model.print_trainable_parameters()
model.config.use_cache = False
model.enable_input_require_grads()

tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, use_fast=False, padding_side='right')
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.unk_token

formatting_prompts_func, response_template = get_formatting_prompts_func(args.template, tokenizer.eos_token)
response_template_ids = tokenizer.encode(response_template, add_special_tokens=False)[2:]
data_collator = DataCollatorForCompletionOnlyLM(response_template_ids, tokenizer=tokenizer)

# ===== Dataset =====
dataset = get_dataset('state_tactic_pairs', args.local_data_dir)
dataset = process_sft_dataset('state_tactic_pairs', dataset, args.dataset_sample)
dataset = dataset.rename_column('tactic', 'labels')
split = dataset.train_test_split(test_size=0.01, seed=42)
train_dataset = split['train']
eval_dataset = split['test']
local_datasets = split_dataset(
    argparse.Namespace(
        fed_alg=args.fed_alg, num_clients=args.num_clients,
        sample_clients=args.sample_clients, split_strategy=args.split_strategy,
        num_poisoned_clients=0), args, train_dataset)
sample_num_list = [len(local_datasets[i]) for i in range(args.num_clients)]

# ===== Eval dataset =====
def preprocess_eval(example):
    batch = {'instruction': [example['instruction']], 'response': [example['response']]}
    texts = formatting_prompts_func(batch)
    tokens = tokenizer(texts[0], truncation=True, max_length=args.seq_length, padding='max_length')
    tokens['labels'] = tokens['input_ids'].copy()
    return tokens

eval_processed = eval_dataset.map(preprocess_eval, batched=False, remove_columns=eval_dataset.column_names)

# ===== V2 modules =====
gadba = GADBA(ema_decay=args.v2_gadba_ema) if USE_GADBA else None
vafa = VAFA(tau=args.v2_vafa_tau, w_min=args.v2_vafa_wmin) if USE_VAFA else None
aqc = AQC(ema_decay=args.v2_aqc_ema, b_min=args.v2_aqc_bmin, b_max=args.v2_aqc_bmax) if USE_AQC else None

# Initialize GADBA
if gadba:
    gadba.initialize_from_model(model)

# ===== FL state =====
init_dict = copy.deepcopy(get_peft_model_state_dict(model))
global_dict = copy.deepcopy(init_dict)
local_dict_list = [copy.deepcopy(init_dict) for _ in range(args.num_clients)]

# ===== Metrics logging =====
metrics_log = []

# ===== Training loop =====
print(f"\n{'='*70}")
print(f"FedQAT-Math V2 | Ablation={ABLATION} | Rounds={args.num_rounds} | Clients={args.num_clients}")
print(f"GADBA={USE_GADBA} | VAFA={USE_VAFA} | AQC={USE_AQC}")
print(f"{'='*70}\n")

for round_idx in tqdm(range(args.num_rounds + 1)):
    clients_this_round = get_clients_this_round(
        argparse.Namespace(fed_alg=args.fed_alg, num_clients=args.num_clients,
                          sample_clients=args.sample_clients), round_idx)

    new_lr = cosine_learning_rate(round_idx, args.num_rounds, args.learning_rate)
    training_args = TrainingArguments(
        output_dir=args.output_dir, per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=new_lr, logging_steps=1, max_steps=args.max_steps,
        report_to='none', save_steps=999999, gradient_checkpointing=True,
        lr_scheduler_type='constant', disable_tqdm=True)

    # === Step 1: GADBA bit allocation ===
    round_bit_allocation = {}
    if USE_GADBA and gadba:
        sensitivities = gadba.compute_sensitivity()
        round_bit_allocation = gadba.allocate_bits(sensitivities)

        # AQC modifies allocation
        if USE_AQC and aqc:
            target_bw = aqc.get_target_bitwidth()
            round_bit_allocation = aqc.modify_allocation(round_bit_allocation, target_bw)

    elif STATIC_BITS is not None:
        # Static quantization for baselines A1/A2
        for name, param in model.named_parameters():
            if param.requires_grad and ('lora_A' in name or 'lora_B' in name):
                round_bit_allocation[name] = STATIC_BITS

    # === Step 2: Local training on each client ===
    client_bitwidths = {}

    for client in clients_this_round:
        set_peft_model_state_dict(model, global_dict)

        # Refresh weight norms and gradient tracking after state dict replacement
        if gadba:
            gadba.refresh_weight_norms(model)
        if aqc:
            aqc.refresh(model)

        sub_dataset = get_dataset_this_round(local_datasets[client], round_idx,
            argparse.Namespace(fed_alg=args.fed_alg, split_strategy=args.split_strategy,
                              num_poisoned_clients=0), args)

        # Apply QAT
        if round_bit_allocation:
            apply_qat_to_model(model, round_bit_allocation,
                              target_modules=['q_proj','k_proj','v_proj','o_proj',
                                            'gate_proj','up_proj','down_proj',
                                            'lora_A','lora_B','lora_A.default','lora_B.default'])

        trainer = SFTTrainer(
            model=model, tokenizer=tokenizer, args=training_args,
            max_seq_length=args.seq_length, train_dataset=sub_dataset,
            formatting_func=formatting_prompts_func, data_collator=data_collator)

        # Add gradient capture callback
        grad_callback = GradientCaptureCallback()
        trainer.add_callback(grad_callback)

        trainer.train()

        # Collect gradient stats from callback (captured during backward pass)
        if gadba and grad_callback.grad_norms:
            gadba.update_gradient_stats_from_callback(grad_callback.grad_norms)
            # Initialize GADBA weight norms on first training step
            if not gadba.initialized:
                gadba.initialize_from_model(model)
        if aqc and grad_callback.grad_norms:
            total_norm = math.sqrt(sum(grad_callback.grad_norms.values()))
            aqc.ema_gradient_norm = total_norm
            if aqc.initial_gradient_norm == 0.0:
                aqc.initial_gradient_norm = total_norm
            aqc.initialized = True

        # Remove QAT
        if round_bit_allocation:
            remove_qat_from_model(model)

        local_dict_list[client] = copy.deepcopy(get_peft_model_state_dict(model))

        # Compute client average bitwidth
        if round_bit_allocation:
            bits = [round_bit_allocation.get(n, 32) for n in round_bit_allocation]
            client_bitwidths[client] = sum(bits) / len(bits)
        else:
            client_bitwidths[client] = 32.0

    # === Step 3: Aggregation ===
    if USE_VAFA and vafa:
        sample_counts = {c: sample_num_list[c] for c in clients_this_round}
        avg_bitwidths = {c: client_bitwidths.get(c, 32.0) for c in clients_this_round}
        weights = vafa.compute_weights(sample_counts, avg_bitwidths)
        global_dict = vafa.aggregate(global_dict, local_dict_list, weights)
    else:
        # Standard FedAvg
        sample_this_round = sum(sample_num_list[c] for c in clients_this_round)
        for key in global_dict:
            global_dict[key] = sum(
                local_dict_list[c][key] * sample_num_list[c] / sample_this_round
                for c in clients_this_round)

    # === Step 4: Log metrics ===
    avg_bits = sum(client_bitwidths.values()) / len(client_bitwidths) if client_bitwidths else 32.0
    total_comm_bytes = sum(
        20_185_088 * client_bitwidths.get(c, 32) / 8 for c in clients_this_round)

    round_metrics = {
        'round': round_idx,
        'avg_bitwidth': avg_bits,
        'communication_bytes': total_comm_bytes,
    }

    if USE_VAFA and vafa:
        round_metrics['client_weights'] = {str(k): v for k, v in weights.items()}

    if gadba:
        sens = gadba.compute_sensitivity()
        round_metrics['num_sensitivity_tracked'] = len(sens)

    if aqc:
        round_metrics['aqc_target_bitwidth'] = aqc.get_target_bitwidth()
        round_metrics['aqc_ema_gradient_norm'] = aqc.ema_gradient_norm

    metrics_log.append(round_metrics)

    if round_idx % 10 == 0:
        print(f"  Round {round_idx}: avg_bits={avg_bits:.2f}, "
              f"comm={total_comm_bytes/1024**2:.1f}MB")

    # Save model
    if round_idx % args.save_model_freq == 0 and round_idx > 0:
        trainer.save_model(os.path.join(args.output_dir, f'checkpoint-{round_idx}'))

# ===== Save metrics =====
with open(os.path.join(args.output_dir, 'v2_metrics.json'), 'w') as f:
    json.dump(metrics_log, f, indent=2)

print(f"\n[DONE] Metrics saved to {args.output_dir}/v2_metrics.json")
print(f"[DONE] Ablation={ABLATION} completed!")
