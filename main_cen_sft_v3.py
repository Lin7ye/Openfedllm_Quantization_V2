"""
FedQAT-Math V3: Centralized SFT with OBA + BLUE + LQC.

This script implements the optimization-theoretic V3 pipeline:
1. OBA:  Optimal Bit Allocation (Module 1)
2. BLUE: Best Linear Unbiased Estimation aggregation (Module 2)
3. LQC:  Logarithmic Quantization Curriculum (Module 3)

Usage (unbuffered output for tee/logging):
    PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=0 python main_cen_sft_v3.py --v3_ablation B5

Ablation configs (set via --v3_ablation):
  B0: Full Precision LoRA (no QAT, same as A0)
  B1: OBA only   (FedAvg aggregation, fixed avg_bit_budget)
  B2: BLUE only  (fixed uniform bitwidth, no OBA)
  B3: LQC only   (FedAvg aggregation, uniform bitwidth per round)
  B4: OBA + BLUE (no temporal schedule)
  B5: OBA + BLUE + LQC (full V3)
"""

import argparse
import copy
import json
import math
import os
from typing import Dict

import torch
from tqdm import tqdm

from transformers import (
    AutoModelForCausalLM, AutoTokenizer, TrainingArguments, TrainerCallback,
)
from trl import SFTTrainer, DataCollatorForCompletionOnlyLM
from peft import (
    get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict,
    LoraConfig, TaskType,
)

from federated_learning.qat_utils_v3 import (
    OBA, BLUE, LQC, ErrorTracker, ConvergenceLogger,
    apply_qat_to_model, remove_qat_from_model, compute_model_quantization_noise,
    save_layer_sensitivity_csv, save_oba_allocation_csv, save_lqc_schedule_csv,
    save_aggregation_variance_csv,
)
from utils import *
from federated_learning import (
    get_clients_this_round, split_dataset, get_dataset_this_round,
)


# ==============================================================================
# Gradient Capture Callback
# ==============================================================================

class GradientCaptureCallback(TrainerCallback):
    """Captures gradient Frobenius norms after backward, before optimizer step."""

    def __init__(self):
        self.grad_norms = {}  # {param_name: ‖grad‖²_F}
        self.total_grad_norm_sq = 0.0

    def on_substep_end(self, args, state, control, model=None, **kwargs):
        if model is None:
            return
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if 'lora_A' in name or 'lora_B' in name:
                norm_name = name.replace('.original_linear.', '.')
                grad = param.grad
                if grad is not None:
                    self.grad_norms[norm_name] = (
                        grad.data.float().norm().item() ** 2)
                else:
                    self.grad_norms[norm_name] = 0.0
        self.total_grad_norm_sq = sum(self.grad_norms.values())


def cosine_learning_rate(round_idx, total_rounds, base_lr, min_lr=1e-6):
    return min_lr + 0.5 * (base_lr - min_lr) * (
        1 + math.cos(math.pi * round_idx / total_rounds)
    )


# ==============================================================================
# Argument parsing
# ==============================================================================

parser = argparse.ArgumentParser(
    description='FedQAT-Math V3: Optimization-Theoretic Framework')

# -- Model & data --
parser.add_argument('--model_name_or_path', type=str,
                    default='/home/lingqing/tan/Qwen2.5-Math-7B')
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
parser.add_argument('--output_dir', type=str, default='output/phase3_v3')

# -- Federated learning --
parser.add_argument('--fed_alg', type=str, default='fedavg')
parser.add_argument('--num_rounds', type=int, default=100)
parser.add_argument('--num_clients', type=int, default=4)
parser.add_argument('--sample_clients', type=int, default=4)
parser.add_argument('--split_strategy', type=str, default='dirichlet_alpha=0.5')
parser.add_argument('--save_model_freq', type=int, default=50)

# -- V3 ablation --
parser.add_argument('--v3_ablation', type=str, default='B5',
                    choices=['B0', 'B1', 'B2', 'B3', 'B4', 'B5'],
                    help='Ablation config: B0=no QAT, B1=OBA, B2=BLUE, '
                         'B3=LQC, B4=OBA+BLUE, B5=OBA+BLUE+LQC (full V3)')

# -- V3 module hyper-parameters --
parser.add_argument('--v3_avg_bit_budget', type=float, default=6.0,
                    help='Target average bitwidth for OBA communication budget')
parser.add_argument('--v3_oba_ema', type=float, default=0.99,
                    help='EMA decay for OBA sensitivity gradient tracking')
parser.add_argument('--v3_bmin', type=int, default=4,
                    help='Minimum bitwidth')
parser.add_argument('--v3_bmax', type=int, default=8,
                    help='Maximum bitwidth')
parser.add_argument('--v3_local_variance_mode', type=str, default='adaptive',
                    choices=['adaptive', 'constant'],
                    help='BLUE local variance mode')
parser.add_argument('--v3_local_variance_c', type=float, default=1.0,
                    help='BLUE constant c (used when mode=constant)')
parser.add_argument('--v3_blue_vmin', type=float, default=1e-6,
                    help='BLUE minimum variance for numerical stability')
parser.add_argument('--v3_client_budget_ratios', type=str, default='0.85,0.95,1.05,1.15',
                    help='Per-client avg_bit_budget ratios for BLUE heterogeneity')

args = parser.parse_args()

# Per-client budget ratios for BLUE heterogeneity
CLIENT_BUDGET_RATIOS = [float(r) for r in args.v3_client_budget_ratios.split(',')]

# ==============================================================================
# Ablation flags
# ==============================================================================

ABLATION = args.v3_ablation

USE_OBA = ABLATION in ['B1', 'B4', 'B5']
USE_BLUE = ABLATION in ['B2', 'B4', 'B5']
USE_LQC = ABLATION in ['B3', 'B5']
USE_QAT = ABLATION != 'B0'

STATIC_BITS = None
if ABLATION == 'B1':
    STATIC_BITS = args.v3_avg_bit_budget  # OBA overrides per-layer
elif ABLATION in ['B2', 'B3', 'B4', 'B5']:
    STATIC_BITS = args.v3_avg_bit_budget  # fallback if OBA disabled

print(f"[V3] Ablation: {ABLATION}")
print(f"[V3] OBA={USE_OBA}  BLUE={USE_BLUE}  LQC={USE_LQC}  QAT={USE_QAT}")

# ==============================================================================
# Setup
# ==============================================================================

os.makedirs(args.output_dir, exist_ok=True)
with open(os.path.join(args.output_dir, 'v3_config.json'), 'w') as f:
    json.dump(vars(args), f, indent=2)

# ==============================================================================
# Model
# ==============================================================================

peft_config = LoraConfig(
    r=args.peft_lora_r,
    lora_alpha=args.peft_lora_alpha,
    lora_dropout=0.05,
    bias='none',
    task_type=TaskType.CAUSAL_LM,
    target_modules=[
        'q_proj', 'k_proj', 'v_proj', 'o_proj',
        'gate_proj', 'up_proj', 'down_proj',
    ],
)

model = AutoModelForCausalLM.from_pretrained(
    args.model_name_or_path,
    device_map='auto',
    torch_dtype=torch.bfloat16,
    trust_remote_code=False,
)
model = get_peft_model(model, peft_config)
model.print_trainable_parameters()
model.config.use_cache = False
model.enable_input_require_grads()

tokenizer = AutoTokenizer.from_pretrained(
    args.model_name_or_path, use_fast=False, padding_side='right')
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.unk_token

formatting_prompts_func, response_template = get_formatting_prompts_func(
    args.template, tokenizer.eos_token)
response_template_ids = tokenizer.encode(
    response_template, add_special_tokens=False)[2:]
data_collator = DataCollatorForCompletionOnlyLM(
    response_template_ids, tokenizer=tokenizer)

# ==============================================================================
# Dataset
# ==============================================================================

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
        num_poisoned_clients=0,
    ),
    args,
    train_dataset,
)
sample_num_list = [len(local_datasets[i]) for i in range(args.num_clients)]

# ==============================================================================
# Compute total LoRA parameter count (dynamic, not hardcoded)
# ==============================================================================

total_lora_params = sum(
    p.numel() for p in model.parameters() if p.requires_grad
)
print(f"[V3] Total LoRA parameters: {total_lora_params:,}")

# ==============================================================================
# V3 modules
# ==============================================================================

oba = None
blue = None
lqc = None

if USE_OBA:
    oba = OBA(
        avg_bit_budget=args.v3_avg_bit_budget,
        b_min=args.v3_bmin,
        b_max=args.v3_bmax,
        ema_decay=args.v3_oba_ema,
    )
    oba.initialize_from_model(model)

if USE_BLUE:
    blue = BLUE(v_min=args.v3_blue_vmin)
    blue.variance_mode = args.v3_local_variance_mode
    blue.constant_c = args.v3_local_variance_c

if USE_LQC:
    lqc = LQC(
        b_min=args.v3_bmin,
        b_max=args.v3_bmax,
        total_rounds=args.num_rounds,
    )
    # Save full LQC schedule for analysis
    save_lqc_schedule_csv(
        os.path.join(args.output_dir, 'lqc_schedule.csv'),
        args.num_rounds, args.v3_bmin, args.v3_bmax,
    )

error_tracker = ErrorTracker()
convergence_logger = ConvergenceLogger()
agg_var_records = []

# ==============================================================================
# Federated learning state
# ==============================================================================

init_dict = copy.deepcopy(get_peft_model_state_dict(model))
global_dict = copy.deepcopy(init_dict)
local_dict_list = [copy.deepcopy(init_dict) for _ in range(args.num_clients)]

# ==============================================================================
# Training loop
# ==============================================================================

print(f"\n{'=' * 70}")
print(f"FedQAT-Math V3 | Ablation={ABLATION} | Rounds={args.num_rounds} "
      f"| Clients={args.num_clients}")
print(f"OBA={USE_OBA} | BLUE={USE_BLUE} | LQC={USE_LQC}")
print(f"Avg bit budget={args.v3_avg_bit_budget} | "
      f"[b_min={args.v3_bmin}, b_max={args.v3_bmax}]")
print(f"{'=' * 70}\n")

for round_idx in tqdm(range(args.num_rounds + 1)):

    # --- Select clients ---
    clients_this_round = get_clients_this_round(
        argparse.Namespace(
            fed_alg=args.fed_alg, num_clients=args.num_clients,
            sample_clients=args.sample_clients,
        ),
        round_idx,
    )

    new_lr = cosine_learning_rate(
        round_idx, args.num_rounds, args.learning_rate)
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        run_name=f'V3-{ABLATION}-R{round_idx}',
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=new_lr,
        logging_steps=1,
        max_steps=args.max_steps,
        report_to='none',
        save_steps=999999,
        gradient_checkpointing=True,
        lr_scheduler_type='constant',
        disable_tqdm=True,
    )

    # ================================================================
    # Step 1: Round-level settings (LQC target, sensitivity snapshots)
    # ================================================================

    round_lqc_target = 0.0
    if USE_LQC and lqc is not None:
        round_lqc_target = lqc.get_target_bitwidth(round_idx)
        if oba is not None:
            oba.avg_bit_budget = round_lqc_target

    target_bw = round_lqc_target if USE_LQC and lqc else args.v3_avg_bit_budget
    print(f"\n  === V3-{ABLATION} | Round {round_idx}/{args.num_rounds} | "
          f"LQC target={target_bw:.2f} bits ===")

    if USE_OBA and oba is not None and round_idx in (0, args.num_rounds // 2, args.num_rounds):
        save_layer_sensitivity_csv(
            os.path.join(args.output_dir,
                         f'layer_sensitivity_round{round_idx}.csv'),
            oba.get_sensitivity(),
        )

    # ================================================================
    # Step 2: Local training on each client
    # ================================================================

    # Print per-client data & quantization distribution
    if round_idx == 0:
        print(f"  Data distribution: {[(c, sample_num_list[c]) for c in clients_this_round]}")
        if USE_OBA and oba is not None:
            budget_info = []
            for c in clients_this_round:
                ratio = CLIENT_BUDGET_RATIOS[c % len(CLIENT_BUDGET_RATIOS)]
                budget = oba.avg_bit_budget * ratio
                budget_info.append((c, f"ratio={ratio:.2f}", f"budget={budget:.2f}"))
            print(f"  Per-client budgets: {budget_info}")

    client_bitwidths: Dict[int, float] = {}
    client_grad_norm_sqs: Dict[int, float] = {}
    client_quant_info: Dict[int, Dict] = {}

    for client in clients_this_round:
        set_peft_model_state_dict(model, global_dict)

        # Refresh weight / gradient tracking after state-dict replacement
        if oba is not None:
            oba.refresh_weight_norms(model)

        # Per-client OBA allocation with heterogeneous budget
        round_bit_allocation: Dict[str, int] = {}
        if USE_OBA and oba is not None:
            # Restore round-level budget first, then apply per-client ratio
            oba.avg_bit_budget = round_lqc_target if round_lqc_target > 0 else args.v3_avg_bit_budget
            ratio = CLIENT_BUDGET_RATIOS[client % len(CLIENT_BUDGET_RATIOS)]
            client_budget = oba.avg_bit_budget * ratio
            oba.avg_bit_budget = client_budget
            round_bit_allocation = oba.compute_allocation(model, total_lora_params)
            if round_idx == 0:
                bit_dist = {}
                for b in round_bit_allocation.values():
                    bit_dist[b] = bit_dist.get(b, 0) + 1
                avg_b = sum(round_bit_allocation.values()) / len(round_bit_allocation)
                print(f"    Client {client}: budget={client_budget:.2f}, "
                      f"avg_bits={avg_b:.2f}, dist={bit_dist}")
        elif STATIC_BITS is not None:
            for name, param in model.named_parameters():
                if param.requires_grad and ('lora_A' in name or 'lora_B' in name):
                    round_bit_allocation[name] = int(round(STATIC_BITS))

        sub_dataset = get_dataset_this_round(
            local_datasets[client], round_idx,
            argparse.Namespace(
                fed_alg=args.fed_alg, split_strategy=args.split_strategy,
                num_poisoned_clients=0,
            ),
            args,
        )

        # Apply QAT
        if round_bit_allocation:
            apply_qat_to_model(
                model, round_bit_allocation,
                target_modules=[
                    'q_proj', 'k_proj', 'v_proj', 'o_proj',
                    'gate_proj', 'up_proj', 'down_proj',
                    'lora_A', 'lora_B',
                    'lora_A.default', 'lora_B.default',
                ],
            )

        trainer = SFTTrainer(
            model=model,
            tokenizer=tokenizer,
            args=training_args,
            max_seq_length=args.seq_length,
            train_dataset=sub_dataset,
            formatting_func=formatting_prompts_func,
            data_collator=data_collator,
        )

        grad_callback = GradientCaptureCallback()
        trainer.add_callback(grad_callback)
        trainer.train()

        # Collect gradient stats
        if oba is not None and grad_callback.grad_norms:
            oba.update_gradient_stats_from_callback(grad_callback.grad_norms)

        # Remove QAT
        if round_bit_allocation:
            remove_qat_from_model(model)

        local_dict_list[client] = copy.deepcopy(
            get_peft_model_state_dict(model))

        # --- Per-client metrics ---
        if round_bit_allocation:
            bits_list = [round_bit_allocation.get(n, 32)
                         for n in round_bit_allocation]
            client_bitwidths[client] = sum(bits_list) / len(bits_list)
        else:
            client_bitwidths[client] = 32.0

        client_grad_norm_sqs[client] = grad_callback.total_grad_norm_sq

        client_quant_info[client] = {
            'bit_allocation': round_bit_allocation,
            'sensitivities': oba.get_sensitivity() if oba else {},
            'total_params': total_lora_params,
            'sample_count': sample_num_list[client],
        }

    # Restore round-level budget for post-loop operations
    if USE_OBA and oba is not None:
        oba.avg_bit_budget = round_lqc_target if round_lqc_target > 0 else args.v3_avg_bit_budget

    # Summary: per-client avg bitwidths
    if round_idx == 0 and client_bitwidths:
        bw_summary = {c: f"{v:.2f}" for c, v in client_bitwidths.items()}
        print(f"  Per-client avg_bits: {bw_summary}")

    # ================================================================
    # Step 3: Aggregation
    # ================================================================

    global_grad_norm_sq = 0.0
    blue_weights: Dict[int, float] = {}

    if USE_BLUE and blue is not None:
        # Update BLUE's global EMA gradient norm (sample-count weighted avg)
        total_samples = sum(sample_num_list[c] for c in clients_this_round)
        weighted_grad_norm_sq = sum(
            client_grad_norm_sqs[c] * sample_num_list[c] / total_samples
            for c in clients_this_round
        )
        blue.update_local_variance(
            weighted_grad_norm_sq, ema_decay=args.v3_oba_ema)

        sample_counts = {c: sample_num_list[c] for c in clients_this_round}
        blue_weights = blue.compute_weights(
            sample_counts, client_quant_info, client_grad_norm_sqs)

        # Aggregate: full state dict with BLUE weights
        for key in global_dict:
            global_dict[key] = sum(
                local_dict_list[c][key] * blue_weights[c]
                for c in clients_this_round
            )

        # Global gradient norm proxy (weighted sum)
        global_grad_norm_sq = sum(
            client_grad_norm_sqs[c] * blue_weights[c]
            for c in clients_this_round
        )
    else:
        # Standard FedAvg
        sample_this_round = sum(
            sample_num_list[c] for c in clients_this_round)
        for key in global_dict:
            global_dict[key] = sum(
                local_dict_list[c][key] * sample_num_list[c] / sample_this_round
                for c in clients_this_round
            )
        global_grad_norm_sq = sum(
            client_grad_norm_sqs.values()
        ) / max(len(client_grad_norm_sqs), 1)

    # ================================================================
    # Step 4: Error tracking (Module 4)
    # ================================================================

    avg_bits = (sum(client_bitwidths.values()) / len(client_bitwidths)
                if client_bitwidths else 32.0)

    # E_G — Layer Distortion
    E_G = 0.0
    if oba and round_bit_allocation:
        E_G = error_tracker.compute_layer_distortion(
            oba.get_sensitivity(), round_bit_allocation)

    # E_V — Aggregation Variance
    E_V = 0.0
    if USE_BLUE and blue is not None and blue_weights:
        E_V = error_tracker.compute_aggregation_variance(
            blue_weights, blue, client_quant_info, client_grad_norm_sqs)

    # E_A — Scheduling Quantization Level
    if USE_LQC and lqc is not None:
        target_bw = lqc.get_target_bitwidth(round_idx)
    else:
        target_bw = avg_bits
    E_A = ErrorTracker.compute_scheduling_quantization_level(target_bw)

    error_tracker.record(round_idx, E_G, E_V, E_A)

    # ================================================================
    # Step 5: Convergence logging (Module 5)
    # ================================================================

    total_comm_bits = sum(
        total_lora_params * client_bitwidths.get(c, 32)
        for c in clients_this_round
    )
    total_comm_bytes = total_comm_bits / 8  # convert bits → bytes

    convergence_logger.record(
        round_idx,
        grad_norm_sq=global_grad_norm_sq,
        E_G=E_G, E_V=E_V, E_A=E_A,
        communication_cost=total_comm_bytes,
    )

    # ================================================================
    # Step 6: Round-level metrics log
    # ================================================================

    round_metrics = {
        'round': round_idx,
        'avg_bitwidth': avg_bits,
        'communication_bytes': total_comm_bytes,
    }
    if USE_BLUE and blue_weights:
        round_metrics['client_weights'] = {
            str(k): v for k, v in blue_weights.items()
        }
    if oba:
        sens = oba.get_sensitivity()
        round_metrics['num_sensitivity_tracked'] = len(sens)
        round_metrics['oba_comm_gap'] = oba.get_gaps()[0]
        round_metrics['oba_dist_gap'] = oba.get_gaps()[1]
    if USE_LQC and lqc is not None:
        round_metrics['lqc_target_bitwidth'] = lqc.get_target_bitwidth(round_idx)

    # Aggregation variance records (for BLUE variance reduction analysis)
    if USE_BLUE and blue is not None and blue_weights:
        blue_var = E_V
        fedavg_weights = {c: sample_num_list[c] / sum(sample_num_list[cc]
                          for cc in clients_this_round)
                          for c in clients_this_round}
        fedavg_var = blue.compute_aggregation_variance(
            fedavg_weights, client_quant_info, client_grad_norm_sqs)
        var_reduction = ((fedavg_var - blue_var) / fedavg_var
                         if fedavg_var > 1e-12 else 0.0)
        agg_var_records.append({
            'round': round_idx,
            'fedavg_variance': fedavg_var,
            'blue_variance': blue_var,
            'variance_reduction_pct': var_reduction,
        })

    # Print every 10 rounds
    if round_idx % 10 == 0:
        msg = (f"  Round {round_idx}: avg_bits={avg_bits:.2f}, "
               f"comm={total_comm_bytes / 1024**2:.1f}MB")
        if USE_LQC and lqc is not None:
            msg += f", lqc_bw={target_bw:.2f}"
        if oba and oba.last_result:
            msg += (f", comm_gap={oba.last_result['communication_gap']:.0f}, "
                    f"dist_gap={oba.last_result['distortion_gap']:.2e}")
        print(msg)

    # Save checkpoint
    if round_idx % args.save_model_freq == 0 and round_idx > 0:
        trainer.save_model(
            os.path.join(args.output_dir, f'checkpoint-{round_idx}'))

# ==============================================================================
# Save core outputs (Storage Constraint)
# ==============================================================================

# 1. convergence_statistics.csv — per-round (grad_norm_sq, E_G, E_V, E_A, comm)
convergence_logger.save_csv(
    os.path.join(args.output_dir, 'convergence_statistics.csv'))

# 2. aggregation_variance_analysis.csv — per-round BLUE vs FedAvg
if agg_var_records:
    save_aggregation_variance_csv(
        os.path.join(args.output_dir, 'aggregation_variance_analysis.csv'),
        agg_var_records)

# 3. oba_bit_allocation.csv — saved during training only when allocation changes

# Optional post-processing artifacts
with open(os.path.join(args.output_dir, 'v3_config.json'), 'w') as f:
    json.dump(vars(args), f, indent=2)

print(f"\n[DONE] V3 ablation={ABLATION} completed.")
print(f"[DONE] Core outputs in {args.output_dir}/")
print(f"  - convergence_statistics.csv")
print(f"  - aggregation_variance_analysis.csv")
print(f"  - oba_bit_allocation.csv (when changed)")
print(f"  - layer_sensitivity_round{{0,T/2,T}}.csv")
if oba:
    print(f"  - layer_sensitivity.csv")
    print(f"  - oba_bit_allocation.csv")
if lqc:
    print(f"  - lqc_schedule.csv")
