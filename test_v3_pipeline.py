"""
FedQAT-Math V3: Minimal end-to-end pipeline verification.

Exercises ALL V3 modules together (B5: OBA + BLUE + LQC) on a tiny model
and validates correctness of every output.

Usage:
    conda activate openfedllm
    CUDA_VISIBLE_DEVICES=0 python test_v3_pipeline.py
"""

import copy
import csv
import json
import math
import os
import sys
import tempfile
import time

os.environ['CUDA_VISIBLE_DEVICES'] = '0'

import torch
from transformers import (
    AutoModelForCausalLM, AutoTokenizer, TrainingArguments, TrainerCallback,
)
from trl import SFTTrainer
from peft import get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict, LoraConfig, TaskType

from federated_learning.qat_utils_v3 import (
    OBA, BLUE, LQC, ErrorTracker, ConvergenceLogger,
    apply_qat_to_model, remove_qat_from_model,
    save_layer_sensitivity_csv, save_oba_allocation_csv,
    save_aggregation_variance_csv,
    FakeQuantizeLinear,
)
from federated_learning import get_clients_this_round, split_dataset, get_dataset_this_round
from utils import get_dataset, process_sft_dataset, get_formatting_prompts_func

import argparse


# ==============================================================================
# Gradient Capture Callback
# ==============================================================================

class GradientCaptureCallback(TrainerCallback):
    def __init__(self):
        self.grad_norms = {}
        self.total_grad_norm_sq = 0.0

    def on_substep_end(self, args, state, control, model=None, **kwargs):
        if model is None:
            return
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if 'lora_A' in name or 'lora_B' in name:
                if param.grad is not None:
                    self.grad_norms[name] = (
                        param.grad.data.float().norm().item() ** 2)
        self.total_grad_norm_sq = sum(self.grad_norms.values())


def cosine_lr(round_idx, total_rounds, base_lr, min_lr=1e-6):
    return min_lr + 0.5 * (base_lr - min_lr) * (
        1 + math.cos(math.pi * round_idx / total_rounds))


# ==============================================================================
# Main verification
# ==============================================================================

def main():
    print("=" * 70)
    print("FedQAT-Math V3 Pipeline Verification (B5: OBA + BLUE + LQC)")
    print("=" * 70)

    # ---- Config (V2-equivalent for ~1hr run) ----
    MODEL_PATH = '/home/lingqing/tan/Qwen2.5-Math-1.5B-Instruct'
    NUM_ROUNDS = 30
    NUM_CLIENTS = 4
    SAMPLE_CLIENTS = 4
    AVG_BIT_BUDGET = 6.0
    B_MIN, B_MAX = 4, 8
    LR = 2e-5
    MAX_STEPS = 3
    BATCH_SIZE = 1
    GRAD_ACCUM = 16
    SEQ_LEN = 8192
    DATASET_SAMPLE = 10000
    TARGET_MODULES = ['q_proj', 'k_proj', 'v_proj', 'o_proj',
                      'gate_proj', 'up_proj', 'down_proj']

    out_dir = '/home/lingqing/tan/OpenFedLLM/output/phase3_v3_pipeline'
    os.makedirs(out_dir, exist_ok=True)
    print(f"Output dir: {out_dir}")

    # ---- Model ----
    print("\n[1/8] Loading Qwen2.5-Math-7B...")
    peft_config = LoraConfig(
        r=2, lora_alpha=4, lora_dropout=0.0,
        bias='none', task_type=TaskType.CAUSAL_LM,
        target_modules=TARGET_MODULES,
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, device_map='auto', torch_dtype=torch.bfloat16,
        trust_remote_code=False)
    model = get_peft_model(model, peft_config)
    model.config.use_cache = False

    total_lora_params = sum(
        p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  LoRA params: {total_lora_params:,}")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH, use_fast=False, padding_side='right')
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ---- Dataset ----
    print("[2/8] Loading dataset...")
    fmt_func, resp_tmpl = get_formatting_prompts_func(
        'alpaca', tokenizer.eos_token)
    dataset = get_dataset('state_tactic_pairs', 'data/')
    dataset = process_sft_dataset('state_tactic_pairs', dataset, DATASET_SAMPLE)
    dataset = dataset.rename_column('tactic', 'labels')

    # Pre-tokenize ONCE (avoid repeated Map per client per round)
    def tokenize_fn(examples):
        texts = fmt_func({'instruction': examples['instruction'],
                          'response': examples['response']})
        tokens = tokenizer(texts, truncation=True, max_length=SEQ_LEN,
                           padding='max_length')
        return tokens  # input_ids + attention_mask only

    dataset = dataset.map(tokenize_fn, batched=True,
                          remove_columns=['instruction', 'response'])

    split_raw = dataset.train_test_split(test_size=0.1, seed=42)
    train_ds = split_raw['train']

    script_args_ns = argparse.Namespace(
        model_name_or_path=MODEL_PATH, template='alpaca',
        local_data_dir='data/', batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM, max_steps=MAX_STEPS)

    # Split tokenized dataset (labels column used for Dirichlet partitioning)
    local_datasets = split_dataset(
        argparse.Namespace(
            fed_alg='fedavg', num_clients=NUM_CLIENTS,
            sample_clients=SAMPLE_CLIENTS, split_strategy='dirichlet_alpha=0.5',
            num_poisoned_clients=0),
        script_args_ns,
        train_ds,
    )
    sample_num_list = [len(local_datasets[i]) for i in range(NUM_CLIENTS)]
    print(f"  Clients: {NUM_CLIENTS}, samples: {sample_num_list}")

    # Remove integer labels (used for splitting) — SFTTrainer will
    # auto-create token-level labels from input_ids for causal LM
    local_datasets = [
        ds.remove_columns(['labels']) for ds in local_datasets
    ]

    # ---- V3 modules ----
    print("[3/8] Initializing V3 modules...")
    oba = OBA(avg_bit_budget=AVG_BIT_BUDGET, b_min=B_MIN, b_max=B_MAX,
              ema_decay=0.99)
    oba.initialize_from_model(model)

    blue = BLUE(v_min=1e-6)
    blue.variance_mode = 'adaptive'

    lqc = LQC(b_min=B_MIN, b_max=B_MAX, total_rounds=NUM_ROUNDS)
    convergence_logger = ConvergenceLogger()
    agg_var_records = []

    # ---- FL state ----
    init_dict = copy.deepcopy(get_peft_model_state_dict(model))
    global_dict = copy.deepcopy(init_dict)
    local_dict_list = [copy.deepcopy(init_dict) for _ in range(NUM_CLIENTS)]

    # ---- Training loop ----
    print(f"[4/8] Running {NUM_ROUNDS} rounds of B5 training...")
    all_grad_norms_captured = []
    training_times = []
    overhead_times = []

    for round_idx in range(NUM_ROUNDS + 1):
        clients = get_clients_this_round(
            argparse.Namespace(fed_alg='fedavg', num_clients=NUM_CLIENTS,
                              sample_clients=SAMPLE_CLIENTS),
            round_idx)

        new_lr = cosine_lr(round_idx, NUM_ROUNDS, LR)
        training_args = TrainingArguments(
            output_dir=out_dir,
            run_name=f'V3-B5-Pipeline-R{round_idx}',
            per_device_train_batch_size=BATCH_SIZE,
            gradient_accumulation_steps=GRAD_ACCUM, learning_rate=new_lr,
            logging_steps=1, max_steps=MAX_STEPS, report_to='none',
            save_steps=999999, gradient_checkpointing=True,
            lr_scheduler_type='constant', disable_tqdm=True,
        )

        # OBA bit allocation
        oba.avg_bit_budget = lqc.get_target_bitwidth(round_idx)
        round_bit_allocation = oba.compute_allocation(model, total_lora_params)

        target_bw = lqc.get_target_bitwidth(round_idx)
        print(f"\n  === V3-B5 | Round {round_idx}/{NUM_ROUNDS} | "
              f"LQC target={target_bw:.2f} bits ===")

        if round_idx in (0, NUM_ROUNDS // 2, NUM_ROUNDS):
            save_layer_sensitivity_csv(
                os.path.join(out_dir,
                             f'layer_sensitivity_round{round_idx}.csv'),
                oba.get_sensitivity())

        if not hasattr(oba, '_prev_allocation') or \
                oba._prev_allocation != round_bit_allocation:
            save_oba_allocation_csv(
                os.path.join(out_dir, 'oba_bit_allocation.csv'),
                oba.get_continuous_solution(),
                oba.get_discrete_solution(),
                *oba.get_gaps())
            oba._prev_allocation = dict(round_bit_allocation)

        client_bitwidths = {}
        client_grad_norm_sqs = {}
        client_quant_info = {}

        for client in clients:
            set_peft_model_state_dict(model, global_dict)
            oba.refresh_weight_norms(model)

            sub_ds = get_dataset_this_round(
                local_datasets[client], round_idx,
                argparse.Namespace(fed_alg='fedavg',
                                  split_strategy='dirichlet_alpha=0.5',
                                  num_poisoned_clients=0),
                script_args_ns)

            t0 = time.time()
            apply_qat_to_model(model, round_bit_allocation,
                              target_modules=TARGET_MODULES + [
                                  'lora_A', 'lora_B',
                                  'lora_A.default', 'lora_B.default'])

            trainer = SFTTrainer(
                model=model, tokenizer=tokenizer, args=training_args,
                max_seq_length=SEQ_LEN, train_dataset=sub_ds)
            grad_cb = GradientCaptureCallback()
            trainer.add_callback(grad_cb)
            trainer.train()
            t1 = time.time()
            training_times.append(t1 - t0)

            oba.update_gradient_stats_from_callback(grad_cb.grad_norms)
            remove_qat_from_model(model)
            local_dict_list[client] = copy.deepcopy(
                get_peft_model_state_dict(model))

            all_grad_norms_captured.append(grad_cb.total_grad_norm_sq)

            bits_list = [round_bit_allocation.get(n, 32)
                         for n in round_bit_allocation]
            client_bitwidths[client] = sum(bits_list) / len(bits_list)
            client_grad_norm_sqs[client] = grad_cb.total_grad_norm_sq
            client_quant_info[client] = {
                'bit_allocation': round_bit_allocation,
                'sensitivities': oba.get_sensitivity(),
                'total_params': total_lora_params,
                'sample_count': sample_num_list[client],
            }

        # BLUE aggregation
        t0 = time.time()
        blue.update_local_variance(sum(client_grad_norm_sqs.values()) / len(client_grad_norm_sqs))
        sample_counts = {c: sample_num_list[c] for c in clients}
        blue_weights = blue.compute_weights(
            sample_counts, client_quant_info, client_grad_norm_sqs)
        for key in global_dict:
            global_dict[key] = sum(
                local_dict_list[c][key] * blue_weights[c] for c in clients)
        t1 = time.time()
        overhead_times.append(t1 - t0)

        # Error tracking
        E_G = 0.0
        if oba and round_bit_allocation:
            E_G = ErrorTracker.compute_layer_distortion(
                oba.get_sensitivity(), round_bit_allocation)
        E_V = blue.compute_aggregation_variance(
            blue_weights, client_quant_info, client_grad_norm_sqs)
        target_bw = lqc.get_target_bitwidth(round_idx)
        E_A = ErrorTracker.compute_scheduling_quantization_level(target_bw)

        global_grad_norm_sq = sum(
            client_grad_norm_sqs[c] * blue_weights[c] for c in clients)
        total_comm = sum(
            total_lora_params * client_bitwidths.get(c, 32) for c in clients)
        convergence_logger.record(
            round_idx, global_grad_norm_sq, E_G, E_V, E_A, total_comm)

        # Aggregation variance analysis
        fedavg_weights = {c: sample_num_list[c] / sum(sample_num_list[cc]
                          for cc in clients) for c in clients}
        fedavg_var = blue.compute_aggregation_variance(
            fedavg_weights, client_quant_info, client_grad_norm_sqs)
        blue_var = E_V
        var_red = ((fedavg_var - blue_var) / fedavg_var
                   if fedavg_var > 1e-12 else 0.0)
        agg_var_records.append({
            'round': round_idx, 'fedavg_variance': fedavg_var,
            'blue_variance': blue_var, 'variance_reduction_pct': var_red,
        })

        avg_bw = sum(client_bitwidths.values()) / len(client_bitwidths)
        print(f"  Round {round_idx}: avg_bits={avg_bw:.2f}, "
              f"E_G={E_G:.2e}, E_V={E_V:.2e}, E_A={E_A:.2e}")

    # ---- Save core outputs (Storage Constraint) ----
    print("[5/8] Saving outputs...")
    convergence_logger.save_csv(
        os.path.join(out_dir, 'convergence_statistics.csv'))
    save_aggregation_variance_csv(
        os.path.join(out_dir, 'aggregation_variance_analysis.csv'),
        agg_var_records)
    # oba_bit_allocation.csv and layer_sensitivity_round*.csv saved during training

    # ---- Validation ----
    print("[6/8] Validating outputs...")
    results = {}
    errors = []

    def check(name, condition, detail=''):
        status = 'PASS' if condition else 'FAIL'
        results[name] = status
        if not condition:
            errors.append(f"  FAIL: {name} — {detail}")
        print(f"  [{status}] {name}" + (f" — {detail}" if detail else ''))

    # Core file existence
    for fname in ['convergence_statistics.csv',
                  'aggregation_variance_analysis.csv']:
        check(f'file_{fname}', os.path.exists(os.path.join(out_dir, fname)))

    # Convergence CSV
    with open(os.path.join(out_dir, 'convergence_statistics.csv')) as f:
        rows = list(csv.DictReader(f))
    check('convergence_rows', len(rows) == NUM_ROUNDS + 1,
          f'got {len(rows)}')
    check('convergence_grad_positive',
          all(float(r['grad_norm_sq']) > 0 for r in rows),
          f'norms: {[float(r["grad_norm_sq"]) for r in rows]}')
    # E_G, E_V, E_A are now in convergence_statistics.csv
    check('convergence_E_G_finite',
          all(math.isfinite(float(r['E_G'])) and float(r['E_G']) >= 0
              for r in rows))
    check('convergence_E_V_finite',
          all(math.isfinite(float(r['E_V'])) and float(r['E_V']) >= 0
              for r in rows))
    check('convergence_E_A_finite',
          all(math.isfinite(float(r['E_A'])) and float(r['E_A']) > 0
              for r in rows))

    # BLUE weights sum to 1
    check('blue_weights_sum',
          abs(sum(blue_weights.values()) - 1.0) < 1e-5,
          f'sum={sum(blue_weights.values()):.6f}')

    # OBA allocation (saved only when changed — may have 1+ snapshots)
    oba_path = os.path.join(out_dir, 'oba_bit_allocation.csv')
    if os.path.exists(oba_path):
        with open(oba_path) as f:
            oba_rows = list(csv.DictReader(f))
        oba_bits = [int(r['discrete_bits']) for r in oba_rows]
        check('oba_bits_in_range', all(B_MIN <= b <= B_MAX for b in oba_bits),
              f'bits={oba_bits}')
    else:
        check('oba_bits_in_range', True, 'no OBA (allocation never changed)')

    # Layer sensitivity snapshots (round 0, T/2, T)
    snap_rounds = [0, NUM_ROUNDS // 2, NUM_ROUNDS]
    for sr in snap_rounds:
        snap_path = os.path.join(out_dir,
                                 f'layer_sensitivity_round{sr}.csv')
        check(f'sensitivity_round{sr}', os.path.exists(snap_path))

    # Aggregation variance
    with open(os.path.join(out_dir, 'aggregation_variance_analysis.csv')) as f:
        av_rows = list(csv.DictReader(f))
    check('agg_var_rows', len(av_rows) == NUM_ROUNDS + 1)
    check('agg_var_finite',
          all(math.isfinite(float(r['fedavg_variance']))
              and float(r['fedavg_variance']) > 0 for r in av_rows))

    # Overhead measurement
    total_training = sum(training_times)
    total_overhead = sum(overhead_times)
    overhead_pct = (total_overhead / total_training * 100
                    if total_training > 0 else 0)
    check('overhead_below_10pct', overhead_pct < 10,
          f'{overhead_pct:.1f}% (training={total_training:.1f}s, '
          f'overhead={total_overhead:.1f}s)')

    # Gradient flow
    check('grads_captured', len(all_grad_norms_captured) > 0,
          f'{len(all_grad_norms_captured)} captured')
    check('grads_positive', all(g > 0 for g in all_grad_norms_captured))

    # FakeQuantizeLinear eval mode check
    print("\n[7/8] Checking FakeQuantizeLinear eval mode...")
    linear = torch.nn.Linear(16, 8)
    x = torch.randn(4, 16)
    fq = FakeQuantizeLinear(linear, bits=4)
    fq.eval()
    out_fq = fq(x)
    out_orig = fq.original_linear(x)
    eval_ok = torch.allclose(out_fq, out_orig, atol=1e-5)
    check('fq_eval_passthrough', eval_ok,
          'eval output matches original' if eval_ok else 'MISMATCH')
    fq.train()
    out_fq_train = fq(x)
    train_diff = (out_fq_train - out_orig).abs().mean().item()
    check('fq_train_noise', train_diff > 0,
          f'mean diff={train_diff:.6f}')

    # Summary
    n_pass = sum(1 for v in results.values() if v == 'PASS')
    n_fail = sum(1 for v in results.values() if v == 'FAIL')
    print(f"\n[8/8] Results: {n_pass} PASS, {n_fail} FAIL out of "
          f"{n_pass + n_fail} checks")
    if errors:
        print("\nFailed checks:")
        for e in errors:
            print(e)
    else:
        print("\nAll checks passed!")

    with open(os.path.join(out_dir, 'validation_results.json'), 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\nResults saved to {out_dir}/validation_results.json")
    return n_fail == 0


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
