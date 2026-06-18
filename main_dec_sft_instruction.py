import copy
import os
from tqdm import tqdm
import numpy as np
import torch

from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DataCollatorForCompletionOnlyLM, SFTTrainer
# from trl.trainer.utils import DataCollatorForCompletionOnlyLM

from peft import get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict, prepare_model_for_kbit_training

from utils import *
from federated_learning import *
from federated_learning.graph import create_graph
from config import get_config, save_config, get_model_config, get_training_args

def average_state_dicts(local_state_dicts):
    """Element-wise average of PEFT (LoRA) state dicts."""
    n = len(local_state_dicts)
    if n == 0:
        raise ValueError("local_state_dicts is empty")

    keys = list(local_state_dicts[0].keys())
    for d in local_state_dicts[1:]:
        if set(d.keys()) != set(keys):
            raise ValueError("All local state dicts must share the same keys")

    avg_dict = {}
    with torch.no_grad():
        for k in keys:
            acc = torch.zeros_like(local_state_dicts[0][k])
            for i in range(n):
                acc.add_(local_state_dicts[i][k])
            acc.div_(float(n))
            avg_dict[k] = acc
    return avg_dict

# ===== Define the arguments =====
script_args, fed_args, peft_config, qat_args = get_config()
training_args = get_training_args(script_args, script_args.learning_rate)
save_config(script_args, fed_args, qat_args)
print(script_args, fed_args)

# ===== Load the dataset =====
dataset = get_dataset(script_args.dataset_name, script_args.local_data_dir)
dataset = process_sft_dataset(script_args.dataset_name, dataset, script_args.dataset_sample)
dataset = dataset.rename_column("tactic", "labels")

split = dataset.train_test_split(test_size=0.01, seed=42)
train_dataset = split["train"]
eval_dataset = split["test"]

# ===== Split the dataset into clients =====
local_datasets = split_dataset(fed_args, script_args, train_dataset)
sample_num_list = [len(local_datasets[i]) for i in range(fed_args.num_clients)]

# ===== Get model config =====
device_map, quantization_config, torch_dtype = get_model_config(script_args)

model = AutoModelForCausalLM.from_pretrained(
    script_args.model_name_or_path,
    quantization_config=quantization_config,
    # device_map=device_map,
    device_map="auto",
    trust_remote_code=script_args.trust_remote_code,
    torch_dtype=torch_dtype,
)

if script_args.load_in_8bit or script_args.load_in_4bit:
    model = prepare_model_for_kbit_training(
                model, use_gradient_checkpointing=training_args.gradient_checkpointing
            )

model = get_peft_model(model, peft_config)
model.print_trainable_parameters()

model.config.use_cache = False  # silence the warnings. Please re-enable for inference!

if training_args.gradient_checkpointing:
    model.enable_input_require_grads()

# ===== Initialize QAT components if enabled =====
if qat_args.use_qat:
    print("[QAT] Initializing Quantization-Aware Training for Decentralized FL...")

    # Parse phase ratios
    phase_ratios = tuple(float(x) for x in qat_args.qat_phase_ratios.split(','))
    assert len(phase_ratios) == 3 and abs(sum(phase_ratios) - 1.0) < 1e-6, \
        f"Phase ratios must sum to 1.0, got {phase_ratios}"

    # Parse target modules
    qat_target_modules = [m.strip() for m in qat_args.qat_target_modules.split(',')]

    # Initialize sensitivity analyzer
    sensitivity_analyzer = SensitivityAnalyzer(ema_decay=qat_args.qat_sensitivity_ema)

    # Initialize dynamic bit allocator
    bit_allocator = DynamicBitAllocator(
        num_rounds=fed_args.num_rounds,
        phase_ratios=phase_ratios,
    )
    bit_allocator.default_bits = {
        'high': qat_args.qat_bits_high,
        'mid': qat_args.qat_bits_mid,
        'low': qat_args.qat_bits_low,
    }

    # Parse per-client bit-width overrides if provided
    per_client_bits = None
    if qat_args.qat_bits_per_client is not None:
        per_client_bits = [int(b) for b in qat_args.qat_bits_per_client.split(',')]
        assert len(per_client_bits) == fed_args.num_clients, \
            f"Per-client bits length ({len(per_client_bits)}) must match num_clients ({fed_args.num_clients})"

    # Attach sensitivity hooks to the base model (before LoRA)
    sensitivity_analyzer.attach_hooks(model, target_names=qat_target_modules)

    print(f"[QAT] Config: bits_high={qat_args.qat_bits_high}, bits_mid={qat_args.qat_bits_mid}, "
          f"bits_low={qat_args.qat_bits_low}, curriculum={qat_args.qat_use_curriculum}")
    print(f"[QAT] Phase ratios: {phase_ratios}")
    print(f"[QAT] Target modules: {qat_target_modules}")
else:
    sensitivity_analyzer = None
    bit_allocator = None
    per_client_bits = None
    qat_target_modules = None

# ===== Define the tokenizer =====
tokenizer = AutoTokenizer.from_pretrained(script_args.model_name_or_path, use_fast=False, padding_side="right")
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.unk_token   # following vicuna

# ===== Define the formatting function (cater to TRL SFTTrainer)=====
formatting_prompts_func, response_template = get_formatting_prompts_func(script_args.template, tokenizer.eos_token)
response_template_ids = tokenizer.encode(response_template, add_special_tokens=False)[2:]   # Now we have it like in the dataset texts: `[2277, 29937, 4007, 22137, 29901]` for Llama2
data_collator = DataCollatorForCompletionOnlyLM(response_template_ids, tokenizer=tokenizer)

# Process eval_dataset: format and tokenize it
def preprocess_eval_dataset(example):
    # Create a batch with a single example for formatting_prompts_func
    batch_example = {
        'instruction': [example['instruction']],
        'response': [example['response']]
    }
    formatted_texts = formatting_prompts_func(batch_example)
    # formatted_texts is a list with one string
    tokens = tokenizer(
        formatted_texts[0],
        truncation=True,
        max_length=script_args.seq_length,
        padding='max_length',  # Pad to max_length
    )
    # For causal LM, labels should be same as input_ids
    tokens['labels'] = tokens['input_ids'].copy()
    return tokens

eval_dataset_processed = eval_dataset.map(
    preprocess_eval_dataset,
    batched=False,
    remove_columns=eval_dataset.column_names,
)

# ===== Init local models (each client has its own LoRA state dict) =====
init_dict = copy.deepcopy(get_peft_model_state_dict(model))
local_dict_list = [copy.deepcopy(init_dict) for _ in range(fed_args.num_clients)]

# ===== Dedicated eval trainer for test loss =====
# Note: eval does not step, args lr is not critical; keep BASE_LR for 
BASE_LR = float(script_args.learning_rate)
eval_training_args = get_training_args(script_args, BASE_LR)
eval_trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    args=eval_training_args,
    max_seq_length=script_args.seq_length,
    train_dataset=train_dataset.select(range(min(len(train_dataset), 1))), 
    eval_dataset=eval_dataset_processed,
    formatting_func=formatting_prompts_func,
    data_collator=data_collator,
)


# ===== Build communication graph if requested =====
G = create_graph(fed_args.graph, fed_args.num_clients, fed_args.num_poisoned_clients)
print(f"[Graph] built {G.name} with neighbor sets: {G.neighbors}")


# ===== Start federated training =====
eval_loss_list = []
regular_clients = list(range(fed_args.num_clients - fed_args.num_poisoned_clients))
poisoned_clients = list(range(fed_args.num_clients - fed_args.num_poisoned_clients, fed_args.num_clients))

# QAT tracking
qat_round_allocations = []
qat_round_noise = []

print('=========================================================')
print('[Task] Text Generation Decentralized Learning')
print('=========================================================')
print('[Setting]')
print('{:12s} model={} seq_length={}'.format('[task]', script_args.model_name_or_path.split('/')[-1], script_args.seq_length))
print('{:12s} dataset={} partition={}'.format(
    '[dataset]', script_args.dataset_name, fed_args.split_strategy))
print('{:12s} name={} attack={} use_peft=True'.format(
    '[Algorithm]', fed_args.fed_alg, fed_args.attack))
print('{:12s} lr={} lr_ctrl={}, batch_size={}'.format(
    '[Optimizer]', script_args.learning_rate, 'cosine_lr', script_args.batch_size))
print('{:12s} size={}, regular_size={}, poisoned_size={}'.format(
    '[Clients]', fed_args.num_clients, fed_args.num_clients - fed_args.num_poisoned_clients, fed_args.num_poisoned_clients))
print('{:12s} rounds={}, eval_interval={}'.format(
    '[Running]', fed_args.num_rounds, fed_args.eval_interval))
print('{:12s} seed={}, fix_seed={}'.format('[Randomness]', script_args.seed,'True'))
print('{:12s} graph={}'.format('[Graph]', fed_args.graph))
if qat_args.use_qat:
    print('{:12s} use_qat=True, bits=({},{},{})'.format(
        '[QAT]', qat_args.qat_bits_high, qat_args.qat_bits_mid, qat_args.qat_bits_low))
print('-------------------------------------------')

print('len of local datasets: {}'.format(
    [len(local_datasets[i]) for i in range(fed_args.num_clients)]
))
print('sets of labels of clients: {}'.format(
    [set(local_datasets[i]['labels']) for i in range(fed_args.num_clients)]
))

# ===== Round-0 evaluation (BEFORE any training) =====
print(">> ==================== Round 0 (Before Training) ====================")
avg0 = average_state_dicts(local_dict_list)  # all clients identical at init
set_peft_model_state_dict(model, avg0)

metrics0 = eval_trainer.evaluate(metric_key_prefix="test")
test_loss0 = float(metrics0.get("test_loss", np.nan))

eval_loss_list.append(test_loss0)
print({"round": 0, "test_loss": test_loss0, **metrics0}, flush=True)

for round in tqdm(range(1, fed_args.num_rounds+1)):

    clients_this_round = get_clients_this_round(fed_args, round)
    regular_clients_this_round = [c for c in clients_this_round if c in regular_clients]
    poisoned_clients_this_round = [c for c in clients_this_round if c in poisoned_clients]
    new_lr = cosine_learning_rate(round, fed_args.num_rounds, script_args.learning_rate, 1e-6)      # manually schedule the learning rate
    training_args = get_training_args(script_args, new_lr)

    print(f">> ==================== Round {round} : Regular: {regular_clients_this_round} Poisoned: {poisoned_clients_this_round} lr: {new_lr}  ====================")

    # ===== QAT: Compute sensitivity and bit allocation for this round =====
    round_bit_allocation = {}
    if qat_args.use_qat and bit_allocator is not None:
        sensitivities = sensitivity_analyzer.compute_sensitivity()
        current_loss = eval_loss_list[-1] if eval_loss_list else None
        prev_loss = eval_loss_list[-2] if len(eval_loss_list) >= 2 else None
        round_bit_allocation = bit_allocator.compute_allocation(
            sensitivities=sensitivities, round_idx=round,
            current_loss=current_loss, prev_loss=prev_loss,
        )
        phase_name = bit_allocator.curriculum.get_phase_name(round)
        phase_progress = bit_allocator.curriculum.get_progress(round)
        print(f"[QAT] Round {round} | Phase: {phase_name} ({phase_progress:.1%}) | "
              f"Layers: {len(round_bit_allocation)}")
        qat_round_allocations.append(round_bit_allocation.copy())

    for client in range(fed_args.num_clients):
        # sync the global model to the local model
        set_peft_model_state_dict(model, local_dict_list[client])
        sub_dataset = get_dataset_this_round(local_datasets[client], round, fed_args, script_args)      # get the required sub-dataset for this round

        # conducting label poisoning attacks if specified
        if fed_args.attack is not None:
            if client in poisoned_clients_this_round:
                sub_dataset = label_poisoning_attacks_in_text_generation(fed_args, sub_dataset, model)

        # ===== QAT: Apply fake quantization before local training =====
        if qat_args.use_qat and round_bit_allocation:
            if per_client_bits is not None:
                client_bit_width = per_client_bits[client]
                client_allocation = {name: client_bit_width for name in round_bit_allocation}
            else:
                client_allocation = round_bit_allocation
            apply_qat_to_model(model, client_allocation, target_modules=qat_target_modules)

        # ===== Train local model on the client side =====
        trainer = SFTTrainer(
                model=model,
                tokenizer=tokenizer,
                args=training_args,
                max_seq_length=script_args.seq_length,
                train_dataset=sub_dataset,
                formatting_func=formatting_prompts_func,
                data_collator=data_collator,
                )

        # ===== Train local model on the client side =====
        trainer.train()

        # ===== QAT: Remove fake quantization after training =====
        if qat_args.use_qat:
            noise_stats = compute_model_quantization_noise(model)
            if noise_stats:
                avg_noise = sum(noise_stats.values()) / len(noise_stats)
                qat_round_noise.append(avg_noise)
            update_qat_params(model)
            remove_qat_from_model(model)

        local_dict_list[client] = copy.deepcopy(get_peft_model_state_dict(model))   # copy is needed!

    # ===== Aggregation step =====
    # decentralized aggregation: use dec_aggregate for each node over its neighbors
    new_local = [None] * fed_args.num_clients
    for i in range(fed_args.num_clients):
        new_local[i] = dec_aggregate(fed_args, i, clients_this_round, local_dict_list, sample_num_list, G)
    local_dict_list = new_local

    # ===== QAT: Log round statistics =====
    if qat_args.use_qat and round % 50 == 0 and round > 0:
        if qat_round_noise:
            avg_noise_this_round = sum(qat_round_noise[-fed_args.num_clients:]) / min(fed_args.num_clients, len(qat_round_noise))
            print(f"[QAT] Round {round} | Avg quantization noise: {avg_noise_this_round:.6f}")
        if bit_allocator:
            savings = bit_allocator.get_communication_savings()
            print(f"[QAT] Round {round} | Communication ratio vs FP32: {savings:.1%}")

    # ===== Save the model =====
    if round % fed_args.save_model_freq == 0 and round > 0:
        trainer.save_model(os.path.join(script_args.output_dir, f"checkpoint-{round}"))

# ===== Save QAT analysis results =====
if qat_args.use_qat:
    if sensitivity_analyzer:
        sensitivity_analyzer.detach_hooks()

    if qat_args.qat_save_sensitivity and sensitivity_analyzer:
        import json
        sensitivity_path = os.path.join(script_args.output_dir, "qat_sensitivity.json")
        with open(sensitivity_path, 'w') as f:
            json.dump({
                'sensitivity_history': bit_allocator.sensitivity_history if bit_allocator else {},
                'allocation_history': [{k: int(v) for k, v in alloc.items()} for alloc in qat_round_allocations],
                'noise_history': [float(n) for n in qat_round_noise],
                'communication_savings': bit_allocator.get_communication_savings() if bit_allocator else None,
            }, f, indent=2)
        print(f"[QAT] Saved sensitivity analysis to {sensitivity_path}")

    import json
    allocation_path = os.path.join(script_args.output_dir, "qat_allocation_history.json")
    with open(allocation_path, 'w') as f:
        json.dump([{k: int(v) for k, v in alloc.items()} for alloc in qat_round_allocations], f, indent=2)
    print(f"[QAT] Saved allocation history to {allocation_path}")

np.save(os.path.join(script_args.output_dir, "eval_loss_list.npy"), np.array(eval_loss_list))
print("Evaluation loss list:", eval_loss_list)
