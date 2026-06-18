from dataclasses import dataclass, field, asdict
from typing import Optional
from transformers import HfArgumentParser, TrainingArguments, BitsAndBytesConfig
from peft import LoraConfig, TaskType
import os
import json
from accelerate import Accelerator
import torch
from datetime import datetime, timedelta


# Define and parse arguments.
@dataclass
class FedArguments:
    fed_alg: Optional[str] = field(default="fedavg", metadata={"help": "the algorithm to use"})
    num_rounds: Optional[int] = field(default=500, metadata={"help": "the number of rounds"})
    num_clients: Optional[int] = field(default=2, metadata={"help": "the number of clients"})
    sample_clients: Optional[int] = field(default=2, metadata={"help": "the number of clients to sample"})
    split_strategy: Optional[str] = field(default="iid", metadata={"help": "the split strategy"})
    prox_mu: Optional[float] = field(default=0.01, metadata={"help": "the mu parameter of FedProx"})
    fedopt_tau: Optional[float] = field(default=1e-3, metadata={"help": "the tau parameter of FedAdagrad, FedYogi and FedAdam"})
    fedopt_eta: Optional[float] = field(default=1e-3, metadata={"help": "the global learning rate parameter of FedAdagrad, FedYogi and FedAdam"})
    fedopt_beta1: Optional[float] = field(default=0.9, metadata={"help": "the beta1 parameter of FedYogi and FedAdam"})
    fedopt_beta2: Optional[float] = field(default=0.99, metadata={"help": "the beta2 parameter of FedYogi and FedAdam"})
    save_model_freq: Optional[int] = field(default=50, metadata={"help": "the frequency to save the model. 50 means save every 50 rounds"})
    num_poisoned_clients: Optional[int] = field(default=2, metadata={"help": "the number of poisoned clients in the set of sampled clients"})
    attack: Optional[str] = field(default=None, metadata={"help": "the type of attack to perform"})
    eval_interval: Optional[int] = field(default=10, metadata={"help": "the interval to evaluate the global model"})
    graph: Optional[str] = field(default=None, metadata={"help": "type of communication graph for decentralized aggregation (e.g. 'Complete','Line', etc). None means central server"})

@dataclass
class QATArguments:
    """Quantization-Aware Training configuration for federated fine-tuning."""
    use_qat: Optional[bool] = field(default=False, metadata={"help": "Enable Quantization-Aware Training"})
    qat_bits_high: Optional[int] = field(default=8, metadata={"help": "Bit-width for high-sensitivity layers"})
    qat_bits_mid: Optional[int] = field(default=4, metadata={"help": "Bit-width for medium-sensitivity layers"})
    qat_bits_low: Optional[int] = field(default=4, metadata={"help": "Bit-width for low-sensitivity layers"})
    qat_phase_ratios: Optional[str] = field(default="0.3,0.4,0.3", metadata={"help": "Phase ratios for quantization curriculum (comma-separated: phase1,phase2,phase3)"})
    qat_sensitivity_ema: Optional[float] = field(default=0.99, metadata={"help": "EMA decay for sensitivity statistics"})
    qat_target_modules: Optional[str] = field(default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj", metadata={"help": "Target modules for QAT (comma-separated)"})
    qat_use_channel_wise: Optional[bool] = field(default=True, metadata={"help": "Use per-channel quantization (more accurate) vs per-tensor"})
    qat_save_sensitivity: Optional[bool] = field(default=True, metadata={"help": "Save sensitivity analysis results"})
    qat_use_curriculum: Optional[bool] = field(default=True, metadata={"help": "Use training-stage adaptive quantization curriculum"})
    qat_communication_weighted: Optional[bool] = field(default=True, metadata={"help": "Use precision-aware weighted aggregation in federated learning"})
    qat_bits_per_client: Optional[str] = field(default=None, metadata={"help": "Per-client bit-width override, e.g. 4,8,4,8 for 4 clients"})
    qat_min_compression: Optional[float] = field(default=0.125, metadata={"help": "Minimum compression ratio bits/32"})
    qat_max_compression: Optional[float] = field(default=1.0, metadata={"help": "Maximum compression ratio bits/32"})

@dataclass
class ScriptArguments:

    model_name_or_path: Optional[str] = field(default="meta-llama/Llama-2-7b-hf", metadata={"help": "the model name"})
    dataset_name: Optional[str] = field(
        default="lucasmccabe-lmi/CodeAlpaca-20k", metadata={"help": "the dataset name"}
    )
    log_with: Optional[str] = field(default="none", metadata={"help": "use 'wandb' to log with wandb"})
    learning_rate: Optional[float] = field(default=2e-5, metadata={"help": "the learning rate"})    # vicuna and alpaca use 2e-5
    batch_size: Optional[int] = field(default=16, metadata={"help": "the batch size"})
    seq_length: Optional[int] = field(default=512, metadata={"help": "Input sequence length"})
    gradient_accumulation_steps: Optional[int] = field(
        default=1, metadata={"help": "the number of gradient accumulation steps"}
    )
    load_in_8bit: Optional[bool] = field(default=False, metadata={"help": "load the model in 8 bits precision"})
    load_in_4bit: Optional[bool] = field(default=False, metadata={"help": "load the model in 4 bits precision"})
    use_peft: Optional[bool] = field(default=True, metadata={"help": "Wether to use PEFT or not to train adapters"})
    trust_remote_code: Optional[bool] = field(default=False, metadata={"help": "Enable `trust_remote_code`"})
    output_dir: Optional[str] = field(default="output", metadata={"help": "the output directory"})
    peft_lora_r: Optional[int] = field(default=8, metadata={"help": "the r parameter of the LoRA adapters"})
    peft_lora_alpha: Optional[int] = field(default=16, metadata={"help": "the alpha parameter of the LoRA adapters"})
    logging_steps: Optional[int] = field(default=100, metadata={"help": "the number of logging steps"})
    use_auth_token: Optional[bool] = field(default=False, metadata={"help": "Use HF auth token to access the model"})   # token and use_auth_token cannot be used together
    num_train_epochs: Optional[int] = field(default=3, metadata={"help": "the number of training epochs"})
    max_steps: Optional[int] = field(default=10, metadata={"help": "the number of training steps"})
    save_steps: Optional[int] = field(
        default=1000, metadata={"help": "Number of updates steps before two checkpoint saves"}
    )
    save_total_limit: Optional[int] = field(default=10, metadata={"help": "Limits total number of checkpoints."})
    push_to_hub: Optional[bool] = field(default=False, metadata={"help": "Push the model to HF Hub"})
    hub_model_id: Optional[str] = field(default=None, metadata={"help": "The name of the model on HF Hub"})
    gradient_checkpointing: Optional[bool] = field(default=True, metadata={"help": "Enable gradient checkpointing"})
    template: Optional[str] = field(default="alpaca", metadata={"help": "the template to use"})
    seed: Optional[int] = field(default=2025, metadata={"help": "the seed to use"})
    dpo_beta: Optional[float] = field(default=0.1, metadata={"help": "the beta parameter of DPO"})
    dataset_sample: Optional[int] = field(default=20000, metadata={"help": "the number of samples to use from the dataset"})
    local_data_dir: Optional[str] = field(default=None, metadata={"help": "the local data directory if you want to use downloaded data"})

parser = HfArgumentParser((ScriptArguments, FedArguments, QATArguments))
script_args, fed_args, qat_args = parser.parse_args_into_dataclasses()

# ===== Define the LoraConfig =====
if script_args.use_peft:
    peft_config = LoraConfig(
        r=script_args.peft_lora_r,
        lora_alpha=script_args.peft_lora_alpha,
        lora_dropout=0.05,
        bias="none",
        # task_type="CAUSAL_LM",
        target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
        # "score", # this setting is not recommended in practice, since the classification head usually has a small number of parameters
        ],
        # task_type=TaskType.CAUSAL_LM,
        task_type=TaskType.SEQ_CLS,
        modules_to_save=["score"],
    )
else:
    peft_config = None

def get_config():
    return script_args, fed_args, peft_config, qat_args

# ===== Define the training arguments =====
def get_training_args(script_args, new_lr):
    training_args = TrainingArguments(
        output_dir=script_args.output_dir,
        per_device_train_batch_size=script_args.batch_size,
        gradient_accumulation_steps=script_args.gradient_accumulation_steps,
        learning_rate=new_lr,
        logging_steps=script_args.logging_steps,
        num_train_epochs=script_args.num_train_epochs,
        max_steps=script_args.max_steps,
        report_to=script_args.log_with,
        save_steps=script_args.save_steps,
        save_total_limit=script_args.save_total_limit,
        push_to_hub=script_args.push_to_hub,
        hub_model_id=script_args.hub_model_id,
        gradient_checkpointing=script_args.gradient_checkpointing,
        lr_scheduler_type="constant",
        disable_tqdm=True,   # 关键参数
    )
    return training_args

def get_model_config(script_args):
    if script_args.load_in_8bit and script_args.load_in_4bit:
        raise ValueError("You can't load the model in 8 bits and 4 bits at the same time")
    elif script_args.load_in_8bit:
        quantization_config = BitsAndBytesConfig(
            load_in_8bit=script_args.load_in_8bit
        )
        # Copy the model to each device
        device_map = {"": Accelerator().local_process_index}
        torch_dtype = torch.bfloat16
    elif script_args.load_in_4bit:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=script_args.load_in_4bit,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        # Copy the model to each device
        device_map = {"": Accelerator().local_process_index}
        torch_dtype = torch.bfloat16
    else:
        device_map = None
        quantization_config = None
        torch_dtype = None
    return device_map, quantization_config, torch_dtype

# def save_config(script_args, fed_args):
#     now_time = (datetime.now()).strftime("%Y%m%d%H%M%S")
#     dataset_name_split = os.path.basename(script_args.dataset_name)
#     output_dir = f"{script_args.output_dir}/{dataset_name_split}_{script_args.dataset_sample}_{fed_args.fed_alg}_c{fed_args.num_clients}s{fed_args.sample_clients}_i{script_args.max_steps}_b{script_args.batch_size}a{script_args.gradient_accumulation_steps}_l{script_args.seq_length}_r{script_args.peft_lora_r}a{script_args.peft_lora_alpha}_{now_time}"
#     while True:
#         if not os.path.exists(output_dir):
#             os.mkdir(output_dir)
#             break
#         else:
#             now_time = (datetime.now() + timedelta(seconds=1)).strftime("%Y%m%d%H%M%S")
#             output_dir = f"{script_args.output_dir}/{dataset_name_split}_{fed_args.fed_alg}_c{fed_args.num_clients}s{fed_args.sample_clients}_i{script_args.max_steps}_b{script_args.batch_size}a{script_args.gradient_accumulation_steps}_l{script_args.seq_length}_{now_time}"

#     script_args.output_dir = output_dir
#     with open(os.path.join(script_args.output_dir, "args.json"), "w") as f:
#         combined_dict = {
#             "script_args": asdict(script_args),
#             "fed_args": asdict(fed_args),
#         }
#         json.dump(combined_dict, f, indent=4)


def save_config(script_args, fed_args, qat_args=None, use_lora=True):
    dataset_name_split = os.path.basename(script_args.dataset_name)
    model_name = script_args.model_name_or_path.split("/")[-1]
    if fed_args.graph is not None:
        graph_name = fed_args.graph
    else:
        graph_name = "fed"

    # Add QAT suffix if enabled
    qat_suffix = ""
    if qat_args is not None and qat_args.use_qat:
        qat_suffix = "_qat"

    if use_lora:
        output_dir = f"{script_args.output_dir}/{model_name}_lora_r{script_args.peft_lora_r}a{script_args.peft_lora_alpha}_l{script_args.seq_length}_{dataset_name_split}_{script_args.dataset_sample}{qat_suffix}/{graph_name}_n={fed_args.num_clients}_b={fed_args.num_poisoned_clients}/{fed_args.split_strategy}/{fed_args.fed_alg}_i{script_args.max_steps}_b{script_args.batch_size}a{script_args.gradient_accumulation_steps}_{fed_args.attack}_lr{script_args.learning_rate}"
    else:
        output_dir = f"{script_args.output_dir}/{model_name}_l{script_args.seq_length}_{dataset_name_split}_{script_args.dataset_sample}{qat_suffix}/{graph_name}_n={fed_args.num_clients}_b={fed_args.num_poisoned_clients}/{fed_args.split_strategy}/{fed_args.fed_alg}_i{script_args.max_steps}_b{script_args.batch_size}a{script_args.gradient_accumulation_steps}_{fed_args.attack}_lr{script_args.learning_rate}"

    if not os.path.exists(output_dir):
        print(f"[INFO] Saving config to: {output_dir}")
        os.makedirs(output_dir, exist_ok=True)

    script_args.output_dir = output_dir
    with open(os.path.join(script_args.output_dir, "args.json"), "w") as f:
        combined_dict = {
            "script_args": asdict(script_args),
            "fed_args": asdict(fed_args),
        }
        if qat_args is not None:
            combined_dict["qat_args"] = asdict(qat_args)
        json.dump(combined_dict, f, indent=4)