#!/usr/bin/env python3
"""
resources_compare.py

比较 federated learning 中行政与去中心化聚合器的计算开销、显存/内存占用、收敛速度。

该脚本通过调用以下主脚本来运行实验：
- main_cen_sft_instruction.py
- main_cen_sft_classification_llama.py
- main_dec_sft_instruction.py
- main_dec_sft_classification_llama.py

默认比较：
- 中央聚合器：fedavg
- 去中心化加权均值：meanW
- 去中心化鲁棒聚合器：trimean、rfa、cc

使用示例：
    python resources_compare.py --num-rounds 2 --max-steps 2 --dataset-sample 1000 --batch-size 1
"""

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

try:
    import psutil
except ImportError:
    psutil = None

try:
    import numpy as np
except ImportError:
    np = None

ROOT = Path(__file__).resolve().parent

TASK_CONFIGS = {
    "instruction": {
        "model_name_or_path": "/home/lingqing/pengj/Qwen2.5-Math-7B",
        "local_data_dir": "./data/",
        "dataset_name": "state_tactic_pairs",
        "dataset_sample": 56407,
        "seq_length": 2048,
        "gradient_accumulation_steps": 1,
        "peft_lora_r": 32,
        "peft_lora_alpha": 64,
        "template": "qwen",
        "trust_remote_code": True,
    },
    "classification": {
        "model_name_or_path": "/home/lingqing/pengj/Llama-3.1-8B",
        "local_data_dir": "./data/",
        "dataset_name": "ag_news",
        "dataset_sample": 7680,
        "seq_length": 8192,
        "gradient_accumulation_steps": 1,
        "peft_lora_r": 32,
        "peft_lora_alpha": 64,
        "template": "qwen",
        "trust_remote_code": True,
    },
}

EXPERIMENTS = [
    {
        "name": "cen_instruction_fedavg",
        "script": "main_cen_sft_instruction.py",
        "fed_alg": "fedavg",
        "graph": None,
        "num_clients": 8,
        "sample_clients": 8,
        "num_poisoned_clients": 1,
        "task": "instruction",
    },
    {
        "name": "cen_instruction_trimean",
        "script": "main_cen_sft_instruction.py",
        "fed_alg": "trimean",
        "graph": None,
        "num_clients": 8,
        "sample_clients": 8,
        "num_poisoned_clients": 1,
        "task": "instruction",
    },
    {
        "name": "cen_instruction_faba",
        "script": "main_cen_sft_instruction.py",
        "fed_alg": "faba",
        "graph": None,
        "num_clients": 8,
        "sample_clients": 8,
        "num_poisoned_clients": 1,
        "task": "instruction",
    },
    {
        "name": "cen_instruction_cc",
        "script": "main_cen_sft_instruction.py",
        "fed_alg": "cc=0.1",
        "graph": None,
        "num_clients": 8,
        "sample_clients": 8,
        "num_poisoned_clients": 1,
        "task": "instruction",
    },
    # {
    #     "name": "cen_classification_fedavg",
    #     "script": "main_cen_sft_classification_llama.py",
    #     "fed_alg": "fedavg",
    #     "graph": None,
    #     "num_clients": 4,
    #     "sample_clients": 4,
    #     "num_poisoned_clients": 1,
    #     "task": "classification",
    # },
    # {
    #     "name": "cen_classification_trimean",
    #     "script": "main_cen_sft_classification_llama.py",
 #     "fed_alg": "trimean",
    #     "graph": None,
    #     "num_clients": 4,
    #     "sample_clients": 4,
    #     "num_poisoned_clients": 1,
    #     "task": "classification",
    # },
    # {
    #     "name": "cen_classification_faba",
    #     "script": "main_cen_sft_classification_llama.py",
    #     "fed_alg": "faba",
    #     "graph": None,
    #     "num_clients": 4,
    #     "sample_clients": 4,
    #     "num_poisoned_clients": 1,
    #     "task": "classification",
    # },
    # {
    #     "name": "cen_classification_cc",
    #     "script": "main_cen_sft_classification_llama.py",
    #     "fed_alg": "cc=0.1",
    #     "graph": None,
    #     "num_clients": 4,
    #     "sample_clients": 4,
    #     "num_poisoned_clients": 1,
    #     "task": "classification",
    # },
    {
        "name": "dec_instruction_meanW",
        "script": "main_dec_sft_instruction.py",
        "fed_alg": "meanW",
        "graph": "Fan_n=8_b=1",
        "num_clients": 8,
        "sample_clients": 8,
        "num_poisoned_clients": 1,
        "task": "instruction",
    },
    {
        "name": "dec_instruction_trimean",
        "script": "main_dec_sft_instruction.py",
        "fed_alg": "trimean",
        "graph": "Fan_n=8_b=1",
        "num_clients": 8,
        "sample_clients": 8,
        "num_poisoned_clients": 1,
        "task": "instruction",
    },
    {
        "name": "dec_instruction_rfa",
        "script": "main_dec_sft_instruction.py",
        "fed_alg": "rfa",
        "graph": "Fan_n=8_b=1",
        "num_clients": 8,
        "sample_clients": 8,
        "num_poisoned_clients": 1,
        "task": "instruction",
    },
    {
        "name": "dec_instruction_faba",
        "script": "main_dec_sft_instruction.py",
        "fed_alg": "faba",
        "graph": "Fan_n=8_b=1",
        "num_clients": 8,
        "sample_clients": 8,
        "num_poisoned_clients": 1,
        "task": "instruction",
    },
    {
        "name": "dec_instruction_cc",
        "script": "main_dec_sft_instruction.py",
        "fed_alg": "cc=0.01",
        "graph": "Fan_n=8_b=1",
        "num_clients": 8,
        "sample_clients": 8,
        "num_poisoned_clients": 1,
        "task": "instruction",
    },
    {
        "name": "dec_instruction_ios",
        "script": "main_dec_sft_instruction.py",
        "fed_alg": "ios",
        "graph": "Fan_n=8_b=1",
        "num_clients": 8,
        "sample_clients": 8,
        "num_poisoned_clients": 1,
        "task": "instruction",
    },
    {
        "name": "dec_instruction_cg",
        "script": "main_dec_sft_instruction.py",
        "fed_alg": "cg=0.01",
        "graph": "Fan_n=8_b=1",
        "num_clients": 8,
        "sample_clients": 8,
        "num_poisoned_clients": 1,
        "task": "instruction",
    },
    # {
    #     "name": "dec_classification_meanW",
    #     "script": "main_dec_sft_classification_llama.py",
    #     "fed_alg": "meanW",
    #     "graph": "Fan_n=4_b=1",
    #     "num_clients": 4,
    #     "sample_clients": 4,
    #     "num_poisoned_clients": 1,
    #     "task": "classification",
    # },
    # {
    #     "name": "dec_classification_faba",
    #     "script": "main_dec_sft_classification_llama.py",
    #     "fed_alg": "faba",
    #     "graph": "Fan_n=4_b=1",
    #     "num_clients": 4,
    #     "sample_clients": 4,
    #     "num_poisoned_clients": 1,
    #     "task": "classification",
    # },
    # {
    #     "name": "dec_classification_trimean",
    #     "script": "main_dec_sft_classification_llama.py",
    #     "fed_alg": "trimean",
    #     "graph": "Fan_n=4_b=1",
    #     "num_clients": 4,
    #     "sample_clients": 4,
    #     "num_poisoned_clients": 1,
    #     "task": "classification",
    # },
    # {
    #     "name": "dec_classification_rfa",
    #     "script": "main_dec_sft_classification_llama.py",
    #     "fed_alg": "rfa",
    #     "graph": "Fan_n=4_b=1",
    #     "num_clients": 4,
    #     "sample_clients": 4,
    #     "num_poisoned_clients": 1,
    #     "task": "classification",
    # },
    # {
    #     "name": "dec_classification_cc",
    #     "script": "main_dec_sft_classification_llama.py",
    #     "fed_alg": "cc=0.01",
    #     "graph": "Fan_n=4_b=1",
    #     "num_clients": 4,
    #     "sample_clients": 4,
    #     "num_poisoned_clients": 1,
    #     "task": "classification",
    # },
    # {
    #     "name": "dec_classification_ios",
    #     "script": "main_dec_sft_classification_llama.py",
    #     "fed_alg": "ios",
    #     "graph": "Fan_n=4_b=1",
    #     "num_clients": 4,
    #     "sample_clients": 4,
    #     "num_poisoned_clients": 1,
    #     "task": "classification",
    # },
    # {
    #     "name": "dec_classification_cg",
    #     "script": "main_dec_sft_classification_llama.py",
    #     "fed_alg": "cg=0.01",
    #     "graph": "Fan_n=4_b=1",
    #     "num_clients": 4,
    #     "sample_clients": 4,
    #     "num_poisoned_clients": 1,
    #     "task": "classification",
    # },
]


def parse_args():
    parser = argparse.ArgumentParser(description="资源比较：中央/去中心化聚合器运行指标")
    parser.add_argument("--output-dir", type=str, default="output/resources_compare",
                        help="实验结果保存目录")
    parser.add_argument("--num-rounds", type=int, default=2,
                        help="训练轮数（用于快速比较）")
    parser.add_argument("--max-steps", type=int, default=2,
                        help="每个客户端本地训练的最大步数")
    parser.add_argument("--dataset-sample", type=int, default=None,
                        help="从数据集中抽取的样本数量，用于快速实验，默认使用任务配置值")
    parser.add_argument("--batch-size", type=int, default=1,
                        help="每个客户端训练批次大小")
    parser.add_argument("--num-clients", type=int, default=2,
                        help="客户端数量")
    parser.add_argument("--sample-clients", type=int, default=2,
                        help="每轮采样客户端数量")
    parser.add_argument("--num-poisoned-clients", type=int, default=0,
                        help="伪造客户端数量，鲁棒聚合实验可设为 0 或更少")
    parser.add_argument("--eval-interval", type=int, default=1,
                        help="评估间隔轮数")
    parser.add_argument("--task-types", nargs="*", default=["instruction", "classification"],
                        choices=["instruction", "classification"],
                        help="选择要比较的任务类型")
    parser.add_argument("--aggregators", nargs="*", default=["fedavg", "trimean", "faba", "cc=0.1", "meanW", "cc=0.01", "ios", "cg=0.01", "rfa"],
                        help="要比较的聚合器名称")
    parser.add_argument("--dry-run", action="store_true",
                        help="只打印将执行的命令，不实际运行")
    return parser.parse_args()


def find_script(script_name: str) -> Path:
    script_path = ROOT / script_name
    if not script_path.exists():
        raise FileNotFoundError(f"脚本不存在: {script_path}")
    return script_path


def build_command(script_path: Path, fed_alg: str, graph: str, task: str, args: argparse.Namespace, experiment_output_dir: Path, override: dict = None) -> list:
    command = [sys.executable, str(script_path)]
    command += ["--fed_alg", fed_alg]
    command += ["--num_rounds", str(args.num_rounds)]
    command += ["--max_steps", str(args.max_steps)]
    command += ["--batch_size", str(args.batch_size)]
    if override is None:
        override = {}

    if override.get("num_clients") is not None:
        command += ["--num_clients", str(override["num_clients"])]
    elif args.num_clients is not None:
        command += ["--num_clients", str(args.num_clients)]

    if override.get("sample_clients") is not None:
        command += ["--sample_clients", str(override["sample_clients"])]
    elif args.sample_clients is not None:
        command += ["--sample_clients", str(args.sample_clients)]

    if override.get("num_poisoned_clients") is not None:
        command += ["--num_poisoned_clients", str(override["num_poisoned_clients"])]
    elif args.num_poisoned_clients is not None:
        command += ["--num_poisoned_clients", str(args.num_poisoned_clients)]

    command += ["--eval_interval", str(args.eval_interval)]
    command += ["--attack", "static_label_flipping"]

    task_config = TASK_CONFIGS.get(task, {})
    command += ["--model_name_or_path", task_config.get("model_name_or_path")]
    command += ["--local_data_dir", task_config.get("local_data_dir")]
    command += ["--dataset_name", task_config.get("dataset_name")]
    if args.dataset_sample is not None:
        command += ["--dataset_sample", str(args.dataset_sample)]
    else:
        command += ["--dataset_sample", str(task_config.get("dataset_sample"))]
    command += ["--seq_length", str(task_config.get("seq_length"))]
    command += ["--gradient_accumulation_steps", str(task_config.get("gradient_accumulation_steps"))]
    command += ["--peft_lora_r", str(task_config.get("peft_lora_r"))]
    command += ["--peft_lora_alpha", str(task_config.get("peft_lora_alpha"))]
    command += ["--use_peft"]
    command += ["--trust_remote_code", str(task_config.get("trust_remote_code"))]
    command += ["--template", task_config.get("template")]
    command += ["--output_dir", str(experiment_output_dir)]
    if graph is not None:
        command += ["--graph", graph]
    return command


def get_gpu_memory(pid: int) -> int:
    try:
        import pynvml
    except ImportError:
        return 0
    try:
        pynvml.nvmlInit()
        device_count = pynvml.nvmlDeviceGetCount()
        total_mem = 0
        for dev_index in range(device_count):
            handle = pynvml.nvmlDeviceGetHandleByIndex(dev_index)
            procs = pynvml.nvmlDeviceGetComputeRunningProcesses(handle)
            for proc in procs:
                if proc.pid == pid:
                    total_mem += proc.usedGpuMemory
        pynvml.nvmlShutdown()
        return int(total_mem)
    except Exception:
        return 0


def monitor_process(proc: subprocess.Popen, interval: float = 0.5):
    monitor = {
        "peak_rss": 0,
        "peak_vms": 0,
        "gpu_peak": 0,
        "samples": 0,
    }
    if psutil is None:
        return monitor

    try:
        p = psutil.Process(proc.pid)
    except psutil.NoSuchProcess:
        return monitor

    while proc.poll() is None:
        try:
            mem = p.memory_info()
            monitor["peak_rss"] = max(monitor["peak_rss"], getattr(mem, "rss", 0))
            monitor["peak_vms"] = max(monitor["peak_vms"], getattr(mem, "vms", 0))
            if get_gpu_memory(proc.pid):
                monitor["gpu_peak"] = max(monitor["gpu_peak"], get_gpu_memory(proc.pid))
            monitor["samples"] += 1
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            break
        time.sleep(interval)

    try:
        mem = p.memory_info()
        monitor["peak_rss"] = max(monitor["peak_rss"], getattr(mem, "rss", 0))
        monitor["peak_vms"] = max(monitor["peak_vms"], getattr(mem, "vms", 0))
        if get_gpu_memory(proc.pid):
            monitor["gpu_peak"] = max(monitor["gpu_peak"], get_gpu_memory(proc.pid))
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        pass
    return monitor


def run_experiment(experiment: dict, args: argparse.Namespace, output_dir: Path, dry_run: bool = False) -> dict:
    script_path = find_script(experiment["script"])
    experiment_output_dir = output_dir / experiment["name"]
    experiment_output_dir.mkdir(parents=True, exist_ok=True)
    override = {
        "num_clients": experiment.get("num_clients"),
        "sample_clients": experiment.get("sample_clients"),
        "num_poisoned_clients": experiment.get("num_poisoned_clients"),
    }
    command = build_command(script_path, experiment["fed_alg"], experiment["graph"], experiment["task"], args, experiment_output_dir, override)
    log_path = experiment_output_dir / "run.log"

    if dry_run:
        return {
            "name": experiment["name"],
            "command": shlex.join(command),
            "status": "dry-run",
            "returncode": 0,
            "wall_time_s": 0,
            "peak_rss_bytes": 0,
            "peak_vms_bytes": 0,
            "peak_gpu_bytes": 0,
            "output_dir": str(experiment_output_dir),
        }

    print(f"\n[Experiment] {experiment['name']}")
    print(f"Command: {shlex.join(command)}")
    print(f"Log: {log_path}")

    with open(log_path, "w", encoding="utf-8") as log_file:
        proc = subprocess.Popen(
            command,
            cwd=str(ROOT),
            stdout=log_file,
            stderr=subprocess.STDOUT,
            env=dict(os.environ, CUDA_VISIBLE_DEVICES="0,1,2"),
        )
        start = time.time()
        monitor = monitor_process(proc)
        returncode = proc.wait()
        elapsed = time.time() - start

    result = {
        "name": experiment["name"],
        "script": str(script_path),
        "command": shlex.join(command),
        "status": "success" if returncode == 0 else "failed",
        "returncode": returncode,
        "wall_time_s": round(elapsed, 2),
        "peak_rss_bytes": monitor.get("peak_rss", 0),
        "peak_vms_bytes": monitor.get("peak_vms", 0),
        "peak_gpu_bytes": monitor.get("gpu_peak", 0),
        "output_dir": str(experiment_output_dir),
    }

    metrics = load_eval_metrics(experiment_output_dir)
    if metrics:
        result.update(metrics)

    return result


def find_metric_file(experiment_output_dir: Path, filename: str) -> Path:
    if (experiment_output_dir / filename).exists():
        return experiment_output_dir / filename
    for child in experiment_output_dir.rglob(filename):
        return child
    return None


def load_eval_metrics(experiment_output_dir: Path) -> dict:
    if np is None:
        return {}
    out = {}
    loss_path = find_metric_file(experiment_output_dir, "eval_loss_list.npy")
    if loss_path is not None:
        try:
            loss_list = np.load(loss_path)
            out["eval_loss_list"] = loss_list.tolist()
            out["final_eval_loss"] = float(loss_list[-1]) if len(loss_list) > 0 else None
        except Exception:
            pass
    acc_path = find_metric_file(experiment_output_dir, "eval_accuracy_list.npy")
    if acc_path is not None:
        try:
            acc_list = np.load(acc_path)
            out["eval_accuracy_list"] = acc_list.tolist()
            out["final_eval_accuracy"] = float(acc_list[-1]) if len(acc_list) > 0 else None
        except Exception:
            pass
    return out


def filter_experiments(args: argparse.Namespace):
    filtered = []
    for exp in EXPERIMENTS:
        if exp["task"] not in args.task_types:
            continue
        if args.aggregators and exp["fed_alg"] not in args.aggregators:
            continue
        filtered.append(exp)
    return filtered


def summarize_results(results: list, output_dir: Path):
    summary_path = output_dir / "compare_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n比较结果已保存到 {summary_path}")
    print("\nSummary:")
    for res in results:
        print("-", res["name"], res["status"], f"time={res['wall_time_s']}s", 
              f"rss={res['peak_rss_bytes']:,} bytes", 
              f"gpu={res['peak_gpu_bytes']:,} bytes", 
              f"final_loss={res.get('final_eval_loss', None)}", 
              f"final_acc={res.get('final_eval_accuracy', None)}")


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    experiments = filter_experiments(args)

    if len(experiments) == 0:
        raise ValueError("没有待比较的实验，请检查 --task-types 和 --aggregators 参数")

    print(f"将运行 {len(experiments)} 个实验，结果保存在 {output_dir}")
    results = []
    for experiment in experiments:
        result = run_experiment(experiment, args, output_dir, dry_run=args.dry_run)
        results.append(result)
        if result["status"] != "success" and not args.dry_run:
            print(f"警告：实验 {experiment['name']} 返回码 {result['returncode']}，请检查日志 {result['output_dir']}/run.log")
    summarize_results(results, output_dir)


if __name__ == "__main__":
    main()
