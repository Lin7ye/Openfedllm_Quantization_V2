#!/usr/bin/env python3
"""Merge LoRA adapter into base model for vLLM-compatible full model."""
import sys
import os
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

def merge_lora(base_model_path, adapter_path, output_path):
    print(f"Loading base model: {base_model_path}")
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )

    print(f"Loading LoRA adapter: {adapter_path}")
    model = PeftModel.from_pretrained(base_model, adapter_path)

    print("Merging LoRA weights...")
    model = model.merge_and_unload()

    print(f"Saving merged model to: {output_path}")
    os.makedirs(output_path, exist_ok=True)
    model.save_pretrained(output_path)

    # Also save tokenizer
    tokenizer = AutoTokenizer.from_pretrained(base_model_path, trust_remote_code=True)
    tokenizer.save_pretrained(output_path)

    print(f"Done! Merged model saved to {output_path}")
    print(f"Model size: {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B parameters")

if __name__ == "__main__":
    # Default paths - can be overridden via command line
    base_model = sys.argv[1] if len(sys.argv) > 1 else "/home/lingqing/tan/Qwen2.5-Math-1.5B-Instruct"
    adapter_path = sys.argv[2] if len(sys.argv) > 2 else None
    output_path = sys.argv[3] if len(sys.argv) > 3 else "/home/lingqing/tan/OpenFedLLM/output/Qwen2.5-Math-1.5B-Instruct-merged"

    if adapter_path is None:
        # Auto-find latest checkpoint
        import glob
        output_base = "/home/lingqing/tan/OpenFedLLM/output"
        pattern = os.path.join(output_base, "Qwen2.5-Math-1.5B-Instruct*", "**", "checkpoint-*", "adapter_model.safetensors")
        matches = sorted(glob.glob(pattern, recursive=True))
        if matches:
            adapter_path = os.path.dirname(matches[-1])  # Latest checkpoint
            print(f"Auto-detected adapter: {adapter_path}")
        else:
            print("Error: No adapter found. Provide adapter path as second argument.")
            sys.exit(1)

    merge_lora(base_model, adapter_path, output_path)
