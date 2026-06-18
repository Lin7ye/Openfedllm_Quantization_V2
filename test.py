import transformers
import torch

# model_id = "/home/lingqing/pengj/Llama-3.1-8B"
# model_id = "/home/lingqing/pengj/mistral-7B"
# model_id = "/home/lingqing/pengj/GPT2-Small"
model_id = "/home/lingqing/pengj/Qwen2.5-Math-7B"

pipe = transformers.pipeline(
    "text-generation",
    model=model_id,
    model_kwargs={"dtype": torch.bfloat16},
    device_map="auto",
)

while True:
    prompt = input("You: ")
    if prompt.strip().lower() in ["exit", "quit"]:
        break
    out = pipe(prompt, max_new_tokens=1000)
    print("Model:", out[0]["generated_text"])