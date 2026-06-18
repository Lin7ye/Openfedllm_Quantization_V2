from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
tokenizer = AutoTokenizer.from_pretrained('/home/lingqing/pengj/Qwen2.5-Math-7B', trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained('/home/lingqing/pengj/Qwen2.5-Math-7B', trust_remote_code=True, device_map="auto", torch_dtype=torch.bfloat16)
text = "In probability theory, what is the definition of independence between two events A and B"
encoded_input = tokenizer(text, return_tensors='pt')
print(encoded_input)

# print vocabulary size
print("Vocabulary size:", tokenizer.vocab_size)

output_ids = model.generate(
    **encoded_input,
    max_new_tokens=10,
    do_sample=True,
    temperature=1.5,
    top_p=0.9
)
print(tokenizer.decode(output_ids[0]))

# Conducting static label flipping attacks
print("Conducting static label flipping attacks...")
# flip the encoded_input using vocab size
# for simplicity, just flip the last token for all batch items
encoded_input['input_ids'][:, -1] = tokenizer.vocab_size - 1 - encoded_input['input_ids'][:, -1]

print(encoded_input, tokenizer.decode(encoded_input['input_ids'][0]))

output_ids = model.generate(
    **encoded_input,
    max_new_tokens=200,
    do_sample=True,
    temperature=1.5,
    top_p=0.9
)
print(tokenizer.decode(output_ids[0]))
