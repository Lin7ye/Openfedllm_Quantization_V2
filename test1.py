from transformers import RobertaTokenizer, RobertaModel
tokenizer = RobertaTokenizer.from_pretrained('/home/lingqing/pengj/Roberta-Large')
model = RobertaModel.from_pretrained('/home/lingqing/pengj/Roberta-Large')
text = "Replace me by any text you'd like."
encoded_input = tokenizer(text, return_tensors='pt')
output = model(**encoded_input)
# Decode output for verification
print(output.last_hidden_state)

