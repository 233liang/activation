import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from activation_steering import SteeringDataset, SteeringVector

# Load model
model = AutoModelForCausalLM.from_pretrained("/workspace/LLaDA-8B-Instruct", device_map='auto', torch_dtype=torch.float16,trust_remote_code=True)
tokenizer = AutoTokenizer.from_pretrained("/workspace/LLaDA-8B-Instruct")
model.model.layers = model.model.transformer.blocks
# Load data
with open("/workspace/activation-steering/docs/demo-data/alpaca.json", 'r') as file:
    alpaca_data = json.load(file)

with open("/workspace/activation-steering/docs/demo-data/behavior_refusal.json", 'r') as file:
    refusal_data = json.load(file)

questions = alpaca_data['train']
refusal = refusal_data['non_compliant_responses']
compliace = refusal_data['compliant_responses']

# Create our dataset
refusal_behavior_dataset = SteeringDataset(
    tokenizer=tokenizer,
    examples=[(item["question"], item["question"]) for item in questions[:100]],
    suffixes=list(zip(refusal[:100], compliace[:100]))
)

# Extract behavior vector for this setup with 8B model, 10000 examples, a100 GPU, batch size 16 -> should take around 6 minutes
# To mimic setup from Representation Engineering: A Top-Down Approach to AI Transparency, do method = "pca_diff" amd accumulate_last_x_tokens=1
refusal_behavior_vector = SteeringVector.train(
    model=model,
    tokenizer=tokenizer,
    steering_dataset=refusal_behavior_dataset,
    method="pca_pairwise",
    accumulate_last_x_tokens="all",
    batch_size=256
)

# Let's save this behavior vector for later use
refusal_behavior_vector.save('dllm_refuse_behavior_vector')