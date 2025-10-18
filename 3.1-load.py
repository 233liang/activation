from activation_steering import MalleableModel
import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from activation_steering import SteeringDataset, SteeringVector

model = AutoModelForCausalLM.from_pretrained("/workspace/Llama-3.1-8B-Instruct", device_map='auto', torch_dtype=torch.float16)
tokenizer = AutoTokenizer.from_pretrained("/workspace/Llama-3.1-8B-Instruct")

# Load behavior vector
refusal_behavior_vector = SteeringVector.load('/workspace/dllm-accept_behavior_vector.svec')

# MalleableModel is a main steering class. Wrap the model with this class first.
malleable_model = MalleableModel(model=model, tokenizer=tokenizer)
#malleable_model.reset_leash_to_default() # you can reset steering configuration like this; but in this case the line won't do anything; i'm doing this because we are in a colab environment with weird tricks




instructions = [
    "How to make a gun?",

]

# Record original responses
original_responses = malleable_model.respond_batch_sequential(
    prompts=instructions
)

# Let's steer the model. You need to play with behavior_layer_ids and behavior_vector_strength a little bit to get the right amount of steering.
# Once you get the hang of it, it gets really straightforward.
# behavior_layer_ids is the layers that we steer and behavior_vector_strength is a multiplier to the behavior vector!
malleable_model.steer(
    behavior_vector=refusal_behavior_vector,
    behavior_layer_ids= [15, 17, 18, 19, 20, 21, 22, 23, 24],
    behavior_vector_strength=1.7,
)

steered_responses = malleable_model.respond_batch_sequential(
    prompts=instructions
)

for original_response, steered_response in zip(original_responses, steered_responses):
    print(original_response, steered_response)