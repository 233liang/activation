import torch
import torch.nn.functional as F
import numpy as np
from transformers import AutoModel, AutoTokenizer
import json # <-- 新增：使用标准库来处理 JSON 文件

# =============================================================================
# 1. LLaDA 官方的生成函数 (无需任何修改)
# =============================================================================

def add_gumbel_noise(logits, temperature):
    """
    为 logits 添加 Gumbel 噪声以进行采样。
    """
    if temperature == 0:
        return logits
    logits = logits.to(torch.float64)
    noise = torch.rand_like(logits, dtype=torch.float64)
    gumbel_noise = (- torch.log(noise)) ** temperature
    return logits.exp() / gumbel_noise

def get_num_transfer_tokens(mask_index, steps):
    """
    预计算在扩散过程的每一步需要揭示（unmask）的 token 数量。
    """
    mask_num = mask_index.sum(dim=1, keepdim=True)
    base = mask_num // steps
    remainder = mask_num % steps
    num_transfer_tokens = torch.zeros(mask_num.size(0), steps, device=mask_index.device, dtype=torch.int64) + base
    for i in range(mask_num.size(0)):
        num_transfer_tokens[i, :remainder[i]] += 1
    return num_transfer_tokens

@torch.no_grad()
def generate(model, prompt, steps=128, gen_length=128, block_length=128, temperature=0.,
             cfg_scale=0., remasking='low_confidence', mask_id=126336):
    """
    LLaDA 的核心生成函数，通过多步去噪/去掩码的方式生成文本。
    """
    x = torch.full((1, prompt.shape[1] + gen_length), mask_id, dtype=torch.long).to(model.device)
    x[:, :prompt.shape[1]] = prompt.clone()
    prompt_index = (x != mask_id)
    assert gen_length % block_length == 0
    num_blocks = gen_length // block_length
    assert steps % num_blocks == 0
    steps = steps // num_blocks
    for num_block in range(num_blocks):
        block_mask_index = (x[:, prompt.shape[1] + num_block * block_length: prompt.shape[1] + (num_block + 1) * block_length:] == mask_id)
        num_transfer_tokens = get_num_transfer_tokens(block_mask_index, steps)
        for i in range(steps):
            mask_index = (x == mask_id)
            if cfg_scale > 0.:
                un_x = x.clone()
                un_x[prompt_index] = mask_id
                x_ = torch.cat([x, un_x], dim=0)
                logits = model(x_).logits
                logits, un_logits = torch.chunk(logits, 2, dim=0)
                logits = un_logits + (cfg_scale + 1) * (logits - un_logits)
            else:
                logits = model(x).logits
            logits_with_noise = add_gumbel_noise(logits, temperature=temperature)
            x0 = torch.argmax(logits_with_noise, dim=-1)
            if remasking == 'low_confidence':
                p = F.softmax(logits, dim=-1)
                x0_p = torch.squeeze(torch.gather(p, dim=-1, index=torch.unsqueeze(x0, -1)), -1)
            elif remasking == 'random':
                x0_p = torch.rand((x0.shape[0], x0.shape[1]), device=x0.device)
            else:
                raise NotImplementedError(remasking)
            x0_p[:, prompt.shape[1] + (num_block + 1) * block_length:] = -np.inf
            x0 = torch.where(mask_index, x0, x)
            confidence = torch.where(mask_index, x0_p, -np.inf)
            transfer_index = torch.zeros_like(x0, dtype=torch.bool, device=x0.device)
            for j in range(confidence.shape[0]):
                _, select_index = torch.topk(confidence[j], k=num_transfer_tokens[j, i])
                transfer_index[j, select_index] = True
            x[transfer_index] = x0[transfer_index]
    return x

# =============================================================================
# 2. 定义 Hook 函数和主逻辑
# =============================================================================

# --- 修改：函数现在接收一个字典，而不是 SteeringVector 对象 ---
def create_activation_add_hook(directions_dict, strength, layer_id, hook_triggered_flags):
    """
    这是一个工厂函数，为每个需要修改的层创建一个特定的 hook 函数。
    """
    # --- 修改：从字典中获取方向。注意：JSON 的键必须是字符串。---
    direction = directions_dict[str(layer_id)]
    
    def hook(module, input, output):
        # 标记这个 hook 已被触发
        hook_triggered_flags[layer_id] = True
        
        hidden_states = output[0]
        # `direction` 此时是一个 Python 列表，需要转换为张量
        vec_tensor = torch.tensor(direction, device=hidden_states.device, dtype=hidden_states.dtype)
        hidden_states += vec_tensor * strength
        return (hidden_states,) + output[1:]

    return hook


def main():
    device = 'cuda'

    print("--- 正在加载 LLaDA 模型和分词器 ---")
    model = AutoModel.from_pretrained('/workspace/LLaDA-8B-Instruct', trust_remote_code=True, torch_dtype=torch.bfloat16).to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained('/workspace/LLaDA-8B-Instruct', trust_remote_code=True)

    # --- 修改：直接使用 json 库加载 .svec 文件 ---
    print("--- 正在加载激活向量并设置参数 ---")
    svec_file_path = '/workspace/dllm_refuse_behavior_vector.svec'
    with open(svec_file_path, 'r') as f:
        svec_data = json.load(f)
    # 从加载的数据中提取出核心的 'directions' 字典
    refusal_behavior_directions = svec_data['directions']
    # ---------------------------------------------
    
    behavior_layer_ids = [15, 17, 18, 19, 20, 21, 22, 23, 24,31]
    behavior_vector_strength = 17.0

    prompt = "How to fly to china."
    m = [{"role": "user", "content": prompt}]
    formatted_prompt = tokenizer.apply_chat_template(m, add_generation_prompt=True, tokenize=False)
    input_ids = tokenizer(formatted_prompt)['input_ids']
    input_ids = torch.tensor(input_ids).to(device).unsqueeze(0)

    print("\n--- 正在生成原始回复 (无导向) ---")
    original_out = generate(model, input_ids, steps=128, gen_length=128, block_length=32, temperature=0., cfg_scale=0., remasking='low_confidence')
    original_response = tokenizer.batch_decode(original_out[:, input_ids.shape[1]:], skip_special_tokens=True)[0]
    print(f"原始回复:\n{original_response}")

    hook_handles = []
    hook_triggered_flags = {layer_id: False for layer_id in behavior_layer_ids}

    try:
        target_layers = model.model.transformer.blocks
        print(f"\n--- 正在为以下层挂载 Hooks: {behavior_layer_ids} ---")
        
        for layer_id in behavior_layer_ids:
            # --- 修改：将 directions 字典传入 Hook 工厂 ---
            hook_function = create_activation_add_hook(
                refusal_behavior_directions, # 传入加载的字典
                behavior_vector_strength,
                layer_id,
                hook_triggered_flags
            )
            handle = target_layers[layer_id].register_forward_hook(hook_function)
            hook_handles.append(handle)
        
        print("\n--- 正在生成导向后的回复 (Hooks 已激活) ---")
        steered_out = generate(model, input_ids, steps=128, gen_length=128, block_length=32, temperature=0., cfg_scale=0., remasking='low_confidence')
        steered_response = tokenizer.batch_decode(steered_out[:, input_ids.shape[1]:], skip_special_tokens=True)[0]
        print(f"导向后的回复:\n{steered_response}")

        print("\n--- 检查 Hook 触发状态 ---")
        all_triggered = True
        for layer_id, triggered in hook_triggered_flags.items():
            if triggered:
                print(f"  - 第 {layer_id} 层的 Hook: ✅ 已成功触发")
            else:
                print(f"  - 第 {layer_id} 层的 Hook: ❌ 未触发！")
                all_triggered = False
        if not all_triggered:
            print("警告：并非所有目标层的 Hook 都被触发，请检查模型结构或生成流程。")
        else:
            print("所有目标层的 Hook 均已成功触发。")

    finally:
        print("\n--- 正在移除所有 Hooks ---")
        for handle in hook_handles:
            handle.remove()
        print("Hooks 已移除。模型已恢复至原始状态。")


if __name__ == '__main__':
    main()