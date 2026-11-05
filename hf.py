import torch, torch.nn as nn
import torch.nn.functional as F
from pprint import pprint
import sys
ex = lambda: sys.exit(0)

from torchvision.models.feature_extraction import create_feature_extractor, get_graph_node_names
from transformers import (AutoConfig, AutoTokenizer, AutoModelForCausalLM)
from torch.fx import symbolic_trace

model_id = "LiquidAI/LFM2-350M"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, device_map="cpu", dtype="bfloat16")
model.eval()

from lfm_arch import LFM2350M
from lfm_config import LFM2Config
from lfm_weight import transferLFMWeights

from safetensors.torch import load_file
my_model = LFM2350M(LFM2Config)
pretrained_state_dict = load_file("model.safetensors")
transferLFMWeights(my_model, pretrained_state_dict)
del pretrained_state_dict
my_model.eval()

def create_hook(name, executed, activations):
    def hook(module, input, output):
        if isinstance(output, tuple):
            output = output[0]
        if isinstance(output, torch.Tensor):
            activations[name] = {"shape": tuple(output.shape)}
            executed.append(name)
    return hook

@torch.inference_mode()
def get_hooks(model):
    executed = []; activations = {}; handles = []
    for name, module in model.named_modules():
        handle = module.register_forward_hook(create_hook(name, executed, activations))
        handles.append(handle)
    model(torch.tensor([[1]], dtype=torch.int64))
    for handle in handles:
        handle.remove()
    return executed

def save(lines: list[str], f_name: str):
    with open(f_name, "w") as f:
        f.writelines(line + "\n" for line in lines)
#executed_a = get_hooks(model)#executed_b = get_hooks(my_model)# get_hooks(lambda x: my_model(x, hybrid_cache))
# save(executed_a, "hooks_a.txt") # save(executed_b, "hooks_b.txt")

ids = torch.tensor([[1]], dtype=torch.int64)
# print(model.get_submodule('model.layers.0')(ids))
# print(getattr(my_model, 'backbones.0')(ids))

def inter_out(model: nn.Module, layer: str, ids: torch.Tensor):
    res = None
    def hook(module, _in, _out):
        nonlocal res
        res = _out
    model.get_submodule(layer).register_forward_hook(hook)
    model(ids)
    return res

def compare_tensors(expected, actual):
    a = expected.float(); b = actual.float()
    diff = (a - b).abs()
    relative_l2 = (
        torch.linalg.vector_norm(a - b) /
        torch.linalg.vector_norm(a).clamp_min(1e-8)
    )
    cosine = F.cosine_similarity(
        a.flatten().unsqueeze(0),
        b.flatten().unsqueeze(0)
    )
    print("Max absolute error:", diff.max().item())
    print("Mean absolute error:", diff.mean().item())
    print("RMSE:", diff.square().mean().sqrt().item())
    print("Relative L2 error:", relative_l2.item())
    print("Cosine similarity:", cosine.item())

for i in range(0):
    print("layer ", i + 1)
    expected = inter_out(model, f'model.layers.{i}', ids)
    actual = inter_out(my_model, f'backbones.{i}', ids)
    # torch.testing.assert_close(expected, actual, rtol=1e-3, atol=1e-3)
    compare_tensors(expected, actual)
    # print(expected.argmax(dim=-1), actual.argmax(dim=-1))

expected = inter_out(model, f'model.layers.2', ids)
actual = inter_out(my_model, f'backbones.2', ids)
torch.testing.assert_close(expected, actual, rtol=3e-3, atol=3e-3)
ex()

prompt = "What is the capital of Finland?"
input_ids = tokenizer.apply_chat_template(
    [{"role": "user", "content": prompt}],
    add_generation_prompt=True,
    return_tensors="pt", tokenize=True).to(model.device)

# print(tokenizer.decode(output[0], skip_special_tokens=False))
# output = model.generate(input_ids['input_ids'],
#     do_sample=True, temperature=0.3, min_p=0.15,
#     repetition_penalty=1.05, max_new_tokens=1)
# with torch.inference_mode():
#     traced_embed = symbolic_trace(model.model.layers[0].embedding)
#     print(traced_embed.code)
# print(model.model.embed_tokens) # print(model.model.layers[0].conv.out_proj)
