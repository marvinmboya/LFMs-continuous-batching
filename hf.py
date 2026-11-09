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
model = AutoModelForCausalLM.from_pretrained(
    "./", use_safetensors=True,
    device_map="cpu", 
    torch_dtype="bfloat16"
)
model.eval()

from lfm_arch import LFM2350M
from lfm_config import LFM2Config
from lfm_weight import transferLFMWeights

from safetensors.torch import load_file
config = LFM2Config()
my_model = LFM2350M(config)
my_model(torch.tensor([[1,3,4,5,65,7,8,9,9]]))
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

# with torch.inference_mode():
#     expected = model.get_submodule('model.layers.0.operator_norm')(ids)
#     actual = my_model.get_submodule('backbones.0.norm1')(ids)
#     print(expected, actual)
#     compare_tensors(expected, actual)
#     torch.testing.assert_close(expected, actual, atol=0, rtol=0)

for i in range(16):
    print("layer ", i)
    expected = inter_out(model, f'model.layers.{i}', ids)
    actual = inter_out(my_model, f'backbones.{i}', ids)
    torch.testing.assert_close(expected, actual, rtol=1e-5, atol=1e-5)
    compare_tensors(expected, actual)
    # print(expected.argmax(dim=-1), actual.argmax(dim=-1))

print(">"*50)
torch.random.manual_seed(42)
with torch.inference_mode():
    expected = model(ids).logits
    actual = my_model(ids)
    print(expected.argmax(dim=-1), actual.argmax(dim=-1), F.cosine_similarity(
            expected.flatten().unsqueeze(0),
            actual.flatten().unsqueeze(0)
        ))
a = expected.float()
b = actual.float()
torch.testing.assert_close(expected, actual, atol=0, rtol=0)
ex()

prompt = "What is the capital of Finland?"
input_ids = tokenizer.apply_chat_template(
    [{"role": "user", "content": prompt}],
    add_generation_prompt=True,
    return_tensors="pt", tokenize=True).to(model.device)