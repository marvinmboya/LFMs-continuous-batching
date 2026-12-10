from pathlib import Path

import torch, torch.nn as nn
import torch.nn.functional as F
from pprint import pprint
import sys

from lfm_decode import decode_next_token
from lfm_tokenizer import Lfm2Tokenizer
ex = lambda: sys.exit(0)

from transformers import AutoTokenizer, AutoModelForCausalLM

model_id = "LiquidAI/LFM2-350M"
tokenizer = AutoTokenizer.from_pretrained(model_id)

if not Path("./model.safetensors").exists():
    from huggingface_hub import hf_hub_download
    hf_hub_download(
        repo_id =model_id, local_dir = "./",
        filename = "model.safetensors",
        revision="3dbef32")

model = AutoModelForCausalLM.from_pretrained(
    "./", use_safetensors=True, device_map="cpu",
    torch_dtype="bfloat16")
model.eval()

from lfm_arch import LFM2350M
from lfm_config import LFM2Config
from lfm_weight import transferLFMWeights

config = LFM2Config()
my_model = LFM2350M(config)
from safetensors.torch import load_file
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
def get_layers_order_in_inference(model):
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

executed_a = get_layers_order_in_inference(model)
executed_b = get_layers_order_in_inference(my_model) # get_hooks(lambda x: my_model(x, hybrid_cache))
save(executed_a, "order_of_layers_call_reference.txt")

tokenizer = Lfm2Tokenizer("tokenizer.json")
ids = tokenizer.encode("2 + 2")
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
    cosine = F.cosine_similarity(
        a.flatten().unsqueeze(0),
        b.flatten().unsqueeze(0)
    )
    print("Max absolute error:", diff.max().item())
    print("RMSE:", diff.square().mean().sqrt().item())
    print("Cosine similarity:", cosine.item())

for i in range(16):
    print("layer ", i)
    expected = inter_out(model, f'model.layers.{i}', ids)
    actual = inter_out(my_model, f'backbones.{i}', ids)
    torch.testing.assert_close(expected, actual, rtol=1e-5, atol=1e-5)
    compare_tensors(expected, actual)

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

prompt = "What is the capital city of Massachusetts?"
tokens = tokenizer.encode(prompt)
tensor_tokens = torch.tensor(tokens, device = "cpu").unsqueeze(0)
with torch.no_grad():
    decode_next_token(model, tokenizer, tensor_tokens,
    tokenizer.eos_token_id, temperature=0.3, max_tokens=100)