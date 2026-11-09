import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.fx import symbolic_trace
from pprint import pprint
from lfm_config import LFM2Config
from lfm_arch import LFM2350M
from safetensors.torch import load_file
from lfm_weight import transferLFMWeights

import sys
ex = lambda: sys.exit(0)

SEED = 42; torch.random.manual_seed(SEED)

from transformers import AutoModelForCausalLM
ref_model = AutoModelForCausalLM.from_pretrained("LiquidAI/LFM2-350M")
cus_model = LFM2350M(LFM2Config)
weights = load_file("model.safetensors")
transferLFMWeights(cus_model, weights)
del weights
ref_model.eval(); cus_model.eval()

ref_layers = ["model.embed_tokens", "model.layers.", "model.embedding_norm", "lm_head"]
cus_layers = ["embedding", "backbones.", "norm_out", "lin_out"]

def create_hook(name, executed):
    def hook(module, input, output):
        if isinstance(output, tuple):
            output = output[0]
        if isinstance(output, torch.Tensor):
            executed[name] = output
    return hook

@torch.inference_mode()
def register_and_run_hook(model, layers, executed):
    hs = []; idx = 0
    hs.append(model.get_submodule(layers[idx]) \
        .register_forward_hook(create_hook(layers[idx], executed)))
    idx += 1
    for i in range(16):
        l = f"{layers[idx]}{i}"
        hs.append(model.get_submodule(l).register_forward_hook(create_hook(l, executed)))
    idx += 1
    hs.append(model.get_submodule(layers[idx]) \
            .register_forward_hook(create_hook(layers[idx], executed)))
    idx += 1
    hs.append(model.get_submodule(layers[idx]) \
            .register_forward_hook(create_hook(layers[idx], executed)))
    model(torch.tensor([[ 1, 6, 6423, 708, 3493, 856, 64033, 797, 15869, 1220,
           540, 7, 708, 6, 64015, 708]], dtype=torch.int))
    for h in hs:
        h.remove()

ref_executed = {}; cus_executed = {}
register_and_run_hook(ref_model, ref_layers, ref_executed)
register_and_run_hook(cus_model, cus_layers, cus_executed)
from lfm_tokenizer import Lfm2Tokenizer
tokenizer = Lfm2Tokenizer("tokenizer.json")
ids = tokenizer.encode("2 + 2")
ids_t = torch.tensor(ids).unsqueeze(0)
ref_out = ref_model(ids_t).logits
cus_out = cus_model(ids_t)
torch.testing.assert_close(ref_out, cus_out, rtol=0, atol=0)
ex()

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

for name, a, b in zip(cus_executed.keys(), ref_executed.values(), cus_executed.values()):
    print(name)
    compare_tensors(a, b)
    torch.testing.assert_close(a, b, atol=0, rtol=0)

@torch.inference_mode()
def get_hooks(model):
    executed = {}; handles = []
    for name, module in model.named_modules():
        handle = module.register_forward_hook(
            create_hook(name, executed)
        )
        handles.append(handle)
    model(torch.tensor([[1]], dtype=torch.int64))
    for handle in handles:
        handle.remove()
    return executed