"""
test_lfm.py — per-layer numerical equivalence check between the PyTorch
LFM2350M (lfm_arch.py) and the pure-C LFM2 engine (lfm-built-for-C), which is
loaded into this process as a torch extension (binds/lfm_c.cpp + .c sources).

Run from anywhere (chdir to repo root happens here):
    python test_lfm.py -p "What is hello in spanish?"

Checks, in order:
  Gate 0: every fp32_c bin == dequantized bf16 HF safetensors weight (atol=0),
          plus the RoPE tables of both engines.
  Gate 1: per name-mapped layer — cosine similarity (fp64) and
          torch.testing.assert_close on the flattened outputs of:
            embedding, backbones.0..15, norm_out, and the final logits.
Both engines run FP32 (the PyTorch model is cast to .float(); bf16 -> fp32
widening is exact, so any diff is pure compute, not quantization).
"""

import os
import sys
import argparse
import platform
import warnings
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.cpp_extension import load
from glob import glob

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)  # C weights load from CWD-relative "files/fp32_bins/*"

parser = argparse.ArgumentParser()
parser.add_argument("-p", "--prompt", type=str, default="What is hello in spanish?")
parser.add_argument("--rtol", type=float, default=1e-4, help="assert_close rtol, hidden layers")
parser.add_argument("--atol", type=float, default=1e-5, help="assert_close atol, hidden layers")
parser.add_argument("--norm-rtol", type=float, default=1e-3, help="assert_close rtol, final norm")
parser.add_argument("--norm-atol", type=float, default=1e-3, help="assert_close atol, final norm")
parser.add_argument("--logit-rtol", type=float, default=4e-3, help="assert_close rtol, logits")
parser.add_argument("--logit-atol", type=float, default=5e-2, help="assert_close atol, logits")
parser.add_argument("--cos-floor", type=float, default=0.999, help="minimum cosine similarity")
parser.add_argument("--threads", type=int, default=0, help="OpenMP threads (0 = engine default)")
parser.add_argument("--skip-weights", action="store_true", help="skip Gate 0 weight identity check")
args = parser.parse_args()

def set_cpp_compiler_path():
    """Use Homebrew LLVM clang for compiling the C archive (working -fopenmp),
    but leave CXX unset so torch builds the .cpp binder with the default
    Apple clang++ (Homebrew LLVM 20's libc++ is broken for <complex>)."""
    llvm = Path("/opt/homebrew/opt/llvm")
    if (llvm / "bin/clang").exists():
        os.environ["CC"] = str(llvm / "bin/clang")


def get_gemm_import_flags_by_arch():
    """Mirror lfm-built-for-C/Makefile: ArmPL on arm64, OneMKL on x86_64."""
    cflags, ldflags = [], []
    machine = platform.machine()
    if machine == "arm64":
        armpl = "/opt/arm/armpl_26.01_flang-21"
        cflags += [f"-I{armpl}/include", f"-I{armpl}/examples_ilp64", "-mcpu=native"]
        ldflags += [f"-L{armpl}/lib", f"-Wl,-rpath,{armpl}/lib", "-larmpl_lp64_mp", "-lamath"]
    elif machine == "x86_64":
        onemkl = "/opt/intel/oneapi/mkl/2025.0"
        cflags += [f"-I{onemkl}/include"]
        ldflags += [f"-L{onemkl}/lib/intel64", f"-Wl,-rpath,{onemkl}/lib/intel64",
                    "-lmkl_intel_lp64", "-lmkl_sequential", "-lmkl_core", "-lpthread", "-ldl"]
    else:
        ldflags += ["-lm"]
    # Do NOT link libomp here: torch already loads its own libomp into the
    # process (a second copy aborts with OMP Error #15). The extension's
    # omp_* references resolve to that loaded copy at dlopen.
    return cflags, ldflags


set_cpp_compiler_path()
extra_cflags, extra_ldflags = get_gemm_import_flags_by_arch()

# torch's cpp_extension compiles .c sources with the C++ compiler, which breaks
# this C code (C-style void* conversions, 'new' as a parameter name, VLAs).
# So the C engine is precompiled into a static archive with the plain C
# compiler — mirroring lfm-built-for-C/Makefile — and the .cpp binder links it.
C_DIR = ROOT / "lfm-built-for-C"

def get_c_include_flags():
    return [
        f"-I{C_DIR}", f"-I{C_DIR / 'model'}", f"-I{C_DIR / 'model' / 'backbone'}",
        f"-I{C_DIR / 'model' / 'attention'}", f"-I{C_DIR / 'cache'}",
    ]


def build_c_archive(cflags):
    """Compile every needed .c source into .cache/lfm_objs/liblfm_engine.a."""
    from subprocess import run
    obj_dir = ROOT / ".cache" / "lfm_objs"
    obj_dir.mkdir(parents=True, exist_ok=True)
    lib = obj_dir / "liblfm_engine.a"
    if lib.exists():
        lib.unlink()
    cc = os.environ.get("CC", "clang")
    objs = []
    for src in sorted(C_DIR.rglob("*.c")):
        if src.name == "main.c" or "engine" in src.parts or "tokenizer" in src.parts:
            continue
        obj = obj_dir / (str(src.relative_to(C_DIR)).replace("/", "__") + ".o")
        if not obj.exists() or obj.stat().st_mtime < src.stat().st_mtime:
            run([cc, *cflags, "-O3", "-fopenmp", *extra_cflags, "-c",
                 str(src), "-o", str(obj)], check=True)
        objs.append(str(obj))
    run(["ar", "rcs", str(lib), *objs], check=True)
    return str(lib.parent)


torch_lib_dir = Path(torch.__file__).parent / "lib"
omp_include = Path(torch.__file__).parent / "include"


def clear_stale_build_lock():
    """torch's FileBaton (used inside load()) leaves build_directory/lock
    behind when a run is killed mid-build, and FileBaton.wait() then polls
    it forever — load() hangs indefinitely. This test is single-instance:
    remove the lock unless another test_lfm.py process is alive."""
    lock = (ROOT / ".cache" / "lfm_c_build") / "lock"
    if not lock.exists():
        return
    try:
        from subprocess import run as _run
        pids = _run(["pgrep", "-f", "test_lfm.py"],
                    capture_output=True, text=True).stdout.split()
    except FileNotFoundError:  # pgrep unavailable — leave the lock alone
        return
    if any(int(p) != os.getpid() for p in pids):
        return  # a concurrent instance may own it
    lock.unlink(missing_ok=True)
    print(">>> removed stale torch build lock (a previous run was killed mid-load)")


clear_stale_build_lock()

module = load(
    name="lfm_c",
    sources=glob(str(ROOT / "binds" / "*.cpp")),
    extra_include_paths=[
        str(C_DIR), str(C_DIR / "model"), str(C_DIR / "model" / "backbone"),
        str(C_DIR / "model" / "attention"), str(C_DIR / "cache"),
        str(omp_include),
    ],
    extra_cflags=["-O3", *extra_cflags],
    extra_ldflags=[*extra_ldflags,
                   f"-L{build_c_archive(get_c_include_flags())}", "-llfm_engine"],
    build_directory=str(
        (ROOT / ".cache" / "lfm_c_build").mkdir(parents=True, exist_ok=True)
        or (ROOT / ".cache" / "lfm_c_build")),
    verbose=True,
)

# ---------------- PyTorch model, exactly as in main.py ----------------
from lfm_tokenizer import Lfm2Tokenizer
from lfm_config import LFM2Config
from lfm_arch import LFM2350M
from lfm_weight import transferLFMWeights
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

tokenizer = Lfm2Tokenizer("tokenizer.json")
encoded_prompt = tokenizer.encode(args.prompt)

if not Path("./model.safetensors").exists():
    hf_hub_download(
        repo_id="LiquidAI/LFM2-350M", local_dir="./",
        filename="model.safetensors", revision="3dbef32",
    )
pretrained_state_dict = load_file("model.safetensors")

model = LFM2350M(LFM2Config)
transferLFMWeights(model, pretrained_state_dict)

model.to("cpu").float().eval()
assert next(model.parameters()).dtype == torch.float32

# ---------------- inputs: identical token ids for both engines ----------------
ids_tensor = torch.tensor(encoded_prompt, dtype=torch.int32, device="cpu").unsqueeze(0)
with torch.no_grad():
    ids_long = ids_tensor.long()

# ---------------- Gate 0a: C weight bins == HF safetensors (bit-exact) ----------------
def gate_weights():
    from numpy import fromfile
    bins = ROOT / "files" / "fp32_bins"
    attn_layers = (2, 5, 8, 10, 12, 14)
    d_model, head_dim, heads, kv_groups, k_size = (
        1024, LFM2Config.head_dim, LFM2Config.heads, LFM2Config.nkv_groups, LFM2Config.k_size)
    d_out, kv_d_out = heads * head_dim, kv_groups * head_dim

    checks = [(
        "embed.bin", pretrained_state_dict["model.embed_tokens.weight"],
    ), (
        # C stores lin_out as [d_model, n_vocab] row-major (transposed HF layout)
        "lin_out.bin", pretrained_state_dict.get(
            "lm_head.weight", pretrained_state_dict["model.embed_tokens.weight"]),
        (d_model, -1),
    ), (
        "rms_out.bin", pretrained_state_dict["model.embedding_norm.weight"],
    )]
    for i in range(16):
        checks += [
            (f"rms_before_{i}.bin", pretrained_state_dict[f"model.layers.{i}.operator_norm.weight"]),
            (f"rms_after_{i}.bin", pretrained_state_dict[f"model.layers.{i}.ffn_norm.weight"]),
            (f"ffw1_{i}.bin", pretrained_state_dict[f"model.layers.{i}.feed_forward.w1.weight"].t()),
            (f"ffv_{i}.bin", pretrained_state_dict[f"model.layers.{i}.feed_forward.w3.weight"].t()),
            (f"ffw2_{i}.bin", pretrained_state_dict[f"model.layers.{i}.feed_forward.w2.weight"].t()),
        ]
        if i in attn_layers:  # C wqkv: three sequential blocks, each stored as W.t()
            hf_w = torch.cat([
                pretrained_state_dict[f"model.layers.{i}.self_attn.q_proj.weight"].t().flatten(),
                pretrained_state_dict[f"model.layers.{i}.self_attn.k_proj.weight"].t().flatten(),
                pretrained_state_dict[f"model.layers.{i}.self_attn.v_proj.weight"].t().flatten(),
            ], dim=0)
            checks += [
                (f"wqkv_{i}.bin", hf_w),
                (f"wo_{i}.bin", pretrained_state_dict[f"model.layers.{i}.self_attn.out_proj.weight"].t()),
                (f"qnorm_{i}.bin", pretrained_state_dict[f"model.layers.{i}.self_attn.q_layernorm.weight"]),
                (f"knorm_{i}.bin", pretrained_state_dict[f"model.layers.{i}.self_attn.k_layernorm.weight"]),
            ]
        else:  # gsc: bin [d_model, 3d] row-major -> .t() == in_proj; conv: [d_model * k_size]
            checks += [
                (f"gate_w1_{i}.bin", pretrained_state_dict[f"model.layers.{i}.conv.in_proj.weight"].t()),
                (f"gate_w2_{i}.bin", pretrained_state_dict[f"model.layers.{i}.conv.out_proj.weight"].t()),
                (f"gate_conv_{i}.bin", pretrained_state_dict[f"model.layers.{i}.conv.conv.weight"].flatten()),
            ]

    for entry in checks:
        bin_name, hf_weight = entry[0], entry[1]
        src_shape = entry[2] if len(entry) > 2 else None
        ref = hf_weight.float().flatten()
        loaded = torch.from_numpy(fromfile(bins / bin_name, dtype="<f4"))
        loaded = loaded.reshape(src_shape) if src_shape else loaded.reshape_as(ref)
        if src_shape:
            loaded = loaded.reshape(src_shape).t().flatten()
        torch.testing.assert_close(
            loaded, ref, rtol=0, atol=0,
            msg=lambda err, n=bin_name: f"{n} != HF checkpoint:\n{err}")
    print(f"GATE 0a  weights: {len(checks)}/{len(checks)} fp32 bins are bit-exact vs the BF16 HF checkpoint")


# ---------------- Python-side per-layer capture via forward hooks ----------------
capture = {}
def hook(name):
    return lambda mod, inp, out: capture.__setitem__(name, out)

model.embedding.register_forward_hook(hook("embedding"))
for i, blk in enumerate(model.backbones):
    blk.register_forward_hook(hook(f"backbones.{i}"))
model.norm_out.register_forward_hook(hook("norm_out"))
model.lin_out.register_forward_hook(hook("lin_out"))

PY_NAMES = ["embedding"] + [f"backbones.{i}" for i in range(16)] + ["norm_out", "lin_out"]
C_NAMES = ["embedding"] + [f"backbones.{i}" for i in range(16)] + ["norm_out", "lin_out"]


def gate_rope(c_cos, c_sin):
    half = model.cos.shape[-1] // 2
    seq = c_cos.shape[0]
    torch.testing.assert_close(
        model.cos[:seq, :half].float(), c_cos.float(), rtol=1e-5, atol=1e-5,
        msg=lambda err: f"cos rope tables differ:\n{err}")
    torch.testing.assert_close(
        model.sin[:seq, :half].float(), c_sin.float(), rtol=1e-5, atol=1e-5,
        msg=lambda err: f"sin rope tables differ:\n{err}")
    print(f"GATE 0b  rope: cos/sin tables match for all {seq} positions")


def main():
    if not args.skip_weights:
        gate_weights()

    with torch.no_grad():
        model(ids_long)  # populates `capture`

    module.init_model(ids_tensor.shape[-1], batch=1, n_threads=args.threads)
    c_outs = module.forward_model(ids_tensor, capture=True)
    c_cos, c_sin = module.rope_tables(ids_tensor.shape[-1])
    gate_rope(c_cos, c_sin)

    assert len(c_outs) == len(PY_NAMES), (len(c_outs), len(PY_NAMES))

    rtols = [
        args.rtol,
        *([args.rtol] * 16),
        args.norm_rtol,
        args.logit_rtol,
    ]
    atols = [
        args.atol,
        *([args.atol] * 16),
        args.norm_atol,
        args.logit_atol,
    ]

    rows, failed = [], []
    for name, rtol, atol in zip(PY_NAMES, rtols, atols):
        py, c_tensor = capture[name], c_outs[PY_NAMES.index(name)]
        assert py.shape == c_tensor.shape, (name, py.shape, c_tensor.shape)
        a, b = py.flatten().double(), c_tensor.flatten().double()
        cos = float(F.cosine_similarity(a, b, dim=0))
        max_abs = float((a - b).abs().max())
        try:
            torch.testing.assert_close(
                py.float(), c_tensor.float(), rtol=rtol, atol=atol,
                msg=lambda err, n=name: f"{n}:\n{err}")
            status = "PASS"
        except AssertionError:
            status = "FAIL"
            failed.append(name)
        rows.append((name, tuple(py.shape), cos, max_abs, rtol, atol, status))

    name_w = max(len(r[0]) for r in rows)
    print(f"\n{'layer'.ljust(name_w)}  {'shape':<20} {'cosine':>8} {'max_abs':>10}"
          f" {'rtol':>8} {'atol':>8}  status")
    for name, shape, cos, max_abs, rtol, atol, status in rows:
        print(f"{name.ljust(name_w)}  {str(shape):<20} {cos:>8.6f} {max_abs:>10.3e}"
              f" {rtol:>8.0e} {atol:>8.0e}  {status}")

    # greedy token agreement on the prompt positions
    py_argmax = capture["lin_out"].argmax(-1)
    c_argmax = c_outs[-1].argmax(-1)
    agree = int((py_argmax == c_argmax).sum())
    print(f"\nargmax agreement over {py_argmax.shape[-1]} positions: "
          f"{agree}/{py_argmax.shape[-1]}  "
          f"(first next token: py={int(py_argmax[0, -1])}, c={int(c_argmax[0, -1])})")

    cos_ok = all(r[3] == 0 or r[2] >= args.cos_floor for r in rows)
    if failed or not cos_ok:
        print(f"\nFAILED layers: {failed}")
        sys.exit(1)
    print("ALL LAYERS PASS")


if __name__ == "__main__":
    main()
