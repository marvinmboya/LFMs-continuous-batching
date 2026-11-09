import torch 

def compute_rope(
        context_len, head_dim, 
        theta_base = 10_000, dtype = torch.float32
    ):
    thetas = theta_base ** (
        -torch.arange(0, head_dim, 2, dtype = dtype).float() / head_dim
    )
    m = torch.arange(context_len, dtype=dtype)
    m = torch.arange(context_len, dtype=torch.float32)
    mthetas = torch.outer(m, thetas)
    freqs = torch.cat([mthetas, mthetas],dim=1)
    return torch.cos(freqs), torch.sin(freqs)

def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)

def apply_rope(q, k, cos, sin, dtype=torch.float32):
    cos = cos.unsqueeze(0).unsqueeze(0).to(q.dtype)
    sin = sin.unsqueeze(0).unsqueeze(0).to(q.dtype)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed