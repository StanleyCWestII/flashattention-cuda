# PyTorch reference timing. Not part of the kernel.
# Same shapes as bench_heads.cu: (1, H, T, 64), FP32, TF32 disabled.
# "efficient" is PyTorch's fused memory-efficient attention kernel.
# "math" is the unfused path: matmul, softmax, matmul as separate kernels.
import torch, torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
D = 64

x = torch.randn(32, 4096, D, device="cuda")
for _ in range(200): x @ x.transpose(1, 2)          # clock warmup
torch.cuda.synchronize()

def best_ms(fn):
    for _ in range(3): fn()
    torch.cuda.synchronize(); best = 1e9
    for _ in range(20):
        a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
        a.record(); fn(); b.record(); b.synchronize(); best = min(best, a.elapsed_time(b))
    return best

# precision check: is the fused path true FP32?
q, k, v = (torch.randn(1, 16, 2048, D, device="cuda") for _ in range(3))
ref = F.scaled_dot_product_attention(q.double(), k.double(), v.double())
with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
    err = (F.scaled_dot_product_attention(q, k, v).double() - ref).abs().max().item()
print(f"torch {torch.__version__}, efficient path worst error vs FP64: {err:.2e}\n")

print("H    T      efficient ms   math ms")
for H in (1, 16, 32):
    for T in (512, 1024, 2048, 4096):
        q, k, v = (torch.randn(1, H, T, D, device="cuda") for _ in range(3))
        r = {}
        for name, be in (("eff", SDPBackend.EFFICIENT_ATTENTION), ("math", SDPBackend.MATH)):
            with sdpa_kernel(be): r[name] = best_ms(lambda: F.scaled_dot_product_attention(q, k, v))
        print(f"{H:<4} {T:<6} {r['eff']:<14.3f} {r['math']:.3f}")
