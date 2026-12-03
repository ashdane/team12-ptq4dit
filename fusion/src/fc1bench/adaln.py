"""INT8 weight-only storage for the batched adaLN projection (scaffold token `a8`).

All 28 blocks' adaLN Linear layers run as one GEMM on SiLU(c) (fused_ops.prepare_fused): a
[2B, 1152] x [1152, 28 * 6 * 1152] product whose 223M weights are the largest floating-point tensor
left in the W8A8 model (446 MB in FP16). Here they are stored as INT8 with one FP32 scale per output
channel (symmetric absmax, levels -127..127) and dequantized in registers: the activation stays FP16,
the MMA runs in FP16 with FP32 accumulation, and the scale and bias are applied in the epilogue.
"""
import torch
import triton
import triton.language as tl


def quantize_rows_int8(w):
    wf = w.float()
    s = (wf.abs().amax(1) / 127.0).clamp_min(1e-10)
    q = torch.clamp(torch.round(wf / s[:, None]), -127, 127).to(torch.int8)
    return q.contiguous(), s.contiguous()


def _configs():
    out = []
    for bn, bk, w, s in ((64, 128, 4, 4), (128, 128, 4, 3), (128, 64, 4, 4), (256, 64, 8, 3), (128, 128, 8, 4),
                         (256, 128, 8, 3), (64, 64, 4, 5)):
        out.append(triton.Config({"BN": bn, "BK": bk}, num_warps=w, num_stages=s))
    return out


@triton.autotune(configs=_configs(), key=["M", "N", "K", "BM"])
@triton.jit
def _w8a16(X, W, S, B, Y, M, N: tl.constexpr, K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
           BK: tl.constexpr):
    pn = tl.program_id(0)
    pm = tl.program_id(1)
    m = pm * BM + tl.arange(0, BM)
    n = pn * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    mm = m < M
    acc = tl.zeros((BM, BN), tl.float32)
    for kb in range(0, K // BK):
        a = tl.load(X + m[:, None] * K + (kb * BK + k)[None, :], mask=mm[:, None], other=0.0)
        w = tl.load(W + n[None, :] * K + (kb * BK + k)[:, None])
        acc = tl.dot(a, w.to(tl.float16), acc)
    y = acc * tl.load(S + n)[None, :] + tl.load(B + n)[None, :]
    tl.store(Y + m[:, None] * N + n[None, :], y.to(tl.float16), mask=mm[:, None])


def w8a16_linear_impl(x, q, s, b):
    if x.dtype != torch.float16 or q.dtype != torch.int8 or not (x.is_contiguous() and q.is_contiguous()):
        raise ValueError("expected contiguous FP16 x [M, K] and INT8 q [N, K]")
    m, k = x.shape
    n = q.shape[0]
    if k % 128 or n % 256:
        raise ValueError("adaLN shape not tile-aligned")
    bm = max(16, min(64, triton.next_power_of_2(m)))
    y = torch.empty((m, n), device=x.device, dtype=torch.float16)
    grid = lambda meta: (n // meta["BN"], triton.cdiv(m, bm))
    _w8a16[grid](x, q, s, b, y, m, N=n, K=k, BM=bm)
    return y


@torch.library.custom_op("fc1bench::w8a16_linear", mutates_args=())
def w8a16_linear(x: torch.Tensor, q: torch.Tensor, s: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return w8a16_linear_impl(x, q, s, b)


@w8a16_linear.register_fake
def _(x, q, s, b):
    return x.new_empty((x.shape[0], q.shape[0]), dtype=torch.float16)
