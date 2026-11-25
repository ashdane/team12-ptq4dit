"""Triton kernels for running PTQ4DiT's quantized DiT block with real INT8 arithmetic.

PTQ4DiT (official code, external/PTQ4DiT-main) quantizes every activation with a static per-tensor
asymmetric quantizer (UniformAffineQuantizer, 8 bit, zero point zp, step delta):

    code = clamp(round(x / delta) + zp, 0, 255),     x_dq = (code - zp) * delta

Activations are stored here as INT8 `code - 128` plus the INT32 row sum of those values, which the
GEMM epilogues need for the zero-point correction (cutlass_gemm.asym_*).

  _ptq_ln_quant    LayerNorm (no affine) -> modulate(shift, scale) -> divide by the CSB vector s
                   -> quantize. This is DiTBlock's `modulate(norm(x), shift, scale)` followed by
                   PTQ4DiT's runtime `x / scale_qkv` (or `scale_fc1`) and the layer's act quantizer.
  _ptq_attn        one (image, head, query block): dequantized Q.K^T with the q/k quantizers,
                   softmax, the softmax-probability quantizer, P.V with the v quantizer, then the
                   proj input path `x / scale_proj` and proj's act quantizer. Integer-valued FP16
                   operands make both tensor-core products exact (sums stay below 2^24).
  _gemm_asym_gelu  the fc1 INT8 GEMM (same main loop as fused_gemm._gemm_v3) with the zero-point
                   epilogue, bias, GELU(tanh) and fc2's act quantizer; row sums via INT32 atomics.

Divisions use IEEE round-to-nearest (tl.div_rn) and rounding is round-half-to-even (rint), the same
operations as PyTorch's `x / delta` and `torch.round` in the official quantizer.
"""
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

try:
    from triton.language.extra import libdevice
except ImportError:  # pragma: no cover
    from triton.language.extra.cuda import libdevice

from .fused_gemm import _configs as _gemm_configs
from .fused_ops import _configs as _row_configs, _split


@triton.jit
def _quant_code(v, delta, zp):
    q = libdevice.rint(tl.div_rn(v, delta)) + zp
    return tl.minimum(tl.maximum(q, 0.0), 255.0) - 128.0


# --------------------------------------------------------------------------- LayerNorm + modulate + CSB + quant
@triton.autotune(configs=_row_configs(), key=["M", "C", "HAS_SC"])
@triton.jit
def _ptq_ln_quant(X, MOD, SC, Q, RX, M, T, mod_stride, shift_off, scale_off, eps, delta, zp,
                  C: tl.constexpr, HAS_SC: tl.constexpr,
                  BLOCK_A: tl.constexpr, BLOCK_B: tl.constexpr, ROWS: tl.constexpr):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    rmask = rows < M
    b = rows // T
    ca = tl.arange(0, BLOCK_A)
    cb = BLOCK_A + tl.arange(0, BLOCK_B)
    mb = cb < C
    ma = rmask[:, None]
    mbb = rmask[:, None] & mb[None, :]
    base = rows.to(tl.int64)[:, None] * C
    xa = tl.load(X + base + ca[None, :], mask=ma, other=0.0).to(tl.float32)
    xb = tl.load(X + base + cb[None, :], mask=mbb, other=0.0).to(tl.float32)
    mean = (tl.sum(xa, 1) + tl.sum(xb, 1)) / C
    xca = xa - mean[:, None]
    xcb = tl.where(mbb, xb - mean[:, None], 0.0)
    var = (tl.sum(xca * xca, 1) + tl.sum(xcb * xcb, 1)) / C
    rstd = tl.div_rn(tl.full(var.shape, 1.0, tl.float32), tl.sqrt_rn(var + eps))
    mo = b.to(tl.int64)[:, None] * mod_stride
    sha = tl.load(MOD + mo + shift_off + ca[None, :], mask=ma, other=0.0)
    shb = tl.load(MOD + mo + shift_off + cb[None, :], mask=mbb, other=0.0)
    sca = tl.load(MOD + mo + scale_off + ca[None, :], mask=ma, other=0.0)
    scb = tl.load(MOD + mo + scale_off + cb[None, :], mask=mbb, other=0.0)
    ya = (xca * rstd[:, None]) * (1.0 + sca) + sha
    yb = (xcb * rstd[:, None]) * (1.0 + scb) + shb
    if HAS_SC:
        ya = tl.div_rn(ya, tl.load(SC + ca)[None, :])
        yb = tl.div_rn(yb, tl.load(SC + cb, mask=mb, other=1.0)[None, :])
    qa = _quant_code(ya, delta, zp)
    qb = tl.where(mbb, _quant_code(yb, delta, zp), 0.0)
    tl.store(Q + base + ca[None, :], qa.to(tl.int8), mask=ma)
    tl.store(Q + base + cb[None, :], qb.to(tl.int8), mask=mbb)
    rs = tl.sum(qa.to(tl.int32), 1) + tl.sum(qb.to(tl.int32), 1)
    tl.store(RX + rows, rs, mask=rmask)


def ln_quant_launch(x, mod, shift_off, scale_off, sc, delta, zp, tokens, eps):
    if x.ndim != 2 or not x.is_contiguous() or x.dtype not in (torch.float32, torch.float16):
        raise ValueError("x must be contiguous FP32/FP16 [M, C]")
    if mod.dtype != torch.float32 or mod.stride(1) != 1:
        raise ValueError("mod must be FP32 rows")
    m, c = x.shape
    a, b, _ = _split(c)
    q = torch.empty((m, c), device=x.device, dtype=torch.int8)
    rx = torch.empty(m, device=x.device, dtype=torch.int32)
    grid = lambda meta: (triton.cdiv(m, meta["ROWS"]),)
    _ptq_ln_quant[grid](x, mod, sc if sc is not None else mod, q, rx, m, tokens, mod.stride(0), shift_off, scale_off,
                        eps, float(delta), float(zp), C=c, HAS_SC=sc is not None, BLOCK_A=a, BLOCK_B=b)
    return q, rx


@torch.library.custom_op("fc1bench::ptq_ln_quant", mutates_args=())
def ptq_ln_quant(x: torch.Tensor, mod: torch.Tensor, shift_off: int, scale_off: int, sc: Optional[torch.Tensor],
                 delta: float, zp: float, tokens: int, eps: float) -> Tuple[torch.Tensor, torch.Tensor]:
    return ln_quant_launch(x, mod, shift_off, scale_off, sc, delta, zp, tokens, eps)


@ptq_ln_quant.register_fake
def _(x, mod, shift_off, scale_off, sc, delta, zp, tokens, eps):
    return x.new_empty(x.shape, dtype=torch.int8), x.new_empty((x.shape[0],), dtype=torch.int32)


# --------------------------------------------------------------------------- quantized attention
def _attn_configs():
    return [triton.Config({"BM": bm}, num_warps=w, num_stages=s)
            for bm, w, s in ((16, 4, 1), (32, 4, 1), (32, 4, 2), (64, 4, 1), (64, 8, 1), (64, 8, 2),
                             (128, 8, 1), (32, 2, 1))]


@triton.autotune(configs=_attn_configs(), key=["T", "H", "D", "NIMG"], reset_to_zero=["RX"])
@triton.jit
def _ptq_attn(QKV, O, RX, SPROJ, NIMG, aq, ak, av, sqk, dp, zpp, spv, dpr, zpr,
              T: tl.constexpr, H: tl.constexpr, D: tl.constexpr, BM: tl.constexpr):
    """QKV: INT8 codes-128 [M, 3C] (Q columns already include head_dim^-0.5 before quantization).
    aq/ak/av = 128 - zp of the q/k/v quantizers, so (stored + a) = code - zp (exact integers)."""
    C: tl.constexpr = H * D
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // H
    h = bh % H
    rows = pid_m * BM + tl.arange(0, BM)
    keys = tl.arange(0, T)
    d0 = tl.arange(0, 64)
    d1 = 64 + tl.arange(0, 16)
    m1 = d1 < D
    tok = b.to(tl.int64) * T
    qrow = QKV + (tok + rows)[:, None] * (3 * C) + h * D
    krow = QKV + (tok + keys)[:, None] * (3 * C) + C + h * D
    vrow = krow + C
    q0 = (tl.load(qrow + d0[None, :]).to(tl.float32) + aq).to(tl.float16)
    q1 = tl.where(m1[None, :], tl.load(qrow + d1[None, :], mask=m1[None, :], other=0).to(tl.float32) + aq,
                  0.0).to(tl.float16)
    k0 = (tl.load(krow + d0[None, :]).to(tl.float32) + ak).to(tl.float16)
    k1 = tl.where(m1[None, :], tl.load(krow + d1[None, :], mask=m1[None, :], other=0).to(tl.float32) + ak,
                  0.0).to(tl.float16)
    s = tl.dot(q0, tl.trans(k0)) + tl.dot(q1, tl.trans(k1))          # exact integer sums, FP32
    s = s * sqk                                                       # delta_q * delta_k
    mx = tl.max(s, 1)
    p = tl.exp(s - mx[:, None])
    l = tl.sum(p, 1)
    p = tl.div_rn(p, l[:, None])                                      # softmax probabilities
    pc = libdevice.rint(tl.div_rn(p, dp)) + zpp
    pc = tl.minimum(tl.maximum(pc, 0.0), 255.0)
    pt = (pc - zpp).to(tl.float16)                                    # code - zp, exact in FP16
    v0 = (tl.load(vrow + d0[None, :]).to(tl.float32) + av).to(tl.float16)
    v1 = tl.where(m1[None, :], tl.load(vrow + d1[None, :], mask=m1[None, :], other=0).to(tl.float32) + av,
                  0.0).to(tl.float16)
    o0 = tl.dot(pt, v0) * spv                                         # delta_p * delta_v
    o1 = tl.dot(pt, v1) * spv
    sp0 = tl.load(SPROJ + h * D + d0)
    sp1 = tl.load(SPROJ + h * D + d1, mask=m1, other=1.0)
    c0 = _quant_code(tl.div_rn(o0, sp0[None, :]), dpr, zpr)           # x / scale_proj -> proj act quant
    c1 = tl.where(m1[None, :], _quant_code(tl.div_rn(o1, sp1[None, :]), dpr, zpr), 0.0)
    orow = O + (tok + rows)[:, None] * C + h * D
    tl.store(orow + d0[None, :], c0.to(tl.int8))
    tl.store(orow + d1[None, :], c1.to(tl.int8), mask=m1[None, :])
    rs = tl.sum(c0.to(tl.int32), 1) + tl.sum(c1.to(tl.int32), 1)
    tl.atomic_add(RX + tok + rows, rs)


def attention_launch(qkv, n_img, tokens, heads, aq, ak, av, sqk, dp, zpp, spv, sproj, dpr, zpr):
    m, c3 = qkv.shape
    c = c3 // 3
    d = c // heads
    if qkv.dtype != torch.int8 or not qkv.is_contiguous() or m != n_img * tokens:
        raise ValueError("expected contiguous INT8 qkv codes [n_img * tokens, 3C]")
    if tokens & (tokens - 1) or not 64 < d <= 80:
        raise ValueError("kernel assumes a power-of-two token count and 64 < head dim <= 80")
    o = torch.empty((m, c), device=qkv.device, dtype=torch.int8)
    rx = torch.zeros(m, device=qkv.device, dtype=torch.int32)
    grid = lambda meta: (tokens // meta["BM"], n_img * heads)
    _ptq_attn[grid](qkv, o, rx, sproj, n_img, float(aq), float(ak), float(av), float(sqk), float(dp), float(zpp),
                    float(spv), float(dpr), float(zpr), T=tokens, H=heads, D=d)
    return o, rx


@torch.library.custom_op("fc1bench::ptq_attention", mutates_args=())
def ptq_attention(qkv: torch.Tensor, n_img: int, tokens: int, heads: int, aq: float, ak: float, av: float,
                  sqk: float, dp: float, zpp: float, spv: float, sproj: torch.Tensor, dpr: float,
                  zpr: float) -> Tuple[torch.Tensor, torch.Tensor]:
    return attention_launch(qkv, n_img, tokens, heads, aq, ak, av, sqk, dp, zpp, spv, sproj, dpr, zpr)


@ptq_attention.register_fake
def _(qkv, n_img, tokens, heads, aq, ak, av, sqk, dp, zpp, spv, sproj, dpr, zpr):
    m = qkv.shape[0]
    return qkv.new_empty((m, qkv.shape[1] // 3), dtype=torch.int8), qkv.new_empty((m,), dtype=torch.int32)


# --------------------------------------------------------------------------- fc1: GEMM + GELU + fc2 quantizer
def _prune(configs, named_args, **kwargs):
    a = {**named_args, **kwargs}
    return [c for c in configs
            if not (a["M"] % c.kwargs["BM"] or a["N"] % c.kwargs["BN"] or a["K"] % c.kwargs["BK"])]


@triton.autotune(configs=_gemm_configs(), key=["M", "N", "K"], prune_configs_by={"early_config_prune": _prune},
                 reset_to_zero=["RX2"])
@triton.jit
def _gemm_asym_gelu(X, W, RX, BV, DV, S, B, Q, RX2, delta2, zp2,
                    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, HAS_BIAS: tl.constexpr,
                    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    nm: tl.constexpr = M // BM
    nn: tl.constexpr = N // BN
    GROUP: tl.constexpr = 8
    group = pid // (GROUP * nn)
    first_m = group * GROUP
    group_size = tl.minimum(nm - first_m, GROUP)
    pm = first_m + (pid % (GROUP * nn)) % group_size
    pn = (pid % (GROUP * nn)) // group_size
    m = pm * BM + tl.arange(0, BM)
    n = pn * BN + tl.arange(0, BN)
    kk = tl.arange(0, BK)
    xp = X + m.to(tl.int64)[:, None] * K + kk[None, :]
    wp = W + n.to(tl.int64)[None, :] * K + kk[:, None]
    acc = tl.zeros((BM, BN), tl.int32)
    for block in range(0, K // BK):
        a = tl.load(xp)
        w = tl.load(wp)
        acc = tl.dot(a, w, acc, out_dtype=tl.int32)
        xp += BK
        wp += BK
    z = acc + tl.load(RX + m)[:, None] * tl.load(BV + n)[None, :] + tl.load(DV + n)[None, :]   # exact INT32
    y = z.to(tl.float32) * tl.load(S + n)[None, :]
    if HAS_BIAS:
        y += tl.load(B + n)[None, :]
    k0 = 0.7978845608028654       # sqrt(2/pi): nn.GELU(approximate="tanh") as in DiT's Mlp
    g = 0.5 * y * (1.0 + libdevice.tanh(k0 * (y + 0.044715 * (y * y * y))))
    c = _quant_code(g, delta2, zp2)
    out = m.to(tl.int64)[:, None] * N + n[None, :]
    tl.store(Q + out, c.to(tl.int8))
    tl.atomic_add(RX2 + m, tl.sum(c.to(tl.int32), 1))


def fc1_launch(x, rx, w, bv, dv, s, bias, delta2, zp2):
    m, k = x.shape
    n = w.shape[0]
    if x.dtype != torch.int8 or w.dtype != torch.int8 or not (x.is_contiguous() and w.is_contiguous()):
        raise ValueError("expected contiguous INT8 x [M, K] and w [N, K]")
    if m % 64 or n % 64 or k % 64:
        raise ValueError(f"shape {m}x{n}x{k} is not tile-aligned")
    q = torch.empty((m, n), device=x.device, dtype=torch.int8)
    rx2 = torch.zeros(m, device=x.device, dtype=torch.int32)
    grid = lambda meta: ((m // meta["BM"]) * (n // meta["BN"]),)
    _gemm_asym_gelu[grid](x, w, rx, bv, dv, s, bias if bias is not None else s, q, rx2, float(delta2), float(zp2),
                          M=m, N=n, K=k, HAS_BIAS=bias is not None)
    return q, rx2


@torch.library.custom_op("fc1bench::ptq_fc1", mutates_args=())
def ptq_fc1(x: torch.Tensor, rx: torch.Tensor, w: torch.Tensor, bv: torch.Tensor, dv: torch.Tensor, s: torch.Tensor,
            bias: Optional[torch.Tensor], delta2: float, zp2: float) -> Tuple[torch.Tensor, torch.Tensor]:
    return fc1_launch(x, rx, w, bv, dv, s, bias, delta2, zp2)


@ptq_fc1.register_fake
def _(x, rx, w, bv, dv, s, bias, delta2, zp2):
    return x.new_empty((x.shape[0], w.shape[0]), dtype=torch.int8), x.new_empty((x.shape[0],), dtype=torch.int32)


# --------------------------------------------------------------------------- references (PyTorch, official op order)
def quant_ref(x, delta, zp):
    """UniformAffineQuantizer.forward codes (as code - 128): clamp(round(x / delta) + zp, 0, 255) - 128."""
    d = torch.as_tensor(delta, dtype=x.dtype, device=x.device)
    return (torch.round(x / d) + zp).clamp(0, 255).sub(128).to(torch.int8)


def ln_quant_ref(x, mod, shift_off, scale_off, sc, delta, zp, tokens, eps):
    m, c = x.shape
    b = torch.arange(m, device=x.device) // tokens
    y = torch.nn.functional.layer_norm(x.float(), (c,), eps=eps)
    y = y * (1 + mod[b, scale_off:scale_off + c]) + mod[b, shift_off:shift_off + c]
    if sc is not None:
        y = y / sc
    q = quant_ref(y, delta, zp)
    return q, q.int().sum(1, dtype=torch.int32)


def attention_ref(qkv, n_img, tokens, heads, zq, zk, zv, dq, dk, dv, dp, zpp, sproj, dpr, zpr):
    """Official Attention.forward on dequantized codes, in float64 (no TF32), then proj's quantizer."""
    m, c3 = qkv.shape
    c = c3 // 3
    hd = c // heads
    codes = qkv.double() + 128
    t = codes.view(n_img, tokens, 3, heads, hd).permute(2, 0, 3, 1, 4)
    q = (t[0] - zq) * dq
    k = (t[1] - zk) * dk
    v = (t[2] - zv) * dv
    attn = (q @ k.transpose(-2, -1)).softmax(dim=-1)
    pq = (torch.round(attn / dp) + zpp).clamp(0, 255)
    o = ((pq - zpp) * dp) @ v
    o = o.transpose(1, 2).reshape(m, c)
    o = o / sproj.double()
    q2 = (torch.round(o / dpr) + zpr).clamp(0, 255).sub(128)
    return q2.to(torch.int8), q2.sum(1).to(torch.int32)
