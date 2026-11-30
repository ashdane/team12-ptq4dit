"""Group-wise W4A8 projections: 4-bit weights with one scale per (output channel, G input channels),
INT8 activations, INT8 tensor-core MMAs on in-register unpacked nibbles.

Weight format of one projection W [N, K] (G = group size along K, 128 by default):
  packed  int8 [N, K/2]. In every group of G input channels, byte j (0 <= j < G/2) holds channel j in
          its low nibble and channel j + G/2 in its high nibble (two's-complement nibbles). A K-step of
          G channels therefore unpacks into two K = G/2 INT8 operands with two shifts and no shuffle.
  Scales, two formats:
    fp     gscale FP16 [K/G, N]: w = gscale[g, n] * q,           q in [-7, 7]
    int    gscale INT8 [K/G, N] in [1, 17] and cscale FP32 [N]:   w = cscale[n] * gscale[g, n] * q
           (progressive group quantization as in QServe: q * gscale fits in INT8 (|.| <= 119), so the
           kernel multiplies the nibbles by the integer group scale and accumulates the whole K in INT32
           with one FP32 scale per output channel at the end; the fp format rescales every group in FP32)

Activations: per-token INT8 (fused_ops kernels), or for the fc2 input one scale per (token, 128 columns)
written by the fc1 GELU epilogue (the v3/v4 MLP numerics).

Kernel epilogues (as fused_gemm._gemm_v3):
  EPI 0 plain       Y = acc + b                                     FP16
  EPI 1 residual    Y = R + gate[row // T] * (acc + b)              FP16
  EPI 2 GELU+quant  GELU_tanh(acc + b) quantized per (row, QG columns) -> INT8 [M, N], FP32 [M, N/QG]

Quantization methods: RTN (absmax per group) and GPTQ (Frantar et al. 2023; static groups, no act-order,
1% damping) on Hessians from calibration activations (fc1bench.gptq).
"""
from typing import Optional, Tuple

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

try:
    from triton.language.extra import libdevice
except ImportError:  # pragma: no cover
    from triton.language.extra.cuda import libdevice

from .fused_ops import _tanh_fast

QMAX = 7          # symmetric 4-bit levels -7..7
CMAX = 119        # int format: per-channel INT8 grid, so that |q * gscale| <= 7 * 17 = 119
GMAX_INT = 17


# --------------------------------------------------------------------------- quantization (torch)
def fp_group_scale(wg):
    """wg [N, G] -> FP16-representable scale [N] (absmax / 7), as FP32."""
    s = (wg.abs().amax(1) / QMAX).clamp_min(2.0 ** -14)
    return s.half().float()


def int_channel_scale(w):
    return (w.abs().amax(1) / CMAX).clamp_min(1e-10)


def int_group_scale(wg, cscale):
    return torch.clamp(torch.round(wg.abs().amax(1) / (QMAX * cscale)), 1, GMAX_INT)


def quantize_rtn(w, group=128, int_scales=False):
    """w [N, K] FP32 -> (codes int8 [N, K], gscale [K/G, N], cscale [N] or None)."""
    n, k = w.shape
    if k % group:
        raise ValueError("K must be a multiple of the group size")
    wg = w.float().view(n, k // group, group)
    if int_scales:
        cs = int_channel_scale(w.float())
        gs = torch.clamp(torch.round(wg.abs().amax(2) / (QMAX * cs[:, None])), 1, GMAX_INT)   # [N, K/G]
        eff = cs[:, None] * gs
    else:
        cs = None
        gs = (wg.abs().amax(2) / QMAX).clamp_min(2.0 ** -14).half().float()
        eff = gs
    q = torch.clamp(torch.round(wg / eff[:, :, None]), -QMAX, QMAX).to(torch.int8).view(n, k)
    return q, gs.T.contiguous(), cs


@torch.no_grad()
def quantize_gptq(w, hessian, group=128, int_scales=False, blocksize=128, percdamp=0.01):
    """GPTQ with static groups (scale fixed when the group is entered, from the updated weights)."""
    W = w.clone().float()
    n, k = W.shape
    if k % group or blocksize % group:
        raise ValueError("group must divide K and the GPTQ block size")
    H = hessian.clone().float()
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    damp = percdamp * torch.mean(torch.diag(H))
    H += damp * torch.eye(k, device=H.device)
    L = torch.linalg.cholesky(H)
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(L), upper=True)
    del H, L
    cs = int_channel_scale(W) if int_scales else None
    codes = torch.zeros((n, k), dtype=torch.int8, device=W.device)
    gs = torch.zeros((k // group, n), dtype=torch.float32, device=W.device)
    eff = None
    for i1 in range(0, k, blocksize):
        i2 = min(i1 + blocksize, k)
        W1 = W[:, i1:i2].clone()
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]
        for i in range(i2 - i1):
            col = i1 + i
            if col % group == 0:
                wg = W1[:, i:i + group]
                if int_scales:
                    g = int_group_scale(wg, cs)
                    eff = cs * g
                else:
                    g = fp_group_scale(wg)
                    eff = g
                gs[col // group] = g
            wc = W1[:, i]
            q = torch.clamp(torch.round(wc / eff), -QMAX, QMAX)
            codes[:, col] = q.to(torch.int8)
            err = (wc - q * eff) / Hinv1[i, i]
            W1[:, i:] -= err[:, None] * Hinv1[i, i:][None, :]
            Err1[:, i] = err
        W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]
    return codes, gs.contiguous(), cs


def pack(codes, group=128):
    """codes int8 [N, K] in [-8, 7] -> int8 [N, K/2] in the grouped half-split nibble layout."""
    n, k = codes.shape
    c = codes.to(torch.int16).view(n, k // group, 2, group // 2)
    lo, hi = c[:, :, 0, :], c[:, :, 1, :]
    byte = (lo & 15) | ((hi & 15) << 4)
    return byte.to(torch.uint8).view(torch.int8).reshape(n, k // 2).contiguous()


def unpack(packed, group=128):
    n, kh = packed.shape
    b = packed.to(torch.int16).view(n, kh * 2 // group, group // 2)
    lo = ((b & 15) ^ 8) - 8
    hi = (((b >> 4) & 15) ^ 8) - 8
    return torch.stack((lo, hi), 2).reshape(n, kh * 2).to(torch.int8)


def dequantize(packed, gscale, cscale, group=128):
    q = unpack(packed, group).float()
    n, k = q.shape
    eff = gscale.float().T                                   # [N, K/G]
    if cscale is not None:
        eff = eff * cscale.float()[:, None]
    return (q.view(n, k // group, group) * eff[:, :, None]).view(n, k)


# --------------------------------------------------------------------------- kernel
_CONFIGS = [  # (BM, BN, warps, stages); the K step is one weight group
    (64, 128, 4, 3), (64, 128, 4, 4), (128, 64, 4, 3), (128, 128, 8, 3), (128, 128, 4, 3),
    (128, 128, 8, 2), (64, 256, 8, 3), (128, 256, 8, 3), (256, 128, 8, 3), (64, 64, 4, 4),
]


def _configs():
    return [triton.Config({"BM": bm, "BN": bn}, num_warps=w, num_stages=s) for bm, bn, w, s in _CONFIGS]


def _prune(configs, named_args, **kwargs):
    a = {**named_args, **kwargs}
    m, n, epi, qg = a["M"], a["N"], a["EPI"], a["QG"]
    keep = [c for c in configs if not (m % c.kwargs["BM"] or n % c.kwargs["BN"]
                                       or (epi == 2 and c.kwargs["BN"] % qg))]
    return keep


@triton.autotune(configs=_configs(), key=["M", "N", "K", "EPI", "A_GROUPED", "GA", "G", "QG", "INT_SCALES"],
                 prune_configs_by={"early_config_prune": _prune})
@triton.jit
def _gemm_w4(X, WP, SX, SW, CS, B, Y, R, GT, S, T, g_stride, g_off,
             M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, EPI: tl.constexpr, A_GROUPED: tl.constexpr,
             GA: tl.constexpr, G: tl.constexpr, QG: tl.constexpr, INT_SCALES: tl.constexpr,
             HAS_BIAS: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    pid = tl.program_id(0)
    nm: tl.constexpr = M // BM
    nn: tl.constexpr = N // BN
    GROUP_M: tl.constexpr = 8
    grp_m = pid // (GROUP_M * nn)
    first_m = grp_m * GROUP_M
    size_m = tl.minimum(nm - first_m, GROUP_M)
    pm = first_m + (pid % (GROUP_M * nn)) % size_m
    pn = (pid % (GROUP_M * nn)) // size_m
    m = pm * BM + tl.arange(0, BM)
    n = pn * BN + tl.arange(0, BN)
    H: tl.constexpr = G // 2
    KG: tl.constexpr = K // G
    KA: tl.constexpr = K // GA
    kh = tl.arange(0, H)
    xp = X + m[:, None] * K + kh[None, :]
    wp = WP + n[None, :] * (K // 2) + kh[:, None]
    if INT_SCALES and not A_GROUPED:
        acc = tl.zeros((BM, BN), tl.int32)
    else:
        accf = tl.zeros((BM, BN), tl.float32)
    for g in range(0, KG):
        a_lo = tl.load(xp)
        a_hi = tl.load(xp + H)
        b = tl.load(wp).to(tl.int32)                        # [H, BN], sign-extended bytes
        lo = (b << 28) >> 28                                # low nibble, sign-extended
        hi = b >> 4                                         # high nibble (arithmetic shift)
        if INT_SCALES:
            sg = tl.load(SW + g * N + n).to(tl.int32)[None, :]
            lo = lo * sg
            hi = hi * sg
        w_lo = lo.to(tl.int8)
        w_hi = hi.to(tl.int8)
        if INT_SCALES and not A_GROUPED:
            acc = tl.dot(a_lo, w_lo, acc, out_dtype=tl.int32)
            acc = tl.dot(a_hi, w_hi, acc, out_dtype=tl.int32)
        else:
            part = tl.dot(a_lo, w_lo, out_dtype=tl.int32)
            part = tl.dot(a_hi, w_hi, part, out_dtype=tl.int32)
            pf = part.to(tl.float32)
            if A_GROUPED:
                pf = pf * tl.load(SX + m * KA + (g * G) // GA)[:, None]
            if not INT_SCALES:
                pf = pf * tl.load(SW + g * N + n).to(tl.float32)[None, :]
            accf += pf
        xp += G
        wp += H
    if INT_SCALES and not A_GROUPED:
        y = acc.to(tl.float32) * tl.load(SX + m)[:, None] * tl.load(CS + n)[None, :]
    elif INT_SCALES:
        y = accf * tl.load(CS + n)[None, :]
    elif A_GROUPED:
        y = accf
    else:
        y = accf * tl.load(SX + m)[:, None]
    if HAS_BIAS:
        y += tl.load(B + n)[None, :]
    out = m[:, None] * N + n[None, :]
    if EPI == 0:
        tl.store(Y + out, y.to(tl.float16))
    elif EPI == 1:
        r = tl.load(R + out).to(tl.float32)
        gt = tl.load(GT + (m // T)[:, None] * g_stride + g_off + n[None, :]).to(tl.float32)
        tl.store(Y + out, (r + gt * y).to(tl.float16))
    else:
        k0 = 0.7978845608028654       # sqrt(2/pi); GELU(approximate="tanh") as in DiT's Mlp
        h = 0.5 * y * (1.0 + _tanh_fast(k0 * (y + 0.044715 * y * y * y)))
        NG: tl.constexpr = BN // QG
        h3 = tl.reshape(h, (BM, NG, QG))
        amax = tl.max(tl.abs(h3), 2)
        scale = tl.maximum(amax * (1.0 / 127.0), 1e-8)
        inv = tl.div_rn(tl.full(scale.shape, 1.0, tl.float32), scale)
        q = libdevice.rint(h3 * inv[:, :, None])
        q = tl.minimum(tl.maximum(q, -127.0), 127.0).to(tl.int8)
        tl.store(Y + out, tl.reshape(q, (BM, BN)))
        gcol = pn * NG + tl.arange(0, NG)
        tl.store(S + m[:, None] * (N // QG) + gcol[None, :], scale)


def _launch(x, sx, wp, gs, cs, bias, group, *, epi, out, r=None, gate=None, g_off=0, tokens=1, s=None, qg=128):
    m, k = x.shape
    n = wp.shape[0]
    for t in (x, sx, wp, gs):
        if not t.is_cuda or not t.is_contiguous():
            raise ValueError("operands must be contiguous CUDA tensors")
    if x.dtype != torch.int8 or wp.dtype != torch.int8 or wp.shape[1] * 2 != k:
        raise ValueError("expected INT8 x [M, K] and packed INT8 w [N, K/2]")
    if m % 64 or n % 64 or k % group or gs.shape != (k // group, n):
        raise ValueError(f"shape {m}x{n}x{k} / scales {tuple(gs.shape)} not supported (group {group})")
    grouped = sx.ndim == 2
    if grouped:
        ga = k // sx.shape[1]
        if sx.shape[0] != m or k % sx.shape[1] or ga % group:
            raise ValueError("grouped activation scales must be [M, K/GA] with GA a multiple of the weight group")
    else:
        ga = group
        if tuple(sx.shape) != (m,):
            raise ValueError("activation scales must be [M]")
    int_scales = cs is not None
    g = gate if gate is not None else sx
    grid = lambda meta: ((m // meta["BM"]) * (n // meta["BN"]),)
    _gemm_w4[grid](x, wp, sx, gs, cs if int_scales else sx, bias if bias is not None else sx, out,
                   r if r is not None else out, g, s if s is not None else sx,
                   tokens, g.stride(0) if gate is not None else 0, g_off,
                   M=m, N=n, K=k, EPI=epi, A_GROUPED=grouped, GA=ga, G=group, QG=qg,
                   INT_SCALES=int_scales, HAS_BIAS=bias is not None)
    return out


def w4_plain_impl(x, sx, wp, gs, cs, bias, group):
    out = torch.empty((x.shape[0], wp.shape[0]), device=x.device, dtype=torch.float16)
    return _launch(x, sx, wp, gs, cs, bias, group, epi=0, out=out)


def w4_res_impl(x, sx, wp, gs, cs, bias, group, r, gate, g_off, tokens):
    if r.dtype != torch.float16 or not r.is_contiguous() or gate.stride(1) != 1:
        raise ValueError("residual must be contiguous FP16 and gate rows unit-stride")
    return _launch(x, sx, wp, gs, cs, bias, group, epi=1, out=torch.empty_like(r), r=r, gate=gate,
                   g_off=g_off, tokens=tokens)


def w4_gelu_gq_impl(x, sx, wp, gs, cs, bias, group, qg=128):
    m, n = x.shape[0], wp.shape[0]
    q = torch.empty((m, n), device=x.device, dtype=torch.int8)
    s = torch.empty((m, n // qg), device=x.device, dtype=torch.float32)
    _launch(x, sx, wp, gs, cs, bias, group, epi=2, out=q, s=s, qg=qg)
    return q, s


# --------------------------------------------------------------------------- custom ops
@torch.library.custom_op("fc1bench::w4_plain", mutates_args=())
def w4_plain(x: torch.Tensor, sx: torch.Tensor, wp: torch.Tensor, gs: torch.Tensor, cs: Optional[torch.Tensor],
             bias: Optional[torch.Tensor], group: int) -> torch.Tensor:
    return w4_plain_impl(x, sx, wp, gs, cs, bias, group)


@w4_plain.register_fake
def _(x, sx, wp, gs, cs, bias, group):
    return x.new_empty((x.shape[0], wp.shape[0]), dtype=torch.float16)


@torch.library.custom_op("fc1bench::w4_res", mutates_args=())
def w4_res(x: torch.Tensor, sx: torch.Tensor, wp: torch.Tensor, gs: torch.Tensor, cs: Optional[torch.Tensor],
           bias: Optional[torch.Tensor], group: int, r: torch.Tensor, gate: torch.Tensor, g_off: int,
           tokens: int) -> torch.Tensor:
    return w4_res_impl(x, sx, wp, gs, cs, bias, group, r, gate, g_off, tokens)


@w4_res.register_fake
def _(x, sx, wp, gs, cs, bias, group, r, gate, g_off, tokens):
    return torch.empty_like(r)


@torch.library.custom_op("fc1bench::w4_gelu_gq", mutates_args=())
def w4_gelu_gq(x: torch.Tensor, sx: torch.Tensor, wp: torch.Tensor, gs: torch.Tensor, cs: Optional[torch.Tensor],
               bias: Optional[torch.Tensor], group: int) -> Tuple[torch.Tensor, torch.Tensor]:
    return w4_gelu_gq_impl(x, sx, wp, gs, cs, bias, group)


@w4_gelu_gq.register_fake
def _(x, sx, wp, gs, cs, bias, group):
    m, n = x.shape[0], wp.shape[0]
    return x.new_empty((m, n), dtype=torch.int8), x.new_empty((m, n // 128), dtype=torch.float32)


# --------------------------------------------------------------------------- module + conversion
class W4Linear(torch.nn.Module):
    """Group-wise W4 projection used by the fused W4A8 block (inputs come pre-quantized)."""

    def __init__(self, codes, gscale, cscale, bias, group):
        super().__init__()
        self.out_features, self.in_features = codes.shape
        self.group = group
        self.bits = 4
        self.use_custom_op = False      # attributes shared with TunedLinear (set by latency_bench.build)
        self.quant_mode = "kernel"
        self.register_buffer("weight", pack(codes, group))
        if cscale is None:
            self.register_buffer("gscale", gscale.half().contiguous())
            self.register_buffer("cscale", None)
        else:
            self.register_buffer("gscale", gscale.to(torch.int8).contiguous())
            self.register_buffer("cscale", cscale.float().contiguous())
        self.register_buffer("bias", None if bias is None else bias.float().contiguous())

    def dequantized(self):
        return dequantize(self.weight, self.gscale, self.cscale, self.group)

    def forward(self, x):  # unfused reference path (per-token A8, FP32 math); the fused block bypasses it
        from .quantization import quantize_rows
        flat = x.reshape(-1, self.in_features)
        q, s = quantize_rows(flat.float())
        y = F.linear(q.float() * s[:, None], self.dequantized(), self.bias)
        return y.to(x.dtype).reshape(*x.shape[:-1], self.out_features)


def convert_w4(model, names, state, group=128, int_scales=False, weights=None):
    """Replace projections by W4Linear: RTN from the checkpoint, or codes from a GPTQ file."""
    records = []
    meta = None
    if weights is not None:
        data = torch.load(weights, map_location="cpu", weights_only=True)
        meta = data["meta"]
        if meta["group"] != group or bool(meta["int_scales"]) != bool(int_scales):
            raise ValueError(f"{weights}: group/int_scales {meta} do not match the scaffold "
                             f"(group {group}, int_scales {int_scales})")
    for name in names:
        layer = model.get_submodule(name)
        b = state.get(name + ".bias")
        b = None if b is None else b.to(device="cuda", dtype=torch.float32)
        if weights is None:
            w = state[name + ".weight"].to(device="cuda", dtype=torch.float32)
            codes, gs, cs = quantize_rtn(w, group, int_scales)
        else:
            e = data["layers"][name]
            codes = unpack(e["packed"].cuda(), group)
            gs = e["gscale"].cuda()
            cs = None if e.get("cscale") is None else e["cscale"].cuda()
        rep = W4Linear(codes, gs, cs, b, group).eval()
        if rep.out_features != layer.out_features or rep.in_features != layer.in_features:
            raise ValueError(f"shape mismatch for {name}")
        parent, _, leaf = name.rpartition(".")
        setattr(model.get_submodule(parent), leaf, rep)
        records.append(dict(name=name, bits=4, group=group, int_scales=bool(int_scales),
                            method="gptq" if weights is not None else "rtn",
                            weight_bytes=rep.weight.numel(), scale_bytes=rep.gscale.numel() * rep.gscale.element_size()
                            + (0 if rep.cscale is None else rep.cscale.numel() * 4),
                            bias_bytes=0 if b is None else b.numel() * 4))
    return records


def _lin(layer):
    return layer.weight, layer.gscale, layer.cscale, layer.bias, layer.group


def fused_dit_forward_w4(model, x, t, y, block_hook=None, fast=True):
    """W4A8 block: LN+mod+quant -> qkv -> SDPA -> row-quant -> proj(+residual) -> LN+mod+quant ->
    fc1(+GELU+128-column group quant) -> fc2 (grouped activations, +residual). Same structure and
    activation numerics as v3/v4, with group-wise 4-bit weights in every projection."""
    from .fused_ops import adaln_mods, ln_mod_quant, prepare_fused, row_quant
    prepare_fused(model)
    x = model.x_embedder(x) + model.pos_embed
    c = model.t_embedder(t) + model.y_embedder(y, False)
    n_img, tokens, hidden = x.shape
    heads = model.blocks[0].attn.num_heads
    hd = hidden // heads
    m = n_img * tokens
    eps = model.blocks[0].norm1.eps
    six = 6 * hidden
    mods = adaln_mods(model, c).contiguous()
    xs = x.reshape(m, hidden).contiguous()
    for i, blk in enumerate(model.blocks):
        if block_hook is not None:
            block_hook(i, "start")
        mod = mods[:, i * six:(i + 1) * six]
        base = i * six
        q, s = ln_mod_quant(xs, mod, 0, hidden, tokens, eps, fast)
        qkv = w4_plain(q, s, *_lin(blk.attn.qkv))
        qkv = qkv.view(n_img, tokens, 3, heads, hd).permute(2, 0, 3, 1, 4)
        o = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2])
        o = o.transpose(1, 2).reshape(m, hidden)
        q, s = row_quant(o, fast)
        xs = w4_res(q, s, *_lin(blk.attn.proj), xs, mods, base + 2 * hidden, tokens)
        q, s = ln_mod_quant(xs, mod, 3 * hidden, 4 * hidden, tokens, eps, fast)
        hq, hs = w4_gelu_gq(q, s, *_lin(blk.mlp.fc1))
        xs = w4_res(hq, hs, *_lin(blk.mlp.fc2), xs, mods, base + 5 * hidden, tokens)
        if block_hook is not None:
            block_hook(i, "end")
    out = model.final_layer(xs.view(n_img, tokens, hidden), c)
    return model.unpatchify(out)


# --------------------------------------------------------------------------- references (tests)
def ref_w4(x, sx, packed, gs, cs, bias, group):
    """Float64 reference with the kernel's scale placement (exact INT32 per weight group)."""
    q = unpack(packed, group)
    m, k = x.shape
    n = q.shape[0]
    y = torch.zeros((m, n), dtype=torch.float64, device=x.device)
    for g in range(k // group):                                 # one weight group at a time (bounded memory)
        cols = slice(g * group, (g + 1) * group)
        wg = q[:, cols].double()
        if cs is not None:
            wg = wg * gs[g].double()[:, None]                   # integer group scales: exact
        part = x[:, cols].double() @ wg.T                       # exact INT32 product of the group
        if sx.ndim == 2:
            part = part * sx[:, (g * group) // (k // sx.shape[1])].double()[:, None]
        if cs is None:
            part = part * gs[g].double()[None, :]
        y += part
    if sx.ndim == 1:
        y = y * sx.double()[:, None]
    if cs is not None:
        y = y * cs.double()[None, :]
    if bias is not None:
        y = y + bias.double()
    return y.float()
