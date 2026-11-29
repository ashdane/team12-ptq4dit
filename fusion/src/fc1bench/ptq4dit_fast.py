"""PTQ4DiT-calibrated DiT-XL/2 executed with real INT8 kernels (export from ptq4dit_official.export).

Every Linear/Conv of the model is quantized exactly as in PTQ4DiT's QuantModel: 8-bit asymmetric
per-channel weights (codes from the official quantizer, AdaRound rounding after reconstruction) and
8-bit asymmetric per-tensor static activations; CSB divides the qkv / fc1 / proj inputs by the
calibrated vectors; attention quantizes q, k, v and the softmax probabilities.

Per block (4 INT8 GEMMs, the v4 kernel set with zero-point epilogues):
  ptq_ln_quant  -> qkv   CUTLASS asym GEMM, epilogue writes q/k/v codes      (cutlass_gemm.asym_codes)
  ptq_attention -> proj  CUTLASS asym GEMM + gated residual                  (cutlass_gemm.asym_res)
  ptq_ln_quant  -> fc1   Triton GEMM (fused_gemm._gemm_v3 main loop) + GELU + fc2 quantizer
                -> fc2   CUTLASS asym GEMM + gated residual
The patch embedding, timestep MLP, the 29 adaLN projections and the final linear (M = images or
K = 16: under 1% of the work) use INT8 torch._int_mm with the same zero-point algebra. Integer
products are exact; non-quantized tensors (residual stream, adaLN outputs, LayerNorm, softmax,
GELU) are FP32 as in the official model, or an FP16 residual stream with resid=torch.float16.
"""
import math

import torch
import torch.nn.functional as F

from . import cutlass_gemm as cgm
from .ptq4dit_kernels import ptq_attention, ptq_fc1, ptq_ln_quant

INT32_MAX = 2 ** 31 - 1


class QLayer:
    """One quantized layer: INT8 weights (w_q - 128) and the epilogue vectors of the zero-point algebra."""

    def __init__(self, name, e, device):
        w = e["w"]
        n, k = w.shape
        zpw = e["zpw"].double().round().long()
        self.name, self.n, self.k = name, n, k
        self.da = e["act"]["delta"]
        self.zpa = e["act"]["zp"]
        a = 128 - int(round(self.zpa))
        b = 128 - zpw                                          # [N]
        wt = w.long() + 128 - zpw[:, None]                     # w_q - zp_w
        cw = wt.sum(1)
        d = a * cw
        bound = k * 128 * 128 + k * 128 * b.abs().max().item() + d.abs().max().item()
        if bound > INT32_MAX:
            raise OverflowError(f"{name}: INT32 epilogue bound {bound} exceeds 2^31")
        self.w = w.contiguous().to(device)
        self.bv = b.int().to(device)
        self.dv = d.int().to(device)
        self.s = (torch.tensor(self.da, dtype=torch.float64) * e["dw"].double()).float().to(device)
        self.bias = None if e["bias"] is None else e["bias"].float().contiguous().to(device)
        self.da_t = torch.tensor(self.da, dtype=torch.float32, device=device)   # x / delta as a CUDA tensor
        self.wt_mm = self.w.t()                                                  # [K, N] for torch._int_mm

    def quant(self, x):
        """UniformAffineQuantizer codes (- 128) of x: clamp(round(x / delta) + zp, 0, 255) - 128."""
        return (torch.round(x / self.da_t) + self.zpa).clamp(0, 255).sub(128).to(torch.int8)

    def small(self, x):
        """y = official QuantModule(x) for a small layer, via torch._int_mm (exact INT32)."""
        q = self.quant(x)
        rx = q.sum(1, dtype=torch.int32)
        m = q.shape[0]
        mp = max(32, -(-m // 8) * 8)                            # torch._int_mm needs M > 16
        if mp != m:
            q = F.pad(q, (0, 0, 0, mp - m))
        z = torch._int_mm(q, self.wt_mm)[:m]
        z = z + rx[:, None] * self.bv[None, :] + self.dv[None, :]
        y = z.float() * self.s
        return y + self.bias if self.bias is not None else y


class AttnParams:
    def __init__(self, a, hidden, device):
        q, k, v, p = a["q"], a["k"], a["v"], a["p"]
        self.aq, self.ak, self.av = 128 - q["zp"], 128 - k["zp"], 128 - v["zp"]
        self.sqk = float(torch.tensor(q["delta"] * k["delta"], dtype=torch.float32))
        self.spv = float(torch.tensor(p["delta"] * v["delta"], dtype=torch.float32))
        self.dp, self.zpp = p["delta"], p["zp"]
        scale = float(torch.tensor(a["scale"], dtype=torch.float32))
        self.mul = torch.cat([torch.full((hidden,), scale), torch.ones(2 * hidden)]).float().to(device)
        self.qdelta = torch.cat([torch.full((hidden,), q["delta"]), torch.full((hidden,), k["delta"]),
                                 torch.full((hidden,), v["delta"])]).float().to(device)
        self.qzp = torch.cat([torch.full((hidden,), q["zp"]), torch.full((hidden,), k["zp"]),
                              torch.full((hidden,), v["zp"])]).float().to(device)
        # exactness of the integer-valued FP16 tensor-core products (FP32 sums below 2^24)
        mq = max(abs(self.aq - 128), abs(self.aq + 127))
        mk = max(abs(self.ak - 128), abs(self.ak + 127))
        mv = max(abs(self.av - 128), abs(self.av + 127))
        mp = max(abs(p["zp"]), abs(255 - p["zp"]))
        self.exact_qk = 80 * mq * mk < 2 ** 24
        self.exact_pv = 256 * mp * mv < 2 ** 24


_FREQS = {}


def timestep_embedding(t, dim, max_period=10000):
    """DiT TimestepEmbedder.timestep_embedding (identical operations). The frequency table is computed on the CPU
    exactly as DiT does and cached on the device, so the function can run inside CUDA-graph capture."""
    half = dim // 2
    key = (half, max_period, t.device)
    if key not in _FREQS:
        _FREQS[key] = torch.exp(-math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32)
                                / half).to(device=t.device)
    freqs = _FREQS[key]
    args = t[:, None].float() * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    return embedding


class PTQ4DiTFast:
    def __init__(self, export, device="cuda", resid=torch.float32):
        e = torch.load(export, map_location="cpu", weights_only=False) if not isinstance(export, dict) else export
        meta = e["meta"]
        self.meta = meta
        self.hidden, self.heads, self.depth = meta["hidden"], meta["heads"], meta["depth"]
        self.patch, self.in_ch, self.out_ch, self.eps = meta["patch"], meta["in_channels"], meta["out_channels"], \
            meta["eps"]
        self.resid = resid
        self.L = {name: QLayer(name, ent, device) for name, ent in e["layers"].items()}
        self.csb = {k: v.float().contiguous().to(device) for k, v in e["csb"].items()}
        self.A = {int(i): AttnParams(a, self.hidden, device) for i, a in e["attn"].items()}
        self.pos_embed = e["pos_embed"].to(device)
        self.y_table = e["y_table"].to(device)
        self.tuning = False

    # ------------------------------------------------------------------ pieces (also used by the verifier)
    def embed(self, x, t, y):
        n = x.shape[0]
        p, c = self.patch, self.in_ch
        hgrid = x.shape[-1] // p
        patches = x.float().view(n, c, hgrid, p, hgrid, p).permute(0, 2, 4, 1, 3, 5).reshape(n * hgrid * hgrid,
                                                                                             c * p * p)
        h = self.L["x_embedder.proj"].small(patches).view(n, hgrid * hgrid, self.hidden) + self.pos_embed
        temb = self.L["t_embedder.mlp.2"].small(F.silu(self.L["t_embedder.mlp.0"].small(timestep_embedding(t, 256))))
        cond = temb + self.y_table[y]
        return h, cond

    def adaln(self, cond):
        sc = F.silu(cond)
        mods = torch.cat([self.L[f"blocks.{i}.adaLN_modulation.1"].small(sc) for i in range(self.depth)], dim=1)
        return mods.contiguous(), sc

    def _codes(self, q, rx, lay, a, tokens):
        if self.tuning:
            cgm.tune_asym("codes", q, rx, lay.w, lay.bv, lay.dv, lay.s, lay.bias, tokens, mul=a.mul, qdelta=a.qdelta,
                          qzp=a.qzp)
        return cgm.asym_codes(q, rx, lay.w, lay.bv, lay.dv, lay.s, lay.bias, a.mul, a.qdelta, a.qzp, tokens)

    def _res(self, q, rx, lay, r, mods, off, tokens):
        if self.tuning:
            epi = "res32" if r.dtype == torch.float32 else "res16"
            cgm.tune_asym(epi, q, rx, lay.w, lay.bv, lay.dv, lay.s, lay.bias, tokens, r, mods, off)
        return cgm.asym_res(q, rx, lay.w, lay.bv, lay.dv, lay.s, lay.bias, r, mods, off, tokens)

    def block(self, i, xs, mods, n_img, tokens, trace=None):
        """DiTBlock i on the residual stream xs [n_img * tokens, C]; returns the new residual stream."""
        c = self.hidden
        base = i * 6 * c
        pre = f"blocks.{i}."
        qkv_l, proj_l, fc1_l, fc2_l = (self.L[pre + n] for n in ("attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2"))
        a = self.A[i]
        q, rx = ptq_ln_quant(xs, mods, base, base + c, self.csb[pre + "attn.qkv"], qkv_l.da, qkv_l.zpa, tokens,
                             self.eps)
        qkv = self._codes(q, rx, qkv_l, a, tokens)
        o, rxo = ptq_attention(qkv, n_img, tokens, self.heads, a.aq, a.ak, a.av, a.sqk, a.dp, a.zpp, a.spv,
                               self.csb[pre + "attn.proj"], proj_l.da, proj_l.zpa)
        xs = self._res(o, rxo, proj_l, xs, mods, base + 2 * c, tokens)
        if trace is not None:
            trace.update(qkv_in=q, qkv_codes=qkv, proj_in=o, x_mid=xs)
        q, rx = ptq_ln_quant(xs, mods, base + 3 * c, base + 4 * c, self.csb[pre + "mlp.fc1"], fc1_l.da, fc1_l.zpa,
                             tokens, self.eps)
        h, rxh = ptq_fc1(q, rx, fc1_l.w, fc1_l.bv, fc1_l.dv, fc1_l.s, fc1_l.bias, fc2_l.da, fc2_l.zpa)
        if trace is not None:
            trace.update(fc1_in=q, fc2_in=h)
        return self._res(h, rxh, fc2_l, xs, mods, base + 5 * c, tokens)

    def final(self, xs, sc, n_img, tokens):
        shift, scale = self.L["final_layer.adaLN_modulation.1"].small(sc).chunk(2, dim=1)
        xf = F.layer_norm(xs.float().view(n_img, tokens, self.hidden), (self.hidden,), eps=self.eps)
        xf = xf * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        out = self.L["final_layer.linear"].small(xf.reshape(n_img * tokens, self.hidden))
        return self.unpatchify(out.view(n_img, tokens, -1))

    def unpatchify(self, x):
        c, p = self.out_ch, self.patch
        h = w = int(x.shape[1] ** 0.5)
        x = x.reshape(shape=(x.shape[0], h, w, p, p, c))
        x = torch.einsum('nhwpqc->nchpwq', x)
        return x.reshape(shape=(x.shape[0], c, h * p, h * p))

    # ------------------------------------------------------------------ model
    def forward(self, x, t, y):
        h, cond = self.embed(x, t, y)
        n_img, tokens, c = h.shape
        mods, sc = self.adaln(cond)
        xs = h.reshape(n_img * tokens, c).to(self.resid).contiguous()
        for i in range(self.depth):
            xs = self.block(i, xs, mods, n_img, tokens)
        return self.final(xs, sc, n_img, tokens)

    def forward_with_cfg(self, x, t, y, cfg_scale):
        """PTQ4DiT QuantModel.forward / DiT.forward_with_cfg (guidance on 3 channels)."""
        half = x[: len(x) // 2]
        combined = torch.cat([half, half], dim=0)
        model_out = self.forward(combined, t, y)
        eps, rest = model_out[:, :3], model_out[:, 3:]
        cond_eps, uncond_eps = torch.split(eps, len(eps) // 2, dim=0)
        half_eps = uncond_eps + cfg_scale * (cond_eps - uncond_eps)
        eps = torch.cat([half_eps, half_eps], dim=0)
        return torch.cat([eps, rest], dim=1)

    __call__ = forward_with_cfg

    @torch.no_grad()
    def tune(self, n_img, cfg_scale=1.5, seed=0):
        """Pick CUTLASS tiles (and trigger Triton autotuning) for a CFG batch of n_img images."""
        g = torch.Generator(device="cuda").manual_seed(seed)
        x = torch.randn(n_img, self.in_ch, 32, 32, device="cuda", generator=g).repeat(2, 1, 1, 1)
        t = torch.full((2 * n_img,), 500, device="cuda", dtype=torch.long)
        y = torch.cat([torch.arange(n_img, device="cuda"), torch.full((n_img,), 1000, device="cuda")])
        self.tuning = True
        try:
            self.forward_with_cfg(x, t, y, cfg_scale)
        finally:
            self.tuning = False
        torch.cuda.synchronize()

    @torch.no_grad()
    def graphed(self, n_img, cfg_scale=1.5):
        """CUDA-graph one CFG forward for 2 * n_img rows; returns (run(x, t, y) -> out, static tensors)."""
        self.tune(n_img, cfg_scale)
        sx = torch.zeros(2 * n_img, self.in_ch, 32, 32, device="cuda")
        st = torch.full((2 * n_img,), 500, device="cuda", dtype=torch.long)
        sy = torch.cat([torch.arange(n_img, device="cuda"), torch.full((n_img,), 1000, device="cuda")])
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                self.forward_with_cfg(sx, st, sy, cfg_scale)
        torch.cuda.current_stream().wait_stream(s)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = self.forward_with_cfg(sx, st, sy, cfg_scale)

        def run(x, t, y):
            sx.copy_(x)
            st.copy_(t)
            sy.copy_(y)
            graph.replay()
            return out
        return run, graph
