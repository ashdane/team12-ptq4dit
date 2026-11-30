"""Group-wise W4A8 GEMMs (w4a8.py), GPTQ, and the INT8 weight-only adaLN GEMM (adaln.py).

Run: PYTHONPATH=src python3 tests/test_w4a8.py
"""
import unittest

import torch

CUDA = torch.cuda.is_available()
SHAPES = {"qkv": (3456, 1152), "proj": (1152, 1152), "fc1": (4608, 1152), "fc2": (1152, 4608)}


class PackingTests(unittest.TestCase):
    def test_roundtrip(self):
        from fc1bench.w4a8 import pack, unpack
        for group in (64, 128):
            q = torch.randint(-8, 8, (96, 4 * group), dtype=torch.int8)
            self.assertTrue(torch.equal(unpack(pack(q, group), group), q))

    def test_rtn_grid(self):
        from fc1bench.w4a8 import dequantize, pack, quantize_rtn
        w = torch.randn(256, 1152) * 0.02
        for ints in (False, True):
            q, gs, cs = quantize_rtn(w, 128, ints)
            self.assertLessEqual(q.abs().max().item(), 7)
            if ints:
                self.assertTrue(bool((gs >= 1).all() and (gs <= 17).all()))
            dq = dequantize(pack(q), gs.half() if cs is None else gs.to(torch.int8), cs)
            rel = ((dq - w).norm() / w.norm()).item()
            print(f"RTN int_scales={ints}: weight rel L2 {rel:.3e}")
            self.assertLess(rel, 0.15)


@unittest.skipUnless(CUDA, "CUDA required")
class W4KernelTests(unittest.TestCase):
    def setUp(self):
        from fc1bench import w4a8
        self.w = w4a8
        g = torch.Generator(device="cpu").manual_seed(0)
        self.rand = lambda *s, scale=1.0: (torch.randn(*s, generator=g) * scale).cuda()

    def operands(self, m, layer, group, ints, grouped=False):
        n, k = SHAPES[layer]
        x = torch.randint(-127, 128, (m, k), device="cuda", dtype=torch.int8)
        sx = (self.rand(m, k // 128) if grouped else self.rand(m)).abs() * 0.01 + 1e-3
        codes, gs, cs = self.w.quantize_rtn(self.rand(n, k) / k ** 0.5, group, ints)
        wp = self.w.pack(codes, group)
        gs = gs.half() if cs is None else gs.to(torch.int8)
        b = self.rand(n, scale=0.01).float()
        return x, sx.float().contiguous(), wp, gs.contiguous(), cs, b

    def check_close(self, name, got, ref, rtol=1e-4):
        err = ((got.float() - ref).norm() / ref.norm()).item()
        print(f"{name}: rel L2 {err:.2e}")
        self.assertLess(err, rtol, name)

    def test_plain(self):
        for ints in (False, True):
            for group in (128, 64):
                for m in (2048, 16384):
                    x, sx, wp, gs, cs, b = self.operands(m, "qkv", group, ints)
                    y = self.w.w4_plain(x, sx, wp, gs, cs, b, group)
                    self.check_close(f"plain qkv M={m} G={group} int={ints}", y,
                                     self.w.ref_w4(x, sx, wp, gs, cs, b, group), 2e-3)

    def test_residual(self):
        tokens = 256
        for ints in (False, True):
            for layer, grouped in (("proj", False), ("fc2", True)):
                for group in (128, 64):
                    m = 4096
                    x, sx, wp, gs, cs, b = self.operands(m, layer, group, ints, grouped)
                    n = wp.shape[0]
                    r = self.rand(m, n, scale=2.0).half()
                    mods = self.rand(m // tokens, 28 * 6 * n, scale=0.5).half()
                    off = 6 * n * 7 + 2 * n
                    y = self.w.w4_res(x, sx, wp, gs, cs, b, group, r, mods, off, tokens)
                    lin = self.w.ref_w4(x, sx, wp, gs, cs, b, group)
                    gate = mods.float()[torch.arange(m, device="cuda") // tokens, off:off + n]
                    self.check_close(f"residual {layer} G={group} int={ints}", y, r.float() + gate * lin, 2e-3)

    def test_gelu_group_quant(self):
        from fc1bench.fused_gemm import ref_gelu_gq
        for ints in (False, True):
            x, sx, wp, gs, cs, b = self.operands(4096, "fc1", 128, ints)
            q, s = self.w.w4_gelu_gq(x, sx, wp, gs, cs, b, 128)
            qr, sr = ref_gelu_gq(self.w.ref_w4(x, sx, wp, gs, cs, b, 128), 128)
            dq = (q.int() - qr.int()).abs()
            frac = (dq > 0).float().mean().item()
            print(f"w4 gelu_gq int={ints}: INT8 mismatch fraction {frac:.2e} (max |dq| {dq.max().item()})")
            self.assertLessEqual(dq.max().item(), 1)
            self.assertLess(frac, 2e-2)

    def test_linear_module(self):
        """W4Linear.forward (reference path) agrees with the kernel on per-token quantized input."""
        from fc1bench.quantization import quantize_rows
        w = self.rand(1152, 1152) / 1152 ** 0.5
        b = self.rand(1152, scale=0.01)
        for ints in (False, True):
            codes, gs, cs = self.w.quantize_rtn(w, 128, ints)
            lin = self.w.W4Linear(codes, gs, cs, b, 128).cuda()
            x = self.rand(2048, 1152).half()
            q, s = quantize_rows(x.float())
            y = self.w.w4_plain(q, s, lin.weight, lin.gscale, lin.cscale, lin.bias, 128)
            with torch.no_grad():
                ref = lin(x.float())
            self.check_close(f"W4Linear int={ints}", y, ref, 2e-3)

    def test_gptq_beats_rtn(self):
        torch.manual_seed(0)
        n, k = 256, 1152
        w = torch.randn(n, k, device="cuda") * 0.02
        x = torch.randn(8192, k, device="cuda") * torch.linspace(0.1, 3.0, k, device="cuda")   # anisotropic inputs
        h = x.T @ x / x.shape[0]
        for ints in (False, True):
            codes, gs, cs = self.w.quantize_gptq(w, h, 128, ints)
            gsq = gs.half() if cs is None else gs.to(torch.int8)
            wq = self.w.dequantize(self.w.pack(codes), gsq, cs)
            rq, rgs, rcs = self.w.quantize_rtn(w, 128, ints)
            wr = self.w.dequantize(self.w.pack(rq), rgs.half() if rcs is None else rgs.to(torch.int8), rcs)
            e = lambda a: (((a - w) @ h) * (a - w)).sum().item()
            print(f"GPTQ int={ints}: output error {e(wq):.3e} vs RTN {e(wr):.3e}")
            self.assertLess(e(wq), e(wr))


@unittest.skipUnless(CUDA, "CUDA required")
class AdaLNTests(unittest.TestCase):
    def test_w8a16(self):
        from fc1bench.adaln import quantize_rows_int8, w8a16_linear
        torch.manual_seed(0)
        k, n = 1152, 4 * 6 * 1152          # 4 of the 28 blocks: same kernel and tiling, less memory
        w = (torch.randn(n, k, device="cuda") * 0.02).half()
        b = torch.randn(n, device="cuda") * 0.1
        q, s = quantize_rows_int8(w)
        for m in (8, 16, 64, 128):
            x = torch.randn(m, k, device="cuda").half()
            y = w8a16_linear(x, q, s, b)
            ref = (x.float() @ (q.float() * s[:, None]).T) + b
            err = ((y.float() - ref).norm() / ref.norm()).item()
            full = ((x.float() @ w.float().T + b) - ref).norm() / ref.norm()
            print(f"w8a16 M={m}: rel L2 vs dequantized {err:.2e}; INT8 weight error vs FP16 {full.item():.2e}")
            self.assertLess(err, 2e-3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
