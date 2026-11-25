"""PTQ4DiT-quantizer kernels (ptq4dit_kernels.py, cutlass_gemm asym_*) vs float64 references.

Synthetic quantizer parameters (asymmetric 8-bit: step + zero point), DiT-XL/2 shapes.
Needs nvcc and CUTLASS_DIR for the CUTLASS tests.
Run: PYTHONPATH=src python3 tests/test_ptq4dit_kernels.py
"""
import unittest

import torch

CUDA = torch.cuda.is_available()
SHAPES = {"qkv": (3456, 1152), "proj": (1152, 1152), "fc1": (4608, 1152), "fc2": (1152, 4608)}
T = 256


def codes(shape, zp, spread=60.0, seed=0):
    """Plausible activation codes - 128 around a zero point (clamped to [0, 255])."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    c = (torch.randn(shape, generator=g) * spread + zp).round().clamp(0, 255)
    return (c - 128).to(torch.int8).cuda()


def weights(n, k, seed=1):
    g = torch.Generator(device="cpu").manual_seed(seed)
    w = torch.randn(n, k, generator=g) / k ** 0.5
    lo, hi = w.amin(1, keepdim=True), w.amax(1, keepdim=True)
    dw = (hi - lo) / 255
    zpw = (-lo / dw).round()
    wq = (torch.round(w / dw) + zpw).clamp(0, 255)
    return (wq - 128).to(torch.int8).cuda(), zpw.view(-1), dw.view(-1)


def layer(n, k, zpa, da, seed=1):
    from fc1bench.ptq4dit_fast import QLayer
    w, zpw, dw = weights(n, k, seed)
    g = torch.Generator(device="cpu").manual_seed(seed + 7)
    e = dict(w=w.cpu(), zpw=zpw, dw=dw, act=dict(delta=da, zp=zpa), bias=torch.randn(n, generator=g) * 0.05)
    return QLayer("t", e, "cuda")


def dequant_ref(xc, lay, zpa):
    """Official QuantModule math in float64: ((x_q - zp_x) da) @ ((w_q - zp_w) dw)^T + bias."""
    xd = (xc.double() + 128 - zpa) * lay.da
    zpw = (128 - lay.bv.double())                                   # b = 128 - zp_w
    wd = (lay.w.double() + 128 - zpw[:, None]) * (lay.s.double() / lay.da)[:, None]
    return xd @ wd.T + lay.bias.double()


@unittest.skipUnless(CUDA, "CUDA required")
class PTQ4DiTKernelTests(unittest.TestCase):
    def setUp(self):
        from fc1bench import cutlass_gemm, ptq4dit_kernels
        self.c, self.k = cutlass_gemm, ptq4dit_kernels
        torch.manual_seed(0)

    def test_zero_point_algebra(self):
        """bv/dv/s reproduce the dequantized product (small layer path, torch._int_mm)."""
        for zpa in (0.0, 37.0, 128.0, 201.0):
            lay = layer(1152, 1152, zpa, 0.013)
            x = torch.randn(64, 1152, device="cuda") * 2 + 0.3
            xc = lay.quant(x)
            ref = dequant_ref(xc, lay, zpa)
            y = lay.small(x)
            err = ((y.double() - ref).norm() / ref.norm()).item()
            print(f"small layer zp={zpa}: rel {err:.2e}")
            self.assertLess(err, 1e-6)

    def test_cutlass_asym(self):
        for m in (2048, 16384):
            for name, (n, k) in SHAPES.items():
                zpa = 91.0 if name != "fc2" else 12.0
                lay = layer(n, k, zpa, 0.02)
                x = codes((m, k), zpa)
                rx = x.int().sum(1, dtype=torch.int32)
                ref = dequant_ref(x, lay, zpa)
                y64 = self.c.ref_asym(x, rx, lay.w, lay.bv, lay.dv, lay.s, lay.bias)
                self.assertLess(((y64 - ref).norm() / ref.norm()).item(), 1e-12)   # algebra is exact
                if name == "qkv":
                    mul = torch.cat([torch.full((1152,), 72 ** -0.5), torch.ones(2304)]).float().cuda()
                    qd = torch.cat([torch.full((1152,), 0.05), torch.full((1152,), 0.04),
                                    torch.full((1152,), 0.03)]).float().cuda()
                    qz = torch.cat([torch.full((1152,), 120.0), torch.full((1152,), 130.0),
                                    torch.full((1152,), 127.0)]).float().cuda()
                    self.c.tune_asym("codes", x, rx, lay.w, lay.bv, lay.dv, lay.s, lay.bias, T, mul=mul,
                                     qdelta=qd, qzp=qz)
                    out = self.c.asym_codes(x, rx, lay.w, lay.bv, lay.dv, lay.s, lay.bias, mul, qd, qz, T)
                    d = (out.int() - self.c.ref_codes(ref, mul, qd, qz).int()).abs()
                    print(f"M={m} qkv codes: mismatch {(d > 0).float().mean().item():.2e}, max {d.max().item()}")
                    self.assertLessEqual(d.max().item(), 1)
                    self.assertLess((d > 0).float().mean().item(), 1e-4)
                else:
                    mods = (torch.randn(m // T, 28 * 6 * n, device="cuda") * 0.5).float()
                    off = 6 * n * 9 + 2 * n
                    gate = mods[torch.arange(m, device="cuda") // T, off:off + n].double()
                    for dt, tol in ((torch.float32, 1e-6), (torch.float16, 1e-3)):
                        r = (torch.randn(m, n, device="cuda") * 2).to(dt)
                        epi = "res32" if dt == torch.float32 else "res16"
                        self.c.tune_asym(epi, x, rx, lay.w, lay.bv, lay.dv, lay.s, lay.bias, T, r, mods, off)
                        z = self.c.asym_res(x, rx, lay.w, lay.bv, lay.dv, lay.s, lay.bias, r, mods, off, T)
                        zref = r.double() + gate * ref
                        err = ((z.double() - zref).norm() / zref.norm()).item()
                        print(f"M={m} {name} {epi}: rel {err:.2e}")
                        self.assertLess(err, tol)

    def test_ln_quant(self):
        c = 1152
        for m in (2048, 16384):
            x = torch.randn(m, c, device="cuda") * 3 + 0.5
            mods = (torch.randn(m // T, 28 * 6 * c, device="cuda") * 0.3).float()
            sc = (torch.rand(c, device="cuda") * 3 + 0.2).float()
            for xs, s in ((x, sc), (x.half(), sc), (x, None)):
                q, rx = self.k.ptq_ln_quant(xs.contiguous(), mods, 6 * c * 4, 6 * c * 4 + c, s, 0.021, 117.0, T, 1e-6)
                qr, _ = self.k.ln_quant_ref(xs.float(), mods, 6 * c * 4, 6 * c * 4 + c, s, 0.021, 117.0, T, 1e-6)
                d = (q.int() - qr.int()).abs()
                print(f"ln_quant M={m} {xs.dtype} csb={s is not None}: mismatch {(d > 0).float().mean().item():.2e}")
                self.assertLessEqual(d.max().item(), 1)
                self.assertLess((d > 0).float().mean().item(), 1e-4)
                self.assertTrue(torch.equal(rx, q.int().sum(1, dtype=torch.int32)))

    def test_attention(self):
        heads, c = 16, 1152
        for n_img in (2, 16):
            m = n_img * T
            qkv = torch.cat([codes((m, c), 120, 40, 3), codes((m, c), 131, 40, 4), codes((m, c), 125, 50, 5)], 1)
            qkv = qkv.contiguous()
            zq, zk, zv, dq, dk, dv, dp, zpp = 120.0, 131.0, 125.0, 0.06, 0.05, 0.04, 1 / 255, 0.0
            sproj = (torch.rand(c, device="cuda") * 2 + 0.5).float()
            sqk = float(torch.tensor(dq * dk, dtype=torch.float32))
            spv = float(torch.tensor(dp * dv, dtype=torch.float32))
            o, rx = self.k.ptq_attention(qkv, n_img, T, heads, 128 - zq, 128 - zk, 128 - zv, sqk, dp, zpp, spv,
                                         sproj, 0.01, 110.0)
            o_ref, _ = self.k.attention_ref(qkv, n_img, T, heads, zq, zk, zv, dq, dk, dv, dp, zpp, sproj, 0.01, 110.0)
            d = (o.int() - o_ref.int()).abs()
            print(f"attention n_img={n_img}: mismatch {(d > 0).float().mean().item():.2e}, max {d.max().item()}")
            self.assertLessEqual(d.max().item(), 1)
            self.assertLess((d > 0).float().mean().item(), 2e-3)
            self.assertTrue(torch.equal(rx, o.int().sum(1, dtype=torch.int32)))

    def test_fc1_gelu_quant(self):
        n, k = SHAPES["fc1"]
        for m in (2048, 16384):
            zpa = 100.0
            lay = layer(n, k, zpa, 0.03)
            x = codes((m, k), zpa)
            rx = x.int().sum(1, dtype=torch.int32)
            q, rx2 = self.k.ptq_fc1(x, rx, lay.w, lay.bv, lay.dv, lay.s, lay.bias, 0.012, 14.0)
            g = torch.nn.functional.gelu(dequant_ref(x, lay, zpa), approximate="tanh")
            qr = (torch.round(g / 0.012) + 14.0).clamp(0, 255).sub(128)
            d = (q.int() - qr.int()).abs()
            print(f"fc1 M={m}: mismatch {(d > 0).float().mean().item():.2e}, max {d.max().item()}")
            self.assertLessEqual(d.max().item(), 1)
            self.assertLess((d > 0).float().mean().item(), 5e-4)
            self.assertTrue(torch.equal(rx2, q.int().sum(1, dtype=torch.int32)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
