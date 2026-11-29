"""Check that the INT8-kernel model (ptq4dit_fast) computes PTQ4DiT's quantized model (official code).

  calib-data  official calibration trajectories for classes 0..15 (ptq4dit_official.calibration_data)
  verify      build the official QuantModel (init-only, or resume a quant_sample.py --recon checkpoint),
              export it, and compare the fast model against it:
                layers    every quantized op of blocks 0/13/27 and the small layers, fed the official
                          inputs captured with hooks: activation codes must match the official
                          quantizer's codes; GEMM outputs are compared with float64 references
                blocks    full DiTBlocks from the official block input
                model     one CFG forward
                sampling  50-step ancestral sampling with matched noise (latent error, decoded PSNR)
                kernels   CUDA kernels launched by one forward (which GEMM kernels run, and that no
                          FP16/FP32 GEMM is used)
                latency   CUDA-graphed CFG step at several batch sizes
              The yardstick for "same model" is the official model itself: its released setting
              (TF32 matmuls) against FP32 matmuls. The reference is official FP32 (TF32 off).

  python -m fc1bench.ptq4dit_verify calib-data --ckpt DiT-XL-2-256x256.pt --out calib/imagenet_DiT-256_c16.pt
  python -m fc1bench.ptq4dit_verify verify --ckpt ... --calib ... [--resume ckpt.pth] --out results/ptq4dit/l4
"""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import statistics
import time

import torch
import torch.nn.functional as F

SHOWCASE = [1, 88, 207, 291, 388, 417, 437, 511]


@contextmanager
def tf32(enabled):
    old = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = enabled
    torch.backends.cudnn.allow_tf32 = enabled
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = old


def rel(a, b):
    a, b = a.double(), b.double()
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


def code_cmp(ours, ref):
    d = (ours.int() - ref.int()).abs()
    return dict(mismatch=(d > 0).float().mean().item(), max_abs=int(d.max().item()), n=d.numel())


def off_codes(u, q):
    """Codes (- 128) that the official quantizer module q assigns to its input u."""
    return (torch.round(u / q.delta) + q.zero_point).clamp(0, 255).sub(128).to(torch.int8)


# --------------------------------------------------------------------------- capture official internals
class Capture:
    def __init__(self, qnn, detail_blocks):
        self.d, self.h = {}, []
        mdl = qnn.model

        def pre(name):
            def f(mod, args):
                self.d[name + ".in"] = args[0].detach().clone()
                if len(args) > 1 and torch.is_tensor(args[1]):
                    self.d[name + ".in1"] = args[1].detach().clone()
            return f

        def post(name):
            def f(mod, args, out):
                self.d[name + ".out"] = out.detach().clone()
            return f

        def both(name, mod):
            self.h += [mod.register_forward_pre_hook(pre(name)), mod.register_forward_hook(post(name))]

        both("x_embedder.proj", mdl.x_embedder.proj)
        both("t_embedder.mlp.0", mdl.t_embedder.mlp[0])
        both("t_embedder.mlp.2", mdl.t_embedder.mlp[2])
        both("final_layer.adaLN_modulation.1", mdl.final_layer.adaLN_modulation[1])
        both("final_layer.linear", mdl.final_layer.linear)
        for i, blk in enumerate(mdl.blocks):
            both(f"blocks.{i}", blk)
            both(f"blocks.{i}.adaLN_modulation.1", blk.adaLN_modulation[1])
            if i in detail_blocks:
                for n in ("attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2"):
                    both(f"blocks.{i}.{n}", blk.get_submodule(n))
                for n in ("q", "k", "v", "w"):
                    self.h.append(getattr(blk.attn, f"act_quantizer_{n}").register_forward_pre_hook(
                        pre(f"blocks.{i}.attn.{n}")))

    def remove(self):
        for h in self.h:
            h.remove()


# --------------------------------------------------------------------------- checks
def check_layers(m, qnn, fast, cap, blocks, n_rows, tokens):
    from . import cutlass_gemm as cgm
    from .ptq4dit_kernels import attention_ref, ptq_attention, ptq_fc1, ptq_ln_quant
    d, mdl, out = cap.d, qnn.model, {}
    c = fast.hidden
    mods = torch.cat([d[f"blocks.{j}.adaLN_modulation.1.out"] for j in range(fast.depth)], 1).float().contiguous()
    m_rows = n_rows * tokens
    flat = lambda t: t.reshape(m_rows, -1).contiguous()
    heads = lambda t: t.permute(0, 2, 1, 3).reshape(m_rows, c)          # [B, H, N, hd] -> [M, C]
    for i in blocks:
        blk, pre, r = mdl.blocks[i], f"blocks.{i}.", {}
        L = {n: fast.L[pre + n] for n in ("attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2")}
        a = fast.A[i]
        base = i * 6 * c
        x_in = flat(d[pre[:-1] + ".in"]).float()
        # LayerNorm + modulate + CSB + qkv quantizer
        q_ref = off_codes(flat(d[pre + "attn.qkv.in"]), blk.attn.qkv.act_quantizer)
        q, rx = ptq_ln_quant(x_in, mods, base, base + c, fast.csb[pre + "attn.qkv"], L["attn.qkv"].da,
                             L["attn.qkv"].zpa, tokens, fast.eps)
        r["ln1_codes"] = code_cmp(q, q_ref)
        r["ln1_rowsum_consistent"] = bool(torch.equal(rx, q.int().sum(1, dtype=torch.int32)))
        # qkv GEMM (zero-point epilogue) -> q/k/v codes, from the official codes
        rx_ref = q_ref.int().sum(1, dtype=torch.int32)
        lay = L["attn.qkv"]
        cgm.tune_asym("codes", q_ref, rx_ref, lay.w, lay.bv, lay.dv, lay.s, lay.bias, tokens, mul=a.mul,
                      qdelta=a.qdelta, qzp=a.qzp, verbose=False)
        qkv = cgm.asym_codes(q_ref, rx_ref, lay.w, lay.bv, lay.dv, lay.s, lay.bias, a.mul, a.qdelta, a.qzp, tokens)
        kq = {n: off_codes(heads(d[f"{pre}attn.{n}.in"]), getattr(blk.attn, f"act_quantizer_{n}"))
              for n in ("q", "k", "v")}
        for j, n in enumerate(("q", "k", "v")):
            r[f"qkv_{n}_codes"] = code_cmp(qkv[:, j * c:(j + 1) * c], kq[n])
        y64 = cgm.ref_asym(q_ref, rx_ref, lay.w, lay.bv, lay.dv, lay.s, lay.bias)
        r["qkv_official_fp32_vs_exact"] = rel(flat(d[pre + "attn.qkv.out"]), y64)
        # attention (q/k/v and softmax quantizers) + proj input path, from the official q/k/v codes
        qkv_ref = torch.cat([kq["q"], kq["k"], kq["v"]], 1).contiguous()
        o, rxo = ptq_attention(qkv_ref, n_rows, tokens, fast.heads, a.aq, a.ak, a.av, a.sqk, a.dp, a.zpp, a.spv,
                               fast.csb[pre + "attn.proj"], L["attn.proj"].da, L["attn.proj"].zpa)
        o_ref = off_codes(flat(d[pre + "attn.proj.in"]), blk.attn.proj.act_quantizer)
        r["attn_codes"] = code_cmp(o, o_ref)
        at = blk.attn
        o64, _ = attention_ref(qkv_ref, n_rows, tokens, fast.heads, *(_s(getattr(at, f"act_quantizer_{n}").zero_point)
                               for n in "qkv"), *(_s(getattr(at, f"act_quantizer_{n}").delta) for n in "qkv"),
                               _s(at.act_quantizer_w.delta), _s(at.act_quantizer_w.zero_point),
                               fast.csb[pre + "attn.proj"], L["attn.proj"].da, L["attn.proj"].zpa)
        r["attn_codes_float64_ref"] = code_cmp(o, o64)
        r["attn_codes_official_vs_float64"] = code_cmp(o_ref, o64)
        # proj GEMM + gated residual (FP32), from the official codes
        rxo_ref = o_ref.int().sum(1, dtype=torch.int32)
        lay = L["attn.proj"]
        cgm.tune_asym("res32", o_ref, rxo_ref, lay.w, lay.bv, lay.dv, lay.s, lay.bias, tokens, x_in, mods,
                      base + 2 * c, verbose=False)
        x_mid = cgm.asym_res(o_ref, rxo_ref, lay.w, lay.bv, lay.dv, lay.s, lay.bias, x_in, mods, base + 2 * c, tokens)
        g = d[f"{pre}adaLN_modulation.1.out"].float().chunk(6, dim=1)
        x_mid_ref = (d[pre[:-1] + ".in"] + g[2].unsqueeze(1) * d[pre + "attn.proj.out"]).reshape(m_rows, c)
        r["proj_residual_rel"] = rel(x_mid, x_mid_ref)
        # LayerNorm + modulate + CSB + fc1 quantizer
        f1_ref = off_codes(flat(d[pre + "mlp.fc1.in"]), blk.mlp.fc1.act_quantizer)
        q, _ = ptq_ln_quant(x_mid_ref.contiguous(), mods, base + 3 * c, base + 4 * c, fast.csb[pre + "mlp.fc1"],
                            L["mlp.fc1"].da, L["mlp.fc1"].zpa, tokens, fast.eps)
        r["ln2_codes"] = code_cmp(q, f1_ref)
        # fc1 GEMM + GELU + fc2 quantizer, from the official codes
        lay = L["mlp.fc1"]
        h, rxh = ptq_fc1(f1_ref, f1_ref.int().sum(1, dtype=torch.int32), lay.w, lay.bv, lay.dv, lay.s, lay.bias,
                         L["mlp.fc2"].da, L["mlp.fc2"].zpa)
        f2_ref = off_codes(flat(d[pre + "mlp.fc2.in"]), blk.mlp.fc2.act_quantizer)
        r["fc1_gelu_codes"] = code_cmp(h, f2_ref)
        r["fc1_rowsum_consistent"] = bool(torch.equal(rxh, h.int().sum(1, dtype=torch.int32)))
        # fc2 GEMM + gated residual, from the official codes
        rx2 = f2_ref.int().sum(1, dtype=torch.int32)
        lay = L["mlp.fc2"]
        xm = x_mid_ref.contiguous().float()
        cgm.tune_asym("res32", f2_ref, rx2, lay.w, lay.bv, lay.dv, lay.s, lay.bias, tokens, xm, mods, base + 5 * c,
                      verbose=False)
        x_out = cgm.asym_res(f2_ref, rx2, lay.w, lay.bv, lay.dv, lay.s, lay.bias, xm, mods, base + 5 * c, tokens)
        r["fc2_residual_rel"] = rel(x_out, flat(d[pre[:-1] + ".out"]))
        out[f"block{i}"] = r
    small = {}
    for name in ("t_embedder.mlp.0", "t_embedder.mlp.2", "blocks.0.adaLN_modulation.1",
                 "final_layer.adaLN_modulation.1", "final_layer.linear"):
        u = d[name + ".in"]
        y = fast.L[name].small(u.reshape(-1, u.shape[-1]).float())
        small[name] = rel(y, d[name + ".out"].reshape(y.shape))
    u = d["x_embedder.proj.in"]
    n = u.shape[0]
    patches = u.float().view(n, 4, 16, 2, 16, 2).permute(0, 2, 4, 1, 3, 5).reshape(n * 256, 16)
    y = fast.L["x_embedder.proj"].small(patches).view(n, 256, -1)
    small["x_embedder.proj"] = rel(y, d["x_embedder.proj.out"].flatten(2).transpose(1, 2))
    out["small_layers_rel"] = small
    return out


def _s(v):
    return float(v.detach().reshape(-1)[0]) if torch.is_tensor(v) else float(v)


def check_blocks(qnn, fast, cap, blocks, n_rows, tokens):
    d, out = cap.d, {}
    c = fast.hidden
    mods = torch.cat([d[f"blocks.{j}.adaLN_modulation.1.out"] for j in range(fast.depth)], 1).float().contiguous()
    for i in blocks:
        x_in, cond = d[f"blocks.{i}.in"], d[f"blocks.{i}.in1"]
        ref = d[f"blocks.{i}.out"]
        ours = fast.block(i, x_in.reshape(-1, c).float().contiguous(), mods, n_rows, tokens).view_as(ref)
        blk = qnn.model.blocks[i]
        with torch.no_grad(), tf32(True):
            off_tf32 = blk(x_in, cond)
        out[f"block{i}"] = dict(ours_vs_official_fp32=rel(ours, ref), official_tf32_vs_fp32=rel(off_tf32, ref))
    return out


def sample(fn, diffusion, noise, y, cfg, seed):
    from .eval_utils import matched_rng
    with torch.no_grad(), matched_rng(seed):
        out = diffusion.p_sample_loop(fn, noise.shape, noise=noise.clone(), clip_denoised=False,
                                      model_kwargs=dict(y=y, cfg_scale=cfg), device="cuda", progress=False)
    return out[: len(out) // 2].float()


_VAE = {}


def decode(lat):
    from diffusers import AutoencoderKL
    if "vae" not in _VAE:
        _VAE["vae"] = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse").eval().cuda()
    with torch.no_grad():
        return _VAE["vae"].decode(lat.cuda() / 0.18215).sample.clamp(-1, 1).float().cpu()


def psnr(a, b):
    mse = ((a - b) ** 2).flatten(1).mean(1)
    p = 10 * torch.log10(4.0 / mse.clamp_min(1e-12))
    return dict(median=p.median().item(), min=p.min().item())


def check_sampling(m, qnn, fast, n_img, steps, cfg, seed, outdir):
    diffusion = m.diffusion.create_diffusion(str(steps))
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(n_img, 4, 32, 32, generator=g).cuda()
    labels = torch.tensor((SHOWCASE * n_img)[:n_img], device="cuda")
    noise = torch.cat([z, z])
    y = torch.cat([labels, torch.full_like(labels, 1000)])
    runs, times = {}, {}

    def run(name, fn, **flags):
        t0 = time.perf_counter()
        runs[name] = sample(fn, diffusion, noise, y, cfg, seed + 1)
        times[name] = time.perf_counter() - t0
        print(f"  sampled {name} ({times[name]:.0f}s)", flush=True)

    with tf32(False):
        run("official_fp32", qnn.forward)
    with tf32(True):
        run("official_tf32", qnn.forward)
    with tf32(False):
        qnn.set_quant_state(False, False)
        run("unquantized_fp32", qnn.forward)
        qnn.set_quant_state(True, True)
        fast.resid = torch.float32
        fast.tune(n_img, cfg)
        run("ours_fp32_residual", fast.forward_with_cfg)
        fast.resid = torch.float16
        fast.tune(n_img, cfg)
        run("ours_fp16_residual", fast.forward_with_cfg)
        fast.resid = torch.float32
    ref = runs["official_fp32"]
    dec = {k: decode(v) for k, v in runs.items()}
    res = {}
    for k, v in runs.items():
        per = ((v - ref).flatten(1).norm(dim=1) / ref.flatten(1).norm(dim=1)).tolist()
        res[k] = dict(latent_rel_l2=rel(v, ref), per_image_median=statistics.median(per), per_image_max=max(per),
                      psnr_vs_official_fp32=psnr(dec[k], dec["official_fp32"]) if k != "official_fp32" else None,
                      wall_s=times[k])
    try:
        from torchvision.utils import save_image
        grid = torch.cat([dec[k] for k in ("unquantized_fp32", "official_tf32", "official_fp32",
                                           "ours_fp32_residual", "ours_fp16_residual")])
        save_image(grid, Path(outdir) / "sampling_grid.png", nrow=n_img, normalize=True, value_range=(-1, 1))
    except Exception as exc:  # pragma: no cover
        print("grid not saved:", exc)
    return dict(images=n_img, steps=steps, cfg=cfg, labels=labels.tolist(), runs=res,
                grid_rows=["unquantized_fp32", "official_tf32", "official_fp32", "ours_fp32_residual",
                           "ours_fp16_residual"])


def classify(name):
    n = name.lower()
    if "_ptq_attn" in n:
        return "ptq_attention (Triton)"
    if "_gemm_asym_gelu" in n:
        return "fc1 INT8 GEMM+GELU+quant (Triton, _gemm_v3 main loop)"
    if "_ptq_ln_quant" in n:
        return "LayerNorm+modulate+CSB+quant (Triton)"
    if "cutlass::kernel2" in n:                       # t12 kernels; cuBLASLt's are named cutlass_80_*
        return "CUTLASS INT8 GEMM (t12 KernelA)"
    if "gemm" in n or "imma" in n or "xmma" in n or "cutlass" in n or "matmul" in n:
        if any(s in n for s in ("i8", "s8", "imma", "int8", "_i32")):
            return "cuBLASLt INT8 GEMM (torch._int_mm, small layers)"
        return "FLOATING-POINT GEMM"
    return "other (elementwise/reduction/copy)"


def check_kernels(fast, n_img, cfg):
    from torch.profiler import ProfilerActivity, profile
    x = torch.randn(2 * n_img, 4, 32, 32, device="cuda")
    t = torch.full((2 * n_img,), 500, device="cuda", dtype=torch.long)
    y = torch.cat([torch.arange(n_img, device="cuda"), torch.full((n_img,), 1000, device="cuda")])
    fast.tune(n_img, cfg)
    with torch.no_grad():
        fast.forward_with_cfg(x, t, y, cfg)
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            fast.forward_with_cfg(x, t, y, cfg)
            torch.cuda.synchronize()
    groups, names = {}, {}
    for ev in prof.key_averages():
        if ev.device_type is None or "cuda" not in str(ev.device_type).lower():
            continue
        if getattr(ev, "self_device_time_total", getattr(ev, "self_cuda_time_total", 0)) <= 0:
            continue
        cat = classify(ev.key)
        tus = getattr(ev, "self_device_time_total", getattr(ev, "self_cuda_time_total", 0))
        gi = groups.setdefault(cat, dict(launches=0, time_us=0.0))
        gi["launches"] += ev.count
        gi["time_us"] += tus
        names.setdefault(cat, set()).add(ev.key[:160])
    depth = fast.depth
    expect = {"CUTLASS INT8 GEMM (t12 KernelA)": 3 * depth,
              "fc1 INT8 GEMM+GELU+quant (Triton, _gemm_v3 main loop)": depth,
              "ptq_attention (Triton)": depth,
              "LayerNorm+modulate+CSB+quant (Triton)": 2 * depth}
    ok = all(groups.get(k, {}).get("launches") == v for k, v in expect.items()) and \
        "FLOATING-POINT GEMM" not in groups
    return dict(groups=groups, names={k: sorted(v)[:6] for k, v in names.items()}, expected_launches=expect,
                pass_=ok)


def check_latency(fast, batches, cfg, repeats=50, warmup=10):
    out = {}
    for resid in (torch.float32, torch.float16):
        fast.resid = resid
        for b in batches:
            run, graph = fast.graphed(b, cfg)
            for _ in range(warmup):
                graph.replay()
            torch.cuda.synchronize()
            ts = []
            for _ in range(repeats):
                s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                s.record()
                graph.replay()
                e.record()
                e.synchronize()
                ts.append(s.elapsed_time(e))
            key = f"{'fp32' if resid == torch.float32 else 'fp16'}_residual_b{b}"
            out[key] = dict(median_ms=statistics.median(ts), min_ms=min(ts))
            print(f"  latency {key}: {out[key]['median_ms']:.2f} ms", flush=True)
            del graph, run
            torch.cuda.empty_cache()
    fast.resid = torch.float32
    return out


def official_step_ms(qnn, n_img, cfg, repeats=3):
    x = torch.randn(2 * n_img, 4, 32, 32, device="cuda")
    t = torch.full((2 * n_img,), 500, device="cuda", dtype=torch.long)
    y = torch.cat([torch.arange(n_img, device="cuda"), torch.full((n_img,), 1000, device="cuda")])
    with torch.no_grad(), tf32(True):
        qnn(x, t, y, cfg)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(repeats):
            qnn(x, t, y, cfg)
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / repeats * 1e3


# --------------------------------------------------------------------------- main
def cmd_calib(args):
    from .ptq4dit_official import calibration_data, official
    m = official()
    t0 = time.perf_counter()
    logs = calibration_data(m, args.ckpt, args.out, classes=args.classes)
    print(f"saved {args.out}: xs {tuple(logs['xs'].shape)} ({time.perf_counter() - t0:.0f}s)")


def cmd_verify(args):
    from .ptq4dit_fast import PTQ4DiTFast
    from .ptq4dit_official import build_qnn, export, official, source_record
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    m = official()
    t0 = time.perf_counter()
    qnn, (cx, ct, cy) = build_qnn(m, args.ckpt, args.calib, resume_ckpt=args.resume)
    build_s = time.perf_counter() - t0
    e = export(m, qnn, out / "export.pt", meta=dict(resume=str(args.resume), calib=str(args.calib)))
    fast = PTQ4DiTFast(e)
    report = dict(official_sources=source_record(m.repo), mode="recon checkpoint" if args.resume else "init-only",
                  build_s=build_s, gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                  attention_exact_products={i: dict(qk=a.exact_qk, pv=a.exact_pv) for i, a in fast.A.items()})
    # CFG batch from the calibration init rows: timesteps 0, 12, 24 of the 25, two images each
    half = cx.shape[0] // 2
    pick = [0, 1, 24, 25, 48, 49]
    idx = torch.tensor(pick + [p + half for p in pick])
    x, t, y = cx[idx].cuda(), ct[idx].cuda(), cy[idx].cuda()
    n_rows, tokens = x.shape[0], 256
    blocks = [0, fast.depth // 2 - 1, fast.depth - 1]
    cap = Capture(qnn, blocks)
    with torch.no_grad(), tf32(False):
        ref_out = qnn(x, t, y, args.cfg)
    cap.remove()
    print("layers", flush=True)
    with torch.no_grad(), tf32(False):
        report["layers"] = check_layers(m, qnn, fast, cap, blocks, n_rows, tokens)
        report["blocks"] = check_blocks(qnn, fast, cap, blocks, n_rows, tokens)
        fast.tune(n_rows // 2, args.cfg)
        ours = fast.forward_with_cfg(x, t, y, args.cfg)
    with torch.no_grad(), tf32(True):
        off_tf32 = qnn(x, t, y, args.cfg)
    report["model"] = dict(ours_vs_official_fp32=rel(ours, ref_out), official_tf32_vs_fp32=rel(off_tf32, ref_out))
    save = lambda: (out / "report.json").write_text(json.dumps(report, indent=2, default=str))
    save()
    del cap
    torch.cuda.empty_cache()
    print("sampling", flush=True)
    report["sampling"] = check_sampling(m, qnn, fast, args.images, args.steps, args.cfg, args.seed, out)
    save()
    print("kernels", flush=True)
    report["kernels"] = check_kernels(fast, 16, args.cfg)
    save()
    if args.batches:
        print("latency", flush=True)
        report["latency_ours"] = check_latency(fast, args.batches, args.cfg)
        save()
        report["latency_official_eager_ms_b8"] = official_step_ms(qnn, 8, args.cfg)
    report["summary"] = summarize(report)
    (out / "report.json").write_text(json.dumps(report, indent=2, default=str))
    (out / "summary.md").write_text(report["summary"])
    print(report["summary"])


def summarize(r):
    lines = [f"# PTQ4DiT exact-method check ({r['gpu']}, {r['mode']})", ""]
    lines += ["## Quantized ops vs the official model (official inputs, official quantizer codes)", "",
              "| Block | Op | Code mismatch | Max code diff |", "|---|---|---:|---:|"]
    for b, ops in r["layers"].items():
        if not b.startswith("block"):
            continue
        for k, v in ops.items():
            if isinstance(v, dict) and "mismatch" in v:
                lines.append(f"| {b} | {k} | {v['mismatch']:.2e} | {v['max_abs']} |")
    lines += ["", "| Block | GEMM + residual | Rel. error vs official |", "|---|---|---:|"]
    for b, ops in r["layers"].items():
        if b.startswith("block"):
            for k in ("proj_residual_rel", "fc2_residual_rel"):
                lines.append(f"| {b} | {k} | {ops[k]:.2e} |")
    lines += ["", "| Small layer | Rel. error vs official |", "|---|---:|"]
    for k, v in r["layers"]["small_layers_rel"].items():
        lines.append(f"| {k} | {v:.2e} |")
    lines += ["", "## Same-model yardstick (reference: official, FP32 matmuls)", "",
              "| Scope | Ours (INT8 kernels) | Official, TF32 matmuls (released setting) |", "|---|---:|---:|"]
    for b, v in r["blocks"].items():
        lines.append(f"| {b} | {v['ours_vs_official_fp32']:.2e} | {v['official_tf32_vs_fp32']:.2e} |")
    lines.append(f"| full model, one step | {r['model']['ours_vs_official_fp32']:.2e} | "
                 f"{r['model']['official_tf32_vs_fp32']:.2e} |")
    s = r["sampling"]["runs"]
    lines += ["", f"## 50-step sampling, {r['sampling']['images']} images, matched noise", "",
              "| Run | Latent rel. L2 vs official FP32 | PSNR median (dB) | PSNR min (dB) |", "|---|---:|---:|---:|"]
    for k, v in s.items():
        if v["psnr_vs_official_fp32"]:
            lines.append(f"| {k} | {v['latent_rel_l2']:.3e} | {v['psnr_vs_official_fp32']['median']:.2f} | "
                         f"{v['psnr_vs_official_fp32']['min']:.2f} |")
    k = r["kernels"]
    lines += ["", "## Kernels in one forward (16 images, CFG)", "", "| Kernel group | Launches | GPU time (ms) |",
              "|---|---:|---:|"]
    for name, v in sorted(k["groups"].items(), key=lambda kv: -kv[1]["time_us"]):
        lines.append(f"| {name} | {v['launches']} | {v['time_us'] / 1e3:.2f} |")
    lines.append(f"\nExpected launches matched and no floating-point GEMM: {k['pass_']}")
    if "latency_ours" in r:
        lines += ["", "## CUDA-graphed CFG step", "", "| Setting | Median (ms) |", "|---|---:|"]
        for kk, v in r["latency_ours"].items():
            lines.append(f"| {kk} | {v['median_ms']:.2f} |")
        lines.append(f"| official code (simulated quantization, eager), batch 8 | "
                     f"{r['latency_official_eager_ms_b8']:.1f} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("calib-data")
    c.add_argument("--ckpt", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--classes", type=int, default=16)
    v = sub.add_parser("verify")
    v.add_argument("--ckpt", required=True)
    v.add_argument("--calib", required=True)
    v.add_argument("--resume", default=None, help="ckpt.pth written by quant_sample.py --ptq --recon")
    v.add_argument("--out", required=True)
    v.add_argument("--images", type=int, default=8)
    v.add_argument("--steps", type=int, default=50)
    v.add_argument("--cfg", type=float, default=1.5)
    v.add_argument("--seed", type=int, default=1)
    v.add_argument("--batches", type=int, nargs="*", default=[4, 8, 16, 32])
    args = p.parse_args(argv)
    {"calib-data": cmd_calib, "verify": cmd_verify}[args.cmd](args)


if __name__ == "__main__":
    main()
