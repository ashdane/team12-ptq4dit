"""GPTQ group-wise W4 weights for the DiT-XL/2 projections (used by mode w4a8 via --w4-weights).

Calibration: the FP16 model (SDPA, pure FP16) samples --images images of random ImageNet classes with
the generation sampler (50 DDPM steps, CFG 1.5). The calibration seed (--seed, default 1000) is
disjoint from the evaluation seeds. At every --every-th sampling step, the inputs of all 112
projections (both CFG halves) are accumulated into H = X^T X in FP32. Each projection is then
quantized with GPTQ (w4a8.quantize_gptq: static groups, no act-order, 1 % damping).

For every layer the file also records the relative output-error proxy
    tr(E H E^T) / tr(W H W^T),  E = W - dequant(W)
for both GPTQ and RTN, so the effect of GPTQ is visible per layer.

Output: torch file {"meta": {...}, "layers": {name: {"packed", "gscale", "cscale"}}}.
"""
import argparse
import json
from pathlib import Path
import time
from types import SimpleNamespace

import torch

from .eval_utils import matched_rng, write_json
from .full_model import load_checkpoint, load_official
from .quality_data import sha256


def collect_hessians(model, fwd, diffusion, names, images, batch, every, seed, cfg=1.5):
    hs, counts, handles = {}, {}, []
    state = {"record": False}
    for name in names:
        layer = model.get_submodule(name)
        hs[name] = torch.zeros(layer.in_features, layer.in_features, device="cuda", dtype=torch.float32)
        counts[name] = 0

        def hook(m, inputs, name=name):
            if state["record"]:
                x = inputs[0].reshape(-1, m.in_features).float()
                hs[name].addmm_(x.T, x)
                counts[name] += x.shape[0]
        handles.append(layer.register_forward_pre_hook(hook))
    step = {"i": 0}

    def model_fn(x, t, y=None, cfg_scale=None):
        state["record"] = step["i"] % every == 0
        step["i"] += 1
        return fwd(x, t, y).float()
    try:
        for b in range(images // batch):
            with matched_rng(seed + b):
                z = torch.randn(batch, 4, 32, 32, device="cuda")
                labels = torch.randint(0, 1000, (batch,), device="cuda")
                y = torch.cat([labels, torch.full_like(labels, 1000)])
                z = torch.cat([z, z])
                step["i"] = 0
                diffusion.p_sample_loop(model_fn, z.shape, noise=z, clip_denoised=False,
                                        model_kwargs=dict(y=y, cfg_scale=cfg), device="cuda", progress=False)
            print(f"  calibration batch {b + 1}/{images // batch}", flush=True)
    finally:
        for h in handles:
            h.remove()
    for name in names:
        hs[name] /= max(counts[name], 1)
    return hs, counts


def rel_error(w, wq, h):
    e = w - wq
    return (torch.sum((e @ h) * e) / torch.sum((w @ h) * w)).item()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dit-repo", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--group", type=int, default=128)
    p.add_argument("--int-scales", action="store_true", help="Integer group scales (scaffold token w4i)")
    p.add_argument("--images", type=int, default=32)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--every", type=int, default=5, help="Record every n-th of the 50 sampling steps")
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--percdamp", type=float, default=0.01)
    p.add_argument("--hessians", help="Reuse / save the calibration Hessians at this path")
    args = p.parse_args(argv)
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    from .latency_bench import Scaffold, build, make_forward, patch_timestep_embedding
    from .w4a8 import dequantize, pack, quantize_gptq, quantize_rtn
    models, diffusion_module = load_official(args.dit_repo)
    patch_timestep_embedding(models)
    state = load_checkpoint(args.checkpoint)
    t0 = time.perf_counter()
    if args.hessians and Path(args.hessians).exists():
        saved = torch.load(args.hessians, map_location="cuda", weights_only=True)
        hs, counts, names = saved["h"], saved["counts"], saved["names"]
        print(f"Loaded Hessians from {args.hessians}", flush=True)
    else:
        sc = Scaffold.parse("sdpa_pure16")
        ns = SimpleNamespace(image_size=256, scope="all")
        with torch.inference_mode():
            model, dtype, names, _ = build(models, state, ns, "fp16", args.batch, sc, None)
            fwd = make_forward(model, dtype, 1.5, sc)
            diffusion = diffusion_module.create_diffusion("50")
            hs, counts = collect_hessians(model, fwd, diffusion, names, args.images, args.batch, args.every,
                                          args.seed)
        del model
        torch.cuda.empty_cache()
        if args.hessians:
            torch.save(dict(h=hs, counts=counts, names=names), args.hessians)
    t_cal = time.perf_counter() - t0
    layers, report = {}, {}
    for name in names:
        w = state[name + ".weight"].to(device="cuda", dtype=torch.float32)
        h = hs[name]
        damp = args.percdamp
        for attempt in range(4):
            try:
                codes, gs, cs = quantize_gptq(w, h, args.group, args.int_scales, percdamp=damp)
                break
            except torch.linalg.LinAlgError:
                damp *= 10
                print(f"  {name}: Cholesky failed, damping {damp}", flush=True)
        else:
            raise RuntimeError(f"GPTQ failed for {name}")
        packed = pack(codes, args.group)
        wq = dequantize(packed, gs.half() if cs is None else gs.to(torch.int8), cs, args.group)
        rq, rgs, rcs = quantize_rtn(w, args.group, args.int_scales)
        wr = dequantize(pack(rq, args.group), rgs.half() if rcs is None else rgs.to(torch.int8), rcs, args.group)
        report[name] = dict(gptq_rel_output_error=rel_error(w, wq, h), rtn_rel_output_error=rel_error(w, wr, h),
                            damp=damp, tokens=int(counts[name]))
        layers[name] = dict(packed=packed.cpu(), gscale=(gs.half() if cs is None else gs.to(torch.int8)).cpu(),
                            cscale=None if cs is None else cs.cpu())
        print(f"  {name}: GPTQ {report[name]['gptq_rel_output_error']:.3e}  RTN {report[name]['rtn_rel_output_error']:.3e}",
              flush=True)
    meta = dict(group=args.group, int_scales=args.int_scales, images=args.images, batch=args.batch,
                every=args.every, seed=args.seed, percdamp=args.percdamp, method="GPTQ static groups, no act-order",
                calibration_s=t_cal, total_s=time.perf_counter() - t0)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(meta=meta, layers=layers), out)
    g = [r["gptq_rel_output_error"] for r in report.values()]
    r = [r["rtn_rel_output_error"] for r in report.values()]
    summary = dict(meta, output=str(out), output_sha256=sha256(out),
                   mean_gptq_rel_output_error=sum(g) / len(g), mean_rtn_rel_output_error=sum(r) / len(r),
                   layers=report)
    write_json(out.with_suffix(".json"), summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "layers"}, indent=1), flush=True)


if __name__ == "__main__":
    main()
