"""Paired accuracy vs FP32 for any list of configurations (same protocol as csb.py evaluate).

Every configuration samples the same --images images (labels and initial noise from --seed, sampling
noise from --seed + 1; 50 DDPM steps, CFG 1.5) and is compared with the FP32 model (explicit
attention, TF32 off): relative L2 of the final latents and PSNR of the decoded images
(sd-vae-ft-ema, pixel range [-1, 1]). The FP32 reference latents are cached in --ref so later runs
and the framework baselines (frameworks.py) reuse them.

  --configs label,mode,scaffold[,w4-weights] ...
e.g.  v4,int8,sdpa_pure16_v4   w4_gptq,w4a8,sdpa_pure16_w4,/content/review/gptq/w4_g128.pt
"""
import argparse
import json
from pathlib import Path
import time
from types import SimpleNamespace

import torch

from .eval_utils import matched_rng, write_json

STEPS, CFG = 50, 1.5


def paired_inputs(images, seed, image_size=256):
    g = torch.Generator().manual_seed(seed)
    latent = image_size // 8
    z = torch.randn(images, 4, latent, latent, generator=g).cuda()
    labels = torch.randint(0, 1000, (images,), generator=g).cuda()
    return torch.cat([z, z]), torch.cat([labels, torch.full_like(labels, 1000)])


def sample_latents(step_fn, diffusion, noise, y, images, seed):
    """step_fn(x, t, y) -> model output (any dtype); returns the final latents [images, 4, h, w] FP32 CPU."""
    fn = lambda x, t, y=None, cfg_scale=None: step_fn(x, t, y).float()
    with matched_rng(seed + 1):
        out = diffusion.p_sample_loop(fn, noise.shape, noise=noise.clone(), clip_denoised=False,
                                      model_kwargs=dict(y=y, cfg_scale=CFG), device="cuda", progress=False)
    return out[:images].float().cpu()


def compare(final, ref, decode=True):
    from .csb import decode_psnr
    rel = ((final - ref).norm() / ref.norm()).item()
    per = (final - ref).flatten(1).norm(dim=1) / ref.flatten(1).norm(dim=1)
    row = dict(final_latent_rel_l2_vs_fp32=rel, per_image_rel_l2_median=per.median().item(),
               per_image_rel_l2_max=per.max().item())
    if decode:
        row.update(decode_psnr(final, ref))
    return row


def fp32_reference(models, diffusion, state, args, noise, y):
    from .latency_bench import Scaffold, build, make_forward
    ref_path = Path(args.ref)
    if ref_path.exists():
        data = torch.load(ref_path, weights_only=True)
        if data["images"] == args.images and data["seed"] == args.seed:
            return data["latents"]
    sc = Scaffold("fp32_reference")
    ns = SimpleNamespace(image_size=256, scope="all")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model, dtype, _, _ = build(models, state, ns, "fp32", args.images, sc, None)
    fwd = make_forward(model, dtype, CFG, sc)
    ref = sample_latents(fwd, diffusion, noise, y, args.images, args.seed)
    del model
    torch.cuda.empty_cache()
    ref_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(latents=ref, images=args.images, seed=args.seed), ref_path)
    return ref


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dit-repo", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--ref", required=True, help="FP32 reference latents cache (.pt)")
    p.add_argument("--configs", nargs="+", required=True)
    p.add_argument("--images", type=int, default=16)
    p.add_argument("--seed", type=int, default=2)
    args = p.parse_args(argv)
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False      # as csb.py evaluate
    torch.backends.cudnn.allow_tf32 = False
    from .full_model import load_checkpoint, load_official
    from .generate import DefaultBank
    from .latency_bench import Scaffold, build, make_forward, patch_timestep_embedding
    models, diffusion_module = load_official(args.dit_repo)
    patch_timestep_embedding(models)
    state = load_checkpoint(args.checkpoint)
    diffusion = diffusion_module.create_diffusion(str(STEPS))
    out = Path(args.output)
    rows = json.loads(out.read_text())["results"] if out.exists() else []
    done = {r["label"] for r in rows}
    with torch.inference_mode():
        noise, y = paired_inputs(args.images, args.seed)
        ref = fp32_reference(models, diffusion, state, args, noise, y)
        for spec in args.configs:
            parts = spec.split(",")
            label, mode, scaffold = parts[:3]
            weights = parts[3] if len(parts) > 3 else None
            if label in done:
                continue
            t0 = time.perf_counter()
            try:
                sc = Scaffold.parse(scaffold)
                ns = SimpleNamespace(image_size=256, scope="all", w4_weights=weights)
                model, dtype, _, _ = build(models, state, ns, mode, args.images, sc, DefaultBank())
                fwd = make_forward(model, dtype, CFG, sc)
                final = sample_latents(fwd, diffusion, noise, y, args.images, args.seed)
                del model, fwd
                torch.cuda.empty_cache()
                row = dict(label=label, mode=mode, scaffold=scaffold, w4_weights=weights, status="ok",
                           **compare(final, ref), wall_s=time.perf_counter() - t0)
            except Exception as exc:  # record and continue with the next configuration
                row = dict(label=label, mode=mode, scaffold=scaffold, w4_weights=weights, status="failed",
                           error=f"{type(exc).__name__}: {exc}")
            rows.append(row)
            print(json.dumps(row), flush=True)
            write_json(out, dict(images=args.images, seed=args.seed, steps=STEPS, cfg=CFG,
                                 reference="FP32, explicit attention, TF32 off",
                                 note="Paired, matched noise; latent rel-L2 and decoded PSNR (sd-vae-ft-ema) vs FP32",
                                 results=rows))


if __name__ == "__main__":
    main()
