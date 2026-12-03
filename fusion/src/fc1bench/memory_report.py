"""Measured GPU memory per configuration: resident weights by category and the denoising-step peak.

Each configuration (label,mode,scaffold[,w4-weights]) is built exactly as latency_bench and generate
build it (conversion, CUTLASS tile tuning, prepare_fused, torch.compile, CUDA graph capture), once
per batch size, and measured with the PyTorch caching allocator and cudaMemGetInfo:

  resident_bytes         memory_allocated() after construction minus the empty-process baseline
  by_category            every distinct storage counted once, by the parameter/buffer that owns it:
                         projection_weights, projection_scales_bias, adaln_weights,
                         adaln_scales_bias, other_float (embedders, final layer, positional table)
  aliased_bytes          parameters/buffers that are views of an already-counted storage. In the
                         fused blocks the 28 per-block adaLN Linear weights are views into the
                         batched adaLN buffer, so they appear here and not as a second copy.
  step_peak_bytes        max_memory_allocated() over CUDA-graph capture + 10 replays of one CFG step
                         (weights + activations + workspaces) minus the baseline
  reserved_bytes         allocator reservation at the peak
  device_used_bytes      total - free device memory (CUDA context, cuBLAS/CUTLASS/Triton modules,
                         allocator cache): what nvidia-smi attributes to the process
"""
import argparse
from collections import defaultdict
import gc
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from .eval_utils import write_json

PROJ = (".attn.qkv.", ".attn.proj.", ".mlp.fc1.", ".mlp.fc2.")


def category(name):
    leaf = name.rsplit(".", 1)[-1]
    if "_fc1bench_adaln" in name or (name.startswith("blocks.") and ".adaLN_modulation." in name):
        return "adaln_weights" if leaf in ("_fc1bench_adaln_w", "_fc1bench_adaln_q", "weight") else "adaln_scales_bias"
    if any(p in name for p in PROJ):
        return "projection_weights" if leaf == "weight" else "projection_scales_bias"
    return "other_float"


def breakdown(model):
    seen, cats, aliased = set(), defaultdict(int), defaultdict(int)
    tensors = list(model.named_parameters(remove_duplicate=False)) + list(model.named_buffers(remove_duplicate=False))
    for name, t in tensors:
        if t is None or t.numel() == 0 or not t.is_cuda:
            continue
        key = t.untyped_storage().data_ptr()
        if key in seen:
            aliased[category(name)] += t.numel() * t.element_size()
            continue
        seen.add(key)
        cats[category(name)] += t.untyped_storage().nbytes()
    return dict(cats), dict(aliased)


def measure(models, state, spec, batch, replays=10):
    from .generate import DefaultBank
    from .latency_bench import Scaffold, build, make_forward, make_graphed, make_inputs
    parts = spec.split(",")
    label, mode, scaffold = parts[:3]
    weights = parts[3] if len(parts) > 3 else None
    sc = Scaffold.parse(scaffold)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    ns = SimpleNamespace(image_size=256, scope="all", w4_weights=weights, seed=1, cfg=1.5)
    model, dtype, _, _ = build(models, state, ns, mode, batch, sc, DefaultBank())
    fwd = make_forward(model, dtype, 1.5, sc)
    from .fused_ops import prepare_fused
    if sc.fused and mode != "fp16":
        prepare_fused(model)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    resident = torch.cuda.memory_allocated() - base
    cats, aliased = breakdown(model)
    x, t, y = make_inputs(batch, 256, 1)
    fwd(x, t, y)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    graph = None
    if sc.graphs:
        replay, graph = make_graphed(fwd, x, t, y)
        call = replay
    else:
        call = lambda: fwd(x, t, y)
    for _ in range(replays):
        call()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base
    reserved = torch.cuda.max_memory_reserved()
    free, total = torch.cuda.mem_get_info()
    row = dict(label=label, mode=mode, scaffold=scaffold, batch=batch, w4_weights=weights,
               resident_bytes=resident, by_category=cats, aliased_bytes=sum(aliased.values()),
               aliased_by_category=aliased, step_peak_bytes=peak, activation_and_workspace_bytes=peak - resident,
               reserved_bytes=reserved, device_used_bytes=total - free, device_total_bytes=total)
    del model, fwd, call, graph
    if sc.compile:
        torch._dynamo.reset()
    gc.collect()
    torch.cuda.empty_cache()
    return row


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dit-repo", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--configs", nargs="+", required=True, help="label,mode,scaffold[,w4-weights]")
    p.add_argument("--batches", nargs="+", type=int, default=[4, 32])
    args = p.parse_args(argv)
    torch.set_grad_enabled(False)
    from .full_model import load_checkpoint, load_official
    from .latency_bench import patch_timestep_embedding
    models, _ = load_official(args.dit_repo)
    patch_timestep_embedding(models)
    state = load_checkpoint(args.checkpoint)
    out = Path(args.output)
    rows = json.loads(out.read_text())["results"] if out.exists() else []
    done = {(r["label"], r["batch"]) for r in rows}
    with torch.inference_mode():
        for spec in args.configs:
            for batch in args.batches:
                if (spec.split(",")[0], batch) in done:
                    continue
                try:
                    row = measure(models, state, spec, batch)
                except Exception as exc:
                    row = dict(label=spec.split(",")[0], batch=batch, status="failed",
                               error=f"{type(exc).__name__}: {exc}")
                rows.append(row)
                print(json.dumps(row), flush=True)
                write_json(out, dict(note=__doc__.split("\n\n")[0], results=rows,
                                     gpu=torch.cuda.get_device_name()))


if __name__ == "__main__":
    main()
