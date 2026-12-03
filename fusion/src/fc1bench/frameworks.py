"""Existing inference frameworks on the same DiT-XL/2 CFG step: TensorRT (FP16 / INT8) and torchao W8A8.

Timed region and protocol as latency_bench: one forward_with_cfg at model batch 2 x B, CUDA-graph
replay, CUDA events, median of 50 after 10 warmups. Accuracy: the paired 16-image check of paired.py
(same images, noise and FP32 reference latents).

torchao  Int8DynamicActivationInt8WeightConfig on the 112 attention/MLP projections of the pure-FP16
         SDPA model: dynamic per-token symmetric INT8 activations and per-channel symmetric INT8
         weights (the same quantizer family as our W8A8), then torch.compile and CUDA-graph replay
         (our scaffold sdpa_graph_pure16_compile).
TensorRT The CFG step (patch/timestep/label embeddings, 28 blocks, final layer, guidance combination)
         exported to ONNX in FP16 (explicit attention, opset 19, static shapes; FP32 input/output) and
         built as a strongly typed network (TensorRT 11 builds only strongly typed networks):
           fp16     the floating-point network
           int8     plus explicit Q/DQ on the 112 projections: per-output-channel symmetric INT8 weights
                    and one static symmetric scale per projection input, FP16 scales (TensorRT INT8 GEMMs take
                    per-tensor activation scales), calibrated as the max |x| over the calibration
                    trajectories (seed 1000, disjoint from the evaluation seeds)
           int8_sq  int8 with SmoothQuant (alpha 0.5): per-input-channel factors folded into the
                    weights and an explicit activation rescale before each quantizer
         Executed with execute_async_v3 inside a CUDA graph.
"""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import shutil
import time
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from .eval_utils import matched_rng, write_json

CFG = 1.5


# --------------------------------------------------------------------------- shared
def dit_forward(model, x, t, y):
    """DiT.forward with a reshape/permute unpatchify (ONNX/TensorRT friendly; same values)."""
    x = model.x_embedder(x) + model.pos_embed
    c = model.t_embedder(t) + model.y_embedder(y, False)
    for block in model.blocks:
        x = block(x, c)
    x = model.final_layer(x, c)
    ch, p = model.out_channels, model.x_embedder.patch_size[0]
    h = w = int(x.shape[1] ** 0.5)
    x = x.reshape(x.shape[0], h, w, p, p, ch).permute(0, 5, 1, 3, 2, 4)
    return x.reshape(x.shape[0], ch, h * p, w * p)


class CFGStep(torch.nn.Module):
    """forward_with_cfg for a fixed image batch (static shapes for export)."""

    def __init__(self, model, batch):
        super().__init__()
        self.model, self.batch = model, batch

    def forward(self, x, t, y):
        b = self.batch
        half = x[:b].to(self.model.pos_embed.dtype)
        out = dit_forward(self.model, torch.cat([half, half], 0), t, y)
        eps, rest = out[:, :3], out[:, 3:]
        cond, uncond = eps[:b], eps[b:]
        half_eps = uncond + CFG * (cond - uncond)
        return torch.cat([torch.cat([half_eps, half_eps], 0), rest], 1).float()


def timed(call, warmup, repeats):
    from .latency_bench import time_calls
    return time_calls(call, warmup, repeats)


def paired_psnr(step_fn, args, diffusion, state, models, label):
    """Latent error here; VAE decoding + PSNR in the system Python (diffusers 0.35 fails to import next to
    the torchao installed in this environment)."""
    from .paired import compare, fp32_reference, paired_inputs, sample_latents
    ns = SimpleNamespace(ref=args.ref, images=args.psnr_batch, seed=2)
    noise, y = paired_inputs(args.psnr_batch, 2)
    ref = fp32_reference(models, diffusion, state, ns, noise, y)
    final = sample_latents(step_fn, diffusion, noise, y, args.psnr_batch, 2)
    row = compare(final, ref, decode=False)
    path = Path(args.work) / "latents" / f"{label}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(final=final, ref=ref), path)
    row.update(decode_psnr_subprocess(path))
    return row


def decode_psnr_subprocess(path):
    import os
    import subprocess
    torch.cuda.empty_cache()                        # leave the child room for the VAE
    code = ("import json, sys, torch; from fc1bench.csb import decode_psnr; "
            "d = torch.load(sys.argv[1], weights_only=True); "
            "print('PSNR_JSON ' + json.dumps(decode_psnr(d['final'], d['ref'])))")
    exe = shutil.which("python3", path=os.environ.get("PATH", "").replace("/content/fw-env/bin:", ""))
    env = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}
    out = subprocess.run([exe, "-c", code, str(path)], capture_output=True, text=True, env=env)
    for line in out.stdout.splitlines():
        if line.startswith("PSNR_JSON "):
            return json.loads(line[len("PSNR_JSON "):])
    return dict(decode_error=(out.stderr or out.stdout)[-500:])


def projection_list(model):
    from .model_layers import projection_names
    return projection_names(model, "all")


def calibrate_amax(models, state, images=8, batch=8, seed=1000):
    """Per-input-channel max |x| of every projection over full 50-step CFG sampling trajectories."""
    from .latency_bench import Scaffold, build, make_forward
    sc = Scaffold.parse("sdpa_pure16")
    ns = SimpleNamespace(image_size=256, scope="all")
    model, dtype, names, _ = build(models, state, ns, "fp16", batch, sc, None)
    fwd = make_forward(model, dtype, CFG, sc)
    amax, handles = {}, []
    for name in names:
        layer = model.get_submodule(name)
        amax[name] = torch.zeros(layer.in_features, device="cuda")

        def hook(m, inputs, name=name):
            x = inputs[0].reshape(-1, m.in_features).float().abs().amax(0)
            torch.maximum(amax[name], x, out=amax[name])
        handles.append(layer.register_forward_pre_hook(hook))
    import importlib
    diffusion = importlib.import_module("diffusion").create_diffusion("50")
    try:
        for b in range(images // batch):
            with matched_rng(seed + b):
                z = torch.randn(batch, 4, 32, 32, device="cuda")
                labels = torch.randint(0, 1000, (batch,), device="cuda")
                y = torch.cat([labels, torch.full_like(labels, 1000)])
                diffusion.p_sample_loop(lambda xx, tt, y=None, cfg_scale=None: fwd(xx, tt, y).float(),
                                        (2 * batch, 4, 32, 32), noise=torch.cat([z, z]), clip_denoised=False,
                                        model_kwargs=dict(y=y, cfg_scale=CFG), device="cuda", progress=False)
    finally:
        for h in handles:
            h.remove()
    del model, fwd
    torch.cuda.empty_cache()
    return {k: v.cpu().numpy() for k, v in amax.items()}


# --------------------------------------------------------------------------- torchao
def run_torchao(models, state, args, diffusion, rows):
    from .latency_bench import Scaffold, build, make_forward, make_graphed, make_inputs
    import torchao
    from torchao.quantization import quantize_
    try:
        from torchao.quantization import Int8DynamicActivationInt8WeightConfig
        config = Int8DynamicActivationInt8WeightConfig()
    except ImportError:  # older torchao
        from torchao.quantization import int8_dynamic_activation_int8_weight
        config = int8_dynamic_activation_int8_weight()
    import torch._inductor.config as ic
    if hasattr(ic, "force_fuse_int_mm_with_mul"):
        ic.force_fuse_int_mm_with_mul = True
    sc = Scaffold.parse("sdpa_graph_pure16_compile")
    ns = SimpleNamespace(image_size=256, scope="all")
    for batch in args.batches:
        if ("torchao", "w8a8_dynamic", batch) in args.done:
            continue
        t0 = time.perf_counter()
        row = dict(framework="torchao", variant="w8a8_dynamic", batch=batch, torchao_version=torchao.__version__)
        try:
            gc.collect()
            torch.cuda.empty_cache()
            base = torch.cuda.memory_allocated()
            with torch.inference_mode(False), torch.no_grad():     # torchao wraps ordinary parameters
                model, dtype, names, _ = build(models, state, ns, "fp16", batch, sc, None)
                keep = set(names)
                quantize_(model, config, filter_fn=lambda m, fqn: isinstance(m, torch.nn.Linear) and fqn in keep)
            gc.collect()
            torch.cuda.empty_cache()
            row["resident_bytes"] = torch.cuda.memory_allocated() - base
            torch._dynamo.reset()
            fwd = make_forward(model, dtype, CFG, sc)
            x, t, y = make_inputs(batch, 256, 1)
            fwd(x, t, y)
            replay, graph = make_graphed(fwd, x, t, y)
            torch.cuda.reset_peak_memory_stats()
            row["timing"] = timed(replay, args.warmup, args.repeats)
            row["median_ms"] = row["timing"]["median_ms"]
            row["step_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
            row["status"] = "ok"
            if batch == args.psnr_batch:
                try:
                    row.update(paired_psnr(lambda xx, tt, yy: replay(xx, tt, yy).clone(), args, diffusion, state,
                                           models, "torchao"))
                except Exception as exc:
                    row["psnr_error"] = f"{type(exc).__name__}: {exc}"
            del model, fwd, replay, graph
        except Exception as exc:
            row.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        torch._dynamo.reset()
        gc.collect()
        torch.cuda.empty_cache()
        row["wall_s"] = time.perf_counter() - t0
        rows.append(row)
        print(json.dumps({k: v for k, v in row.items() if k != "timing"}), flush=True)
        args.save(rows)


# --------------------------------------------------------------------------- TensorRT
def export_onnx(models, state, batch, path):
    with torch.inference_mode(False), torch.no_grad():     # the ONNX tracer needs ordinary tensors
        return _export_onnx(models, state, batch, path)


def _export_onnx(models, state, batch, path):
    from .latency_bench import Scaffold, build, make_inputs
    sc = Scaffold("fp16_export")                       # explicit attention, FP16 weights and compute
    ns = SimpleNamespace(image_size=256, scope="all")
    model, _, _, _ = build(models, state, ns, "fp16", batch, sc, None)
    wrapper = CFGStep(model, batch).eval()
    x, t, y = make_inputs(batch, 256, 1)
    path.parent.mkdir(parents=True, exist_ok=True)
    kw = dict(input_names=["x", "t", "y"], output_names=["out"], do_constant_folding=True)
    try:
        torch.onnx.export(wrapper, (x, t, y), str(path), opset_version=19, dynamo=False, **kw)
        how = "torchscript"
    except Exception as exc1:  # TorchScript exporter unavailable: dynamo exporter
        print(f"  TorchScript ONNX export failed ({type(exc1).__name__}: {exc1}); trying dynamo=True", flush=True)
        for f in path.parent.iterdir():
            f.unlink()
        torch.onnx.export(wrapper, (x, t, y), str(path), opset_version=19, dynamo=True, external_data=True,
                          input_names=["x", "t", "y"], output_names=["out"])
        how = "dynamo"
    # FP16-rounded values: what the exported FP16 initializers hold (used to identify the projections)
    weights = {n: state[n + ".weight"].half().float().numpy() for n in projection_list(model)}
    del model, wrapper
    torch.cuda.empty_cache()
    return how, weights


def insert_qdq(src, dst, weights, amax, alpha=None):
    """Explicit Q/DQ for the projections of an FP32 ONNX graph; returns the number of projections."""
    import onnx
    from onnx import helper, numpy_helper, TensorProto
    m = onnx.load(str(src), load_external_data=True)
    g = m.graph
    inits = {i.name: i for i in g.initializer}
    producers = {o: n for n in g.node for o in n.output}
    sha = lambda a: hashlib.sha1(np.ascontiguousarray(a).tobytes()).hexdigest()
    finger, shapes = {}, set()
    for name, w in weights.items():
        finger[sha(w)] = (name, False)            # stored [N, K]
        finger[sha(w.T)] = (name, True)           # stored [K, N]
        shapes |= {tuple(w.shape), tuple(w.T.shape)}
    head, body, replaced, done = [], [], set(), set()
    for node in g.node:
        pre = []
        if node.op_type in ("MatMul", "Gemm") and len(node.input) >= 2:
            src_name, transpose = node.input[1], None
            if src_name not in inits and src_name in producers and producers[src_name].op_type == "Transpose" \
                    and producers[src_name].input[0] in inits:
                transpose = producers[src_name]
                src_name = transpose.input[0]
            init = inits.get(src_name)
            if init is not None and tuple(init.dims) in shapes and src_name not in replaced:
                arr = numpy_helper.to_array(init).astype(np.float32)
                hit = finger.get(sha(arr))
                if hit is not None:
                    name, kn = hit
                    if node.op_type == "Gemm" and transpose is None:
                        trans_b = next((a.i for a in node.attribute if a.name == "transB"), 0)
                        kn = not trans_b
                    oc_axis = 1 if kn else 0
                    in_axis = 1 - oc_axis
                    sdt = np.float16 if init.data_type == TensorProto.FLOAT16 else np.float32
                    s = np.ones(arr.shape[in_axis], np.float32)
                    ax = amax[name].astype(np.float32)
                    if alpha is not None:
                        wmax = np.abs(arr).max(axis=oc_axis)
                        s = (np.power(np.maximum(ax, 1e-5), alpha) / np.power(np.maximum(wmax, 1e-5), 1 - alpha))
                        s = np.clip(s, 1e-4, 1e4).astype(np.float32)
                    ws = arr * (s[:, None] if in_axis == 0 else s[None, :])
                    sw = (np.abs(ws).max(axis=in_axis) / 127.0).clip(1e-7).astype(sdt)
                    swf = sw.astype(np.float32)
                    q = np.clip(np.rint(ws / (swf[None, :] if oc_axis == 1 else swf[:, None])), -127, 127).astype(np.int8)
                    base = f"t12q_{len(done)}"
                    g.initializer.remove(init)
                    g.initializer.extend([numpy_helper.from_array(q, base + "_wq"),
                                          numpy_helper.from_array(sw, base + "_ws"),
                                          numpy_helper.from_array(np.zeros_like(sw, dtype=np.int8), base + "_wz")])
                    head.append(helper.make_node("DequantizeLinear", [base + "_wq", base + "_ws", base + "_wz"],
                                                 [base + "_wdq"], axis=oc_axis, name=base + "_wdq"))
                    if transpose is not None:
                        transpose.input[0] = base + "_wdq"
                    else:
                        node.input[1] = base + "_wdq"
                    act = node.input[0]
                    if alpha is not None:
                        g.initializer.append(numpy_helper.from_array((1.0 / s).astype(sdt), base + "_inv"))
                        pre.append(helper.make_node("Mul", [act, base + "_inv"], [base + "_xs"], name=base + "_mul"))
                        act = base + "_xs"
                    sa = np.array(max(float((ax / s).max()), 1e-4) / 127.0, dtype=sdt)
                    g.initializer.extend([numpy_helper.from_array(sa, base + "_as"),
                                          numpy_helper.from_array(np.array(0, dtype=np.int8), base + "_az")])
                    pre.append(helper.make_node("QuantizeLinear", [act, base + "_as", base + "_az"], [base + "_xq"],
                                                name=base + "_q"))
                    pre.append(helper.make_node("DequantizeLinear", [base + "_xq", base + "_as", base + "_az"],
                                                [base + "_xdq"], name=base + "_dq"))
                    node.input[0] = base + "_xdq"
                    replaced.add(src_name)
                    done.add(name)
        body.extend(pre)
        body.append(node)
    del g.node[:]
    g.node.extend(head + body)
    for imp in m.opset_import:                      # FP16 Q/DQ scales need opset >= 19
        if imp.domain in ("", "ai.onnx") and imp.version < 19:
            imp.version = 19
    if len(done) != len(weights):
        raise RuntimeError(f"Q/DQ matched {len(done)} of {len(weights)} projections")
    dst.parent.mkdir(parents=True, exist_ok=True)
    onnx.save_model(m, str(dst), save_as_external_data=True, all_tensors_to_one_file=True,
                    location=dst.name + ".data", size_threshold=1024)
    return len(done)


def build_engine(onnx_path, int8, cache_path):
    import tensorrt as trt
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    # Strongly typed: precisions come from the FP16 / Q-DQ ONNX graph (the only mode in TensorRT 11).
    strong = hasattr(trt.NetworkDefinitionCreationFlag, "STRONGLY_TYPED")
    flags = 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED) if strong else 0
    network = builder.create_network(flags)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx_path)):
        raise RuntimeError("ONNX parse failed: " + "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 8 << 30)
    if not strong:
        config.set_flag(trt.BuilderFlag.FP16)
        if int8:
            config.set_flag(trt.BuilderFlag.INT8)
    cache = config.create_timing_cache(cache_path.read_bytes() if cache_path.exists() else b"")
    config.set_timing_cache(cache, False)
    t0 = time.perf_counter()
    ser = builder.build_serialized_network(network, config)
    if ser is None:
        raise RuntimeError("TensorRT engine build failed")
    build_s = time.perf_counter() - t0
    cache_path.write_bytes(bytes(config.get_timing_cache().serialize()))
    return bytes(ser), build_s, trt.__version__


class TRTStep:
    def __init__(self, engine_bytes, batch):
        import tensorrt as trt
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(engine_bytes)
        self.ctx = self.engine.create_execution_context()
        n = 2 * batch
        self.buf = dict(x=torch.empty(n, 4, 32, 32, device="cuda"),
                        t=torch.empty(n, device="cuda", dtype=torch.int64),
                        y=torch.empty(n, device="cuda", dtype=torch.int64),
                        out=torch.empty(n, 8, 32, 32, device="cuda"))
        for name, tensor in self.buf.items():
            if tuple(self.engine.get_tensor_shape(name)) != tuple(tensor.shape):
                raise RuntimeError(f"engine tensor {name} shape {self.engine.get_tensor_shape(name)}")
            self.ctx.set_tensor_address(name, tensor.data_ptr())
        mem = getattr(self.engine, "device_memory_size_v2", None)
        self.activation_bytes = int(mem if mem is not None else self.engine.device_memory_size)
        self.graph = None

    def enqueue(self):
        if not self.ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream):
            raise RuntimeError("execute_async_v3 failed")

    def capture(self):
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                self.enqueue()
        torch.cuda.current_stream().wait_stream(side)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.enqueue()

    def __call__(self, x=None, t=None, y=None):
        if x is not None:
            self.buf["x"].copy_(x)
            self.buf["t"].copy_(t)
            self.buf["y"].copy_(y)
        self.graph.replay()
        return self.buf["out"]


def run_trt(models, state, args, diffusion, rows):
    import tensorrt as trt
    from .latency_bench import make_inputs
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    plan = {}
    for spec in args.trt_variants:
        name, _, batches = spec.partition(":")
        plan[name] = [int(b) for b in batches.split(",")] if batches else list(args.batches)
    amax = None
    if any(v != "fp16" for v in plan):
        amax_path = work / "amax.npz"
        if amax_path.exists():
            amax = dict(np.load(amax_path))
        else:
            amax = calibrate_amax(models, state)
            np.savez(amax_path, **amax)
    cache = work / "timing.cache"
    for batch in sorted({b for bs in plan.values() for b in bs}):
        if all(("tensorrt", v, batch) in args.done for v, bs in plan.items() if batch in bs):
            continue
        onnx_dir = work / f"onnx_b{batch}"
        if onnx_dir.exists():
            shutil.rmtree(onnx_dir)
        try:
            how, weights = export_onnx(models, state, batch, onnx_dir / "model.onnx")
        except Exception as exc:
            rows.append(dict(framework="tensorrt", variant="export", batch=batch, status="failed",
                             error=f"{type(exc).__name__}: {exc}"))
            args.save(rows)
            continue
        for variant, batches in plan.items():
            if batch not in batches or ("tensorrt", variant, batch) in args.done:
                continue
            t0 = time.perf_counter()
            row = dict(framework="tensorrt", variant=variant, batch=batch, tensorrt_version=trt.__version__,
                       onnx_export=how)
            try:
                path = onnx_dir / "model.onnx"
                if variant != "fp16":
                    path = work / f"onnx_b{batch}_{variant}" / "model.onnx"
                    row["qdq_projections"] = insert_qdq(onnx_dir / "model.onnx", path, weights, amax,
                                                        alpha=0.5 if variant == "int8_sq" else None)
                engine, build_s, _ = build_engine(path, variant != "fp16", cache)
                row.update(build_s=build_s, engine_bytes=len(engine))
                gc.collect()
                torch.cuda.empty_cache()
                base = torch.cuda.memory_allocated()
                step = TRTStep(engine, batch)
                del engine
                x, t, y = make_inputs(batch, 256, 1)
                step.buf["x"].copy_(x)
                step.buf["t"].copy_(t)
                step.buf["y"].copy_(y)
                step.capture()
                row["timing"] = timed(lambda: step(), args.warmup, args.repeats)
                row["median_ms"] = row["timing"]["median_ms"]
                row["activation_bytes"] = step.activation_bytes
                free, total = torch.cuda.mem_get_info()
                row["device_used_bytes"] = total - free
                row["torch_allocated_delta_bytes"] = torch.cuda.memory_allocated() - base
                row["status"] = "ok"
                if batch == args.psnr_batch:
                    try:
                        row.update(paired_psnr(lambda xx, tt, yy: step(xx, tt, yy).clone(), args, diffusion, state,
                                               models, f"tensorrt_{variant}"))
                    except Exception as exc:
                        row["psnr_error"] = f"{type(exc).__name__}: {exc}"
                del step
            except Exception as exc:
                row.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            if variant != "fp16":
                shutil.rmtree(work / f"onnx_b{batch}_{variant}", ignore_errors=True)
            gc.collect()
            torch.cuda.empty_cache()
            row["wall_s"] = time.perf_counter() - t0
            rows.append(row)
            print(json.dumps({k: v for k, v in row.items() if k != "timing"}), flush=True)
            args.save(rows)
        shutil.rmtree(onnx_dir, ignore_errors=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dit-repo", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--ref", required=True, help="FP32 reference latents cache shared with paired.py")
    p.add_argument("--work", default="/content/review/trt")
    p.add_argument("--frameworks", nargs="+", default=["torchao", "tensorrt"], choices=["torchao", "tensorrt"])
    p.add_argument("--batches", nargs="+", type=int, default=[4, 8, 16, 32])
    p.add_argument("--psnr-batch", type=int, default=16)
    p.add_argument("--trt-variants", nargs="+", default=["fp16", "int8", "int8_sq:16"],
                   help="variant[:batch,batch,...] with variant in fp16, int8, int8_sq")
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--repeats", type=int, default=50)
    p.add_argument("--decode-missing", action="store_true",
                   help="Only fill in PSNR of rows whose decode failed, from the latents saved under --work")
    args = p.parse_args(argv)
    if args.decode_missing:
        return decode_missing(Path(args.output), Path(args.work))
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    from .full_model import load_checkpoint, load_official
    from .latency_bench import patch_timestep_embedding
    models, diffusion_module = load_official(args.dit_repo)
    patch_timestep_embedding(models)
    state = load_checkpoint(args.checkpoint)
    diffusion = diffusion_module.create_diffusion("50")
    out = Path(args.output)
    rows = json.loads(out.read_text())["results"] if out.exists() else []
    rows = [r for r in rows if r.get("status") == "ok"]            # failed entries are retried
    args.done = {(r.get("framework"), r.get("variant"), r.get("batch")) for r in rows}
    args.save = lambda r: write_json(out, dict(note=__doc__.split("\n\n")[0], gpu=torch.cuda.get_device_name(),
                                               torch=torch.__version__, results=r))
    with torch.inference_mode():
        for fw in args.frameworks:
            try:
                (run_torchao if fw == "torchao" else run_trt)(models, state, args, diffusion, rows)
            except Exception as exc:
                rows.append(dict(framework=fw, status="failed", error=f"{type(exc).__name__}: {exc}"))
                print(json.dumps(rows[-1]), flush=True)
                args.save(rows)


def decode_missing(out, work):
    """Decode saved paired latents (work/latents/<label>.pt) for rows without PSNR, in this process.

    Same per-image PSNR as csb.decode_psnr, decoded 4 images at a time (the VAE at batch 16 needs ~30 GB)."""
    def decode_psnr(final, ref, chunk=4):
        from .csb import decode_psnr as one
        vals = []
        for i in range(0, final.shape[0], chunk):
            for j in range(min(chunk, final.shape[0] - i)):
                vals.append(one(final[i + j:i + j + 1], ref[i + j:i + j + 1])["decoded_psnr_db_median"])
            torch.cuda.empty_cache()
        v = torch.tensor(vals)
        return dict(decoded_psnr_db_median=v.median().item(), decoded_psnr_db_min=v.min().item())
    data = json.loads(out.read_text())
    changed = 0
    for r in data["results"]:
        if r.get("status") != "ok" or "final_latent_rel_l2_vs_fp32" not in r or "decoded_psnr_db_median" in r:
            continue
        label = "torchao" if r["framework"] == "torchao" else f"tensorrt_{r['variant']}"
        path = work / "latents" / f"{label}.pt"
        if not path.exists():
            continue
        d = torch.load(path, weights_only=True)
        r.update(decode_psnr(d["final"], d["ref"]))
        r.pop("decode_error", None)
        changed += 1
        print(f"{label}: PSNR {r['decoded_psnr_db_median']:.2f} dB", flush=True)
    write_json(out, data)
    print(f"decoded {changed} rows", flush=True)


if __name__ == "__main__":
    main()
