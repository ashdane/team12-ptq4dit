"""Run PTQ4DiT's own code (external/PTQ4DiT-main) and export its calibrated quantizers.

Nothing here re-implements the method: calibration data, CSB + SSC, quantizer initialization,
AdaRound / block reconstruction and checkpoint loading are the official functions, called in the
order of the official scripts.

  calibration_data   get_calibration_set.py for the first `classes` classes. The official script
                     samples class 0, 1, ... in order from one seeded CUDA stream, so these entries
                     are identical to the start of its 1000-class file; quant_sample.py only reads the
                     first cali_n = 64 rows (classes 0-15) per timestep. The VAE decode of the
                     official loop is skipped (it does not use the random stream).
  build_qnn          quant_sample.py `main` up to and including calibration: QuantModel with the
                     official quantizer settings, the CSB + SSC initialization forward on the
                     100-row batch, then either the official weight/activation initialization
                     (init-only) or resume_cali_model on a checkpoint written by quant_sample.py
                     --ptq --recon.
  export             per quantized layer: INT8 weight codes (AdaRound hard rounding or nearest),
                     per-channel weight step and zero point, activation step and zero point, bias;
                     per block: the CSB vectors and the q/k/v/softmax quantizers.
"""
import hashlib
import importlib
import inspect
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

REPO = Path(os.environ.get("PTQ4DIT_REPO", Path(__file__).resolve().parents[3] / "external" / "PTQ4DiT-main"))
OFFICIAL_FILES = ("models.py", "quant_sample.py", "get_calibration_set.py", "quant/quant_layer.py",
                  "quant/quant_model.py", "quant/quant_block.py", "quant/block_recon.py", "quant/layer_recon.py",
                  "quant/adaptive_rounding.py", "quant/utils.py", "diffusion/gaussian_diffusion_calib.py",
                  "diffusion/respace_calib.py")
# README W8A8 ImageNet 256 command (quant_sample.py arguments)
README_W8A8 = dict(weight_bit=8, act_bit=8, cali_st=25, cali_n=64, cali_batch_size=32, sm_abit=8, cfg_scale=1.5,
                   seed=1, num_sampling_steps=50, image_size=256, cali_iters=20000)


def official(repo=REPO):
    repo = Path(repo).resolve()
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    models = importlib.import_module("models")
    if Path(models.__file__).resolve() != repo / "models.py":
        raise RuntimeError(f"imported {models.__file__}, expected the PTQ4DiT models.py; use a fresh process")
    if "calib" not in inspect.signature(models.DiT.forward).parameters:
        raise RuntimeError("not the PTQ4DiT models.py")
    ns = SimpleNamespace(repo=repo, models=models,
                         diffusion=importlib.import_module("diffusion"),
                         download=importlib.import_module("download"),
                         quant_model=importlib.import_module("quant.quant_model"),
                         quant_layer=importlib.import_module("quant.quant_layer"),
                         adaround=importlib.import_module("quant.adaptive_rounding"),
                         utils=importlib.import_module("quant.utils"))
    ns.QuantModel = ns.quant_model.QuantModel
    ns.QuantModule = ns.quant_layer.QuantModule
    ns.UniformAffineQuantizer = ns.quant_layer.UniformAffineQuantizer
    ns.AdaRoundQuantizer = ns.adaround.AdaRoundQuantizer
    return ns


def source_record(repo=REPO):
    repo = Path(repo)
    return {f: hashlib.sha256((repo / f).read_bytes()).hexdigest() for f in OFFICIAL_FILES}


def load_dit(m, ckpt, image_size=256):
    latent = image_size // 8
    model = m.models.DiT_models["DiT-XL/2"](input_size=latent, num_classes=1000).to("cuda")
    model.load_state_dict(m.download.find_model(str(ckpt)))
    model.eval()
    return model


# --------------------------------------------------------------------------- calibration data
def calibration_data(m, ckpt, out, classes=16, image_size=256, steps=50, cfg=1.5, seed=1):
    """get_calibration_set.py main() for classes 0..classes-1 (identical tensors, same file layout)."""
    torch.backends.cuda.matmul.allow_tf32 = True     # module-level settings of the official script
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(seed)
    torch.set_grad_enabled(False)
    device = "cuda"
    latent_size = image_size // 8
    model = load_dit(m, ckpt, image_size)
    diffusion = m.diffusion.create_diffusion(str(steps), calib=True)
    logs = {}
    for c in np.arange(1000)[:classes]:
        class_labels = [c] * 2
        n = len(class_labels)
        z = torch.randn(n, 4, latent_size, latent_size, device=device)
        y = torch.tensor(class_labels, device=device)
        z = torch.cat([z, z], 0)
        y_null = torch.tensor([1000] * n, device=device)
        y = torch.cat([y, y_null], 0)
        model_kwargs = dict(y=y, cfg_scale=cfg, calib=True)
        samples, intermediates = diffusion.p_sample_loop(
            model.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=False,
            device=device)
        xs = torch.stack(intermediates["xs"]).cpu()
        ts = torch.stack(intermediates["ts"]).cpu()
        if "xs" in logs:
            logs["xs"] = torch.cat([logs["xs"], xs], dim=1)
            logs["ts"] = torch.cat([logs["ts"], ts], dim=1)
            logs["y"] = torch.cat([logs["y"], y.unsqueeze(0).repeat(ts.shape[0], 1)], dim=1)
        else:
            logs["xs"] = xs
            logs["ts"] = ts
            logs["y"] = y.unsqueeze(0).repeat(ts.shape[0], 1)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(logs, out)
    return logs


# --------------------------------------------------------------------------- quant_sample.py main (calibration part)
def build_qnn(m, ckpt, calib_path, resume_ckpt=None, weight_bit=8, act_bit=8, cali_st=25, cali_n=64, sm_abit=8,
              cfg_scale=1.5, seed=1, image_size=256, log=print):
    """Returns (qnn, cali_init) with quantization enabled, exactly as quant_sample.py leaves it before inference."""
    torch.backends.cuda.matmul.allow_tf32 = True      # quant_sample.py module-level settings
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(seed)
    torch.set_grad_enabled(False)
    latent_size = image_size // 8
    model = load_dit(m, ckpt, image_size)

    a_scale_method = 'mse'
    wq_params = {'n_bits': weight_bit, 'channel_wise': True, 'scale_method': 'mse'}
    aq_params = {'n_bits': act_bit, 'symmetric': False, 'channel_wise': False, 'scale_method': a_scale_method,
                 'leaf_param': True}
    if resume_ckpt:
        wq_params['scale_method'] = 'max'
        aq_params['scale_method'] = 'max'
    qnn = m.QuantModel(model=model, weight_quant_params=wq_params, act_quant_params=aq_params, sm_abit=sm_abit)
    qnn.cuda()
    qnn.eval()

    args = SimpleNamespace(cali_n=cali_n, cali_st=cali_st)
    sample_data = torch.load(calib_path)
    cali_data = m.utils.get_train_samples(args, sample_data)
    del sample_data
    cali_xs, cali_ts, cali_ys = cali_data
    timesteps = [cali_ts[args.cali_n * i] for i in range(args.cali_st)]
    inds = []
    n_per_t = 4
    for t in timesteps:
        idx = torch.where(cali_ts == t)[0][:n_per_t]
        inds.extend(idx.tolist())
    cali_xs_init = cali_xs[inds].cpu()
    cali_ts_init = cali_ts[inds].cpu()
    cali_ys_init = cali_ys[inds].cpu()
    normal_index = torch.where(cali_ys_init != 1000)[0].cpu()
    null_index = torch.where(cali_ys_init == 1000)[0].cpu()
    cali_xs_init = torch.cat([cali_xs_init[normal_index], cali_xs_init[null_index]], 0)
    cali_ts_init = torch.cat([cali_ts_init[normal_index], cali_ts_init[null_index]], 0)
    cali_ys_init = torch.cat([cali_ys_init[normal_index], cali_ys_init[null_index]], 0)
    log(f"cali_init rows {cali_xs_init.shape[0]}, timesteps {sorted(set(cali_ts_init.tolist()))}")

    log("Initializing scaling factors (CSB + SSC)")
    qnn.set_quant_state(False, False)
    with torch.no_grad():
        _ = qnn(cali_xs_init.cuda(), cali_ts_init.cuda(), cali_ys_init.cuda(), cfg_scale)

    if resume_ckpt:
        log(f"Loading calibrated checkpoint {resume_ckpt}")
        cali_data = (torch.randn(4, 4, latent_size, latent_size), torch.randint(0, 1000, (4,)),
                     torch.randint(0, 1000, (4,)), cfg_scale)
        m.utils.resume_cali_model(qnn, str(resume_ckpt), cali_data)
    else:
        log("Initializing weight quantization parameters")
        qnn.set_quant_state(True, False)
        with torch.no_grad():
            _ = qnn(cali_xs_init.cuda(), cali_ts_init.cuda(), cali_ys_init.cuda(), cfg_scale)
        log("Initializing activation quantization parameters")
        qnn.set_quant_state(True, True)
        with torch.no_grad():
            _ = qnn(cali_xs_init.cuda(), cali_ts_init.cuda(), cali_ys_init.cuda(), cfg_scale)
        for mod in qnn.model.modules():
            if isinstance(mod, m.UniformAffineQuantizer):
                mod.delta = torch.nn.Parameter(mod.delta)
                if mod.zero_point is not None:
                    if not torch.is_tensor(mod.zero_point):
                        mod.zero_point = torch.nn.Parameter(torch.tensor(float(mod.zero_point)))
                    else:
                        mod.zero_point = torch.nn.Parameter(mod.zero_point.float())
    qnn.set_quant_state(True, True)
    return qnn, (cali_xs_init, cali_ts_init, cali_ys_init)


# --------------------------------------------------------------------------- export
def _scalar(v):
    return float(v.detach().reshape(-1)[0].item()) if torch.is_tensor(v) else float(v)


def _act(q):
    if q.sym or q.n_bits != 8 or q.n_levels != 256:
        raise ValueError("expected 8-bit asymmetric activation quantizer")
    zp = _scalar(q.zero_point)
    if zp != round(zp):
        raise ValueError(f"non-integer activation zero point {zp}")
    return dict(delta=_scalar(q.delta), zp=zp)


def weight_codes(m, mod):
    """Integer codes of mod.weight under its official weight quantizer, checked against its forward."""
    wq = mod.weight_quantizer
    w = mod.weight.detach()
    with torch.no_grad():
        delta = wq.delta.detach()
        zp = wq.zero_point.detach() if torch.is_tensor(wq.zero_point) else torch.tensor(wq.zero_point)
        zp = zp.to(w.device)
        if isinstance(wq, m.AdaRoundQuantizer):
            if wq.round_mode != "learned_hard_sigmoid" or wq.soft_targets:
                raise ValueError("expected hard AdaRound rounding")
            x_int = torch.floor(w / delta) + (wq.alpha >= 0).float()
            codes = torch.clamp(x_int + zp, 0, wq.n_levels - 1)
        else:
            x_int = torch.round(w / delta) + zp
            codes = torch.clamp(x_int, 0, wq.n_levels - 1)
        if not torch.equal((codes - zp) * delta, wq(w)):
            raise AssertionError("weight codes do not reproduce the official quantizer output")
    if wq.n_levels != 256 or wq.sym:
        raise ValueError("expected 8-bit asymmetric weights")
    n = w.shape[0]
    zpv = zp.reshape(-1).expand(n) if zp.numel() == 1 else zp.reshape(n)
    if not torch.equal(zpv, zpv.round()):
        raise ValueError("non-integer weight zero point")
    dl = delta.reshape(-1).expand(n) if delta.numel() == 1 else delta.reshape(n)
    return (codes.reshape(n, -1) - 128).to(torch.int8).cpu(), zpv.float().cpu(), dl.float().cpu()


def export(m, qnn, path=None, meta=None):
    model = qnn.model
    layers = {}
    for name, mod in model.named_modules():
        if isinstance(mod, m.QuantModule):
            if mod.disable_act_quant or not (mod.use_weight_quant and mod.use_act_quant):
                raise ValueError(f"{name}: expected weight and activation quantization enabled")
            w, zpw, dw = weight_codes(m, mod)
            layers[name] = dict(w=w, zpw=zpw, dw=dw, act=_act(mod.act_quantizer),
                                bias=None if mod.bias is None else mod.bias.detach().float().cpu(),
                                shape=list(mod.weight.shape))
    csb, attn = {}, {}
    for i, blk in enumerate(model.blocks):
        for key, s in (("attn.qkv", blk.attn.scale_qkv), ("attn.proj", blk.attn.scale_proj),
                       ("mlp.fc1", blk.mlp.scale_fc1)):
            if s is None:
                raise ValueError(f"block {i} {key}: CSB scale not initialized")
            csb[f"blocks.{i}.{key}"] = s.detach().float().cpu()
        a = blk.attn
        attn[i] = dict(q=_act(a.act_quantizer_q), k=_act(a.act_quantizer_k), v=_act(a.act_quantizer_v),
                       p=_act(a.act_quantizer_w), scale=float(a.scale))
    out = dict(meta=dict(meta or {}, hidden=model.blocks[0].attn.qkv.weight.shape[1], heads=model.num_heads,
                         depth=len(model.blocks), patch=model.patch_size, in_channels=model.in_channels,
                         out_channels=model.out_channels, eps=model.blocks[0].norm1.eps,
                         official_sources=source_record(m.repo)),
               pos_embed=model.pos_embed.detach().float().cpu(),
               y_table=model.y_embedder.embedding_table.weight.detach().float().cpu(),
               layers=layers, csb=csb, attn=attn)
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(out, path)
    return out
