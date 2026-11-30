#!/usr/bin/env python3
"""Build the reviewer-experiment tables from downloaded results (writes fusion/results_review/tables.md).

  python3 fusion/scripts/review_tables.py

Reads fusion/results_review/{a100,l4}/ (stages of review_experiments.sh) and, for seed 1 and the earlier
variants, fusion/results_full/{a100,l4}/. Missing results print as "pending".
"""
import csv
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REV = ROOT / "results_review"
FULL = ROOT / "results_full"
GPUS = ("a100", "l4")
BATCHES = (4, 8, 16, 32)
NA = "–"


def load_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def load_csv(path):
    try:
        with open(path, newline="") as f:
            return list(csv.DictReader(f))
    except OSError:
        return []


def fnum(v, fmt="{:.2f}"):
    if v is None or v == "":
        return NA
    try:
        return fmt.format(float(v))
    except (TypeError, ValueError):
        return str(v)


def mib(b):
    return NA if b is None else f"{b / 2**20:,.0f}"


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" if i == 0 else "---:" for i in range(len(header))) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


# --------------------------------------------------------------------------- latency
def latency(gpu):
    rows = load_csv(REV / gpu / "latency" / "summary.csv")
    res = load_json(REV / gpu / "latency" / "results.json") or []
    main_keys = {(r["mode"], r["batch"], r["scaffold"]) for r in rows}
    extra = load_csv(REV / gpu / "latency_extra" / "summary.csv")   # later W4A8 variants, same protocol
    rows += [r for r in extra if (r["mode"], r["batch"], r["scaffold"]) not in main_keys and r["mode"] != "fp16"]
    res += load_json(REV / gpu / "latency_extra" / "results.json") or []
    sampling = {(r["mode"], r["batch"], r["scaffold"]): r.get("sampling", {}).get("median_ms")
                for r in res if r.get("status") == "ok"}
    out = {}
    for r in rows:
        if r.get("status") != "ok":
            continue
        key = (r["mode"], int(r["batch"]), r["scaffold"])
        out[key] = dict(ms=float(r["median_ms"]), peak=float(r["peak_allocated_bytes"] or 0),
                        sampling_ms=sampling.get((r["mode"], int(r["batch"]), r["scaffold"])))
    return out


SETTINGS = [("eager", "", "no", "no"), ("compile", "_compile", "yes", "no"),
            ("graphs", "graph", "no", "yes"), ("graphs + compile", "graph_compile", "yes", "yes")]


def scaffold_name(setting, block):
    base = {"eager": "sdpa_pure16", "compile": "sdpa_pure16_compile", "graphs": "sdpa_graph_pure16",
            "graphs + compile": "sdpa_graph_pure16_compile"}[setting]
    return base + block


def graphs_section(gpu):
    lat = latency(gpu)
    if not lat:
        return f"### {gpu.upper()}\n\n{NA}\n"
    rows, speed = [], []
    for label, mode, block in (("FP16", "fp16", ""), ("W8A8 v4", "int8", "_v4"), ("W8A8 v4c", "int8", "_v4c")):
        for setting, _, comp, graph in SETTINGS:
            sc = scaffold_name(setting, block)
            vals = [lat.get((mode, b, sc), {}).get("ms") for b in BATCHES]
            s4 = lat.get((mode, 4, sc), {}).get("sampling_ms")
            s32 = lat.get((mode, 32, sc), {}).get("sampling_ms")
            rows.append([label, comp, graph] + [fnum(v) for v in vals] +
                        [fnum(None if s4 is None else s4 / 1000), fnum(None if s32 is None else s32 / 1000)])
            if mode != "fp16":
                fp = [lat.get(("fp16", b, scaffold_name(setting, "")), {}).get("ms") for b in BATCHES]
                best = [min((v["ms"] for (m, bb, _), v in lat.items() if m == "fp16" and bb == b), default=None)
                        for b in BATCHES]
                speed.append([label, setting] +
                             [fnum(f / v if f and v else None, "{:.2f}×") for f, v in zip(fp, vals)] +
                             [fnum(bf / v if bf and v else None, "{:.2f}×") for bf, v in zip(best, vals)])
    hdr = ["Variant", "compile", "CUDA graphs"] + [f"b{b} ms" for b in BATCHES] + ["50 steps b4 (s)", "50 steps b32 (s)"]
    shdr = ["W8A8", "setting (both)"] + [f"vs FP16 same setting b{b}" for b in BATCHES] + \
           [f"vs best FP16 b{b}" for b in BATCHES]
    return (f"### {gpu.upper()}\n\nStep latency (one CFG step, median of 50 after 10 warmups):\n\n" + table(hdr, rows) +
            "\n\nW8A8 speedup with the same compile / CUDA-graph setting applied to FP16, and against the fastest "
            "FP16 setting:\n\n" + table(shdr, speed) + "\n")


# --------------------------------------------------------------------------- paired accuracy
def paired(gpu):
    data = load_json(REV / gpu / "paired" / "paired.json") or {}
    return {r["label"]: r for r in data.get("results", []) if r.get("status") == "ok"}


def full_psnr(gpu):
    out = {}
    for v, label in (("int8", "int8"), ("v2", "int8_v2"), ("v3", "int8_v3"), ("v4", "int8_v4"), ("v4w", "int8_v4w"),
                     ("v4c", "int8_v4c")):
        d = load_json(FULL / gpu / "accuracy" / f"accuracy_{v}.json") or {}
        for r in d.get("results", []):
            if r["mode"] == "fp16":
                out["fp16"] = r.get("decoded_psnr_db_median")
            elif r["mode"] == "int8":
                out[label] = r.get("decoded_psnr_db_median")
    return out


# --------------------------------------------------------------------------- quality
def quality_rows(path):
    d = load_json(path) or {}
    return {r["mode"]: r for r in d.get("results", [])} if d.get("status") == "complete" else {}


def seeds():
    """{label: {seed: (gpu, row)}} for FID over seeds (seed 1 from results_full A100)."""
    out = {}
    for mode, r in quality_rows(FULL / "a100" / "gen" / "quality" / "comparison.json").items():
        out.setdefault(mode, {})[1] = ("A100", r)
    for gpu in GPUS:
        for d in sorted((REV / gpu).glob("gen_s*")):
            import re
            seed = int(re.match(r"gen_s(\d+)", d.name).group(1))
            for mode, r in quality_rows(d / "quality" / "comparison.json").items():
                out.setdefault(mode, {})[seed] = (gpu.upper(), r)
    return out


METRICS = ("FID", "sFID", "IS", "Precision", "Recall")


def mean_std(vals):
    if not vals:
        return NA
    if len(vals) == 1:
        return f"{vals[0]:.2f}"
    return f"{statistics.mean(vals):.2f} ± {statistics.stdev(vals):.2f}"


def seeds_section():
    data = seeds()
    rows = []
    for label in ("fp32", "fp16", "int8_v3", "int8_v4", "int8_v4c", "w4_gptq", "w4g64_gptq_a8"):
        if label not in data:
            continue
        for seed in sorted(data[label]):
            gpu, r = data[label][seed]
            rows.append([label, seed, gpu, r["num_samples"] if "num_samples" in r else "10000"] +
                        [fnum(r[m], "{:.4f}" if m in ("Precision", "Recall") else "{:.2f}") for m in METRICS])
    summary = []
    for label in ("fp16", "int8_v4", "int8_v4c"):
        if label not in data:
            continue
        runs = [data[label][s][1] for s in sorted(data[label])]
        summary.append([label, len(runs)] + [mean_std([float(r[m]) for r in runs]) if m not in ("Precision", "Recall")
                                             else (f"{statistics.mean([r[m] for r in runs]):.4f}" if runs else NA)
                                             for m in METRICS])
    # paired by seed: the same labels and noise for FP16 and the INT8 variant, so seed variation cancels
    diffs = []
    for label in ("int8_v4", "int8_v4c"):
        common = sorted(set(data.get(label, {})) & set(data.get("fp16", {})))
        if not common:
            continue
        per = {m: [float(data[label][s][1][m]) - float(data["fp16"][s][1][m]) for s in common] for m in METRICS}
        fmt = lambda v, m: f"{v:+.4f}" if m in ("Precision", "Recall") else f"{v:+.2f}"
        diffs.append([label, ", ".join(str(s) for s in common)] +
                     [" / ".join(fmt(v, m) for v in per[m]) +
                      (f" (mean {fmt(statistics.mean(per[m]), m)})" if len(per[m]) > 1 else "") for m in METRICS])
    return ("Per seed (10,000 images each, ADM evaluator):\n\n" +
            table(["Variant", "seed", "GPU", "images"] + list(METRICS), rows) +
            "\n\nMean ± sample standard deviation over seeds:\n\n" +
            table(["Variant", "seeds"] + list(METRICS), summary) +
            "\n\nDifference from FP16 with the same seed (per seed, in seed order):\n\n" +
            table(["Variant", "seeds"] + [f"Δ{m}" for m in METRICS], diffs) + "\n")


# --------------------------------------------------------------------------- memory
def memory_section(gpu):
    d = load_json(REV / gpu / "memory" / "memory.json") or {}
    rows = []
    for r in d.get("results", []):
        if r.get("status") == "failed":
            rows.append([r["label"], r["batch"], "failed: " + r.get("error", "")[:60]] + [""] * 8)
            continue
        c = r["by_category"]
        if r["aliased_by_category"].get("adaln_weights"):
            blocks = "views into the one batched FP16 buffer"
        elif "_a8" in r["label"]:
            blocks = "freed; one INT8 batched buffer"
        else:
            blocks = "28 separate FP16 tensors (unfused)"
        rows.append([r["label"], r["batch"], mib(r["resident_bytes"]), mib(c.get("projection_weights", 0)),
                     mib(c.get("projection_scales_bias", 0)), mib(c.get("adaln_weights", 0) + c.get("adaln_scales_bias", 0)),
                     blocks, mib(c.get("other_float", 0)), mib(r["step_peak_bytes"])])
    hdr = ["Variant", "batch", "resident weights", "projection weights", "proj. scales+bias", "adaLN (all blocks)",
           "per-block adaLN weights", "other float", "step peak"]
    note = ("\nResident weights: memory_allocated() after construction. Every storage is counted once; the fused blocks' "
            "per-block adaLN Linear weights point into the batched buffer, so the adaLN column is the only copy. Step peak: "
            "max_memory_allocated() over CUDA-graph capture and 10 replays of one CFG step (weights, activations, "
            "workspaces). Whole-device usage is not listed per variant: all variants are measured in one process, so it "
            "accumulates the allocator cache and kernel modules of the variants measured before.\n")
    return f"### {gpu.upper()} (MiB)\n\n" + (table(hdr, rows) + "\n" + note if rows else NA + "\n")


# --------------------------------------------------------------------------- frameworks
def frameworks_section(gpu):
    d = load_json(REV / gpu / "frameworks" / "frameworks.json") or {}
    lat = latency(gpu)
    pr = paired(gpu)
    entries = []                                   # (label, [ms per batch], psnr, note)
    for label, mode, sc, pl in (("Ours FP16 (compile + graphs)", "fp16", "sdpa_graph_pure16_compile", "fp16"),
                                ("Ours W8A8 v4", "int8", "sdpa_graph_pure16_compile_v4", "int8_v4"),
                                ("Ours W8A8 v4c", "int8", "sdpa_graph_pure16_compile_v4c", "int8_v4c")):
        entries.append((label, [lat.get((mode, b, sc), {}).get("ms") for b in BATCHES],
                        pr.get(pl, {}).get("decoded_psnr_db_median"), ""))
    by = {}
    for r in d.get("results", []):
        by.setdefault((r.get("framework"), r.get("variant")), {})[r.get("batch")] = r
    names = {("tensorrt", "fp16"): "TensorRT FP16", ("tensorrt", "int8"): "TensorRT INT8 (static per-tensor act.)",
             ("tensorrt", "int8_sq"): "TensorRT INT8 + SmoothQuant", ("torchao", "w8a8_dynamic"): "torchao W8A8 dynamic"}
    for key, label in names.items():
        if key not in by:
            continue
        rs = by[key]
        ms = [rs.get(b, {}).get("median_ms") if rs.get(b, {}).get("status") == "ok" else None for b in BATCHES]
        psnr = next((r.get("decoded_psnr_db_median") for r in rs.values() if r.get("decoded_psnr_db_median")), None)
        fail = next((r.get("error") for r in rs.values() if r.get("status") == "failed"), None)
        entries.append((label, ms, psnr, f" (failed: {fail[:50]})" if fail and not any(ms) else ""))
    ours16 = entries[0][1]
    trt16 = next((e[1] for e in entries if e[0] == "TensorRT FP16"), [None] * len(BATCHES))
    sp = lambda base, v: fnum(base / v if base and v else None, "{:.2f}×")
    rows = [[label + note] + [fnum(v) for v in ms] + [sp(ours16[-1], ms[-1]), sp(trt16[0], ms[0]), sp(trt16[-1], ms[-1]),
                                                      fnum(psnr)]
            for label, ms, psnr, note in entries]
    hdr = (["Implementation"] + [f"b{b} ms" for b in BATCHES] +
           ["vs our FP16 b32", "vs TensorRT FP16 b4", "vs TensorRT FP16 b32", "PSNR vs FP32 (dB)"])
    return f"### {gpu.upper()}\n\n" + table(hdr, rows) + "\n"


# --------------------------------------------------------------------------- W4A8
def w4_section(gpu):
    pr = paired(gpu)
    lat = latency(gpu)
    mem = {(r["label"], r["batch"]): r for r in (load_json(REV / gpu / "memory" / "memory.json") or {}).get("results", [])
           if r.get("status") != "failed"}
    variants = [("W8A8 v4", "int8_v4", "int8", "sdpa_graph_pure16_compile_v4", "int8_v4"),
                ("W8A8 v4c", "int8_v4c", "int8", "sdpa_graph_pure16_compile_v4c", "int8_v4c"),
                ("W4A8 RTN, FP16 group scales", "w4_rtn", "w4a8", "sdpa_graph_pure16_compile_w4", "w4"),
                ("W4A8 GPTQ, FP16 group scales", "w4_gptq", "w4a8", "sdpa_graph_pure16_compile_w4", "w4"),
                ("W4A8 RTN, integer group scales", "w4i_rtn", "w4a8", "sdpa_graph_pure16_compile_w4i", "w4i"),
                ("W4A8 GPTQ, integer group scales", "w4i_gptq", "w4a8", "sdpa_graph_pure16_compile_w4i", "w4i"),
                ("W4A8 GPTQ + INT8 adaLN", "w4_gptq_a8", "w4a8", "sdpa_graph_pure16_compile_w4_a8", "w4_a8"),
                ("W4A8 GPTQ, 64-column groups + INT8 adaLN", "w4g64_gptq_a8", "w4a8",
                 "sdpa_graph_pure16_compile_w4_g64_a8", "w4_g64_a8"),
                ("W4A8 GPTQ, FP16 scales, 64-column groups", "w4g64_gptq", "w4a8", "sdpa_graph_pure16_compile_w4_g64",
                 "w4_g64")]
    rows = []
    for label, pl, mode, sc, ml in variants:
        p = pr.get(pl, {})
        m32 = mem.get((ml, 32), {})
        rows.append([label, fnum(p.get("decoded_psnr_db_median")), fnum(p.get("final_latent_rel_l2_vs_fp32"), "{:.4f}"),
                     mib(m32.get("by_category", {}).get("projection_weights")), mib(m32.get("resident_bytes")),
                     fnum(lat.get((mode, 4, sc), {}).get("ms")), fnum(lat.get((mode, 32, sc), {}).get("ms"))])
    g = load_json(REV / gpu / "gptq" / "w4_g128.json") or {}
    gi = load_json(REV / gpu / "gptq" / "w4i_g128.json") or {}
    note = ""
    if g:
        note = (f"\n\nGPTQ calibration: {g['images']} images, every {g['every']}th of 50 steps, seed {g['seed']}. Mean "
                f"relative output error tr(E H Eᵀ)/tr(W H Wᵀ) over the 112 projections: GPTQ "
                f"{g['mean_gptq_rel_output_error']:.2e} vs RTN {g['mean_rtn_rel_output_error']:.2e} (FP16 group scales)")
        if gi:
            note += f"; GPTQ {gi['mean_gptq_rel_output_error']:.2e} vs RTN {gi['mean_rtn_rel_output_error']:.2e} (integer group scales)"
        note += ".\n"
    hdr = ["Variant", "PSNR vs FP32 (dB)", "latent rel-L2", "projection weights (MiB)", "resident weights b32 (MiB)",
           "step b4 (ms)", "step b32 (ms)"]
    return f"### {gpu.upper()}\n\n" + table(hdr, rows) + (note or "\n")


# --------------------------------------------------------------------------- combined
def combined_section(gpu):
    lat = latency(gpu)
    fl = {(r["mode"], int(r["batch"]), r["scaffold"]): float(r["median_ms"])
          for r in load_csv(FULL / gpu / "latency" / "summary.csv") if r.get("status") == "ok"}
    q1 = quality_rows(FULL / gpu / "gen" / "quality" / "comparison.json")
    pr, fpsnr = paired(gpu), full_psnr(gpu)
    sd = seeds()
    fp16 = lat.get(("fp16", 32, "sdpa_graph_pure16_compile"), {}).get("ms") or fl.get(("fp16", 32, "sdpa_graph_pure16_compile_tuned"))
    variants = [("FP32", "fp32", None, None), ("FP16", "fp16", "fp16", "sdpa_graph_pure16_compile"),
                ("INT8 unfused", "int8", "int8", "sdpa_graph_pure16_compile_tuned"),
                ("v2", "int8_v2", "int8", "sdpa_graph_pure16_compile_tuned_fused"),
                ("v3", "int8_v3", "int8", "sdpa_graph_pure16_compile_v3"),
                ("v4", "int8_v4", "int8", "sdpa_graph_pure16_compile_v4"),
                ("v4w", "int8_v4w", "int8", "sdpa_graph_pure16_compile_v4w"),
                ("v4c", "int8_v4c", "int8", "sdpa_graph_pure16_compile_v4c"),
                ("W4A8 GPTQ (128-column groups)", "w4_gptq", "w4a8", "sdpa_graph_pure16_compile_w4"),
                ("W4A8 GPTQ (64-column groups) + INT8 adaLN", "w4g64_gptq_a8", "w4a8",
                 "sdpa_graph_pure16_compile_w4_g64_a8")]
    rows = []
    for label, ql, mode, sc in variants:
        ms, base = None, None                 # step time and FP16 step time from the same benchmark run
        if mode and lat.get((mode, 32, sc)):
            ms, base = lat[(mode, 32, sc)]["ms"], lat.get(("fp16", 32, "sdpa_graph_pure16_compile"), {}).get("ms")
        elif mode:
            ms = fl.get((mode, 32, sc)) or (fl.get(("fp16", 32, "sdpa_graph_pure16_compile_tuned")) if mode == "fp16" else None)
            base = fl.get(("fp16", 32, "sdpa_graph_pure16_compile_tuned"))
        # quality on this GPU. A100: seed 1 for every row (one image set for all variants); L4: the 10,000-image
        # seed-2 run where it exists, else the earlier 5,000-image seed-1 benchmark
        q, src = None, None
        own = [(s, r) for s, (g, r) in sorted(sd.get(ql, {}).items()) if g.lower() == gpu and s != 1]
        if own and gpu != "a100":
            src, q = f"10,000 (seed {own[0][0]})", own[0][1]
        elif ql in q1:
            q = q1[ql]
            src = f"{'10,000' if gpu == 'a100' else '5,000'} (seed 1)"
        elif ql in sd and 1 in sd[ql] and sd[ql][1][0].lower() == gpu:
            src, q = "10,000 (seed 1)", sd[ql][1][1]
        multi = [float(r["FID"]) for s, (g, r) in sorted(sd.get(ql, {}).items())]
        psnr = pr.get(ql, {}).get("decoded_psnr_db_median") or fpsnr.get(ql)
        rows.append([label, fnum(ms), fnum(base / ms if base and ms else None, "{:.2f}×"),
                     fnum(q.get("images_per_second") if q else None), src or NA,
                     fnum(q["FID"] if q else None), mean_std(multi) if len(multi) > 1 else "",
                     fnum(q["sFID"] if q else None), fnum(q["IS"] if q else None),
                     fnum(q["Precision"] if q else None, "{:.4f}"), fnum(q["Recall"] if q else None, "{:.4f}"),
                     "–" if ql == "fp32" else fnum(psnr)])
    hdr = ["Variant", "step b32 (ms)", "speedup vs FP16", "images/s", "images (seed)", "FID",
           "FID mean ± std (all seeds)", "sFID", "IS", "Precision", "Recall", "PSNR vs FP32 (dB)"]
    return f"### {gpu.upper()}\n\n" + table(hdr, rows) + "\n"


def main():
    parts = ["# Reviewer experiment tables", "", "Generated by fusion/scripts/review_tables.py from "
             "fusion/results_review and fusion/results_full.", ""]
    parts += ["## 1. CUDA Graphs ablation", ""] + [graphs_section(g) for g in GPUS]
    parts += ["## 2. Existing frameworks", ""] + [frameworks_section(g) for g in GPUS]
    parts += ["## 3. Runtime and quality", ""] + [combined_section(g) for g in GPUS]
    parts += ["## 4. Seeds", "", seeds_section()]
    parts += ["## 5. Group-wise W4A8", ""] + [w4_section(g) for g in GPUS]
    parts += ["## 6. Memory", ""] + [memory_section(g) for g in GPUS]
    text = "\n".join(parts) + "\n"
    (REV / "tables.md").write_text(text, encoding="utf-8")
    print(text.encode("ascii", "replace").decode() if __import__("sys").stdout.encoding.lower() != "utf-8" else text)


if __name__ == "__main__":
    main()
