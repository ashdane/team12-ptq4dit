"""Generate the two quantization diagrams as plain SVG (white background, coloured strokes only)."""
import sys
from pathlib import Path

OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)

INK, BODY, MUTED, RULE = "#111827", "#1F2937", "#6B7280", "#D1D5DB"
BLUE, ORANGE, GREY = "#1F5FBF", "#C2571A", "#9CA3AF"
FONT = "DejaVu Sans, Helvetica, Arial, sans-serif"


class Svg:
    def __init__(self, w, h):
        self.w, self.h, self.parts = w, h, []

    def add(self, s):
        self.parts.append(s)

    def text(self, x, y, s, size=20, fill=BODY, anchor="start", weight="normal", style=""):
        self.add(f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
                 f'font-weight="{weight}" {style}>{s}</text>')

    def lines(self, cx, cy, rows, size=20, lh=None):
        """rows: list of (text, colour, weight). Vertically centred on cy."""
        lh = lh or size * 1.18
        y0 = cy - lh * (len(rows) - 1) / 2 + size * 0.36
        for i, (s, col, wt) in enumerate(rows):
            self.text(cx, y0 + i * lh, s, size, col, "middle", wt)

    def box(self, x, y, w, h, rows, stroke=GREY, sw=2, size=20, dash=None, r=7):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="white" '
                 f'stroke="{stroke}" stroke-width="{sw}"{d}/>')
        if rows:
            self.lines(x + w / 2, y + h / 2, rows, size)

    def arrow(self, x1, y1, x2, y2, kind="fp", label=None, path=None):
        col, sw, mk = (BLUE, 3.2, "ab") if kind == "i8" else (GREY, 2, "ag")
        if path is None:
            path = f"M{x1},{y1} L{x2},{y2}"
        self.add(f'<path d="{path}" fill="none" stroke="{col}" stroke-width="{sw}" marker-end="url(#{mk})"/>')
        if label:
            self.text((x1 + x2) / 2, y1 - 8, label, 15, col, "middle", "bold")

    def bracket(self, x1, x2, y, label=None):
        self.add(f'<path d="M{x1},{y - 7} L{x1},{y} L{x2},{y} L{x2},{y - 7}" fill="none" stroke="{MUTED}" '
                 f'stroke-width="1.6" stroke-dasharray="5 4"/>')
        if label:
            self.text((x1 + x2) / 2, y + 20, label, 17, MUTED, "middle", style='font-style="italic"')

    def save(self, name):
        head = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
                f'viewBox="0 0 {self.w} {self.h}" font-family="{FONT}">\n'
                '<defs>'
                f'<marker id="ab" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="4.2" markerHeight="4.2" orient="auto">'
                f'<path d="M0,0 L10,5 L0,10 z" fill="{BLUE}"/></marker>'
                f'<marker id="ag" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto">'
                f'<path d="M0,0 L10,5 L0,10 z" fill="{GREY}"/></marker>'
                '</defs>\n'
                f'<rect width="{self.w}" height="{self.h}" fill="white"/>\n')
        (OUT / name).write_text(head + "\n".join(self.parts) + "\n</svg>\n")


def R(s, col=BODY, wt="normal"):
    return (s, col, wt)


# =============================================================================== figure 1: the block
def block_figure():
    W, H = 1200, 712
    g = Svg(W, H)
    L, S, GAP = 30, 190, 48          # left margin, slot pitch, gap between boxes
    BH = 80

    def sx(i):                       # left edge of slot i (0-based)
        return L + i * S

    def span(i, k=1):                # x, width of a box covering k slots from slot i
        return sx(i), k * S - GAP

    def mid(y):
        return y + BH / 2

    def section(y0, title, base, ours, base_arrows, ours_arrows, brackets):
        g.text(L, y0, title, 22, INK, weight="bold")
        yb, yo = y0 + 46, y0 + 176
        g.text(L, yb - 10, "FP16 baseline (compiled)", 18, MUTED, weight="bold")
        g.text(L, yo - 10, "Ours: W8A8 (v4)", 18, BLUE, weight="bold")
        for (i, k, rows, st) in base:
            x, w = span(i, k)
            g.box(x, yb, w, BH, rows, stroke=st)
        for (i, k, rows, st) in ours:
            x, w = span(i, k)
            g.box(x, yo, w, BH, rows, stroke=st, sw=2.6 if st != GREY else 2)
        for (a, b, kind, lab) in base_arrows:
            g.arrow(a, mid(yb), b, mid(yb), kind, lab)
        for (a, b, kind, lab) in ours_arrows:
            g.arrow(a, mid(yo), b, mid(yo), kind, lab)
        for (i, k, lab) in brackets:
            x, w = span(i, k)
            g.bracket(x, x + w, yb + BH + 16, lab)

    def right(i, k=1):
        x, w = span(i, k)
        return x + w + 3

    def left(i):
        return sx(i) - 3

    gm = lambda s: R(s, MUTED)
    i8 = lambda s: R(s, BLUE, "bold")
    q8 = lambda s: R(s, ORANGE, "bold")

    # ------------------------------------------------------------------ attention half
    section(
        30, "Attention half",
        base=[(0, 1, [R("LayerNorm"), R("+ modulate")], GREY),
              (1, 1, [R("qkv GEMM"), gm("FP16 × FP16")], GREY),
              (2, 1, [R("attention"), gm("FP16")], GREY),
              (4, 1, [R("proj GEMM"), gm("FP16 × FP16")], GREY),
              (5, 1, [R("gate × out"), R("+ residual")], GREY)],
        ours=[(0, 1, [R("LayerNorm"), R("+ modulate"), q8("+ quantize")], ORANGE),
              (1, 1, [R("qkv GEMM"), i8("INT8 × INT8")], BLUE),
              (2, 1, [R("attention"), gm("FP16")], GREY),
              (3, 1, [q8("quantize"), R("per token")], ORANGE),
              (4, 2, [R(f'proj GEMM: <tspan fill="{BLUE}" font-weight="bold">INT8 × INT8</tspan>'), R("+ gate × out + residual")], BLUE)],
        base_arrows=[(right(0), left(1), "fp", None), (right(1), left(2), "fp", None),
                     (right(2), left(4), "fp", None), (right(4), left(5), "fp", None)],
        ours_arrows=[(right(0), left(1), "i8", "INT8"), (right(1), left(2), "fp", None),
                     (right(2), left(3), "fp", None), (right(3), left(4), "i8", "INT8")],
        brackets=[(4, 2, "one kernel in ours")],
    )
    # ------------------------------------------------------------------ MLP half
    section(
        330, "MLP half",
        base=[(0, 1, [R("LayerNorm"), R("+ modulate")], GREY),
              (1, 1, [R("fc1 GEMM"), gm("FP16 × FP16")], GREY),
              (2, 1, [R("GELU")], GREY),
              (3, 1, [R("fc2 GEMM"), gm("FP16 × FP16")], GREY),
              (4, 1, [R("gate × out"), R("+ residual")], GREY)],
        ours=[(0, 1, [R("LayerNorm"), R("+ modulate"), q8("+ quantize")], ORANGE),
              (1, 2, [R(f'fc1 GEMM: <tspan fill="{BLUE}" font-weight="bold">INT8 × INT8</tspan>'), R("+ GELU"), q8("+ quantize per 128 columns")], BLUE),
              (3, 2, [R(f'fc2 GEMM: <tspan fill="{BLUE}" font-weight="bold">INT8 × INT8</tspan>'), R("+ gate × out + residual")], BLUE)],
        base_arrows=[(right(0), left(1), "fp", None), (right(1), left(2), "fp", None),
                     (right(2), left(3), "fp", None), (right(3), left(4), "fp", None),
                     (right(4), left(5) + 40, "fp", None)],
        ours_arrows=[(right(0), left(1), "i8", "INT8"), (right(1, 2), left(3), "i8", "INT8"),
                     (right(3, 2), left(5) + 40, "fp", None)],
        brackets=[(1, 2, "one kernel in ours"), (3, 2, "one kernel in ours")],
    )
    # labels for the block output
    for yrow in (330 + 46, 330 + 176):
        g.text(sx(5) + 48, mid(yrow) + 7, "next block", 19, MUTED)

    # ------------------------------------------------------------------ legend
    y = 628
    xs = L
    def leg_box(col, label, sw=2.6):
        nonlocal xs
        g.add(f'<rect x="{xs}" y="{y - 13}" width="30" height="20" rx="4" fill="white" stroke="{col}" stroke-width="{sw}"/>')
        g.text(xs + 40, y + 3, label, 18)
        xs += 40 + len(label) * 9.9 + 26
    def leg_arrow(kind, label):
        nonlocal xs
        g.arrow(xs, y - 3, xs + 40, y - 3, kind)
        g.text(xs + 50, y + 3, label, 18)
        xs += 50 + len(label) * 9.9 + 26
    leg_box(GREY, "FP16 op", 2)
    leg_box(BLUE, "INT8 tensor-core GEMM")
    leg_box(ORANGE, "Triton kernel that writes INT8")
    leg_arrow("i8", "INT8 tensor")
    leg_arrow("fp", "FP16 tensor")
    g.text(L, y + 40, "Weights: INT8, one scale per output channel, set offline.   Kept in FP16: residual stream, attention.",
           18, MUTED)
    g.text(L, y + 66, "Activations: INT8, one scale per token (fc1 output: one per 128 columns), computed on the fly.",
           18, MUTED)
    g.save("dit_block_quantization.svg")
    return g


block_figure()


# =============================================================================== figure 2: inside fc1
def fc1_figure():
    W, H = 1200, 722
    g = Svg(W, H)
    L = 30
    gm = lambda t: R(t, MUTED)

    def tensor(x, y, w, h, rows):
        g.box(x, y, w, h, rows, stroke=MUTED, sw=1.6, dash="6 4", size=19)

    def lane(y, title, col):
        g.text(L, y, title, 21, col, weight="bold")

    # ---------------------------------------------------------------- lane 1: FP16 baseline
    y, h = 60, 76
    lane(y - 18, "FP16 baseline", MUTED)
    tensor(L, y, 160, h, [R("x  FP16"), gm("M × 1152")])
    g.box(430, y, 210, h, [R("fc1 GEMM"), gm("FP16 × FP16 + bias")])
    tensor(700, y, 160, h, [R("h  FP16"), gm("M × 4608")])
    g.box(920, y, 120, h, [R("GELU"), gm("own pass")])
    g.arrow(L + 163, y + h / 2, 427, y + h / 2)
    g.arrow(643, y + h / 2, 697, y + h / 2)
    g.arrow(863, y + h / 2, 917, y + h / 2)
    g.arrow(1043, y + h / 2, 1090, y + h / 2)
    g.text(1098, y + h / 2 + 7, "fc2", 19, MUTED)

    # ---------------------------------------------------------------- lane 2: PTQ4DiT simulated
    y = 206
    lane(y - 18, "PTQ4DiT: simulated W8A8", MUTED)
    tensor(L, y, 160, h, [R("x  float"), gm("M × 1152")])
    g.box(230, y, 160, h, [R("quantize"), R("→ dequantize")], stroke=ORANGE, sw=2.2, size=19)
    g.box(430, y, 210, h, [R("fc1 GEMM"), gm("float × float + bias")])
    tensor(700, y, 160, h, [R("h  float"), gm("M × 4608")])
    g.box(920, y, 120, h, [R("GELU"), gm("own pass")])
    g.arrow(L + 163, y + h / 2, 227, y + h / 2)
    g.arrow(393, y + h / 2, 427, y + h / 2)
    g.arrow(643, y + h / 2, 697, y + h / 2)
    g.arrow(863, y + h / 2, 917, y + h / 2)
    g.arrow(1043, y + h / 2, 1090, y + h / 2)
    g.text(1098, y + h / 2 + 7, "fc2", 19, MUTED)
    g.text(430, y + h + 26, "rounded to INT8 levels, but stored and multiplied as floats: no speed-up",
           18, MUTED, style='font-style="italic"')

    # ---------------------------------------------------------------- lane 3: ours, one kernel
    y0 = 378
    lane(y0 - 18, "Ours (v4): one fused kernel", BLUE)
    ky, kh = y0 + 4, 150                        # kernel outline
    kx1, kx2 = 250, 938
    g.box(kx1, ky, kx2 - kx1, kh, None, stroke=BLUE, sw=2.2, dash="9 6", r=10)
    g.text(kx1 + 14, ky + 26, "one Triton kernel: the FP32 tile stays in registers", 17, BLUE,
           style='font-style="italic"')
    sy, sh, sw_, gap = ky + 46, 84, 140, 28
    stages = [
        ([R("INT8 × INT8", BLUE, "bold"), R("→ INT32"), gm("tensor cores")], BLUE),
        ([R("× s<tspan baseline-shift=\"sub\" font-size=\"14\">x</tspan> · s<tspan baseline-shift=\"sub\" font-size=\"14\">w</tspan>"), R("+ bias"), gm("→ FP32")], GREY),
        ([R("GELU"), gm("tanh form")], GREY),
        ([R("quantize", ORANGE, "bold"), R("1 scale per"), R("128 columns")], ORANGE),
    ]
    xs = kx1 + 22
    for i, (rows, col) in enumerate(stages):
        g.box(xs, sy, sw_, sh, rows, stroke=col, sw=2.4 if col != GREY else 2, size=19)
        if i:
            g.arrow(xs - gap + 3, sy + sh / 2, xs - 3, sy + sh / 2)
        xs += sw_ + gap
    # inputs
    tensor(L, ky + 2, 190, 66, [R("x  <tspan fill=\"%s\" font-weight=\"bold\">INT8</tspan>" % BLUE), gm("+ 1 scale / token")])
    tensor(L, ky + 84, 190, 66, [R("W  <tspan fill=\"%s\" font-weight=\"bold\">INT8</tspan>" % BLUE), gm("+ 1 scale / channel")])
    g.arrow(L + 193, ky + 35, kx1 + 19, sy + 24, "i8")
    g.arrow(L + 193, ky + 117, kx1 + 19, sy + 60, "i8")
    # output
    tensor(978, ky + 30, 192, 92, [R("h  <tspan fill=\"%s\" font-weight=\"bold\">INT8</tspan>" % BLUE), gm("M × 4608"), gm("+ M × 36 scales")])
    g.arrow(kx2 - 15 + 3, sy + sh / 2, 975, sy + sh / 2, "i8")
    g.text(1074, ky + kh + 16, "fc2 applies one scale", 17, MUTED, "middle")
    g.text(1074, ky + kh + 36, "per 128-column group", 17, MUTED, "middle")

    # ---------------------------------------------------------------- bottom line: bytes
    yb = 622
    g.add(f'<line x1="{L}" y1="{yb - 24}" x2="{W - L}" y2="{yb - 24}" stroke="{RULE}" stroke-width="1.5"/>')
    g.text(L, yb + 4, "Written to GPU memory per token by fc1:", 19, INK, weight="bold")
    g.text(L, yb + 36, "FP16 baseline  9,216 B for h, then GELU reads it and writes 9,216 B again", 19, BODY)
    g.text(L, yb + 66, "Ours  <tspan fill=\"%s\" font-weight=\"bold\">4,608 B</tspan> INT8 + 144 B of FP32 scales, "
                       "already in the format fc2 reads" % BLUE, 19, BODY)
    g.save("fc1_inside.svg")


fc1_figure()
