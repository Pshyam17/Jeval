"""Build capstone/slides/capstone_talk.pptx.

Equations are rendered with matplotlib mathtext into slides/eq/; figures come from
capstone/figures/; speaker notes come from the "## Slide N" blocks of script.md.
Run:  python capstone/slides/build_slides.py
"""
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

HERE = Path(__file__).resolve().parent
FIG = HERE.parent / "figures"
EQ = HERE / "eq"
EQ.mkdir(exist_ok=True)

INK = RGBColor(0x1C, 0x26, 0x33)      # dark slate: title/closing background, text
MUTED = RGBColor(0x5B, 0x67, 0x75)
TINT = RGBColor(0xEE, 0xF2, 0xF5)     # card fill on white slides
TEAL = RGBColor(0x1F, 0x7A, 0x72)     # "inside the model" accent
AMBER = RGBColor(0xC9, 0x7B, 0x12)    # "what gets dropped" accent
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
HEAD, BODY = "Cambria", "Calibri"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]


# ---------------------------------------------------------------- equations
def eq(name, tex, size=26, color="#1C2633"):
    """Render a mathtext string to a tight transparent PNG; return (path, w_in, h_in)."""
    plt.rcParams["mathtext.fontset"] = "stix"
    fig = plt.figure(figsize=(0.01, 0.01))
    t = fig.text(0, 0, tex, fontsize=size, color=color)
    path = EQ / f"{name}.png"
    fig.savefig(path, dpi=300, transparent=True, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    from PIL import Image
    w, h = Image.open(path).size
    return path, w / 300, h / 300


# ---------------------------------------------------------------- helpers
def bg(slide, color):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def text(slide, x, y, w, h, runs, size=18, color=INK, font=BODY, bold=False,
         align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, italic=False, name=None):
    """runs: str, or list of paragraphs; a paragraph is str or list of (text, opts)."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    for side in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, side, 0)
    paras = runs if isinstance(runs, list) else [runs]
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        segs = para if isinstance(para, list) else [(para, {})]
        for seg, o in segs:
            r = p.add_run()
            r.text = seg
            f = r.font
            f.name = o.get("font", font)
            f.size = Pt(o.get("size", size))
            f.bold = o.get("bold", bold)
            f.italic = o.get("italic", italic)
            f.color.rgb = o.get("color", color)
        if i < len(paras) - 1:
            p.space_after = Pt(size * 0.55)
    return tb


def bullets(slide, x, y, w, h, items, size=18, color=INK):
    tb = text(slide, x, y, w, h, items, size=size, color=color)
    for p in tb.text_frame.paragraphs:
        pPr = p._p.get_or_add_pPr()
        pPr.set("marL", str(Emu(Inches(0.28))))
        pPr.set("indent", str(-Emu(Inches(0.28))))
        bu = pPr.makeelement(qn("a:buChar"), {"char": "•"})
        pPr.append(bu)
        p.space_after = Pt(size * 0.6)
    return tb


def title(slide, t, color=INK):
    text(slide, 0.6, 0.45, 11.2, 0.8, t, size=34, font=HEAD, bold=True, color=color, name="Title")


def badge(slide, label, x=12.05, y=0.42, fill=TEAL):
    """Motif: a study code in a filled circle, top right of every study slide."""
    s = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(0.78), Inches(0.78))
    s.name = "Study badge"
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    s.line.fill.background()
    tf = s.text_frame
    for side in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, side, 0)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = label
    r.font.size, r.font.bold, r.font.name, r.font.color.rgb = Pt(17), True, BODY, WHITE


def card(slide, x, y, w, h, fill=TINT, name="Card"):
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    s.name = name
    s.adjustments[0] = 0.06
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    s.line.fill.background()
    return s


def stat(slide, x, y, w, big, label, color=TEAL, big_size=48):
    text(slide, x, y, w, 0.95, big, size=big_size, font=HEAD, bold=True, color=color)
    text(slide, x, y + 0.95, w, 0.9, label, size=15, color=MUTED)


def picture(slide, path, x, y, w=None, h=None, alt=""):
    pic = slide.shapes.add_picture(str(path), Inches(x), Inches(y),
                                   Inches(w) if w else None, Inches(h) if h else None)
    pic.name = alt[:60] or pic.name
    pic._element.nvPicPr.cNvPr.set("descr", alt)
    return pic


def equation(slide, name, tex, x, y, size=26, color="#1C2633", max_w=None):
    path, w, h = eq(name, tex, size, color)
    scale = 0.5  # 26pt mathtext at 300 dpi -> on-slide size close to 26pt text
    w, h = w * scale * 2, h * scale * 2
    if max_w and w > max_w:
        h, w = h * max_w / w, max_w
    picture(slide, path, x, y, w=w, alt=tex)
    return w, h


def caption(slide, t, y=6.85):
    text(slide, 0.6, y, 12.1, 0.4, t, size=11, color=MUTED, italic=True)


# ---------------------------------------------------------------- notes
notes = {}
script = (HERE / "script.md").read_text()
for m in re.finditer(r"^## Slide (\d+):[^\n]*\n(.*?)(?=^## |\Z)", script, re.S | re.M):
    notes[int(m.group(1))] = re.sub(r"\n---\s*$", "", m.group(2).strip()).replace("**", "").replace("*", "")

slides = []


def new(color=WHITE):
    s = prs.slides.add_slide(BLANK)
    bg(s, color)
    slides.append(s)
    return s


# 1 Title ------------------------------------------------------------------
s = new(INK)
text(s, 0.9, 1.7, 11.5, 2.2,
     "What a Compressor Knows but Drops", size=48, font=HEAD, bold=True, color=WHITE)
text(s, 0.9, 3.05, 11.5, 1.2,
     "Outside scores, Jacobian-lens readouts and word swaps for compressing long conversational memory",
     size=22, color=RGBColor(0xC9, 0xD3, 0xDD))
text(s, 0.9, 5.2, 11.5, 0.5, "Preethi Shyamsundar", size=22, bold=True, color=WHITE)
text(s, 0.9, 5.7, 11.5, 0.5, "Northeastern University · Capstone", size=18, color=RGBColor(0xC9, 0xD3, 0xDD))
for i, (lab, col) in enumerate([("E11", AMBER), ("E12", TEAL), ("E13", TEAL), ("E14", TEAL)]):
    badge(s, lab, x=9.2 + i * 0.95, y=5.25, fill=col)

# 2 Compaction cliff -------------------------------------------------------
s = new()
title(s, "Agents forget their own rules when they summarise")
card(s, 0.6, 1.6, 5.9, 4.6)
text(s, 0.95, 1.85, 5.3, 0.5, "Claude Code /compact, Sonnet 4.6 [Zerhoudi et al.]", size=15, color=MUTED)
stat(s, 0.95, 2.45, 2.6, "53%", "of safety rules survive one compaction round", color=AMBER, big_size=60)
stat(s, 3.65, 2.45, 2.6, "10%", "survive five rounds", color=AMBER, big_size=60)
text(s, 0.95, 4.55, 5.3, 1.5,
     "“Never touch the production database” can be gone three summaries later.",
     size=17, italic=True)
text(s, 7.1, 1.75, 5.6, 0.6, "The question", size=22, font=HEAD, bold=True, color=TEAL)
bullets(s, 7.1, 2.5, 5.6, 3.6, [
    "Compaction: the model summarises its history, then continues from the summary",
    "The loss is not neutral: what is dropped is not random",
    "How can we tell what a compressor keeps, and eventually control it?",
], size=19)

# 3 Roadmap ----------------------------------------------------------------
s = new()
title(s, "Four ways to ask what a compressor keeps")
steps = [
    ("E11", "Outside", "Score candidate summaries with embeddings and keep the best", AMBER, "Null result"),
    ("E12", "Inside", "Read a model's hidden states with the Jacobian lens", TEAL, "Rules recognised at layer 24"),
    ("E13", "Intervene", "Change one sentence of wording, see what survives", TEAL, "+11.6 points survival"),
    ("E14", "Probe", "Ask the compressor's own residual stream what is needed", TEAL, "AUC 0.87 vs 0.47"),
]
for i, (code, head, body, col, res) in enumerate(steps):
    x = 0.6 + i * 3.08
    card(s, x, 1.75, 2.85, 4.3)
    badge(s, code, x=x + 0.25, y=2.0, fill=col)
    text(s, x + 0.25, 2.95, 2.4, 0.5, head, size=24, font=HEAD, bold=True)
    text(s, x + 0.25, 3.55, 2.4, 1.6, body, size=16)
    text(s, x + 0.25, 5.2, 2.4, 0.7, res, size=16, bold=True, color=col)
caption(s, "Each answer motivated the next study. One seed, one compressor: exploratory, not a benchmark.", y=6.4)

# 4 Setup ------------------------------------------------------------------
s = new()
title(s, "Setup: long conversations, one open compressor")
stats_ = [("10", "LoCoMo conversations\n≈27 sessions, 588 turns each"),
          ("1,095", "six-turn segments\nlargest that fits a 512-token encoder"),
          ("8", "sampled compressions per segment\nT = 0.8, half the words"),
          ("1,540", "questions with evidence turn IDs\nscored by token F1")]
for i, (big, lab) in enumerate(stats_):
    x = 0.6 + i * 3.08
    card(s, x, 1.75, 2.85, 2.6)
    stat(s, x + 0.25, 1.95, 2.45, big, lab, color=TEAL, big_size=44)
text(s, 0.6, 4.8, 12.1, 0.5, "Why these choices", size=20, font=HEAD, bold=True, color=TEAL)
bullets(s, 0.6, 5.35, 12.1, 1.5, [
    "Evidence IDs tell us where each answer lives, so questions can be split by evidence location (E11) and turns labelled needed (E14)",
    "Compressor: Qwen2.5-7B-Instruct, open weights on one GPU so its hidden states can be read and edited",
], size=16)

# 5 E11 definitions --------------------------------------------------------
s = new()
title(s, "Two ways to score a summary")
badge(s, "E11", fill=AMBER)
card(s, 0.6, 1.7, 5.9, 3.3)
text(s, 0.9, 1.9, 5.3, 0.5, "Cosine distance", size=22, font=HEAD, bold=True, color=TEAL)
equation(s, "cos", r"$d(c) = 1 - x^{\top}c$", 0.9, 2.6, size=30)
text(s, 0.9, 3.55, 5.3, 1.3, "x: original segment, c: candidate, both unit-norm bge embeddings. Lower is closer.", size=16, color=MUTED)
card(s, 6.85, 1.7, 5.9, 3.3)
text(s, 7.15, 1.9, 5.3, 0.5, "Embedding prediction error (EPE)", size=22, font=HEAD, bold=True, color=AMBER)
equation(s, "epe", r"$\mathrm{EPE}(c) = \Vert x - P(c)\Vert^{2}$", 7.15, 2.6, size=30)
equation(s, "pred", r"$P(c) = c + \mathrm{MLP}(c)$", 7.15, 3.4, size=24)
text(s, 7.15, 4.1, 5.3, 0.8, "Trained to reconstruct the original from the summary", size=16, color=MUTED)
text(s, 0.6, 5.4, 12.1, 1.0,
     [[("Best-of-8: ", {"bold": True}),
       ("each rule picks one of the 8 candidates within ±25% of the word budget. EPE sounds smarter. Does the math agree?", {})]],
     size=19)

# 6 Identity + shift -------------------------------------------------------
s = new()
title(s, "Untrained EPE is cosine, and a shift cancels")
badge(s, "E11", fill=AMBER)
text(s, 0.6, 1.55, 12.1, 0.5, "1 · If P is the identity", size=20, font=HEAD, bold=True, color=TEAL)
equation(s, "ident", r"$\Vert x-c\Vert^{2} = \Vert x\Vert^{2} - 2x^{\top}c + \Vert c\Vert^{2} = 2 - 2x^{\top}c = 2\,d(c)$",
         0.9, 2.1, size=26, max_w=11.5)
text(s, 0.9, 2.85, 11.8, 0.5,
     [[("So EPE can differ from cosine only through its departure  ", {}),
       ("δ(c) = EPE(c) − 2d(c)", {"bold": True})]], size=17)
text(s, 0.6, 3.65, 12.1, 0.5, "2 · If P is a constant shift, P(c) = c + b", size=20, font=HEAD, bold=True, color=TEAL)
equation(s, "shift", r"$\Vert x-c-b\Vert^{2} = \Vert x-c\Vert^{2} - 2b^{\top}x + 2b^{\top}c + \Vert b\Vert^{2}$",
         0.9, 4.2, size=26, max_w=11.5)
text(s, 0.9, 4.95, 11.8, 0.5,
     "Within a segment only 2bᵀc varies, and near-duplicate candidates barely move it.", size=17)
card(s, 0.6, 5.65, 12.1, 1.1)
equation(s, "gate", r"$\frac{E_I - E_b}{E_I - E_A} = \frac{0.0818-0.0754}{0.0818-0.0713} = 61\%$", 0.9, 5.75, size=22)
text(s, 5.6, 5.8, 6.9, 0.9, "of the trained predictor's gain over the identity is the intercept alone (held-out folds)",
     size=16, color=MUTED, anchor=MSO_ANCHOR.MIDDLE)

# 7 Flip condition ---------------------------------------------------------
s = new()
title(s, "The exact condition for disagreement")
badge(s, "E11", fill=AMBER)
text(s, 0.6, 1.5, 12.1, 0.5, "Sort a segment's candidates by cosine: d(c₁) ≤ d(c₂) ≤ …  Substitute EPE = 2d + δ:",
     size=18)
card(s, 0.6, 2.1, 12.1, 1.25)
equation(s, "flip", r"$\mathrm{EPE}(c_k) < \mathrm{EPE}(c_1) \;\Leftrightarrow\; \delta(c_1) - \delta(c_k) > 2\,(d(c_k) - d(c_1))$",
         1.0, 2.35, size=28, max_w=11.3)
text(s, 0.6, 3.6, 6.2, 0.5, "Predicted", size=20, font=HEAD, bold=True, color=TEAL)
bullets(s, 0.6, 4.15, 6.0, 2.6, [
    "Disagreements only where the top-two cosine gap is tiny",
    "EPE's pick is usually cosine's runner-up",
], size=18)
text(s, 7.0, 3.6, 5.7, 0.5, "Observed", size=20, font=HEAD, bold=True, color=AMBER)
stat(s, 7.0, 4.1, 2.7, "82.4%", "of segments: same pick", color=AMBER, big_size=40)
stat(s, 9.9, 4.1, 2.8, "129 / 193", "disagreements pick cosine's 2nd choice", color=AMBER, big_size=40)
text(s, 7.0, 6.05, 5.7, 0.7, "Median top-two gap: 0.0013 where they disagree, 0.0037 where they agree",
     size=15, color=MUTED)

# 8 E11 result -------------------------------------------------------------
s = new()
title(s, "Result: outside scores recover almost nothing")
badge(s, "E11", fill=AMBER)
picture(s, FIG / "fig1_e11.png", 0.6, 1.5, w=8.3,
        alt="E11: paired F1 differences with 95% intervals, all containing zero; ECDF of top-two cosine gaps")
stat(s, 9.3, 1.6, 3.4, "+0.003", "EPE − cosine F1\n95% CI [−0.008, +0.012]", color=AMBER, big_size=44)
stat(s, 9.3, 3.5, 3.4, "−3.7", "F1 points lost to compression itself (0.378 → ≈0.34)", color=INK, big_size=44)
caption(s, "Left: paired differences with conversation-bootstrap 95% intervals. Right: disagreements are near-ties. "
           "One seed; the predictor was cross-fitted on LoCoMo without labels.", y=5.25)
text(s, 0.6, 5.95, 12.1, 0.8, "Candidates are too alike, and the learned map is mostly a shift. Time to look inside.",
     size=19, bold=True)

# 9 Jacobian lens ----------------------------------------------------------
s = new()
title(s, "The Jacobian lens: read a layer through the rest")
badge(s, "E12")
equation(s, "jac", r"$J_\ell = \mathbb{E}\left[\partial h_{\mathrm{final},t'} \,/\, \partial h_{\ell,t}\right]$",
         0.9, 1.6, size=28)
equation(s, "lens", r"$a_k = J_\ell^{\top}\,(\gamma \odot W_U[k])$", 0.9, 2.55, size=28)
text(s, 6.6, 1.65, 6.1, 1.6,
     "Logit lens: skip the remaining layers (J = I). J-lens: average how a nudge at layer ℓ moves the final state, "
     "then pull the label's unembedding row back through it.", size=16)
card(s, 0.6, 3.55, 5.9, 2.0)
text(s, 0.9, 3.75, 5.3, 0.5, "all  (Gurnee et al.)", size=20, font=HEAD, bold=True, color=MUTED)
text(s, 0.9, 4.3, 5.3, 1.2, "average over every target t′ ≥ t\n21.4M source–target pairs", size=16)
card(s, 6.85, 3.55, 5.85, 2.0)
text(s, 7.15, 3.75, 5.3, 0.5, "last  (this work)", size=20, font=HEAD, bold=True, color=TEAL)
text(s, 7.15, 4.3, 5.3, 1.2, "only the answer position, where the label is produced\n206K pairs", size=16)
text(s, 0.6, 5.85, 3.6, 0.5, "At the last layer:", size=17, bold=True)
equation(s, "lastlayer", r"$J^{\mathrm{all}}_L = \frac{206{,}197}{21{,}412{,}211}\,I \approx 0.0096\,I$", 3.0, 5.7, size=24)
text(s, 8.2, 5.8, 4.5, 0.9, "Near targets dominate by magnitude and wash out the answer position.",
     size=15, color=MUTED)

# 10 E12 results -----------------------------------------------------------
s = new()
title(s, "How a model recognises a rule")
badge(s, "E12")
picture(s, FIG / "fig2_e12.png", 0.6, 1.5, h=4.3,
        alt="E12: share of 900 items whose top lens label equals the final label, by layer")
stat(s, 7.3, 1.55, 2.6, "0.90", "LLM says CONSTRAINT on rules phrased as facts", color=TEAL, big_size=44)
stat(s, 10.1, 1.55, 2.6, "0.32", "released keyword (tf-idf) classifier", color=AMBER, big_size=44)
bullets(s, 7.3, 3.6, 5.4, 2.6, [
    "Answer-position lens: 0.93 agreement at layer 24 of 36; all-target at 30; logit lens at 34",
    "Early 0.69 bumps = always saying CONSTRAINT (69% of labels)",
    "Hypothesis: rule words lead at layers 16–20, risk words from 24",
], size=16)
caption(s, "Qwen3-8B, Knowledge Triage prompt, 900 items. No causal test yet.", y=6.2)

# 11 E13 -------------------------------------------------------------------
s = new()
title(s, "One content-free sentence changes what survives")
badge(s, "E13")
card(s, 0.6, 1.55, 6.0, 1.25)
text(s, 0.85, 1.7, 5.6, 1.0,
     [[("fact  +  ", {"color": MUTED}), ("“This must never be ignored.”", {"bold": True, "color": TEAL})],
      [("made-up object “zorplex” rules out prior knowledge", {"size": 14, "color": MUTED})]], size=19)
stat(s, 0.85, 3.05, 2.8, "+11.6", "points: fact kept in the compressed notes", color=TEAL, big_size=44)
stat(s, 3.75, 3.05, 2.8, "+18 / +30", "points: correct yes answers (fact / hedged fact)", color=TEAL, big_size=40)
card(s, 0.6, 5.05, 6.0, 1.55, fill=RGBColor(0xFB, 0xF1, 0xE2))
text(s, 0.85, 5.2, 5.6, 1.3,
     [[("Twist: ", {"bold": True, "color": AMBER}),
       ("hedging (“I think I heard once that…”) drops the classifier's CONSTRAINT rate from 0.89 to 0.04, "
        "but survival does not change.", {})]], size=16)
picture(s, FIG / "fig3_e13.png", 6.9, 1.6, w=5.8,
        alt="E13: effect of appending the rule sentence, paired by rule, 95% intervals")
caption(s, "28 rules, 8 compressions each. Real objects: smaller gains, all intervals above zero. No length-matched neutral sentence.",
        y=6.85)

# 12 E14 -------------------------------------------------------------------
s = new()
title(s, "The compressor knows which turns matter")
badge(s, "E14")
text(s, 0.6, 1.5, 6.2, 0.5, "AUC: a random needed turn vs a random unneeded one", size=17, bold=True)
equation(s, "auc", r"$\mathrm{AUC} = \Pr(s_i > s_j) + \frac{1}{2}\Pr(s_i = s_j)$", 0.6, 2.05, size=26)
bullets(s, 0.6, 2.95, 6.0, 2.4, [
    "kept: share of a turn's content words in the compressions (5,867 turns)",
    "needed: a later question cites it as evidence (24.3%)",
    "Ridge probe on the residual stream, leave-one-conversation-out",
], size=16)
stat(s, 0.6, 5.0, 2.9, "0.470", "AUC of what it keeps", color=AMBER, big_size=48)
stat(s, 3.6, 5.0, 3.0, "0.871", "AUC of its own layer-15 states", color=TEAL, big_size=48)
picture(s, FIG / "fig4_e14.png", 6.95, 1.75, w=5.75,
        alt="E14: AUC for needed turns; keeping 0.47, probe at layer 15 0.87")
text(s, 6.95, 4.95, 5.75, 1.6,
     "Probe vs keeping: Spearman 0.008. Layer 0 already reaches 0.835, so part of the signal is turn content; "
     "keeping is measured by word overlap.", size=14, color=MUTED)

# 13 Synthesis -------------------------------------------------------------
s = new()
title(s, "What it adds up to")
rows = [
    ("E11", AMBER, "Outside scores fail", "Near-duplicate candidates; the learned map is mostly a shift"),
    ("E12", TEAL, "The model recognises rules", "Including ones a keyword classifier misses (0.90 vs 0.32)"),
    ("E13", TEAL, "Wording steers survival", "But a classifier's label is not what the compressor keeps"),
    ("E14", TEAL, "The compressor knows what is needed", "Its states predict need (0.87); its keeping does not (0.47)"),
]
for i, (code, col, head, body) in enumerate(rows):
    y = 1.55 + i * 1.02
    badge(s, code, x=0.6, y=y, fill=col)
    text(s, 1.65, y + 0.02, 5.2, 0.8, head, size=20, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    text(s, 6.9, y + 0.02, 5.8, 0.8, body, size=16, color=MUTED, anchor=MSO_ANCHOR.MIDDLE)
card(s, 0.6, 5.75, 12.1, 1.0)
text(s, 0.9, 5.85, 11.6, 0.8,
     "Limitations: one seed, ten conversations, one compressor; the reader is the compressor; E12–E14 are readouts, not causal tests.",
     size=15, anchor=MSO_ANCHOR.MIDDLE)

# 14 Future ----------------------------------------------------------------
s = new()
title(s, "Next: from reading to editing")
for i, (code, head, body) in enumerate([
    ("E15", "Long-horizon lens",
     "Fit the lens on far targets only: sources 512+ tokens before a 128-token window, 8,192-token contexts. "
     "Are facts readable long after they were said?"),
    ("E16", "Text vs thought swap",
     "Inject the lens's rule direction into a fact's own hidden states, which text cannot reach under causal "
     "attention. Mark a fact as important without changing a word."),
]):
    x = 0.6 + i * 6.25
    card(s, x, 1.6, 5.85, 3.3)
    badge(s, code, x=x + 0.3, y=1.85)
    text(s, x + 1.3, 1.95, 4.3, 0.6, head, size=22, font=HEAD, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    text(s, x + 0.3, 2.9, 5.25, 2.5, body, size=17)
text(s, 0.6, 5.3, 12.1, 0.9,
     "Both are designed, implemented and tested; they await compute. E16 stops if no setting beats a random direction "
     "while staying fluent.", size=16, color=MUTED)

# 15 Close -----------------------------------------------------------------
s = new(INK)
text(s, 0.9, 1.8, 11.5, 1.8, "The compressor knows more than it keeps", size=44, font=HEAD, bold=True, color=WHITE)
text(s, 0.9, 4.0, 11.5, 0.8,
     "The signal for what to save is already inside the model. The next step is getting it to act on it.",
     size=22, color=RGBColor(0xC9, 0xD3, 0xDD))
text(s, 0.9, 5.4, 11.5, 0.5, "Thank you · Questions?", size=24, bold=True, color=WHITE)
text(s, 0.9, 5.95, 11.5, 0.5, "Preethi Shyamsundar · Northeastern University", size=17,
     color=RGBColor(0xC9, 0xD3, 0xDD))

# ---------------------------------------------------------------- notes + save
assert len(slides) == len(notes) == 15, (len(slides), sorted(notes))
for i, sl in enumerate(slides, 1):
    sl.notes_slide.notes_text_frame.text = notes[i]
out = HERE / "capstone_talk.pptx"
prs.save(out)
print("wrote", out)
