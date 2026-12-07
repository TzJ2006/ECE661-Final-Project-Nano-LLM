"""Fill the course poster template (poster/template.pptx, the ECE661 Google Slides template) with our
content. Numbers are typed here from results/summary.md, results/ts_val_loss.json and results/overlap.json.

python poster/make_poster.py        # -> poster/poster.pptx
then export PDF from PowerPoint (File > Export), or on Windows:
powershell -File poster/export.ps1  # -> poster/poster.pdf, poster/poster.png
"""
import math, os
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "..", "results", "figures")
# sizes in template units (see S below): 14/9/6/4 pt here = 56/36/24/16 pt on the printed poster
TITLE, HEAD, BODY, REF, CAP = 14, 9, 6, 4, 4
LINE = BODY * 1.2 / 72           # body line height, inches
COLS = [(0.30, 2.75), (3.61, 2.75), (6.97, 2.74)]  # the template's three column guides
GRAY = RGBColor(0x55, 0x55, 0x55)

# The template slide is 10 x 5.625 in with 14/9/6/4 pt text labelled "55pt/34pt/21pt/14pt": a 1:4 drawing.
# We lay out in template inches and scale everything by S, so the file is the real 40 x 22.5 in poster
# and PowerPoint's PDF export keeps the figures at full resolution.
S = 4


def Inches(x, _emu=Inches):
    return _emu(x * S)


def Pt(x, _emu=Pt):
    return _emu(x * S)


prs = Presentation(os.path.join(HERE, "template.pptx"))
prs.slide_width, prs.slide_height = prs.slide_width * S, prs.slide_height * S
slide = prs.slides[0]
for sh in list(slide.shapes):
    if sh.shape_id == 88:  # keep only the Duke logo group
        sh.left, sh.top, sh.width, sh.height = sh.left * S, sh.top * S, sh.width * S, sh.height * S
    else:
        sh._element.getparent().remove(sh._element)


def text(x, y, w, h, paras, size=BODY, bold=False, color=None):
    """paras: list of strings, or list of runs [(text, bold), ...] per paragraph."""
    tf = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)).text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, p in enumerate(paras):
        par = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        for t, b in ([(p, bold)] if isinstance(p, str) else p):
            r = par.add_run()
            r.text = t
            r.font.size, r.font.name, r.font.bold = Pt(size), "Arial", b
            if color:
                r.font.color.rgb = color
    return tf


def n_lines(s, w, size=BODY):
    chars = w * 72 / (size * 0.47)  # Arial averages ~0.47 em per character
    return math.ceil(len(s) / chars)


class Col:
    def __init__(self, i, y=0.86):
        (self.x, self.w), self.y = COLS[i], y

    def head(self, title, desc=None):
        text(self.x, self.y, self.w, 0.16, [title], HEAD); self.y += 0.19
        if desc:
            text(self.x, self.y, self.w, 0.1, [desc], BODY, bold=True); self.y += 0.14

    def para(self, s, bullet=False):
        flat = s if isinstance(s, str) else "".join(t for t, _ in s)
        if bullet:
            s = flat = "• " + flat
        h = n_lines(flat, self.w) * LINE
        text(self.x, self.y, self.w, h, [s]); self.y += h + 0.025

    def bullets(self, items):
        for s in items:
            self.para(s, bullet=True)

    def pic(self, name, w=None, caption=None, aspect=None):
        w = w or self.w
        p = slide.shapes.add_picture(os.path.join(FIG, name), Inches(self.x + (self.w - w) / 2), Inches(self.y),
                                     width=Inches(w))
        self.y += p.height / 914400 / S + 0.02
        if caption:
            h = n_lines(caption, self.w, CAP) * CAP * 1.2 / 72
            text(self.x, self.y, self.w, h, [caption], CAP, color=GRAY); self.y += h + 0.06

    def table(self, rows, widths, bold_rows=(0,)):
        rh = 0.105
        t = slide.shapes.add_table(len(rows), len(rows[0]), Inches(self.x), Inches(self.y),
                                   Inches(self.w), Inches(rh * len(rows))).table
        # plain "No Style, No Grid" instead of PowerPoint's blue banded default
        t._tbl.tblPr.find(qn("a:tableStyleId")).text = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"
        for j, wj in enumerate(widths):
            t.columns[j].width = Inches(self.w * wj / sum(widths))
        for i, row in enumerate(rows):
            t.rows[i].height = Inches(rh)
            for j, v in enumerate(row):
                c = t.cell(i, j)
                c.margin_left = c.margin_right = Inches(0.03); c.margin_top = c.margin_bottom = Inches(0.01)
                r = c.text_frame.paragraphs[0].add_run()
                r.text, r.font.size, r.font.name, r.font.bold = str(v), Pt(5), "Arial", i in bold_rows
        self.y += rh * len(rows) + 0.07

    def gap(self, h=0.05):
        self.y += h


# ---- header ----
text(0.29, 0.2, 4.9, 0.45, ["Tiny Language Models: Transformer, Looped and Masked-Diffusion LMs at 33M Parameters"], TITLE)
text(5.45, 0.2, 2.6, 0.3, ["Thomas Tang, Michael Wang", "ECE 661, Fall 2026 · Group 24 · Topic 9"], BODY)

# ---- column 1: motivation, contributions, method ----
c = Col(0)
c.head("Motivation")
c.para("TinyStories [1] showed that transformers with 1–33M parameters can write coherent children's stories. "
       "But every TinyStories model is a left-to-right transformer. Masked diffusion LMs [2, 3] and looped "
       "(weight-shared) transformers [4, 5] have mostly been tested at far larger sizes. "
       "At a fixed 33M budget, does it help to change how text is generated, or how depth is obtained?")
c.gap()
c.head("Contributions")
c.bullets([
    "A controlled 2×2 comparison at TinyStories-33M size: {left-to-right, masked diffusion} × "
    "{4 blocks, 4 blocks applied twice}, with the same data, tokenizer, training recipe and 500M-token budget.",
    "One JAX/Flax codebase on a single Cloud TPU v6e chip; each model trains in 17–33 minutes.",
    "One evaluation for every tier: 7 TinyStories checkpoints, our 4 models and 2 Gemini models on MMLU; "
    "5 more benchmarks for local models.",
    "A replication of the TinyStories completion tests (Figs 9–11) and memorization analysis "
    "(Figs 14–17), extended to our models.",
    "A demo that shows stories from all 13 models side by side for one prompt.",
])
c.gap()
c.head("Method", "One model, two switches")
c.para("All four models share LLaMA-style blocks (RoPE, RMSNorm, SwiGLU; width 768, 4 blocks, 12 heads): "
       "28.3M non-embedding parameters, as in TinyStories-33M. GPT-2 BPE tokenizer, context 512. Same recipe "
       "for all four: AdamW, 500M training tokens (about one pass over TinyStories), one seed.")
c.para([("loop. ", True), ("The 4-block stack is applied once or twice with shared weights, so parameters stay "
                           "equal and only compute grows.", False)])
c.para([("objective. ", True), ("Causal next-token loss, or masked diffusion (MDLM [2]): mask each token with "
                                "probability t ~ U(0, 1), predict the masked tokens with bidirectional attention, "
                                "weight the loss by 1/t. Sampling starts fully masked and commits the most "
                                "confident tokens over 64 steps (LLaDA [3]).", False)])
c.table([["Model", "Objective", "Loop", "FLOPs/token", "Train time"],
         ["Transformer", "left-to-right", "1", "420M", "17 min"],
         ["Looped", "left-to-right", "2", "609M", "28 min"],
         ["Diffusion", "masked diffusion", "1", "420M", "22 min"],
         ["Looped diffusion", "masked diffusion", "2", "609M", "33 min"]], [1.25, 1.2, 0.5, 0.9, 0.8])
bottoms = [c.y]

# ---- column 2: results ----
c = Col(1)
c.head("Results", "Looping helps a little; diffusion trails at this size")
c.pic("loss.png", w=2.1, caption="Validation loss on the same 20 batches. Dashed line: the released TinyStories-33M "
                                  "checkpoint. Diffusion values are upper bounds on the negative log-likelihood.")
c.table([["Model", "Val loss", "BLiMP", "LAMBADA", "MMLU", "Figs 9–11"],
         ["TinyStories-33M [1]", "1.46", "64.3", "11.7", "24.5", "19"],
         ["Transformer (ours)", "1.36", "62.4", "11.8", "23.3", "11"],
         ["Looped", "1.33", "63.4", "11.5", "23.2", "12"],
         ["Diffusion", "≤ 2.03", "55.8", "8.3", "25.0", "2"],
         ["Looped diffusion", "≤ 1.95", "56.2", "8.4", "23.7", "3"],
         ["Gemini 4 Argon", "–", "–", "–", "94.6", "–"]], [1.5, 0.7, 0.6, 0.8, 0.6, 1.1])
c.bullets([
    "Our transformer is at the level of TinyStories-33M: lower validation loss (1.36 vs 1.46) and similar "
    "BLiMP and LAMBADA. It passes fewer of the 24 judged completions (11 vs 19).",
    "Looping twice lowers loss by 0.03 and adds 1.0 BLiMP point for 1.45× the compute.",
    "Diffusion is 6–7 BLiMP points behind and passes 2–3 completions. Looping helps its loss more "
    "(−0.08) than it helps the left-to-right model (−0.03).",
])
c.gap()
c.head("Conclusion")
c.bullets([
    "At 33M parameters the left-to-right transformer is still the best choice; reusing its blocks adds "
    "depth without parameters for a small gain.",
    "A 33M masked diffusion LM writes recognizable stories but is less fluent and less accurate.",
    "Limits: one seed per model and 24 judged prompts.",
])
bottoms.append(c.y)

# ---- column 3: scale, replication, references ----
c = Col(2)
c.head("From 1M parameters to Gemini")
c.pic("mmlu_scale.png", w=2.5, caption="MMLU, zero-shot. Gemini answers by letter on a 1,140-question subset (20 per subject).")
c.para("Every model trained on TinyStories is at chance on MMLU (23–25%); Gemini reaches 94–95%. "
       "BLiMP, LAMBADA and validation loss are what separate tiny models.")
c.gap()
c.head("Replicating TinyStories Figs 9–17")
c.pic("figs9_11.png", w=1.62, caption="24 factual, reasoning and context-tracking prompts from the paper. "
                                      "Columns: 7 TinyStories checkpoints, then our 4 models. Labels by Gemini 4 Argon, blind to the model.")
c.para("Memorization (100 stories): completions share fewer 2-grams with their closest training story "
       "(0.36–0.40) than real story endings do (0.53). 19% of our transformer's 5-grams never occur in the "
       "training set; for diffusion it is 54%, partly because its text has more repeated words and broken phrases.")
c.gap(0.04)
text(c.x, c.y, c.w, 0.1, ["References"], BODY, bold=True); c.y += 0.12
text(c.x, c.y, c.w, 0.4, [
    "[1] Eldan and Li. TinyStories. arXiv:2305.07759, 2023.   [2] Sahoo et al. Simple and Effective Masked "
    "Diffusion Language Models. NeurIPS 2024.   [3] Nie et al. Large Language Diffusion Models. arXiv:2502.09992, "
    "2025.   [4] Dehghani et al. Universal Transformers. ICLR 2019.   [5] Saunshi et al. Reasoning with Latent "
    "Thoughts: On the Power of Looped Transformers. ICLR 2025."], REF, color=GRAY)

bottoms.append(c.y + 0.25)
print("column bottoms (in):", [round(b, 2) for b in bottoms])
assert max(bottoms) < 5.5, "a column runs off the slide (5.625 in tall)"
prs.save(os.path.join(HERE, "poster.pptx"))
print("saved poster/poster.pptx")
