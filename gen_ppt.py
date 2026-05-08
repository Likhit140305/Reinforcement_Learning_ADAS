from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

# ── Palette ──────────────────────────────────────────────────────────────────
DARK_BG   = RGBColor(0x0D, 0x1B, 0x2A)
ACCENT    = RGBColor(0x1E, 0x90, 0xFF)
ACCENT2   = RGBColor(0x00, 0xD4, 0xAA)
WHITE     = RGBColor(0xFF, 0xFF, 0xFF)
LIGHTGREY = RGBColor(0xCC, 0xD6, 0xE0)
CARD_BG   = RGBColor(0x13, 0x2A, 0x40)

W, H = Inches(13.33), Inches(7.5)   # 16:9 widescreen

prs = Presentation()
prs.slide_width  = W
prs.slide_height = H

BLANK = prs.slide_layouts[6]   # completely blank layout

# ── Helpers ───────────────────────────────────────────────────────────────────
def bg(slide, color=DARK_BG):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color

def box(slide, l, t, w, h, color, alpha=None):
    s = slide.shapes.add_shape(1, Inches(l), Inches(t), Inches(w), Inches(h))
    s.fill.solid(); s.fill.fore_color.rgb = color
    s.line.fill.background()
    return s

def txt(slide, text, l, t, w, h, size=18, bold=False, color=WHITE,
        align=PP_ALIGN.LEFT, wrap=True):
    tf = slide.shapes.add_textbox(Inches(l), Inches(t), Inches(w), Inches(h))
    tf.word_wrap = wrap
    p = tf.text_frame.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    return tf

def accent_bar(slide, t=0.92, color=ACCENT):
    box(slide, 0, t, 13.33, 0.08, color)

def slide_header(slide, title, subtitle=None):
    accent_bar(slide, 0, ACCENT)
    txt(slide, title, 0.3, 0.12, 9, 0.6, size=32, bold=True, color=WHITE)
    if subtitle:
        txt(slide, subtitle, 0.3, 0.72, 9, 0.4, size=16, color=ACCENT2)

def bullet_block(slide, items, l, t, w, h, title=None, title_color=ACCENT2,
                 bullet="▸ ", size=15, line_gap=0.38):
    if title:
        txt(slide, title, l, t, w, 0.35, size=16, bold=True, color=title_color)
        t += 0.38
    for item in items:
        txt(slide, f"{bullet}{item}", l, t, w, 0.34, size=size, color=LIGHTGREY)
        t += line_gap

def card(slide, l, t, w, h):
    box(slide, l, t, w, h, CARD_BG)

# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 1 – Title / Cover
# ══════════════════════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(BLANK); bg(sl)
box(sl, 0, 0, 13.33, 7.5, DARK_BG)
box(sl, 0, 3.1, 13.33, 0.06, ACCENT)
txt(sl, "Scene Understanding via", 1.5, 1.4, 10, 0.7, size=28, color=ACCENT2)
txt(sl, "Scene Graphs & Logic Tensor Networks", 1.0, 2.1, 11, 1.0, size=40, bold=True, color=WHITE, align=PP_ALIGN.LEFT)
txt(sl, "A Literature Review  ·  Papers 1–4", 1.5, 3.3, 10, 0.5, size=20, color=LIGHTGREY)
box(sl, 0, 6.8, 13.33, 0.7, CARD_BG)
txt(sl, "Xu et al. (CVPR 2017)  ·  Badreddine et al. (AI 2022)  ·  Li et al. (ICCV 2021)  ·  Donadello et al. (2017)",
    0.5, 6.9, 12, 0.45, size=13, color=LIGHTGREY, align=PP_ALIGN.CENTER)

# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 2 – Overview / Roadmap
# ══════════════════════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(BLANK); bg(sl)
slide_header(sl, "Overview", "Four papers — one unified story")
accent_bar(sl)

papers = [
    ("Paper 1", "Scene Graph Generation by Iterative Message Passing", "CVPR 2017"),
    ("Paper 2", "Logic Tensor Networks (LTN)",                          "AI Journal 2022"),
    ("Paper 3", "LOGICSEG – Neural Logic for Segmentation",             "ICCV 2021"),
    ("Paper 4", "LTN for Semantic Image Interpretation",                "2017"),
]
cols = [0.4, 3.7, 7.0, 10.3]
for i, (tag, title, venue) in enumerate(papers):
    lx = cols[i]
    card(sl, lx, 1.3, 2.9, 4.8)
    box(sl, lx, 1.3, 2.9, 0.32, ACCENT if i % 2 == 0 else ACCENT2)
    txt(sl, tag, lx+0.1, 1.32, 2.7, 0.28, size=14, bold=True, color=WHITE)
    txt(sl, title, lx+0.1, 1.75, 2.7, 1.1, size=13, bold=True, color=WHITE)
    txt(sl, venue, lx+0.1, 5.7, 2.7, 0.35, size=12, color=ACCENT2)

# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 3 – Paper 1 Provenance
# ══════════════════════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(BLANK); bg(sl)
slide_header(sl, "Paper 1 – Provenance", "Scene Graph Generation by Iterative Message Passing")
accent_bar(sl)
card(sl, 0.5, 1.3, 12.3, 4.8)
rows = [
    ("Title",   "Scene Graph Generation by Iterative Message Passing"),
    ("Authors", "Danfei Xu, Yuke Zhu, Christopher Choy, Li Fei-Fei"),
    ("Venue",   "CVPR  (Q1 Computer Vision)"),
    ("Year",    "2017"),
]
ty = 1.55
for label, val in rows:
    txt(sl, label, 0.8, ty, 2.8, 0.42, size=15, bold=True, color=ACCENT2)
    txt(sl, val,   3.7, ty, 8.8, 0.42, size=15, color=WHITE)
    ty += 0.9

# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 4 – Paper 1 Core Idea
# ══════════════════════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(BLANK); bg(sl)
slide_header(sl, "Paper 1 – Core Idea", "Why scene graphs matter")
accent_bar(sl)

card(sl, 0.4, 1.3, 5.9, 5.0)
txt(sl, "What is a Scene Graph?", 0.6, 1.4, 5.5, 0.4, size=17, bold=True, color=ACCENT2)
items_l = ["Nodes  →  Objects in the image", "Edges  →  Relationships between objects",
           '"dog"  →  [near]  →  "ball"', '"person"  →  [holding]  →  "cup"']
bullet_block(sl, items_l, 0.7, 1.95, 5.4, 3.5, size=15)

card(sl, 6.8, 1.3, 6.1, 5.0)
txt(sl, "Key Insight", 7.0, 1.4, 5.7, 0.4, size=17, bold=True, color=ACCENT2)
items_r = ["Predictions should NOT be independent",
           "Objects provide context to each other",
           "Iterative message passing refines understanding",
           "Better contextual awareness = better accuracy"]
bullet_block(sl, items_r, 7.0, 1.95, 5.7, 3.5, size=15)

# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 5 – Paper 1 Methodology
# ══════════════════════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(BLANK); bg(sl)
slide_header(sl, "Paper 1 – Methodology", "Graph-based iterative reasoning pipeline")
accent_bar(sl)

steps = [
    ("1. Region Proposal (RPN)",    "Detect object candidate bounding boxes from image"),
    ("2. Feature Extraction (CNN)", "Extract visual features for each object region"),
    ("3. Graph Construction",       "Objects become nodes; pairwise relations become edges"),
    ("4. Iterative Message Passing","Objects exchange context signals over multiple rounds"),
    ("5. Final Prediction",         "Output object labels + relationship labels simultaneously"),
]
ty = 1.3
for title, desc in steps:
    card(sl, 0.4, ty, 12.5, 0.88)
    txt(sl, title, 0.65, ty+0.08, 4.5, 0.72, size=14, bold=True, color=ACCENT2)
    txt(sl, desc,  5.3,  ty+0.08, 7.4, 0.72, size=14, color=LIGHTGREY)
    ty += 1.0

txt(sl, "Outcome  →  Better contextual understanding across the full scene graph",
    0.4, 6.45, 12.5, 0.4, size=14, bold=True, color=ACCENT2, align=PP_ALIGN.CENTER)

# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 6 – Paper 2 Provenance
# ══════════════════════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(BLANK); bg(sl)
slide_header(sl, "Paper 2 – Provenance", "Logic Tensor Networks")
accent_bar(sl)
card(sl, 0.5, 1.3, 12.3, 4.8)
rows = [
    ("Title",   "Logic Tensor Networks (LTN)"),
    ("Authors", "Samy Badreddine, Artur d'Avila Garcez, Luciano Serafini, Michael Spranger"),
    ("Journal", "Artificial Intelligence  (Q1 – Elsevier)"),
    ("Year",    "2022"),
]
ty = 1.55
for label, val in rows:
    txt(sl, label, 0.8, ty, 2.8, 0.42, size=15, bold=True, color=ACCENT2)
    txt(sl, val,   3.7, ty, 8.8, 0.5,  size=15, color=WHITE)
    ty += 0.95

# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 7 – Paper 2 Methodology
# ══════════════════════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(BLANK); bg(sl)
slide_header(sl, "Paper 2 – Methodology", "Combining logic and neural learning")
accent_bar(sl)

comps = [
    ("Real Logic",        "Truth values between 0 and 1\nAllows soft / uncertain reasoning"),
    ("Grounding",         "Map objects → numerical vectors\nMap predicates → neural functions"),
    ("Logical Rules as Constraints", 'Rules like "if x is a cat → x has parts"\nincorporated as learnable constraints'),
    ("Learning Process",  "Model learns by satisfying logical rules\nLogic becomes part of training — not separate"),
]
lx_vals = [0.4, 3.55, 6.7, 9.85]
for i, (title, body) in enumerate(comps):
    lx = lx_vals[i]
    card(sl, lx, 1.3, 3.0, 5.2)
    box(sl, lx, 1.3, 3.0, 0.3, ACCENT if i%2==0 else ACCENT2)
    txt(sl, title, lx+0.1, 1.33, 2.8, 0.25, size=13, bold=True, color=WHITE)
    txt(sl, body,  lx+0.1, 1.75, 2.8, 4.5,  size=13, color=LIGHTGREY)

# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 8 – Paper 3 Provenance
# ══════════════════════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(BLANK); bg(sl)
slide_header(sl, "Paper 3 – Provenance", "LOGICSEG: Neural Logic for Segmentation")
accent_bar(sl)
card(sl, 0.5, 1.3, 12.3, 4.8)
rows = [
    ("Title",   "LOGICSEG: Parsing Visual Scenes with Neural Logic Learning"),
    ("Authors", "Liulei Li et al."),
    ("Venue",   "ICCV  (Q1 Computer Vision)"),
    ("Year",    "2021"),
]
ty = 1.55
for label, val in rows:
    txt(sl, label, 0.8, ty, 2.8, 0.42, size=15, bold=True, color=ACCENT2)
    txt(sl, val,   3.7, ty, 8.8, 0.5,  size=15, color=WHITE)
    ty += 0.95

# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 9 – Paper 3 Methodology
# ══════════════════════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(BLANK); bg(sl)
slide_header(sl, "Paper 3 – Methodology", "Adding logical reasoning to segmentation")
accent_bar(sl)

steps = [
    ("1. Hierarchical Labels",    "Define label taxonomies\n(e.g. utensil → object → thing)"),
    ("2. Define Logical Rules",   '"utensil is part of object"\n"screen belongs to monitor"'),
    ("3. Convert Rules into Loss","Rule violations become penalty terms in the loss function"),
    ("4. Joint Training",         "Segmentation loss + Logic loss trained simultaneously"),
    ("5. Iterative Inference",    "Apply rules iteratively to refine final predictions"),
]
ty = 1.3
for title, desc in steps:
    card(sl, 0.4, ty, 12.5, 0.93)
    txt(sl, title, 0.65, ty+0.1,  4.5, 0.73, size=14, bold=True, color=ACCENT2)
    txt(sl, desc,  5.3,  ty+0.1,  7.4, 0.73, size=14, color=LIGHTGREY)
    ty += 1.0

txt(sl, "Outcome  →  More consistent predictions  ·  Better segmentation accuracy",
    0.4, 6.45, 12.5, 0.4, size=14, bold=True, color=ACCENT2, align=PP_ALIGN.CENTER)

# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 10 – Paper 4 Provenance + Core Idea
# ══════════════════════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(BLANK); bg(sl)
slide_header(sl, "Paper 4 – Provenance & Core Idea", "LTN for Semantic Image Interpretation")
accent_bar(sl)

card(sl, 0.4, 1.3, 6.0, 5.0)
txt(sl, "Provenance", 0.6, 1.4, 5.6, 0.4, size=17, bold=True, color=ACCENT2)
rows = [("Title",   "LTN for Semantic Image Interpretation"),
        ("Authors", "Ivan Donadello et al."),
        ("Year",    "2017")]
ty2 = 1.95
for label, val in rows:
    txt(sl, label+":", 0.7, ty2, 2.0, 0.38, size=14, bold=True, color=ACCENT2)
    txt(sl, val, 2.8, ty2, 3.4, 0.38, size=14, color=WHITE)
    ty2 += 0.75

card(sl, 6.8, 1.3, 6.1, 5.0)
txt(sl, "Core Idea", 7.0, 1.4, 5.7, 0.4, size=17, bold=True, color=ACCENT2)
items = ["Combine image features with logical knowledge",
         "Bridge the semantic gap:",
         "  Pixels  →  Meaning",
         "Use LTN to impose structural constraints",
         "Objects, parts, and relations represented jointly"]
bullet_block(sl, items, 7.0, 1.95, 5.7, 4.0, size=14)

# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 11 – Paper 4 Methodology (YOUR PROJECT)
# ══════════════════════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(BLANK); bg(sl)
slide_header(sl, "Paper 4 – Methodology (Your Project)", "Full pipeline: vision + logic")
accent_bar(sl)

steps = [
    ("1. Object Detection",       "Extract bounding boxes from the input image"),
    ("2. Feature Representation", "Convert detected objects into numerical vectors"),
    ("3. Define Predicates",      "partOf(x, y)  ·  type(x)  ·  near(x, y)"),
    ("4. Add Logical Knowledge",  "partOf is asymmetric  ·  objects have parts"),
    ("5. Training with Logic",    "Model learns to satisfy logical rules during training"),
    ("6. Output",                 "Structured scene representation with reasoning"),
]
ty = 1.3
for title, desc in steps:
    card(sl, 0.4, ty, 12.5, 0.83)
    txt(sl, title, 0.65, ty+0.08, 4.5, 0.67, size=13, bold=True, color=ACCENT2)
    txt(sl, desc,  5.3,  ty+0.08, 7.4, 0.67, size=13, color=LIGHTGREY)
    ty += 0.89

box(sl, 0.4, 6.7, 12.5, 0.45, CARD_BG)
txt(sl, "Key Strengths:  Handles noise  ·  Improves consistency  ·  Adds symbolic reasoning",
    0.4, 6.72, 12.5, 0.4, size=14, bold=True, color=ACCENT2, align=PP_ALIGN.CENTER)

# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 12 – Wrap-Up / How Papers Connect
# ══════════════════════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(BLANK); bg(sl)
slide_header(sl, "Wrap-Up – How the Papers Connect", "A unified reasoning pipeline for scene understanding")
accent_bar(sl)

table_data = [
    ("Paper 1", "Scene Graph Generation (CVPR 2017)", "Structure", "Defines scene as graph (nodes=objects, edges=relations)"),
    ("Paper 2", "Logic Tensor Networks (AI 2022)",    "Logic + Learning", "Embeds logic rules into neural training"),
    ("Paper 3", "LOGICSEG (ICCV 2021)",               "Logic → Vision", "Applies LTN-style logic to segmentation tasks"),
    ("Paper 4", "LTN Semantic Interpretation (2017)", "Full Integration","Combines vision features + logical knowledge end-to-end"),
]
header_cols = ["Paper", "Title / Venue", "Contribution", "Impact"]
col_x = [0.3, 2.0, 6.2, 8.6]
col_w = [1.6, 4.0, 2.2, 4.5]

# Header row
for i, h in enumerate(header_cols):
    box(sl, col_x[i], 1.35, col_w[i], 0.42, ACCENT)
    txt(sl, h, col_x[i]+0.05, 1.37, col_w[i]-0.1, 0.38, size=14, bold=True, color=WHITE)

row_colors = [CARD_BG, RGBColor(0x10, 0x22, 0x35)]
ty = 1.8
for ri, row in enumerate(table_data):
    rc = row_colors[ri % 2]
    for i, val in enumerate(row):
        box(sl, col_x[i], ty, col_w[i], 0.85, rc)
        txt(sl, val, col_x[i]+0.07, ty+0.05, col_w[i]-0.1, 0.75, size=13, color=WHITE if i > 0 else ACCENT2, bold=(i==0))
    ty += 0.88

txt(sl, "Together: Structure  →  Logic  →  Vision Application  →  Full Scene Reasoning",
    0.3, 6.55, 12.7, 0.45, size=15, bold=True, color=ACCENT2, align=PP_ALIGN.CENTER)

# ── Save ──────────────────────────────────────────────────────────────────────
out = r"d:\Desktop\Sem VI\Reinforcement Learning\Term Project\SceneGraph_LTN_Review.pptx"
prs.save(out)
print(f"Saved -> {out}")
