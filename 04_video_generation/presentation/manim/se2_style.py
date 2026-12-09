"""Shared look for the SE2 image-to-video methodology animations (Manim Community v0.18 - v0.19).

Palette, fonts, the LaTeX template and the small drawing helpers used by every scene in se2_scenes.py.
`from se2_style import *` also re-exports everything from `manim`.

Environment knobs
  SE2_NO_LATEX=1   draw equations with plain Text instead of MathTex (render.sh sets it when latex/dvisvgm fail)
  SE2_FONT_DIR     folder with .otf/.ttf files to register (default: the Inter copy on nexus-scratch; optional)
"""
from __future__ import annotations

import glob
import os
import shutil

import numpy as np
from manim import *  # noqa: F401,F403

# ------------------------------------------------------------------------------------------------ palette
BG = ManimColor("#14213D")       # deep navy background
PANEL = ManimColor("#1E3058")    # cards, planes
PANEL2 = ManimColor("#26406F")   # thumbnails, lighter panels
GRID = ManimColor("#3A5288")     # thin strokes on navy
INK = ManimColor("#F5F1E8")      # soft white text
MUTED = ManimColor("#A3B1CB")    # secondary text
ACCENT = ManimColor("#FCA311")   # warm amber: frame 0, highlights, predictions
SPHERE = ManimColor("#74A9E0")   # latent / sphere quantities
PIXEL = ManimColor("#F28472")    # pixel-space quantities
MOTION = ManimColor("#7CCBA2")   # motion / trajectory
NOISE = ManimColor("#B9A3E3")    # noise / source distribution
WARN = ManimColor("#FF6B7A")     # failure modes

config.background_color = BG


def mix(c1, c2, a):
    """Linear blend of two colours (a = 0 -> c1, a = 1 -> c2), robust across Manim versions."""
    a = float(np.clip(a, 0.0, 1.0))
    r1 = np.array(ManimColor(c1).to_rgb(), dtype=float)
    r2 = np.array(ManimColor(c2).to_rgb(), dtype=float)
    return ManimColor(tuple(float(x) for x in (1 - a) * r1 + a * r2))


# ------------------------------------------------------------------------------------------------ fonts
FONT = "DejaVu Sans"


def _register_fonts():
    global FONT
    d = os.environ.get("SE2_FONT_DIR", "/fs/nexus-scratch/aryanvib/fonts/inter")
    files = sorted(glob.glob(os.path.join(d, "*.otf")) + glob.glob(os.path.join(d, "*.ttf")))
    if not files:
        return
    try:
        import manimpango
    except Exception:
        return
    ok = False
    for fn in files:
        try:
            ok = bool(manimpango.register_font(fn)) or ok
        except Exception:
            pass
    if ok:
        FONT = os.environ.get("SE2_FONT", "Inter")


_register_fonts()

# ------------------------------------------------------------------------------------------------ LaTeX
# The cluster's TeX Live has no standalone.cls / preview.sty, which Manim's default template needs, so every
# MathTex (and DecimalNumber, which builds MathTex internally) uses this article-based template instead.
# dvisvgm crops to the glyphs' bounding box, and \pagestyle{empty} removes the page number.
USE_LATEX = (
    os.environ.get("SE2_NO_LATEX", "0") != "1"
    and shutil.which("latex") is not None
    and shutil.which("dvisvgm") is not None
)
TEX = TexTemplate(
    documentclass=r"\documentclass[12pt]{article}",
    preamble="\n".join([r"\usepackage{amsmath}", r"\usepackage{amssymb}", r"\pagestyle{empty}"]),
)
if USE_LATEX:
    config.tex_template = TEX

# crude TeX -> unicode conversion, used only by the no-LaTeX fallback
_PLAIN = [
    (r"\hat y", "ŷ"), (r"\hat z", "ẑ"), (r"\hat x", "x̂"), (r"\hat A", "Â"), (r"\bar s", "s̄"),
    (r"\mathcal{L}", "L"), (r"\mathbb{S}", "S"), (r"\mathbb{E}", "E"),
    (r"\varepsilon", "ε"), (r"\sigma", "σ"), (r"\theta", "θ"), (r"\tau", "τ"), (r"\lambda", "λ"),
    (r"\mu", "μ"), (r"\Delta", "Δ"), (r"\ell", "ℓ"), (r"\sum", "Σ"), (r"\cdot", "·"), (r"\times", "×"),
    (r"\leftarrow", "←"), (r"\Rightarrow", "⇒"), (r"\rightarrow", "→"), (r"\approx", "≈"),
    (r"\angle", "∠"), (r"\langle", "⟨"), (r"\rangle", "⟩"), (r"\dots", "…"), (r"\sqrt", "√"),
    (r"\mid", "|"), (r"\in ", "∈ "), (r"\|", "‖"), (r"\quad", "   "), (r"\qquad", "    "),
    (r"\,", " "), (r"\;", " "), (r"\ ", " "), (r"\!", ""), (r"\Big", ""), (r"\big", ""),
    (r"\left", ""), (r"\right", ""), (r"\text", ""), (r"\mathrm", ""), (r"\tfrac", ""), (r"\frac", ""),
    (r"\exp", "exp"), (r"\log", "log"), (r"\cos", "cos"), (r"\sin", "sin"), (r"\arg\min", "argmin"),
    ("^2", "²"), ("^{2}", "²"),
]


def plainify(tex: str) -> str:
    s = tex
    for a, b in _PLAIN:
        s = s.replace(a, b)
    for ch in "{}\\":
        s = s.replace(ch, "")
    return s.replace("_", "")


# ------------------------------------------------------------------------------------------------ text helpers
def txt(s, size=28, color=INK, bold=False, **kw):
    return Text(s, font=FONT, font_size=size, color=color, weight=BOLD if bold else NORMAL, **kw)


def small(s, size=19, color=MUTED, **kw):
    return txt(s, size=size, color=color, **kw)


def eq(tex, plain=None, size=36, color=INK):
    """One equation: MathTex when LaTeX works, otherwise a unicode Text stand-in."""
    if USE_LATEX:
        return MathTex(tex, font_size=size, color=color)
    return Text(plain if plain is not None else plainify(tex), font=FONT, font_size=size * 0.78, color=color)


def eqs(parts, plains=None, size=36, color=INK):
    """Multi-part equation whose parts can be recoloured by index (eqs(...)[i]); Text fallback keeps the indexing."""
    if USE_LATEX:
        return MathTex(*parts, font_size=size, color=color)
    plains = plains or [plainify(p) for p in parts]
    return VGroup(*[Text(p, font=FONT, font_size=size * 0.78, color=color) for p in plains]).arrange(RIGHT, buff=0.1)


def row(*mobs, buff=0.12):
    return VGroup(*mobs).arrange(RIGHT, buff=buff)


def fit(m, w=None, h=None):
    if w is not None and m.width > w:
        m.scale_to_fit_width(w)
    if h is not None and m.height > h:
        m.scale_to_fit_height(h)
    return m


def title_mob(s):
    bar = RoundedRectangle(corner_radius=0.04, width=0.1, height=0.5).set_fill(ACCENT, 1).set_stroke(width=0)
    t = txt(s, size=34, color=INK, bold=True)
    g = VGroup(bar, t).arrange(RIGHT, buff=0.25)
    fit(g, w=12.8)
    g.to_corner(UL, buff=0.45)
    return g


def caption_mob(s):
    c = txt(s, size=24, color=MUTED)
    fit(c, w=12.9)
    c.move_to(np.array([0.0, -3.62, 0.0]))
    return c


# ------------------------------------------------------------------------------------------------ shapes
def card(mob, color, buff=0.28, fill=0.08, radius=0.18, stroke=2.0):
    r = RoundedRectangle(corner_radius=radius, width=mob.width + 2 * buff, height=mob.height + 2 * buff)
    r.set_fill(color, opacity=fill).set_stroke(color, width=stroke, opacity=0.9)
    r.move_to(mob)
    return r


def node(content, color=INK, min_w=1.1, min_h=0.95, fill=0.10):
    w = max(min_w, content.width + 0.5)
    h = max(min_h, content.height + 0.4)
    box = RoundedRectangle(corner_radius=0.16, width=w, height=h).set_fill(color, fill).set_stroke(color, 2.2)
    content.move_to(box)
    return VGroup(box, content)


def link(a, b, color=MUTED, buff=0.12, width=3.0):
    return Arrow(a.get_right(), b.get_left(), buff=buff, stroke_width=width, tip_length=0.17,
                 max_tip_length_to_length_ratio=0.4, color=color)


def down_link(a, b, color=MUTED, buff=0.1, width=2.5):
    return Arrow(a.get_bottom(), b.get_top(), buff=buff, stroke_width=width, tip_length=0.15,
                 max_tip_length_to_length_ratio=0.4, color=color)


def trapezoid(color, wide_left=True, w=1.1, h_big=1.55, h_small=0.8):
    hb, hs = h_big / 2, h_small / 2
    if wide_left:
        pts = [(-w / 2, hb), (w / 2, hs), (w / 2, -hs), (-w / 2, -hb)]
    else:
        pts = [(-w / 2, hs), (w / 2, hb), (w / 2, -hb), (-w / 2, -hs)]
    return Polygon(*[np.array([x, y, 0.0]) for x, y in pts]).set_fill(color, 0.14).set_stroke(color, 2.5)


def subject_blob(pos, op=1.0, r=0.08):
    """A soft-edged disc: the 'subject' of a tiny frame (a sharp core with a faint halo)."""
    g = VGroup(
        Circle(radius=r * 2.3).set_fill(INK, 0.08 * op).set_stroke(width=0),
        Circle(radius=r * 1.5).set_fill(INK, 0.22 * op).set_stroke(width=0),
        Circle(radius=r).set_fill(INK, op).set_stroke(width=0),
    )
    return g.move_to(pos)


def thumb(offsets, op=1.0, w=1.05, border=GRID):
    """A tiny video frame: dark sky, a ground line and one subject per (ox, oy) offset (fractions of the frame)."""
    h = 0.75 * w
    bgr = RoundedRectangle(corner_radius=0.06, width=w, height=h).set_fill(PANEL2, 1).set_stroke(border, 1.8)
    ground = Line(np.array([-w / 2 + 0.06, -0.2 * h, 0]), np.array([w / 2 - 0.06, -0.2 * h, 0]))
    ground.set_stroke(MUTED, 1.2, 0.5)
    subs = VGroup(*[subject_blob(np.array([ox * w, oy * h, 0.0]), op, 0.07 * w) for ox, oy in offsets])
    return VGroup(bgr, ground, subs)


def landscape(w=1.9, soft=False):
    """A small, self-contained 'image': sky, sun, two hills and a subject."""
    h = w
    sky = Rectangle(width=w, height=h).set_fill(ManimColor("#2B4F86"), 1).set_stroke(width=0)
    sun = Circle(radius=0.12 * w).set_fill(ACCENT, 1).set_stroke(width=0).move_to(np.array([0.24 * w, 0.25 * h, 0]))
    xs = np.linspace(-w / 2, w / 2, 32)
    far = [np.array([x, -0.02 * h + 0.07 * h * np.sin(3.1 * x / w * PI + 0.6), 0.0]) for x in xs]
    near = [np.array([x, -0.2 * h + 0.06 * h * np.sin(2.2 * x / w * PI - 0.4), 0.0]) for x in xs]
    bl, br = np.array([-w / 2, -h / 2, 0.0]), np.array([w / 2, -h / 2, 0.0])
    hill_far = Polygon(*far, br, bl).set_fill(ManimColor("#3F6F93"), 1).set_stroke(width=0)
    hill_near = Polygon(*near, br, bl).set_fill(ManimColor("#2E6A50"), 1).set_stroke(width=0)
    subj = subject_blob(np.array([-0.14 * w, -0.1 * h, 0.0]), 1.0, 0.055 * w)
    border = Rectangle(width=w, height=h).set_fill(opacity=0).set_stroke(INK, 2, 0.7)
    g = VGroup(sky, sun, hill_far, hill_near, subj, border)
    if soft:  # the decoder's redraw: same picture, slightly softer
        g.add(Rectangle(width=w, height=h).set_fill(INK, 0.07).set_stroke(width=0))
    return g


def token_grid(rows=16, cols=16, cell=0.115, gap=0.014, seed=0):
    rng = np.random.default_rng(seed)
    sq = VGroup()
    for _ in range(rows * cols):
        a = rng.uniform(0.15, 1.0)
        c = mix(PANEL, SPHERE if rng.uniform() < 0.8 else NOISE, a)
        sq.add(Square(side_length=cell).set_fill(c, 1).set_stroke(width=0))
    sq.arrange_in_grid(rows=rows, cols=cols, buff=gap)
    return sq


def flat_plane(center, w=6.2, h=4.4, skew=0.9):
    """A slanted parallelogram standing for the tangent plane at z0, with a faint grid and a corner label."""
    cx, cy = float(center[0]), float(center[1])
    p = [np.array([cx - w / 2 - skew / 2, cy - h / 2, 0.0]), np.array([cx + w / 2 - skew / 2, cy - h / 2, 0.0]),
         np.array([cx + w / 2 + skew / 2, cy + h / 2, 0.0]), np.array([cx - w / 2 + skew / 2, cy + h / 2, 0.0])]
    poly = Polygon(*p).set_fill(PANEL, 0.75).set_stroke(GRID, 1.6)
    lines = VGroup()
    for a in (0.25, 0.5, 0.75):
        lines.add(Line(p[0] + a * (p[1] - p[0]), p[3] + a * (p[2] - p[3])))
        lines.add(Line(p[0] + a * (p[3] - p[0]), p[1] + a * (p[2] - p[1])))
    lines.set_stroke(GRID, 1, 0.45)
    lab = row(eq(r"T_{z_0}", size=28, color=MUTED), small("tangent plane at frame 0", size=17))
    lab.next_to(p[3], DR, buff=0.18)
    return VGroup(poly, lines, lab)


def heat_cells(M, vmax, hi, cell=0.26, lo=PANEL):
    """n x n heat map of a matrix as a VGroup of squares (row-major), top-left cell at the origin."""
    n = M.shape[0]
    cells = VGroup()
    for i in range(n):
        for j in range(n):
            sq = Square(side_length=cell).set_stroke(BG, 1.2).set_fill(mix(lo, hi, M[i, j] / max(vmax, 1e-9)), 1)
            sq.move_to(np.array([j * cell, -i * cell, 0.0]))
            cells.add(sq)
    return cells


# ------------------------------------------------------------------------------------------------ scene mixin
class Captioned:
    """Mixin: one caption line at the bottom of the frame (cross-faded), and a helper that pins mobjects to the
    screen in a ThreeDScene (registers them as fixed-in-frame, then removes them so an animation can add them)."""

    _cap = None

    def fix(self, *mobs):
        if hasattr(self, "add_fixed_in_frame_mobjects"):
            self.add_fixed_in_frame_mobjects(*mobs)
            self.remove(*mobs)

    def fix_orient(self, *mobs):
        if hasattr(self, "add_fixed_orientation_mobjects"):
            self.add_fixed_orientation_mobjects(*mobs)
            self.remove(*mobs)

    def cap(self, s):
        """Animations that swap the caption to `s`; pass them into another self.play(...) to save time."""
        new = caption_mob(s)
        self.fix(new)
        anims = [FadeIn(new, shift=0.12 * UP)]
        if self._cap is not None:
            anims.append(FadeOut(self._cap, shift=0.12 * UP))
        self._cap = new
        return anims

    def uncap(self):
        """Animations that remove the current caption (empty list if there is none)."""
        old, self._cap = self._cap, None
        return [FadeOut(old)] if old is not None else []

    def say(self, s, run_time=0.6):
        self.play(*self.cap(s), run_time=run_time)

    def unsay(self, run_time=0.4):
        anims = self.uncap()
        if anims:
            self.play(*anims, run_time=run_time)
