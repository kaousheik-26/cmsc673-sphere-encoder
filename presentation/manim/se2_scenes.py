"""Methodology animations for SE2-latent image-to-video (Manim Community v0.18 - v0.19).

One Scene class per deck slot (render with `manim render -qh --fps 30 se2_scenes.py <Scene>`; see render.sh):
  SE2Sphere         slide 3   an image -> 256 x 384 tokens on a sphere; tangent plane at z0; log / exp maps; clip = path
  FrameNetMean      slide 7   FrameNet v1: regression in the tangent plane averages plausible futures into a haze
  TangentFlow       slide 8   flow matching from frame 0 + sigma noise; x-prediction; 25 Euler steps; x- vs v-prediction
  ThreeLosses       slide 10  L = L_sphere + lambda * w * L_pixel + mu * L_motion (0.3 / 1; w = 1 FrameNet, tau FrameFlow)
  SpaceTimeST       slide 13  the 309 M space-time transformer: all 32 frames jointly, factorised spatial/temporal attn
  MeanCollapse      slide 16  diagnosis: FrameNet averages; FrameFlow's sampler predicts the mean at tau ~ 0, never leaves
  FrameNetPF        slide 18  per-frame (z0, k) -> adaLN-Zero DiT -> tangent * s_k -> exp map -> fine-tuned decoder; K = 8
  TrajectoryMatrix  slide 19  the four FrameNet-PF losses and their weights; the 9 x 9 pairwise-angle matrix, pred vs real
  Journey           extra     timeline of the project

Everything is drawn procedurally (no external assets). Style lives in se2_style.py.
"""
from __future__ import annotations

import numpy as np

from se2_style import *  # noqa: F401,F403  (also re-exports manim)


def _unit(v):
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v)


def _p(x, y):
    return np.array([float(x), float(y), 0.0])


def _fan(O, angs, radii, squash=0.72):
    """Future endpoints around the origin O of a slanted tangent-plane drawing."""
    return [O + r * np.array([np.cos(a), squash * np.sin(a), 0.0]) for a, r in zip(angs, radii)]


def _offs(a):
    """Where the subject sits in a thumbnail of the future that leaves frame 0 in direction a."""
    return (-0.08 + 0.3 * np.cos(a), -0.02 + 0.28 * np.sin(a))


def _gauss_in_disk(rng, n, O, sig, scale=0.45):
    pts = []
    while len(pts) < n:
        e = rng.normal(size=2) * scale
        if e[0] ** 2 + e[1] ** 2 < 1.0:
            pts.append(O + sig * np.array([e[0], 0.72 * e[1], 0.0]))
    return pts


def _noise_disk(O, sig):
    d = Ellipse(width=2 * sig, height=2 * sig * 0.72).move_to(O).set_fill(NOISE, 0.16)
    return d.set_stroke(NOISE, 1.6, 0.9)


# ================================================================================================ SE2Sphere
class SE2Sphere(Captioned, ThreeDScene):
    """An image becomes a point on SE2's sphere; tangent plane at z0; log / exp maps; a clip is a path."""

    def construct(self):
        R = 1.9
        C = np.array([0.0, 0.0, -0.35])
        PHI, THETA = 62 * DEGREES, -62 * DEGREES

        ttl = title_mob("An image becomes a point on a sphere")
        self.fix(ttl)
        self.play(FadeIn(ttl, shift=0.15 * DOWN), run_time=0.8)

        # ---------------- 2-D pipeline (the camera still looks straight down, so flat mobjects render as in 2-D)
        y = 0.55
        img = landscape(1.9).move_to(_p(-5.55, y))
        enc = trapezoid(SPHERE, wide_left=True).move_to(_p(-3.05, y))
        enc_l = eq("E", size=42, color=SPHERE).move_to(enc)
        grid = token_grid(seed=1).move_to(_p(0.0, y))
        dec = trapezoid(PIXEL, wide_left=False).move_to(_p(3.05, y))
        dec_l = eq("D", size=42, color=PIXEL).move_to(dec)
        rec = landscape(1.9, soft=True).move_to(_p(5.55, y))
        a1, a2, a3, a4 = link(img, enc), link(enc, grid), link(grid, dec), link(dec, rec)
        l_img = small("image x  (256 × 256)").next_to(img, DOWN, buff=0.22)
        l_enc = small("encoder · frozen").next_to(enc, DOWN, buff=0.45)
        l_grid = small("z: 256 tokens × 384 numbers").next_to(grid, DOWN, buff=0.22)
        l_dec = small("decoder · frozen").next_to(dec, DOWN, buff=0.45)
        l_rec = eq(r"\hat x = D(z)", size=28, color=MUTED).next_to(rec, DOWN, buff=0.2)
        norm = eq(r"z = E(x) \in \sqrt{L}\,\mathbb{S}^{L-1}, \qquad L = 256 \times 384 = 98{,}304",
                  plain="z = E(x) ∈ √L · S^(L−1),    L = 256 × 384 = 98,304", size=38).move_to(_p(0, -1.75))
        norm_sub = small("every latent has the same length √L: all of them lie on one sphere", size=21)
        norm_sub.next_to(norm, DOWN, buff=0.25)

        self.play(FadeIn(img, shift=0.2 * RIGHT), FadeIn(l_img), run_time=0.8)
        self.play(GrowArrow(a1), FadeIn(VGroup(enc, enc_l), shift=0.2 * RIGHT), FadeIn(l_enc), run_time=0.8)
        self.play(GrowArrow(a2), FadeIn(grid, lag_ratio=0.01), FadeIn(l_grid),
                  *self.cap("The frozen SE2 encoder turns a frame into 256 tokens of 384 numbers."), run_time=1.4)
        self.play(Write(norm), run_time=1.1)
        self.play(FadeIn(norm_sub, shift=0.1 * UP), run_time=0.5)
        self.play(GrowArrow(a3), FadeIn(VGroup(dec, dec_l), shift=0.2 * RIGHT), FadeIn(l_dec), run_time=0.7)
        self.play(GrowArrow(a4), FadeIn(rec, shift=0.2 * RIGHT), FadeIn(l_rec),
                  *self.cap("The frozen decoder D turns any point on that sphere back into an image."), run_time=0.8)
        self.wait(0.8)
        intro = VGroup(img, enc, enc_l, grid, dec, dec_l, rec, a1, a2, a3, a4, l_img, l_enc, l_grid, l_dec, l_rec,
                       norm, norm_sub)
        self.play(FadeOut(intro), run_time=0.6)

        # ---------------- 3-D sphere
        sphere = Sphere(center=C, radius=R, resolution=(32, 16), fill_opacity=0.32, stroke_width=0.4,
                        stroke_color=GRID, checkerboard_colors=[ManimColor("#294A85"), ManimColor("#223E72")])
        sphere.set_fill(opacity=0.32)
        rng = np.random.default_rng(3)
        sc = rng.normal(size=(26, 3))
        sc /= np.linalg.norm(sc, axis=1, keepdims=True)
        scatter = VGroup(*[Dot3D(C + R * 1.012 * p, radius=0.045, color=MUTED, resolution=(6, 6)) for p in sc])
        self.move_camera(phi=PHI, theta=THETA, run_time=2.2,
                         added_anims=[FadeIn(sphere), LaggedStart(*[FadeIn(d, scale=0.5) for d in scatter],
                                                                  lag_ratio=0.06),
                                      *self.cap("Every frame is one point on this sphere "
                                                "(drawn in 3-D; SE2's has 98,304 dimensions).")])

        # geometry of frame 0's point and its tangent plane
        cam = np.array([np.sin(PHI) * np.cos(THETA), np.sin(PHI) * np.sin(THETA), np.cos(PHI)])
        n = _unit(0.6 * cam + np.array([0.0, 0.0, 0.8]))
        p0 = C + R * n
        right = np.array([-np.sin(THETA), np.cos(THETA), 0.0])
        d1 = _unit(right - right.dot(n) * n)   # screen-right, inside the tangent plane
        d2 = np.cross(n, d1)                   # roughly screen-up, inside the tangent plane

        def on_sphere(v, s=1.0):
            """exp map at z0 for a tangent vector v (world units: |v| = arc length), lifted by factor s."""
            L = np.linalg.norm(v)
            if L < 1e-9:
                return C + s * R * n
            th = L / R
            return C + s * R * (np.cos(th) * n + np.sin(th) * v / L)

        z0dot = Dot3D(on_sphere(np.zeros(3), 1.012), radius=0.085, color=ACCENT, resolution=(10, 10))
        z0lab = eq("z_0", size=38, color=ACCENT).move_to(p0 + 0.3 * n - 0.3 * d1)
        self.fix_orient(z0lab)
        self.play(FadeIn(z0dot, scale=0.3), FadeIn(z0lab), run_time=0.8)

        h = 1.45
        corners = [p0 + a * h * d1 + b * h * d2 for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        plane = Polygon(*corners).set_fill(ACCENT, 0.10).set_stroke(ACCENT, 1.6, 0.85)
        glines = VGroup(
            *[Line(p0 + s * d1 - h * d2, p0 + s * d1 + h * d2) for s in (-h / 2, 0.0, h / 2)],
            *[Line(p0 - h * d1 + s * d2, p0 + h * d1 + s * d2) for s in (-h / 2, 0.0, h / 2)],
        ).set_stroke(ACCENT, 1, 0.25)
        plab = eq(r"T_{z_0}", size=32, color=ACCENT).move_to(corners[2] + 0.25 * n + 0.15 * d1)
        self.fix_orient(plab)
        self.play(Create(plane), FadeIn(glines), FadeIn(plab),
                  *self.cap("Around z₀ the sphere is almost flat: the tangent plane at frame 0."), run_time=1.2)

        # right panel: log / exp formulas (pinned to the screen)
        p_log_t = txt("log map: sphere → plane", size=22, color=SPHERE, bold=True)
        p_log = eq(r"\log_{z_0}(z) = R\,\theta\,\frac{z-\cos\theta\,z_0}{\|z-\cos\theta\,z_0\|}",
                   plain="log_z0(z) = Rθ · (z − cosθ·z0) / ‖z − cosθ·z0‖", size=30)
        p_exp_t = txt("exp map: plane → sphere", size=22, color=ACCENT, bold=True)
        p_exp = eq(r"\exp_{z_0}(v) = \cos\tfrac{\|v\|}{R}\,z_0 + R\sin\tfrac{\|v\|}{R}\,\frac{v}{\|v\|}",
                   plain="exp_z0(v) = cos(‖v‖/R)·z0 + R·sin(‖v‖/R)·v/‖v‖", size=30)
        p_def = eq(r"\theta = \angle(z_0, z), \quad R = \sqrt{L}", plain="θ = ∠(z0, z),   R = √L", size=26,
                   color=MUTED)
        panel_r = VGroup(VGroup(p_log_t, p_log).arrange(DOWN, aligned_edge=LEFT, buff=0.16),
                         VGroup(p_exp_t, p_exp).arrange(DOWN, aligned_edge=LEFT, buff=0.16),
                         p_def).arrange(DOWN, aligned_edge=LEFT, buff=0.45)
        fit(panel_r, w=3.7)
        panel_r.move_to(_p(4.95, 0.35))
        self.fix(panel_r)

        # log map: an arc on the sphere unrolls into a tangent vector of the same length
        v1 = 1.2 * d1
        zk_dot = Dot3D(on_sphere(v1, 1.012), radius=0.07, color=SPHERE, resolution=(8, 8))
        arc1 = ParametricFunction(lambda t: on_sphere(t * v1, 1.008), t_range=[0, 1], color=SPHERE, stroke_width=5)
        vec1 = Line(p0, p0 + v1, color=ACCENT, stroke_width=6)
        tip1 = Dot3D(p0 + v1, radius=0.06, color=ACCENT, resolution=(8, 8))
        self.play(FadeIn(zk_dot, scale=0.3), run_time=0.5)
        self.play(Create(arc1), FadeIn(p_log_t), Write(p_log), run_time=1.4)
        self.play(TransformFromCopy(arc1, vec1), FadeIn(tip1), run_time=1.3)

        # exp map: a tangent vector wraps back onto the sphere
        ang = 62 * DEGREES  # up-right on screen, away from the z0 label
        v2 = 1.05 * (np.cos(ang) * d1 + np.sin(ang) * d2)
        vec2 = Line(p0, p0 + v2, color=ACCENT, stroke_width=6)
        tip2 = Dot3D(p0 + v2, radius=0.06, color=ACCENT, resolution=(8, 8))
        arc2 = ParametricFunction(lambda t: on_sphere(t * v2, 1.008), t_range=[0, 1], color=SPHERE, stroke_width=5)
        z2_dot = Dot3D(on_sphere(v2, 1.012), radius=0.07, color=SPHERE, resolution=(8, 8))
        self.play(Create(vec2), FadeIn(tip2), FadeIn(p_exp_t), Write(p_exp), run_time=1.3)
        self.play(TransformFromCopy(vec2, arc2), run_time=1.2)
        self.play(FadeIn(z2_dot, scale=0.3), FadeIn(p_def),
                  *self.cap("log flattens a point onto the plane (arc length kept); "
                            "exp wraps a plane vector back onto the sphere."), run_time=0.8)
        self.wait(0.5)
        self.play(FadeOut(VGroup(zk_dot, arc1, vec1, tip1, vec2, tip2, arc2, z2_dot)), run_time=0.6)

        # ---------------- a clip is a path on the sphere, and a curve in the tangent plane
        dp = _unit(-0.92 * d1 - 0.38 * d2)
        dq = np.cross(n, dp)

        def gam(t):
            return 1.4 * t * dp + 0.30 * np.sin(1.7 * PI * t) * dq

        ts = np.arange(1, 9) / 8.0
        path_s = ParametricFunction(lambda t: on_sphere(gam(t), 1.008), t_range=[0, 1], color=SPHERE, stroke_width=4)
        path_dots = VGroup(*[Dot3D(on_sphere(gam(t), 1.012), radius=0.055, color=mix(ACCENT, SPHERE, t),
                                   resolution=(8, 8)) for t in ts])
        path_p = DashedVMobject(ParametricFunction(lambda t: p0 + gam(t), t_range=[0, 1], color=INK, stroke_width=3),
                                num_dashes=28)
        plane_dots = VGroup(*[Dot3D(p0 + gam(t), radius=0.04, color=INK, resolution=(6, 6)) for t in ts])
        conn = VGroup(*[DashedLine(on_sphere(gam(t), 1.0), p0 + gam(t), dash_length=0.05).set_stroke(MUTED, 1.2, 0.6)
                        for t in ts])

        lp_t = txt("a clip = a path on the sphere", size=22, color=SPHERE, bold=True)
        lp_1 = eq(r"z_0,\ z_1,\ \dots,\ z_{32}", size=30)
        lp_2 = eq(r"y_k = \log_{z_0}(z_k)\,/\,s_k", plain="y_k = log_z0(z_k) / s_k", size=30)
        lp_3 = small("all 32 frames in one flat plane;\nframe 0 is the origin", size=19)
        lp_4 = row(eq("s_k", size=26, color=MUTED), small(": typical angle at horizon k", size=19), buff=0.06)
        lp_5 = eq(r"\hat z_k = \exp_{z_0}(s_k\,\hat y_k)", plain="ẑ_k = exp_z0(s_k · ŷ_k)", size=30, color=ACCENT)
        panel_l = VGroup(lp_t, lp_1, lp_2, lp_3, lp_4, lp_5).arrange(DOWN, aligned_edge=LEFT, buff=0.24)
        fit(panel_l, w=3.7)
        panel_l.move_to(_p(-5.0, 0.3))
        self.fix(panel_l)

        self.play(FadeIn(lp_t), Write(lp_1), Create(path_s),
                  LaggedStart(*[FadeIn(d, scale=0.4) for d in path_dots], lag_ratio=0.15),
                  *self.cap("A video clip is a path: frame 0, frame 1, ... each frame one point on the sphere."),
                  run_time=2.2)
        self.play(LaggedStart(*[Create(c) for c in conn], lag_ratio=0.1), Create(path_p),
                  LaggedStart(*[FadeIn(d) for d in plane_dots], lag_ratio=0.1), Write(lp_2), FadeIn(lp_3),
                  run_time=2.2)
        self.play(FadeIn(lp_4), Write(lp_5),
                  *self.cap("The models predict in this plane; the exp map puts every prediction back on the sphere."),
                  run_time=1.2)
        self.begin_ambient_camera_rotation(rate=0.12)
        self.wait(2.5)
        self.stop_ambient_camera_rotation()


# ================================================================================================ FrameNetMean
class FrameNetMean(Captioned, Scene):
    """FrameNet v1: deterministic regression in the tangent plane, and why it averages into a haze."""

    def construct(self):
        ttl = title_mob("FrameNet: regress the future from frame 0")
        self.play(FadeIn(ttl, shift=0.15 * DOWN), run_time=0.8)

        n_z0 = node(eq(r"z_0", size=36), ACCENT)
        n_f = node(eq(r"f_\theta", size=36), INK)
        n_y = node(eq(r"\hat y_1, \dots, \hat y_{32}", plain="ŷ_1 … ŷ_32", size=32), MOTION)
        n_z = node(eq(r"\hat z_k = \exp_{z_0}(s_k\,\hat y_k)", plain="ẑ_k = exp_z0(s_k·ŷ_k)", size=32), SPHERE)
        n_d = node(eq(r"D(\hat z_k)", plain="D(ẑ_k)", size=32), PIXEL)
        pipe = VGroup(n_z0, n_f, n_y, n_z, n_d).arrange(RIGHT, buff=0.62)
        fit(pipe, w=12.6)
        pipe.move_to(_p(0, 1.1))
        subs = ["frame 0 latent", "network", "unit-scale tangents", "back on the sphere", "frozen decoder"]
        sub_m = VGroup(*[small(s, size=18).next_to(nd, DOWN, buff=0.14) for s, nd in zip(subs, pipe)])
        arrows = VGroup(*[link(a, b) for a, b in zip(pipe[:-1], pipe[1:])])
        tgt = eq(r"\text{trained toward } y_k = \log_{z_0}(z_k)/s_k \text{ of the real frames}",
                 plain="trained toward y_k = log_z0(z_k)/s_k of the real frames", size=30, color=MUTED)
        tgt.move_to(_p(0, -0.9))

        self.play(FadeIn(n_z0, shift=0.2 * RIGHT), FadeIn(sub_m[0]), run_time=0.6)
        for i in range(1, 5):
            self.play(GrowArrow(arrows[i - 1]), FadeIn(pipe[i], shift=0.2 * RIGHT), FadeIn(sub_m[i]), run_time=0.5)
        self.play(FadeIn(tgt, shift=0.1 * UP),
                  *self.cap("Deterministic: one frame 0 in, one future out (all 32 frames at once)."), run_time=0.8)
        self.wait(1.2)

        # ---------------- why it averages
        self.play(FadeOut(VGroup(pipe, sub_m, arrows, tgt)), *self.uncap(), run_time=0.7)
        ttl2 = title_mob("Why a regressor paints a haze")
        self.play(ReplacementTransform(ttl, ttl2), run_time=0.6)

        plane = flat_plane(_p(-3.0, -0.35), w=6.2, h=4.6)
        O = _p(-3.2, -0.75)
        angs = np.deg2rad([12, 48, 88, 128, 163])
        ends = _fan(O, angs, [2.2, 2.0, 2.25, 2.05, 2.15])
        paths = VGroup(*[ArcBetweenPoints(O, e, angle=(0.45 if i % 2 else -0.45)).set_stroke(SPHERE, 3, 0.85)
                         for i, e in enumerate(ends)])
        edots = VGroup(*[Dot(e, radius=0.085, color=SPHERE) for e in ends])
        o_dot = Dot(O, radius=0.1, color=ACCENT)
        o_lab = small("frame 0", size=18, color=ACCENT).next_to(O, DOWN, buff=0.15)
        thumbs = VGroup(*[thumb([_offs(a)], 1.0, w=1.0) for a in angs]).arrange(RIGHT, buff=0.12)
        thumbs.move_to(_p(4.1, 1.35))
        th_lab = small("plausible futures for the same frame 0", size=18).next_to(thumbs, UP, buff=0.18)

        self.play(FadeIn(plane), FadeIn(o_dot, scale=0.5), FadeIn(o_lab), run_time=0.8)
        self.play(LaggedStart(*[AnimationGroup(Create(p), FadeIn(d, scale=0.5), FadeIn(t, shift=0.1 * DOWN))
                                for p, d, t in zip(paths, edots, thumbs)], lag_ratio=0.25), FadeIn(th_lab),
                  *self.cap("From the same frame 0, many futures are plausible: the rider turns left, right, "
                            "keeps going ..."), run_time=2.4)

        mean = O + np.mean([e - O for e in ends], axis=0)
        m_arrow = Arrow(O, mean, buff=0.08, stroke_width=5, tip_length=0.2, max_tip_length_to_length_ratio=0.5,
                        color=WARN)
        m_dot = Dot(mean, radius=0.1, color=WARN)
        m_lab = eq(r"\mathbb{E}[\,y \mid z_0\,]", plain="E[y | z0]", size=30, color=WARN).move_to(O + np.array([1.95, 1.75, 0.0]))
        m_lead = Line(mean, m_lab.get_corner(DL), buff=0.12).set_stroke(WARN, 1.5, 0.8)
        argmin = eq(r"\arg\min_{\hat y}\ \mathbb{E}\,\big\|\hat y - y\big\|^2 = \mathbb{E}[\,y \mid z_0\,]",
                    plain="argmin_ŷ E‖ŷ − y‖² = E[y | z0]", size=32)
        argmin.move_to(_p(4.1, -2.55))
        self.play(Write(argmin), run_time=1.3)
        self.play(GrowArrow(m_arrow), FadeIn(m_dot, scale=0.5), Create(m_lead), FadeIn(m_lab), run_time=1.0)

        ghost = thumb([_offs(a) for a in angs], 0.32, w=1.75, border=WARN).move_to(_p(4.1, -0.5))
        g_lab = small("decoded regression output: the haze", size=18, color=WARN).next_to(ghost, DOWN, buff=0.16)
        self.play(*[TransformFromCopy(t[2][0], ghost[2][i]) for i, t in enumerate(thumbs)],
                  FadeIn(ghost[0]), FadeIn(ghost[1]), run_time=1.4)
        self.play(FadeIn(g_lab),
                  *self.cap("MSE is minimised by the average future: a short step that matches none of them, "
                            "decoded as a ghost."), run_time=0.6)
        self.play(Circumscribe(ghost, color=WARN, fade_out=True), run_time=1.2)
        self.wait(1.6)


# ================================================================================================ TangentFlow
class TangentFlow(Captioned, Scene):
    """Flow matching in the tangent plane from frame 0 + sigma noise; x-prediction; Euler sampling; x vs v."""

    def construct(self):
        ttl = title_mob("FrameFlow: a flow from frame 0 to the future clip")
        self.play(FadeIn(ttl, shift=0.15 * DOWN), run_time=0.8)

        plane = flat_plane(_p(-3.4, -0.45), w=5.9, h=4.5)
        O = _p(-4.75, -1.25)
        rng = np.random.default_rng(7)
        sig = 0.55  # on-screen radius standing for sigma = 0.5
        src = _gauss_in_disk(rng, 14, O, sig, scale=0.42)
        disk = _noise_disk(O, sig)
        src_dots = VGroup(*[Dot(s, radius=0.04, color=NOISE) for s in src])
        o_dot = Dot(O, radius=0.08, color=ACCENT)
        o_lab = small("frame 0", size=17, color=ACCENT).next_to(O, DL, buff=0.1)
        fut = _fan(O, np.deg2rad([14, 38, 61, 84]), [3.3, 3.0, 3.05, 2.7])
        fut_dots = VGroup(*[Dot(f, radius=0.085, color=SPHERE) for f in fut])
        fut_lab = small("real futures y", size=17, color=SPHERE).next_to(fut_dots[1], UR, buff=0.12)
        lines = VGroup(*[Line(src[i], fut[i]).set_stroke(MUTED, 2.2, 0.75) for i in range(4)])

        def line_with_note(tex, plain, note, color=INK, size=30):
            e = eq(tex, plain, size=size, color=color)
            return VGroup(e, small(note, size=17)).arrange(DOWN, aligned_edge=LEFT, buff=0.08)

        L1 = line_with_note(r"x^0 = \sigma\,\varepsilon, \quad \sigma = 0.5", "x⁰ = σ·ε,   σ = 0.5",
                            "start: frame 0 (the origin) jittered by noise", NOISE)
        L2 = line_with_note(r"x_\tau = (1-\tau)\,x^0 + \tau\,y", "x_τ = (1 − τ)·x⁰ + τ·y",
                            "a straight path to a real future")
        L3 = line_with_note(r"\hat y = f_\theta(x_\tau,\ \tau,\ z_0)", "ŷ = f_θ(x_τ, τ, z0)",
                            "x-prediction: the network outputs the clean clip")
        L4 = line_with_note(r"v = \frac{\hat y - x_\tau}{1-\tau}", "v = (ŷ − x_τ) / (1 − τ)",
                            "the velocity is computed, not predicted (1 − τ clamped at 0.05)")
        L5 = line_with_note(r"\mathcal{L} = \|\hat y - y\|^2 + \lambda\,\tau\,\mathcal{L}_{\text{pixel}}"
                            r" + \mu\,\mathcal{L}_{\text{motion}}",
                            "L = ‖ŷ − y‖² + λ·τ·L_pixel + μ·L_motion",
                            "trained on the clean guess ŷ, like FrameNet", ACCENT)
        L6 = line_with_note(r"x \leftarrow x + v\,\Delta\tau, \quad \Delta\tau = \tfrac{1}{25}",
                            "x ← x + v·Δτ,   Δτ = 1/25", "sampling: 25 Euler steps from x⁰", MOTION)
        panel = VGroup(L1, L2, L3, L4, L5, L6).arrange(DOWN, aligned_edge=LEFT, buff=0.26)
        fit(panel, w=5.9, h=6.1)
        panel.move_to(_p(3.85, -0.25))

        self.play(FadeIn(plane), FadeIn(o_dot, scale=0.5), FadeIn(o_lab), run_time=0.8)
        self.play(FadeIn(disk), LaggedStart(*[FadeIn(d, scale=0.5) for d in src_dots], lag_ratio=0.05),
                  FadeIn(L1, shift=0.1 * LEFT),
                  *self.cap("Source: frame 0 plus a little noise. Different starts should reach different, "
                            "sharp futures."), run_time=1.2)
        self.play(LaggedStart(*[FadeIn(d, scale=0.5) for d in fut_dots], lag_ratio=0.15), FadeIn(fut_lab),
                  run_time=0.9)
        self.play(LaggedStart(*[Create(l) for l in lines], lag_ratio=0.15), FadeIn(L2, shift=0.1 * LEFT),
                  run_time=1.2)

        tau = ValueTracker(0.0)
        a0, b0 = src[0], fut[0]
        mover = always_redraw(lambda: Dot((1 - tau.get_value()) * a0 + tau.get_value() * b0, radius=0.09,
                                          color=ACCENT))
        t_lab = eq(r"\tau =", plain="τ =", size=30, color=ACCENT).move_to(_p(-5.5, 0.95))
        if USE_LATEX:
            t_num = DecimalNumber(0.0, num_decimal_places=2, font_size=30, color=ACCENT)
            t_num.next_to(t_lab, RIGHT, buff=0.12)
            t_num.add_updater(lambda m: m.set_value(tau.get_value()))
        else:
            anchor = t_lab.get_right() + 0.12 * RIGHT
            t_num = always_redraw(lambda: Text(f"{tau.get_value():.2f}", font=FONT, font_size=24, color=ACCENT)
                                  .move_to(anchor, aligned_edge=LEFT))
        self.add(mover)
        self.play(FadeIn(t_lab), FadeIn(t_num), run_time=0.4)
        self.play(tau.animate.set_value(1.0), run_time=2.0, rate_func=smooth)
        self.play(tau.animate.set_value(0.45), run_time=0.7)

        # x-prediction at an intermediate point: the network guesses the endpoint, the velocity points there
        xt = (1 - 0.45) * a0 + 0.45 * b0
        guess = Circle(radius=0.09).set_stroke(INK, 2).move_to(b0 + np.array([0.12, 0.06, 0.0]))
        g_lab = eq(r"\hat y", size=28).next_to(guess, UP, buff=0.08)
        v_arr = Arrow(xt, xt + 0.9 * _unit(guess.get_center() - xt), buff=0.0, stroke_width=4, tip_length=0.16,
                      max_tip_length_to_length_ratio=0.5, color=ACCENT)
        v_lab = eq("v", size=28, color=ACCENT).next_to(v_arr.get_end(), UP, buff=0.06)
        self.play(FadeIn(L3, shift=0.1 * LEFT), FadeIn(guess, scale=0.6), FadeIn(g_lab), run_time=0.9)
        self.play(FadeIn(L4, shift=0.1 * LEFT), GrowArrow(v_arr), FadeIn(v_lab),
                  *self.cap("x-prediction: the network outputs the clean clip ŷ; the velocity is derived from it."),
                  run_time=1.0)
        self.play(FadeIn(L5, shift=0.1 * LEFT), run_time=0.8)

        # sampling: 25 Euler steps
        a1, b1 = src[5], fut[2]
        steps = VGroup(*[Dot((1 - t) * a1 + t * b1, radius=0.035, color=MOTION) for t in np.linspace(0, 1, 26)])
        self.play(FadeOut(VGroup(v_arr, v_lab, guess, g_lab)), FadeIn(L6, shift=0.1 * LEFT), run_time=0.6)
        self.play(LaggedStart(*[FadeIn(s, scale=0.4) for s in steps], lag_ratio=0.12),
                  *self.cap("Sampling: start from frame 0 + noise, take 25 Euler steps, then exp-map and decode."),
                  run_time=1.6)
        self.wait(0.8)

        # ---------------- x- vs v-prediction
        self.remove(mover)
        t_num.clear_updaters()
        self.play(FadeOut(VGroup(plane, o_dot, o_lab, disk, src_dots, fut_dots, fut_lab, lines, steps, panel,
                                 t_lab, t_num)), *self.uncap(), run_time=0.8)
        ttl2 = title_mob("Predict the clean clip, not the velocity")
        self.play(ReplacementTransform(ttl, ttl2), run_time=0.6)

        def tgrid(noisy, seed=5, rows=8, cols=12, cell=0.2):
            r = np.random.default_rng(seed)
            g = VGroup()
            for i in range(rows):
                for j in range(cols):
                    base = 0.5 + 0.5 * np.sin(0.45 * j + 0.3 * i) * np.cos(0.2 * i - 0.1 * j)
                    c = mix(PANEL, SPHERE, 0.2 + 0.7 * base)
                    if noisy:
                        z = r.normal()
                        c = mix(c, NOISE if z > 0 else BG, min(1.0, abs(z) * 0.6))
                    g.add(Square(side_length=cell).set_fill(c, 1).set_stroke(BG, 0.8))
            g.arrange_in_grid(rows=rows, cols=cols, buff=0.0)
            return g

        def pred_panel(head, tex, plain, noisy, note, metric, color):
            hd = txt(head, size=28, color=color, bold=True)
            e = eq(tex, plain, size=32)
            nt = small(note, size=18)
            mt = txt(metric, size=22, color=color)
            g = VGroup(hd, e, tgrid(noisy), nt, mt).arrange(DOWN, buff=0.28)
            return VGroup(card(g, color, buff=0.32, fill=0.06), g)

        px = pred_panel("x-prediction", r"\text{target: } \hat y \approx y", "target: ŷ ≈ y", False,
                        "a smooth, structured clip", "latent error 1.2°", ACCENT)
        pv = pred_panel("v-prediction", r"\text{target: } v = y - x^0", "target: v = y − x⁰", True,
                        "must reproduce the input noise:\n32 × 256 × 384 numbers", "latent error 7.7°", MUTED)
        pair = VGroup(px, pv).arrange(RIGHT, buff=0.8)
        fit(pair, w=12.0, h=5.6)
        pair.move_to(_p(0, -0.05))
        foot = small("one-clip overfit test, 3,000 steps, same 58.9 M network", size=17).next_to(pair, DOWN, buff=0.2)
        self.play(FadeIn(px, shift=0.2 * UP), run_time=0.8)
        self.play(FadeIn(pv, shift=0.2 * UP), run_time=0.8)
        self.play(FadeIn(foot),
                  *self.cap("Predicting v forces the network to copy the noise it was given; predicting ŷ does not."),
                  run_time=0.6)
        self.play(Indicate(px[0], color=ACCENT, scale_factor=1.03), run_time=1.0)
        self.wait(1.4)


# ================================================================================================ ThreeLosses
class ThreeLosses(Captioned, Scene):
    """L = L_sphere + lambda * w * L_pixel + mu * L_motion, shared by FrameNet (w = 1) and FrameFlow (w = tau)."""

    def construct(self):
        ttl = title_mob("One loss, three questions")
        self.play(FadeIn(ttl, shift=0.15 * DOWN), run_time=0.8)

        src = node(eq(r"\hat y_1, \dots, \hat y_{32}", plain="ŷ_1 … ŷ_32", size=32), INK)
        src.move_to(_p(-1.2, 2.35))
        src_note = VGroup(row(txt("FrameNet:", size=17, color=SPHERE, bold=True),
                              eq(r"\hat y = f_\theta(z_0)", plain="ŷ = f_θ(z0)", size=24)),
                          row(txt("FrameFlow:", size=17, color=NOISE, bold=True),
                              eq(r"\hat y = f_\theta(x_\tau, \tau, z_0)", plain="ŷ = f_θ(x_τ, τ, z0)", size=24))
                          ).arrange(DOWN, aligned_edge=LEFT, buff=0.08).next_to(src, RIGHT, buff=0.45)

        def loss_card(head, tex, plain, note, color):
            hd = txt(head, size=22, color=color, bold=True)
            e = eq(tex, plain, size=32)
            g = VGroup(hd, e, note).arrange(DOWN, buff=0.2)
            return VGroup(card(g, color, buff=0.26), g)

        c_sph = loss_card("right place",
                          r"\mathcal{L}_{\text{sphere}} = \frac{1}{32}\sum_{k=1}^{32}\big\|\hat y_k - y_k\big\|^2",
                          "L_sphere = (1/32) Σ_k ‖ŷ_k − y_k‖²",
                          small("keeps outputs on SE2's latent manifold", size=17), SPHERE)
        c_pix = loss_card("right look",
                          r"\mathcal{L}_{\text{pixel}} = (\ell_1 + \mathrm{LPIPS})\big(D(\hat z_k),\,x_k\big)",
                          "L_pixel = (ℓ1 + LPIPS)(D(ẑ_k), x_k)",
                          small("decoded prediction vs the real frame", size=17), PIXEL)
        c_mot = loss_card("right movement",
                          r"\mathcal{L}_{\text{motion}} = \frac{1}{32}\sum_{k}\big\|\Delta\hat y_k - \Delta y_k\big\|^2",
                          "L_motion = (1/32) Σ_k ‖Δŷ_k − Δy_k‖²",
                          eq(r"\Delta y_k = s_k\,y_k - s_{k-1}\,y_{k-1}", plain="Δy_k = s_k·y_k − s_(k−1)·y_(k−1)",
                             size=24, color=MUTED), MOTION)
        cards = VGroup(c_sph, c_pix, c_mot).arrange(RIGHT, buff=0.3)
        fit(cards, w=13.4)
        cards.move_to(_p(0, 0.15))
        conns = VGroup(*[Arrow(src.get_bottom(), c.get_top(), buff=0.1, stroke_width=2.5, tip_length=0.15,
                               max_tip_length_to_length_ratio=0.4, color=col)
                         for c, col in zip(cards, (SPHERE, PIXEL, MOTION))])

        self.play(FadeIn(src, shift=0.1 * DOWN), FadeIn(src_note), run_time=0.8)
        self.play(GrowArrow(conns[0]), FadeIn(c_sph, shift=0.15 * UP),
                  *self.cap("Right place: each predicted tangent must land on the real frame's latent."), run_time=0.9)
        self.wait(0.6)
        self.play(GrowArrow(conns[1]), FadeIn(c_pix, shift=0.15 * UP),
                  *self.cap("Right look: decode the prediction and compare it with the real frame."), run_time=0.9)
        self.wait(0.6)
        self.play(GrowArrow(conns[2]), FadeIn(c_mot, shift=0.15 * UP),
                  *self.cap("Right movement: every frame-to-frame step should match the real step."), run_time=0.9)
        self.wait(0.6)

        tot = eqs([r"\mathcal{L}", "=", r"\mathcal{L}_{\text{sphere}}", "+",
                   r"\lambda\,w\,\mathcal{L}_{\text{pixel}}", "+", r"\mu\,\mathcal{L}_{\text{motion}}"],
                  ["L", "=", "L_sphere", "+", "λ·w·L_pixel", "+", "μ·L_motion"], size=40)
        tot[2].set_color(SPHERE)
        tot[4].set_color(PIXEL)
        tot[6].set_color(MOTION)
        vals = eq(r"\lambda = 0.3, \quad \mu = 1", plain="λ = 0.3,  μ = 1", size=34, color=ACCENT)
        tot_g = VGroup(tot, vals).arrange(RIGHT, buff=0.8).move_to(_p(0, -1.85))
        tot_box = card(tot_g, ACCENT, buff=0.2, fill=0.06)
        w_fn = row(txt("FrameNet:", size=19, color=SPHERE, bold=True), eq("w = 1", size=28))
        w_ff = row(txt("FrameFlow:", size=19, color=NOISE, bold=True), eq(r"w = \tau", plain="w = τ", size=28),
                   small("(at τ ≈ 0 the best guess is a blur; LPIPS there would invent detail)", size=16))
        ws = VGroup(w_fn, w_ff).arrange(RIGHT, buff=0.9).move_to(_p(0, -2.85))
        fit(ws, w=13.0)
        self.play(Write(tot), Create(tot_box), *self.uncap(), run_time=1.4)
        self.play(FadeIn(vals, shift=0.1 * LEFT), run_time=0.6)
        self.play(FadeIn(w_fn, shift=0.1 * UP), run_time=0.6)
        self.play(FadeIn(w_ff, shift=0.1 * UP), Indicate(tot[4], color=PIXEL), run_time=1.0)
        self.wait(2.0)


# ================================================================================================ SpaceTimeST
class SpaceTimeST(Captioned, Scene):
    """The space-time transformer (FrameNet-ST / FrameFlow-ST): all 32 frames jointly, factorised attention."""

    def construct(self):
        ttl = title_mob("Space-time transformer: all 32 frames at once")
        self.play(FadeIn(ttl, shift=0.15 * DOWN), run_time=0.8)

        rows_n, cols_n, cell, gap = 8, 12, 0.3, 0.04
        rng = np.random.default_rng(21)
        grid = VGroup(*[Square(side_length=cell).set_fill(mix(PANEL, SPHERE, rng.uniform(0.2, 0.75)), 1)
                        .set_stroke(width=0) for _ in range(rows_n * cols_n)])
        grid.arrange_in_grid(rows=rows_n, cols=cols_n, buff=gap)
        grid.move_to(_p(-1.2, -0.35))

        def cell_at(r, c):
            return grid[r * cols_n + c]

        f1 = small("frame 1", size=16).next_to(cell_at(0, 0), UP, buff=0.14)
        f32 = small("frame 32", size=16).next_to(cell_at(0, cols_n - 1), UP, buff=0.14)
        fdots = small("…", size=18).next_to(cell_at(0, cols_n // 2), UP, buff=0.14)
        g_lab = small("32 frames × 256 tokens each (drawn 12 × 8)", size=17).next_to(grid, DOWN, buff=0.2)

        zcol = VGroup(*[Square(side_length=cell).set_fill(mix(PANEL, ACCENT, rng.uniform(0.35, 0.85)), 1)
                        .set_stroke(width=0) for _ in range(rows_n)]).arrange(DOWN, buff=gap)
        zcol.move_to(_p(-5.7, -0.35))
        z_lab = eq("z_0", size=30, color=ACCENT).next_to(zcol, UP, buff=0.14)
        z_arr = Arrow(zcol.get_right(), grid.get_left(), buff=0.15, stroke_width=3, tip_length=0.17, color=ACCENT)
        z_note = small("frame 0's tokens\nadded to every frame", size=15, color=ACCENT).next_to(z_arr, UP, buff=0.1)

        self.play(FadeIn(grid, lag_ratio=0.01), FadeIn(f1), FadeIn(f32), FadeIn(fdots), FadeIn(g_lab),
                  *self.cap("The ST models see the whole clip at once: 32 frames × 256 tokens."), run_time=1.3)
        self.play(FadeIn(zcol, shift=0.2 * RIGHT), FadeIn(z_lab), GrowArrow(z_arr), FadeIn(z_note), run_time=0.9)

        # block strip: 8 (spatial, temporal) pairs
        blocks = VGroup(*[RoundedRectangle(corner_radius=0.04, width=0.22, height=0.42)
                          .set_fill(SPHERE if i % 2 == 0 else MOTION, 0.25)
                          .set_stroke(SPHERE if i % 2 == 0 else MOTION, 1.6) for i in range(16)]).arrange(RIGHT,
                                                                                                         buff=0.06)
        blocks.move_to(_p(-1.2, 1.95))
        legend = row(small("16 blocks:", size=16, color=INK), small("S = within a frame", size=16, color=SPHERE),
                     small("·", size=16), small("T = across frames", size=16, color=MOTION), buff=0.12)
        legend.next_to(blocks, UP, buff=0.3)
        cursor = Triangle(fill_opacity=1).set_fill(INK, 1).set_stroke(width=0).scale(0.07).rotate(PI)
        cursor.next_to(blocks[0], UP, buff=0.04)
        self.play(FadeIn(blocks, lag_ratio=0.05), FadeIn(legend), run_time=0.8)

        # attention patterns
        def s_band(c):
            col = VGroup(*[cell_at(r, c) for r in range(rows_n)])
            band = RoundedRectangle(corner_radius=0.06, width=col.width + 0.1, height=col.height + 0.1)
            band.set_fill(SPHERE, 0.12).set_stroke(SPHERE, 2.5).move_to(col)
            src = cell_at(2, c).get_center()
            arcs = VGroup(*[ArcBetweenPoints(src, cell_at(r, c).get_center(), angle=-0.9).set_stroke(SPHERE, 2)
                            for r in (0, 4, 5, 7)])
            return VGroup(band, arcs)

        def t_band(r):
            rw = VGroup(*[cell_at(r, c) for c in range(cols_n)])
            band = RoundedRectangle(corner_radius=0.06, width=rw.width + 0.1, height=rw.height + 0.1)
            band.set_fill(MOTION, 0.12).set_stroke(MOTION, 2.5).move_to(rw)
            src = cell_at(r, 1).get_center()
            arcs = VGroup(*[ArcBetweenPoints(src, cell_at(r, c).get_center(), angle=-0.7).set_stroke(MOTION, 2)
                            for c in (4, 7, 9, 11)])
            return VGroup(band, arcs)

        pats = [s_band(3), t_band(5), s_band(8), t_band(2)]
        caps = ["Spatial attention: the 256 tokens of one frame attend to each other.",
                "Temporal attention: one token position attends across all 32 frames.", None, None]
        prev = None
        self.add(cursor)
        for i, (pat, cp) in enumerate(zip(pats, caps)):
            anims = [cursor.animate.next_to(blocks[i], UP, buff=0.04), blocks[i].animate.set_fill(opacity=0.85),
                     FadeIn(pat)]
            if prev is not None:
                anims.append(FadeOut(prev))
            if cp is not None:
                anims += self.cap(cp)
            self.play(*anims, run_time=0.9)
            prev = pat
        self.play(FadeOut(prev), cursor.animate.next_to(blocks[15], UP, buff=0.04),
                  LaggedStart(*[b.animate.set_fill(opacity=0.85) for b in blocks[4:]], lag_ratio=0.12),
                  run_time=1.4)

        specs = VGroup(txt("ClipFlowNet", size=22, color=INK, bold=True),
                       small("309 M parameters", size=18, color=INK),
                       small("width 1024 · 16 heads", size=18),
                       small("8 × (spatial + temporal) block pairs", size=18),
                       small("adaLN conditioning on τ", size=18)).arrange(DOWN, aligned_edge=LEFT, buff=0.1)
        modes = VGroup(row(txt("FrameNet-ST:", size=19, color=SPHERE, bold=True),
                           eq(r"x = 0,\ \tau = 1", plain="x = 0, τ = 1", size=28)),
                       row(txt("FrameFlow-ST:", size=19, color=NOISE, bold=True),
                           eq(r"x = x_\tau,\ \tau \in [0, 1]", plain="x = x_τ, τ ∈ [0, 1]", size=28))
                       ).arrange(DOWN, aligned_edge=LEFT, buff=0.16)
        out = VGroup(small("output: all 32 frames in one pass", size=17, color=INK),
                     eq(r"\hat y_1, \dots, \hat y_{32} \rightarrow \exp_{z_0}(s_k\,\hat y_k) \rightarrow D",
                        plain="ŷ_1 … ŷ_32 → exp_z0(s_k·ŷ_k) → D", size=28)).arrange(DOWN, aligned_edge=LEFT, buff=0.1)
        panel = VGroup(specs, modes, out).arrange(DOWN, aligned_edge=LEFT, buff=0.38)
        fit(panel, w=4.5, h=5.4)
        panel.move_to(_p(4.65, 0.05))
        self.play(FadeIn(specs, shift=0.1 * LEFT), run_time=0.9)
        self.play(FadeIn(modes, shift=0.1 * LEFT),
                  *self.cap("Same network for both: FrameNet-ST feeds no noise, FrameFlow-ST a noisy clip at time τ."),
                  run_time=0.9)
        self.play(FadeIn(out, shift=0.1 * LEFT), run_time=0.8)
        self.wait(2.0)


# ================================================================================================ MeanCollapse
class MeanCollapse(Captioned, Scene):
    """Diagnosis: FrameNet averages uncertain futures; FrameFlow's sampler predicts the mean at tau ~ 0."""

    def construct(self):
        ttl = title_mob("Diagnosis: both models fall back to the mean")
        self.play(FadeIn(ttl, shift=0.15 * DOWN), run_time=0.8)

        plane = flat_plane(_p(-3.3, -0.45), w=5.9, h=4.5)
        O = _p(-3.6, -1.05)
        angs = np.deg2rad([14, 52, 92, 130, 166])
        fut = _fan(O, angs, [2.3, 2.1, 2.25, 2.1, 2.2])
        paths = VGroup(*[ArcBetweenPoints(O, f, angle=(0.4 if i % 2 else -0.4)).set_stroke(SPHERE, 2.5, 0.6)
                         for i, f in enumerate(fut)])
        fut_dots = VGroup(*[Dot(f, radius=0.085, color=SPHERE) for f in fut])
        fut_lab = small("plausible real futures", size=17, color=SPHERE).next_to(fut_dots[2], UP, buff=0.12)
        o_dot = Dot(O, radius=0.08, color=ACCENT)
        o_lab = small("frame 0", size=16, color=ACCENT).next_to(O, DOWN, buff=0.12)
        M = O + np.mean([f - O for f in fut], axis=0)
        m_dot = Dot(M, radius=0.1, color=WARN)
        m_lab = eq(r"\mathbb{E}[\,y \mid z_0\,]", plain="E[y | z0]", size=28, color=WARN).next_to(M, RIGHT, buff=0.14)
        m_lab.add_background_rectangle(color=BG, opacity=0.85, buff=0.05)
        fn_arrow = Arrow(O, M, buff=0.08, stroke_width=5, tip_length=0.2, max_tip_length_to_length_ratio=0.5,
                         color=INK)

        sig = 0.55
        rng = np.random.default_rng(13)
        disk = _noise_disk(O, sig)
        starts = _gauss_in_disk(rng, 6, O, sig)
        s_dots = VGroup(*[Dot(s, radius=0.06, color=NOISE) for s in starts])
        trails = VGroup(*[Line(s, M).set_stroke(NOISE, 2, 0.7) for s in starts])

        H1 = txt("FrameNet (regression)", size=22, color=INK, bold=True)
        E1 = eq(r"\arg\min_{\hat y}\ \mathbb{E}\,\|\hat y - y\|^2 = \mathbb{E}[\,y \mid z_0\,]",
                plain="argmin_ŷ E‖ŷ − y‖² = E[y | z0]", size=28)
        H2 = txt("FrameFlow (sampler)", size=22, color=NOISE, bold=True)
        E2 = eq(r"\tau \approx 0:\ x_\tau \approx \sigma\varepsilon \ \Rightarrow\ \hat y \approx \mathbb{E}[\,y \mid z_0\,]",
                plain="τ ≈ 0:  x_τ ≈ σε  ⇒  ŷ ≈ E[y | z0]", size=28)
        E3 = eq(r"v = \frac{\hat y - x}{1-\tau} \ \Rightarrow\ x_\tau \to \mathbb{E}[\,y \mid z_0\,]",
                plain="v = (ŷ − x)/(1 − τ)  ⇒  x_τ → E[y | z0]", size=28)
        N3 = small("the sampler follows the mean and never leaves it", size=17)
        g1 = VGroup(H1, E1).arrange(DOWN, aligned_edge=LEFT, buff=0.14)
        g2 = VGroup(H2, E2, E3, N3).arrange(DOWN, aligned_edge=LEFT, buff=0.14)
        fpanel = VGroup(g1, g2).arrange(DOWN, aligned_edge=LEFT, buff=0.42)
        fit(fpanel, w=5.6, h=3.7)
        fpanel.move_to(_p(3.9, 1.0))
        samples = VGroup(*[thumb([_offs(a) for a in angs], 0.32, w=0.85, border=WARN) for _ in range(6)])
        samples.arrange(RIGHT, buff=0.1)
        fit(samples, w=5.6)
        samples.move_to(_p(3.9, -1.75))
        s_lab = small("6 seeds, 6 samples, one haze", size=18, color=WARN).next_to(samples, DOWN, buff=0.15)

        self.play(FadeIn(plane), FadeIn(o_dot), FadeIn(o_lab), run_time=0.8)
        self.play(LaggedStart(*[AnimationGroup(Create(p), FadeIn(d, scale=0.5)) for p, d in zip(paths, fut_dots)],
                              lag_ratio=0.2), FadeIn(fut_lab),
                  *self.cap("From one frame 0, several futures are plausible."), run_time=1.4)
        self.play(FadeIn(g1, shift=0.1 * LEFT), GrowArrow(fn_arrow), FadeIn(m_dot, scale=0.5), FadeIn(m_lab),
                  *self.cap("FrameNet's regression lands on their average: one short, hazy step."), run_time=1.3)
        self.wait(0.8)
        self.play(FadeIn(disk), FadeIn(s_dots), FadeIn(H2), FadeIn(E2, shift=0.1 * LEFT),
                  *self.cap("FrameFlow at τ ≈ 0 sees almost pure jitter, so its guess is that same average."),
                  run_time=1.1)
        self.play(FadeIn(E3, shift=0.1 * LEFT), FadeIn(N3), run_time=0.8)
        self.play(*[Create(t) for t in trails], *[d.animate.move_to(M) for d in s_dots], run_time=2.2,
                  rate_func=smooth)
        self.play(Flash(M, color=WARN, line_length=0.25, flash_radius=0.25), run_time=0.6)
        self.play(LaggedStart(*[FadeIn(s, shift=0.1 * UP) for s in samples], lag_ratio=0.12), FadeIn(s_lab),
                  *self.cap("Both end on one hazy average instead of many sharp futures."), run_time=1.2)
        self.wait(2.0)


# ================================================================================================ FrameNetPF
class FrameNetPF(Captioned, Scene):
    """Per-frame DiT on (z0, k) -> tangent * s_k -> exp map -> fine-tuned decoder; K = 8 frames per clip."""

    def construct(self):
        ttl = title_mob("FrameNet-PF: one frame per pass")
        self.play(FadeIn(ttl, shift=0.15 * DOWN), run_time=0.8)

        n_in = node(eq(r"(z_0,\ k)", plain="(z0, k)", size=32), ACCENT)
        blocks = VGroup(*[RoundedRectangle(corner_radius=0.04, width=0.12, height=1.05).set_fill(INK, 0.12)
                          .set_stroke(INK, 1.4, 0.8) for _ in range(12)]).arrange(RIGHT, buff=0.055)
        dit = VGroup(card(blocks, INK, buff=0.14, fill=0.03, radius=0.12), blocks)
        n_t = node(eq(r"\hat y \cdot s_k", plain="ŷ · s_k", size=32), MOTION)
        n_e = node(eq(r"\exp_{z_0}", plain="exp_z0", size=32), SPHERE)
        n_d = node(eq("D", size=34), PIXEL)
        n_x = node(eq(r"\hat x_k", plain="x̂_k", size=32), INK)
        pipe = VGroup(n_in, dit, n_t, n_e, n_d, n_x).arrange(RIGHT, buff=0.55)
        fit(pipe, w=13.2)
        pipe.move_to(_p(0, 1.95))
        arrows = VGroup(*[link(a, b) for a, b in zip(pipe[:-1], pipe[1:])])
        dit_lab = small("adaLN-Zero DiT · 12 blocks · width 768", size=18, color=INK).next_to(dit, UP, buff=0.14)
        subs = VGroup(small("frame 0 latent,\nframe index", size=16).next_to(n_in, DOWN, buff=0.14),
                      small("tangent × sₖ", size=16).next_to(n_t, DOWN, buff=0.14),
                      small("onto the sphere", size=16).next_to(n_e, DOWN, buff=0.14),
                      small("decoder,\nfine-tuned", size=16, color=PIXEL).next_to(n_d, DOWN, buff=0.14),
                      small("frame k", size=16).next_to(n_x, DOWN, buff=0.14))
        kc = VGroup(Circle(radius=0.28).set_fill(ACCENT, 0.15).set_stroke(ACCENT, 2), eq("k", size=30, color=ACCENT))
        kc.move_to(_p(dit.get_center()[0], 0.45))
        kc[1].move_to(kc[0])
        fan = VGroup(*[Line(kc[0].get_top(), b.get_bottom()).set_stroke(ACCENT, 1.2, 0.55) for b in blocks])
        k_lab = small("k sets shift, scale and gate\nin every block (adaLN-Zero)", size=16, color=ACCENT)
        k_lab.next_to(kc, RIGHT, buff=0.2)

        self.play(FadeIn(n_in, shift=0.2 * RIGHT), FadeIn(subs[0]), run_time=0.6)
        self.play(GrowArrow(arrows[0]), FadeIn(dit, shift=0.2 * RIGHT), FadeIn(dit_lab), run_time=0.7)
        self.play(FadeIn(kc, scale=0.6), LaggedStart(*[Create(f) for f in fan], lag_ratio=0.05), FadeIn(k_lab),
                  run_time=1.0)
        for i, sub in zip(range(2, 6), subs[1:]):
            self.play(GrowArrow(arrows[i - 1]), FadeIn(pipe[i], shift=0.2 * RIGHT), FadeIn(sub), run_time=0.45)
        self.play(LaggedStart(*[b.animate.set_fill(ACCENT, 0.7) for b in blocks], lag_ratio=0.08),
                  *self.cap("One pass per frame: frame 0's latent and the index k in, frame k out. "
                            "130.7 M parameters."), run_time=1.0)
        self.play(blocks.animate.set_fill(INK, 0.12), run_time=0.4)

        # one batch: K = 8 frames per clip
        sp = 0.34
        x0 = -5.3
        ticks = VGroup(*[Line(_p(x0 + i * sp, -1.25), _p(x0 + i * sp, -0.95)).set_stroke(MUTED, 2) for i in range(32)])
        bands = VGroup(*[Rectangle(width=4 * sp, height=0.62).set_fill(PANEL, 0.9 if b % 2 == 0 else 0.45)
                         .set_stroke(width=0).move_to(_p(x0 + (4 * b + 1.5) * sp, -1.1)) for b in range(8)])
        f0 = Dot(_p(x0 - 0.5, -1.1), radius=0.08, color=ACCENT)
        f0_lab = small("frame 0", size=15, color=ACCENT).next_to(f0, UP, buff=0.12)
        n1 = small("1", size=15).next_to(ticks[0], DOWN, buff=0.1)
        n32 = small("32", size=15).next_to(ticks[31], DOWN, buff=0.1)
        clip_lab = small("one 4 s clip: 32 frames at 8 fps", size=18, color=INK).next_to(bands, UP, buff=0.12)
        clip_lab.align_to(bands, LEFT)
        rr = np.random.default_rng(11)
        picks = [4 * b + int(rr.integers(0, 4)) for b in range(8)]
        pick_dots = VGroup(*[Dot(ticks[p].get_top() + 0.14 * UP, radius=0.07, color=ACCENT) for p in picks])
        pix_idx = [2 * g + int(rr.integers(0, 2)) for g in range(4)]
        rings = VGroup(*[Circle(radius=0.13).set_stroke(PIXEL, 2.5).move_to(pick_dots[i]) for i in pix_idx])
        b_lab = small("K = 8 frames per clip (one per block of 4)  ·  4 of them decoded for the pixel loss", size=18)
        b_lab.move_to(_p(0, -1.85))

        self.play(FadeIn(bands), Create(ticks, lag_ratio=0.03), FadeIn(f0), FadeIn(f0_lab), FadeIn(n1), FadeIn(n32),
                  FadeIn(clip_lab), run_time=1.0)
        self.play(LaggedStart(*[FadeIn(d, shift=0.15 * DOWN) for d in pick_dots], lag_ratio=0.1), run_time=1.0)
        self.play(LaggedStart(*[Create(r) for r in rings], lag_ratio=0.15), FadeIn(b_lab),
                  *self.cap("Each step: 12 clips per GPU × 8 frames, every frame its own row through the network."),
                  run_time=0.9)
        self.wait(2.0)


# ================================================================================================ TrajectoryMatrix
class TrajectoryMatrix(Captioned, Scene):
    """The four FrameNet-PF losses with their weights, then the pairwise-angle trajectory term."""

    def construct(self):
        ttl = title_mob("FrameNet-PF: four losses")
        self.play(FadeIn(ttl, shift=0.15 * DOWN), run_time=0.8)

        specs = [
            (PIXEL, "pixel", r"(\ell_1 + \mathrm{LPIPS})\big(D(\hat z_k),\,x_k\big)", "(ℓ1 + LPIPS)(D(ẑ_k), x_k)", 1.0,
             "1.0"),
            (SPHERE, "latent",
             r"\mathrm{SmoothL1}_{0.1}(\hat z_k, z_k) + \big\langle 1 - \cos(\hat z_k, z_k)\big\rangle_{\text{tokens}}",
             "SmoothL1_0.1(ẑ_k, z_k) + mean_tokens(1 − cos(ẑ_k, z_k))", 0.1, "0.1"),
            (MOTION, "trajectory",
             r"\frac{\big\langle(\hat A_{ij} - A_{ij})^2\big\rangle_{i<j}}{\big\langle A_{ij}\big\rangle_{i<j}^{2}}",
             "mean_i<j (Â_ij − A_ij)² / (mean_i<j A_ij)²", 0.6, "0.6"),
            (NOISE, "consistency",
             r"\big\langle\|e_j - e_{j-1}\|^2\big\rangle_j, \quad e = s_k(\hat y - y)/\bar s",
             "mean_j ‖e_j − e_(j−1)‖²,  e = s_k(ŷ − y)/s̄", 0.001, "0.001"),
        ]
        ys = [2.05, 0.95, -0.25, -1.4]
        w_head = small("weight", size=17).move_to(_p(4.9, 2.8))
        rows_g, bars = VGroup(), VGroup()
        for (col, name, tex, plain, w, wstr), yy in zip(specs, ys):
            nm = txt(name, size=24, color=col, bold=True).move_to(_p(-5.6, yy))
            e = fit(eq(tex, plain, size=30), w=7.0)
            e.move_to(_p(-0.35, yy))
            bar = Rectangle(width=max(2.3 * w, 0.04), height=0.3).set_fill(col, 0.85).set_stroke(width=0)
            bar.move_to(_p(3.75, yy), aligned_edge=LEFT)
            wt = txt(wstr, size=22, color=col).next_to(_p(3.75 + 2.3, yy), RIGHT, buff=0.15)
            rows_g.add(VGroup(nm, e, wt))
            bars.add(bar)
        self.play(FadeIn(w_head), run_time=0.3)
        for rg, bar in zip(rows_g, bars):
            self.play(FadeIn(rg, shift=0.15 * RIGHT), GrowFromEdge(bar, LEFT), run_time=0.6)
        tot = eq(r"\mathcal{L} = 1.0\,\mathcal{L}_{\text{pix}} + 0.1\,\mathcal{L}_{\text{lat}}"
                 r" + 0.6\,\mathcal{L}_{\text{traj}} + 0.001\,\mathcal{L}_{\text{cons}}",
                 plain="L = 1.0·L_pix + 0.1·L_lat + 0.6·L_traj + 0.001·L_cons", size=36)
        tot.move_to(_p(0, -2.65))
        tot_box = card(tot, ACCENT, buff=0.2, fill=0.06)
        self.play(Write(tot), Create(tot_box),
                  *self.cap("Pixel-led: the decoded frame must look right; latent, trajectory and consistency "
                            "keep it honest."), run_time=1.3)
        self.wait(1.2)

        # ---------------- the trajectory term
        self.play(FadeOut(VGroup(w_head, rows_g, bars, tot, tot_box)), *self.uncap(), run_time=0.7)
        ttl2 = title_mob("Trajectory loss: match every pairwise angle")
        self.play(ReplacementTransform(ttl, ttl2), run_time=0.6)

        ks = np.arange(1, 9)
        r = 0.07 * ks                                    # radians from frame 0 (identical for real and predicted)
        phi = np.deg2rad(36 + 6 * ks)                    # real direction of frame k in the tangent plane
        psi = phi + np.deg2rad(28 * np.sin(1.7 * ks))    # predicted: same distance, wrong direction

        def pts3(ang):
            P = [np.array([0.0, 0.0, 1.0])]
            for rr_, a in zip(r, ang):
                P.append(np.array([np.sin(rr_) * np.cos(a), np.sin(rr_) * np.sin(a), np.cos(rr_)]))
            return np.array(P)

        def angles(P):
            return np.arccos(np.clip(P @ P.T, -1.0, 1.0))

        A, Ah = angles(pts3(phi)), angles(pts3(psi))
        Dm = np.abs(Ah - A)
        vmax = max(A.max(), Ah.max())

        # left: the two paths in the tangent plane
        Os = _p(-5.55, -2.05)
        scl = 3.0 / r[-1]
        real_p = [Os] + [Os + scl * rr_ * np.array([np.cos(a), np.sin(a), 0.0]) for rr_, a in zip(r, phi)]
        pred_p = [Os] + [Os + scl * rr_ * np.array([np.cos(a), np.sin(a), 0.0]) for rr_, a in zip(r, psi)]
        real_line = VMobject().set_points_smoothly(real_p).set_stroke(SPHERE, 3)
        pred_line = VMobject().set_points_smoothly(pred_p).set_stroke(ACCENT, 3)
        real_d = VGroup(*[Dot(p, radius=0.06, color=SPHERE) for p in real_p[1:]])
        pred_d = VGroup(*[Dot(p, radius=0.06, color=ACCENT) for p in pred_p[1:]])
        os_dot = Dot(Os, radius=0.08, color=INK)
        os_lab = eq("z_0", size=26).next_to(Os, DOWN, buff=0.1)
        rings = VGroup(*[DashedVMobject(Arc(radius=scl * r[k], start_angle=-0.05, angle=PI / 2 + 0.35, arc_center=Os)
                                        .set_stroke(MUTED, 1.4, 0.7), num_dashes=22) for k in (3, 7)])
        leg = VGroup(row(Dot(radius=0.06, color=SPHERE), small("real", size=17, color=SPHERE)),
                     row(Dot(radius=0.06, color=ACCENT), small("predicted", size=17, color=ACCENT))
                     ).arrange(DOWN, aligned_edge=LEFT, buff=0.1).move_to(_p(-3.6, 2.55))
        ring_lab = small("same distance\nfrom frame 0", size=16).move_to(_p(-3.2, -2.75))

        self.play(FadeIn(os_dot), FadeIn(os_lab), FadeIn(leg), run_time=0.5)
        self.play(Create(real_line), LaggedStart(*[FadeIn(d, scale=0.5) for d in real_d], lag_ratio=0.1),
                  run_time=1.0)
        self.play(Create(pred_line), LaggedStart(*[FadeIn(d, scale=0.5) for d in pred_d], lag_ratio=0.1),
                  Create(rings), FadeIn(ring_lab),
                  *self.cap("Same distance from frame 0 at every frame, yet the predicted path heads the wrong way."),
                  run_time=1.2)

        # right: A (real), A-hat (predicted), |A-hat - A|
        cell = 0.26
        mats = [heat_cells(A, vmax, SPHERE, cell), heat_cells(Ah, vmax, ACCENT, cell),
                heat_cells(Dm, Dm.max(), WARN, cell)]
        for m, cx in zip(mats, (-0.95, 2.1, 5.15)):
            m.move_to(_p(cx, 0.55))
        heads = [row(eq("A", size=30, color=SPHERE), small("real", size=17)),
                 row(eq(r"\hat A", plain="Â", size=30, color=ACCENT), small("predicted", size=17)),
                 row(eq(r"|\hat A - A|", plain="|Â − A|", size=30, color=WARN), small("difference", size=17))]
        for hd, m in zip(heads, mats):
            hd.next_to(m, UP, buff=0.2)
        idx_lab = fit(small("frames 0, k₁ … k₈: 9 × 9 angles", size=16), w=2.3)
        idx_lab.rotate(PI / 2)
        idx_lab.next_to(mats[0], LEFT, buff=0.12)

        self.play(FadeIn(heads[0]), FadeIn(idx_lab), LaggedStart(*[FadeIn(c, scale=0.6) for c in mats[0]],
                                                                 lag_ratio=0.012), run_time=1.3)
        row0 = Rectangle(width=9 * cell, height=cell).set_fill(opacity=0).set_stroke(ACCENT, 3)
        row0.move_to(VGroup(*mats[0][0:9]).get_center())
        sup = VGroup(*[Square(side_length=cell).set_fill(opacity=0).set_stroke(MOTION, 2.5)
                       .move_to(mats[0][i * 9 + i + 1]) for i in range(8)])
        r0_lab = small("row 0: distance from frame 0", size=16, color=ACCENT)
        st_lab = small("next to the diagonal: the steps", size=16, color=MOTION)
        VGroup(r0_lab, st_lab).arrange(DOWN, aligned_edge=LEFT, buff=0.08).next_to(mats[0], DOWN, buff=0.2)
        self.play(Create(row0), FadeIn(r0_lab), run_time=0.6)
        self.play(Create(sup), FadeIn(st_lab), run_time=0.6)
        self.play(FadeIn(heads[1]), LaggedStart(*[FadeIn(c, scale=0.6) for c in mats[1]], lag_ratio=0.012),
                  run_time=1.2)

        ca, cp = mats[0].copy(), mats[1].copy()
        self.play(ca.animate.move_to(mats[2]).set_opacity(0), cp.animate.move_to(mats[2]).set_opacity(0),
                  FadeIn(heads[2]), FadeIn(mats[2], lag_ratio=0.01), run_time=1.4)
        self.remove(ca, cp)
        row0d = row0.copy().move_to(VGroup(*mats[2][0:9]).get_center()).set_stroke(MOTION, 3)
        d1_lab = small("row 0 ≈ 0: the right distance", size=16, color=MOTION)
        d2_lab = small("everything else ≠ 0: the wrong direction", size=16, color=WARN)
        VGroup(d1_lab, d2_lab).arrange(DOWN, aligned_edge=RIGHT, buff=0.08).next_to(mats[2], DOWN, buff=0.2).align_to(mats[2], RIGHT)
        self.play(Create(row0d), FadeIn(d1_lab), run_time=0.6)
        self.play(FadeIn(d2_lab),
                  *self.cap("Matching distances from frame 0 is not enough: the pairwise angles also pin down "
                            "direction."), run_time=0.6)

        # step direction: one real step vs one predicted step
        j = 4  # step frame 4 -> 5: about 40 degrees apart in this example
        sr = _unit(real_p[j + 1] - real_p[j])
        sh = _unit(pred_p[j + 1] - pred_p[j])
        base = _p(-4.6, -3.0)
        ar_r = Arrow(base, base + 0.95 * sr, buff=0, stroke_width=4, tip_length=0.15, color=SPHERE)
        ar_h = Arrow(base, base + 0.95 * sh, buff=0, stroke_width=4, tip_length=0.15, color=ACCENT)
        a_r, a_h = np.arctan2(sr[1], sr[0]), np.arctan2(sh[1], sh[0])
        wedge = Arc(radius=0.38, start_angle=min(a_r, a_h), angle=abs(a_h - a_r), arc_center=base)
        wedge.set_stroke(INK, 2)
        cos_eq = eq(r"\text{step direction: } \cos\angle\big(\Delta\hat y_j,\ \Delta y_j\big)",
                    plain="step direction: cos∠(Δŷ_j, Δy_j)", size=30)
        cos_eq.move_to(_p(1.4, -2.3))
        cos_note = small("logged every eval; the pairwise term is what trains it", size=16)
        cos_note.next_to(cos_eq, DOWN, buff=0.1)
        self.play(GrowArrow(ar_r), GrowArrow(ar_h), Create(wedge), Write(cos_eq), run_time=1.2)
        self.play(FadeIn(cos_note), Indicate(wedge, color=ACCENT),
                  *self.cap("Right distance from frame 0, and every step pointing the same way as the real one."),
                  run_time=0.9)
        self.wait(1.8)


# ================================================================================================ Journey
class Journey(Captioned, Scene):
    """Timeline of the project (extra)."""

    def construct(self):
        ttl = title_mob("How we got here")
        self.play(FadeIn(ttl, shift=0.15 * DOWN), run_time=0.8)

        xs = [-5.4, -2.7, 0.0, 2.7, 5.4]
        yl = 0.15
        line = Line(_p(-6.4, yl), _p(6.4, yl)).set_stroke(GRID, 4)
        stages = [
            ("AI-generated\nvideo probes", "generated clips → encoder:\neach clip a path on the sphere;\nhow far vs which way", MUTED),
            ("FrameNet\nUCF-101 HorseRiding", "deterministic regression\n→ the average future\n(the haze)", SPHERE),
            ("FrameFlow\nUCF-101", "flow matching, x-prediction,\nσ = 0.5 → samples collapse\nto the mean", NOISE),
            ("Animal Kingdom\nFrameNet-ST / FrameFlow-ST", "309 M space-time transformer,\nall 32 frames jointly,\n15k training 4 s samples", MOTION),
            ("FrameNet-PF", "per-frame DiT + fine-tuned\ndecoder; pixel, latent and\ntrajectory losses", ACCENT),
        ]
        dots, names, notes = VGroup(), VGroup(), VGroup()
        for i, (x, (nm, nt, col)) in enumerate(zip(xs, stages)):
            d = VGroup(Circle(radius=0.2).set_fill(BG, 1).set_stroke(col, 3), Circle(radius=0.09).set_fill(col, 1)
                       .set_stroke(width=0)).move_to(_p(x, yl))
            name = fit(txt(nm, size=21, color=col, bold=True), w=2.55)
            note = fit(small(nt, size=16), w=2.55)
            if i % 2 == 0:
                name.next_to(d, UP, buff=0.35)
                note.next_to(name, UP, buff=0.18)
            else:
                name.next_to(d, DOWN, buff=0.35)
                note.next_to(name, DOWN, buff=0.18)
            dots.add(d)
            names.add(name)
            notes.add(note)

        self.play(Create(line), run_time=0.9)
        cursor = Dot(_p(-6.4, yl), radius=0.07, color=INK)
        self.add(cursor)
        for i in range(5):
            self.play(cursor.animate.move_to(dots[i]), run_time=0.6)
            self.play(FadeIn(dots[i], scale=0.5), FadeIn(names[i], shift=0.1 * (UP if i % 2 == 0 else DOWN)),
                      FadeIn(notes[i]), run_time=0.8)
            self.wait(1.3)
        self.remove(cursor)
        glow = Circle(radius=0.36).set_stroke(ACCENT, 3).move_to(dots[4])
        now = small("now", size=18, color=ACCENT).next_to(glow, DOWN, buff=0.12)
        self.play(Create(glow), FadeIn(now), Indicate(names[4], color=ACCENT),
                  *self.cap("Each step kept the SE2 sphere and changed what the model predicts, and how."),
                  run_time=1.0)
        self.wait(2.0)
