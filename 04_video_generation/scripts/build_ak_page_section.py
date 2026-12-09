"""Turn scripts/eval_ak_test.py's results JSON into a standalone HTML fragment (one <section>, scoped styles): metrics
table with 95% CIs, pass/fail vs the goal criteria, paired FrameFlow - FrameNet differences, per-horizon charts and the
side-by-side videos. Paths to charts/videos stay relative to the JSON's directory, so the fragment is written next to it.
It does not edit or publish any page.

Criteria (each model unless noted):
  C1 rollouts move                 decoded pixel-motion ratio vs real > 0.5
  C2 predicted motion within 20%   latent motion ratio angle(z0, z^_k) / angle(z0, z_k) (sums over k) in [0.8, 1.2]
                                   (per-horizon range and share of horizons inside the band shown alongside)
  C3 FrameFlow best-of-N < FrameNet latent geodesic error (FrameFlow only; paired 95% CI shown)
  C4 flicker no worse than truth   decoded pixel flicker <= decoded truth's
  C5 LPIPS better than freeze      decoded LPIPS < freeze LPIPS (paired 95% CI shown)

  python 04_video_generation/scripts/build_ak_page_section.py                                     # ak_final/results_test.json -> ak_final/section.html
  python 04_video_generation/scripts/build_ak_page_section.py --results .../smoke_val/results_val.json
"""
import argparse
import re
import html
import json
import os.path as osp

REPO = osp.dirname(osp.dirname(osp.dirname(osp.abspath(__file__))))  # repository root: sphere/, workspace/, _setup/ (repo-relative paths resolve here)
FINAL = osp.join(REPO, "_setup/ucf/paper/review/ak_final")
p = argparse.ArgumentParser()
p.add_argument("--results", default=osp.join(FINAL, "results_test.json"))
p.add_argument("--out", default="", help="default: section.html next to --results")
args = p.parse_args()
R = json.load(open(args.results))
S = R["samples"]
D, L, PW = R["decoded"], R["latent"], R["paired"]
e = html.escape


def f(v, d=3):
    return "n/a" if v is None else f"{v:.{d}f}"


def ci(blk, d=3):
    if blk is None:
        return "n/a"
    return f"{f(blk['mean'], d)} <span class=ci>[{f(blk['ci'][0], d)}, {f(blk['ci'][1], d)}]</span>"


def pd(key, d=3):
    b = PW.get(key)
    if b is None:
        return "n/a"
    return (f"{b['mean_diff']:+.{d}f} <span class=ci>[{b['ci'][0]:+.{d}f}, {b['ci'][1]:+.{d}f}]</span>")


# ---------------------------------------------------------------- criteria
crit = []


def add(name, model, ok, value, detail=""):
    crit.append((name, model, bool(ok), value, detail))


for m, lab in (("framenet", "FrameNet"), ("frameflow", "FrameFlow")):
    r = D[m]["pix_move_ratio"]
    add("C1 rollouts move (pixel-motion ratio &gt; 0.5)", lab, r["mean"] > 0.5, ci(r))
for m, lab in (("framenet", "FrameNet"), ("frameflow", "FrameFlow")):
    lr = L[m]["move_ratio"]
    add("C2 predicted motion within 20% of real (latent)", lab, abs(lr["mean"] - 1) <= 0.2, ci(lr),
        f"per-k {f(L[m]['move_ratio_k_min'], 2)}&ndash;{f(L[m]['move_ratio_k_max'], 2)}, "
        f"{100 * L[m]['move_ratio_k_frac_within_20pct']:.0f}% of horizons in band")
bo, fnE = L["frameflow"]["err_bo"], L["framenet"]["err"]
add(f"C3 FrameFlow best-of-{S} below FrameNet error", "FrameFlow", bo["mean"] < fnE["mean"],
    f"{f(bo['mean'])}&deg; vs {f(fnE['mean'])}&deg;", f"paired diff {pd(f'geo_err: frameflow_bo{S} - framenet')}&deg;")
tf = D["truth"]["pix_flicker"]["mean"]
for m, lab in (("framenet", "FrameNet"), ("frameflow", "FrameFlow")):
    v = D[m]["pix_flicker"]["mean"]
    add("C4 flicker no worse than decoded truth", lab, v <= tf, f"{f(v, 4)} vs truth {f(tf, 4)}",
        f"paired diff {pd(f'pix_flicker: {m}_single - truth' if m == 'frameflow' else 'pix_flicker: framenet - truth', 4)}")
fz = D["freeze"]["lpips"]["mean"]
for m, lab in (("framenet", "FrameNet"), ("frameflow", "FrameFlow")):
    v = D[m]["lpips"]["mean"]
    add("C5 LPIPS better than freeze", lab, v < fz, f"{f(v, 4)} vs freeze {f(fz, 4)}",
        f"paired diff {pd(f'lpips: {m}_single - freeze' if m == 'frameflow' else 'lpips: framenet - freeze', 4)}")
n_pass = sum(c[2] for c in crit)

# ---------------------------------------------------------------- tables
rows = [("Decoded truth (ceiling)", "truth"), ("Freeze (z0 repeated)", "freeze"), ("FrameNet-ST", "framenet"),
        (f"FrameFlow-ST (single, mean of {S})", "frameflow")]


def fd_cell(m):
    d = D[m]
    c = d.get("fd_dino_boot_ci") or d.get("fd_dino_s0_boot_ci")
    s = f(d["fd_dino"], 1)
    return s + (f" <span class=ci>[{c[0]:.1f}, {c[1]:.1f}]</span>" if c else "")


dec_tr = []
for lab, m in rows:
    d = D[m]
    dec_tr.append(f"<tr><th>{e(lab)}</th><td>{ci(d['lpips'], 4)}</td><td>{ci(d['psnr'], 2)}</td><td>{ci(d['ssim'], 4)}</td>"
                  f"<td>{ci(d['pix_flicker'], 4)}</td><td>{ci(d['pix_move_ratio'], 3)}</td><td>{fd_cell(m)}</td><td>{f(d['fd_dyn'], 1)}</td></tr>")
ffd = D["frameflow"]
dec_tr.append(f"<tr class=sub><th>FrameFlow best-of-{S} (oracle LPIPS)</th><td>{ci(ffd['lpips_best'], 4)}</td><td colspan=6>"
              f"LPIPS of the latent-best sample {ci(ffd['lpips_at_latent_best'], 4)}; sample 0 only (val protocol): LPIPS {ci(ffd['lpips_s0'], 4)}, "
              f"FD-DINO {f(ffd['fd_dino_s0'], 1)}</td></tr>")
dec_tr.append(f"<tr class=sub><th>Real video</th><td>&ndash;</td><td>&ndash;</td><td>&ndash;</td><td>{ci(D['real']['pix_flicker'], 4)}</td>"
              f"<td>1</td><td>{f(D['real_halves']['fd_dino'], 1)} <span class=ci>split-half floor</span></td><td>{f(D['real_halves']['fd_dyn'], 1)}</td></tr>")

lat_tr = []
for lab, m in (("Freeze", "freeze"), ("FrameNet-ST", "framenet"), ("FrameFlow-ST", "frameflow")):
    l_ = L[m]
    bo_ = ci(l_["err_bo"]) if m == "frameflow" else "&ndash;"
    sp = ci(l_["spread"]) if m == "frameflow" else "&ndash;"
    mr = (f"{ci(l_['move_ratio'])}<br><span class=ci>per-k {f(l_['move_ratio_k_min'], 2)}&ndash;{f(l_['move_ratio_k_max'], 2)}</span>"
          if m != "freeze" else "0")
    lat_tr.append(f"<tr><th>{lab}</th><td>{ci(l_['err'])}</td><td>{bo_}</td><td>{sp}</td><td>{mr}</td><td>{ci(l_['flicker'])}</td>"
                  f"<td>{f(L.get('fd_proxy', {}).get(m), 2)}</td></tr>")
lat_tr.append(f"<tr class=sub><th>Real (encoder latents)</th><td>&ndash;</td><td>&ndash;</td><td>&ndash;</td><td>1</td>"
              f"<td>{ci(L['real']['flicker'])}</td><td>{f(L.get('fd_proxy', {}).get('real_halves'), 2)} <span class=ci>split-half</span></td></tr>")

pair_tr = "".join(f"<tr><th>{e(k)}</th><td>{pd(k, 4)}</td><td>{100 * v['frac_windows_a_lower']:.0f}%</td><td>{v['p_boot_two_sided']:.4f}</td></tr>"
                  for k, v in PW.items())
crit_tr = "".join(f"<tr class={'pass' if ok else 'fail'}><td class=badge>{'PASS' if ok else 'FAIL'}</td><th>{n}</th><td>{mod}</td><td>{v}</td><td>{dt}</td></tr>"
                  for n, mod, ok, v, dt in crit)
CH = R.get("charts", {})
cap = {"lpips": "Decoded LPIPS vs real per horizon", "psnr": "Decoded PSNR per horizon", "ssim": "Decoded SSIM per horizon",
       "geo_err": "Latent geodesic error per horizon", "motion": "Latent motion angle(z0, z_k)", "motion_ratio": "Latent motion ratio (line = 1)",
       "pix_motion": "Pixel motion |x_k - x_0|", "spread": f"FrameFlow spread across {S} samples"}
charts_html = "".join(f"<figure><img src='{e(v)}' alt='{e(cap.get(k, k))}' loading=lazy><figcaption>{e(cap.get(k, k))}</figcaption></figure>"
                      for k, v in CH.items())
vids_html = "".join(
    f"<figure><video src='{e(v['file'])}' controls loop muted playsinline preload=metadata></video>"
    f"<figcaption>{e(v['video_id'])} (window {v['window']}) &middot; LPIPS FrameNet {v['lpips']['framenet']:.3f}, FrameFlow "
    + ", ".join(f"{v['lpips'][k]:.3f}" for k in sorted(v["lpips"]) if k.startswith("frameflow")) + "</figcaption></figure>"
    for v in R.get("videos", []))
mods = R["models"]
banner = "" if R["split"] == "test" and not R.get("smoke") else (
    f"<p class=banner>SMOKE / CHECK RUN on the {e(R['split'])} split ({R['windows']} windows). These are not test results.</p>")
vp = R.get("val_protocol", {}).get("consistency")
vp_html = ("<p class=note>Cross-check against <code>train_ak.evaluate()</code> run on the same windows: LPIPS differences "
           + ", ".join(f"{e(k)} {v:+.1e}" for k, v in vp.items()) + ".</p>") if vp else ""
sel = "; ".join(f"{lab}: <code>{e(osp.relpath(mods[m]['path'], REPO))}</code> (step {mods[m]['step']}, "
                f"val LPIPS {f((mods[m].get('val_metrics') or {}).get('lpips'), 4)})" for m, lab in (("framenet", "FrameNet"), ("frameflow", "FrameFlow")))

CSS = """
#ak-final{--bg:#fcfcfb;--ink:#0b0b0b;--ink2:#52514e;--line:#e4e3df;--pass:#0b7a3e;--passbg:#e3f4ea;--fail:#b42318;--failbg:#fde7e5;--warnbg:#fff4d6;
 background:var(--bg);color:var(--ink);font:14px/1.5 system-ui,-apple-system,Segoe UI,sans-serif;padding:16px;max-width:1200px;margin:0 auto}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]) #ak-final{--bg:#1a1a19;--ink:#f0efec;--ink2:#c3c2b7;--line:#3a3936;--pass:#5fd394;--passbg:#183325;--fail:#ff8a80;--failbg:#3a1d1b;--warnbg:#3a3215}}
:root[data-theme="dark"] #ak-final{--bg:#1a1a19;--ink:#f0efec;--ink2:#c3c2b7;--line:#3a3936;--pass:#5fd394;--passbg:#183325;--fail:#ff8a80;--failbg:#3a1d1b;--warnbg:#3a3215}
#ak-final h2{font-size:1.35em;margin:.2em 0 .4em}#ak-final h3{font-size:1.05em;margin:1.4em 0 .4em}
#ak-final p{color:var(--ink2);margin:.4em 0}#ak-final code{font-size:.9em}
#ak-final .tw{overflow-x:auto;margin:.4em 0}#ak-final table{border-collapse:collapse;font-variant-numeric:tabular-nums;width:100%}
#ak-final th,#ak-final td{padding:5px 8px;border-bottom:1px solid var(--line);text-align:right;vertical-align:top}
#ak-final th{text-align:left;font-weight:600}#ak-final thead th{color:var(--ink2);font-weight:500;font-size:.9em}
#ak-final tr.sub th,#ak-final tr.sub td{color:var(--ink2);font-size:.92em}
#ak-final .ci{color:var(--ink2);font-size:.85em;white-space:nowrap}
#ak-final .badge{font-weight:700;text-align:center;width:4.2em}
#ak-final tr.pass .badge{color:var(--pass);background:var(--passbg)}#ak-final tr.fail .badge{color:var(--fail);background:var(--failbg)}
#ak-final .banner{background:var(--warnbg);color:var(--ink);padding:8px 12px;border-radius:6px;font-weight:600}
#ak-final .grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(340px,1fr));gap:12px}
#ak-final figure{margin:0}#ak-final img{width:100%;height:auto;background:#fff;border-radius:4px}
#ak-final video{width:100%;height:auto;border-radius:4px;background:#000}
#ak-final figcaption{color:var(--ink2);font-size:.85em;margin-top:2px}
#ak-final .vids{display:grid;grid-template-columns:1fr;gap:14px}
"""

doc = f"""<section id="ak-final">
<style>{CSS}</style>
{banner}
<h2>Animal Kingdom final evaluation ({e(R['split'])}, {R['windows']} windows): FrameNet-ST vs FrameFlow-ST</h2>
<p>Both 309M models predict all 32 future frames (8 fps) jointly from frame 0 in the SE2 tangent space and are decoded by the frozen SE2
decoder. FrameFlow: x-prediction flow, source = frame 0 + 0.5&middot;noise, 25 Euler steps, {S} seeded samples per window. Checkpoints were chosen on val
before this split was scored: {sel}. Values are means over windows with 95% percentile-bootstrap CIs ({R['windows']} windows, seeded).</p>
<h3>Goal criteria: {n_pass}/{len(crit)} pass</h3>
<div class=tw><table><thead><tr><th></th><th>Criterion</th><th>Model</th><th>Value</th><th>Detail</th></tr></thead><tbody>{crit_tr}</tbody></table></div>
<h3>Decoded metrics vs the real frames (horizons 1&ndash;32)</h3>
<div class=tw><table><thead><tr><th>Method</th><th>LPIPS &darr;</th><th>PSNR &uarr;</th><th>SSIM &uarr;</th><th>Pixel flicker</th><th>Pixel-motion ratio</th>
<th>FD-DINOv3 &darr;</th><th>FD-dyn &darr;</th></tr></thead><tbody>{''.join(dec_tr)}</tbody></table></div>
<p class=note>FD over {D['frames_per_set']} frames per set; FrameFlow FD = mean over its {S} sample sets (each sample index scored separately, so best-of-N is not rewarded).</p>
<h3>Latent metrics (SE2 sphere, degrees)</h3>
<div class=tw><table><thead><tr><th>Method</th><th>Geodesic error &darr;</th><th>Best-of-{S} &darr;</th><th>Sample spread</th><th>Motion ratio (pred/real)</th>
<th>Latent flicker</th><th>Latent FD proxy &darr;</th></tr></thead><tbody>{''.join(lat_tr)}</tbody></table></div>
<p class=note>Real latent flicker {ci(L['real']['flicker'])}&deg;; real motion {ci(L['real']['move'])}&deg; (mean over k). Freeze error = real motion.</p>
<h3>Paired differences (per window, 95% bootstrap CI)</h3>
<div class=tw><table><thead><tr><th>Difference (a &minus; b)</th><th>Mean [CI]</th><th>Windows a lower</th><th>p (boot)</th></tr></thead><tbody>{pair_tr}</tbody></table></div>
{vp_html}
<h3>Per-horizon curves</h3>
<div class=grid>{charts_html}</div>
<h3>Side-by-side videos (real | decoded truth | FrameNet | 3 FrameFlow samples)</h3>
<div class=vids>{vids_html}</div>
</section>
"""
out = args.out or osp.join(osp.dirname(osp.abspath(args.results)), "section.html")
open(out, "w").write(doc)
print(f"wrote {out}: {n_pass}/{len(crit)} criteria pass")
for n, mod, ok, v, dt in crit:
    print(f"  {'PASS' if ok else 'FAIL'}  {mod:9s} {html.unescape(n)}: {html.unescape(re.sub('<[^>]+>', '', v))}")
