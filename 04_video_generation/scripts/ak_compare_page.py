import argparse
import json
import os.path as osp

p = argparse.ArgumentParser()
p.add_argument("--media", required=True)
p.add_argument("--step", type=int, required=True)
p.add_argument("--old", type=int, required=True)
p.add_argument("--train_clips", type=int, default=15222)
p.add_argument("--clips_per_step", type=int, default=96)
p.add_argument("--out", default="")
a = p.parse_args()
step, old = a.step, a.old
out_path = a.out or osp.join(osp.dirname(osp.abspath(a.media)), "results.html")
mean = lambda xs: sum(xs) / len(xs)
K = ("lpips", "freeze_lpips", "truth_lpips", "geo_err", "dir_deg", "motion_ratio")


def stats(rs):
    ws = [w for r in rs for w in r["windows"]]
    return {k: mean([w[k] for w in ws]) for k in K}, ws


def sec(split, label, blurb):
    idx = json.load(open(osp.join(a.media, split, "index.json")))
    new = sorted([r for r in idx["renders"] if r["step"] == step], key=lambda r: r["split"])
    prev = {r["split"]: r for r in idx["renders"] if r["step"] == old}
    S, ws = stats(new)
    P, _ = stats(prev.values())
    out = [f'<section class="split" id="{split}"><div class="sh"><h2>{label}</h2><p>{blurb}</p></div>', '<div class="tiles">',
           f'<div class="t"><span class="l">LPIPS (lower is better)</span><span class="b">{S["lpips"]:.3f}</span><span class="s">step {old:,}: {P["lpips"]:.3f} · freeze {S["freeze_lpips"]:.3f}</span></div>',
           f'<div class="t"><span class="l">Error to real frame</span><span class="b">{S["geo_err"]:.1f}°</span><span class="s">step {old:,}: {P["geo_err"]:.1f}°</span></div>',
           f'<div class="t"><span class="l">Direction (90° = guessing)</span><span class="b">{S["dir_deg"]:.1f}°</span><span class="s">step {old:,}: {P["dir_deg"]:.1f}° · lower is better</span></div>',
           f'<div class="t"><span class="l">Motion vs real</span><span class="b">{S["motion_ratio"]:.2f}×</span><span class="s">step {old:,}: {P["motion_ratio"]:.2f}× · 1.00× is ideal</span></div>', '</div>']
    for r in new:
        o = prev[r["split"]]
        out.append(f'<figure><video src="{r["file"]}" controls loop muted autoplay playsinline></video>'
                   f'<figcaption>Step {step:,}. Rows, top to bottom: real video · real clip passed through the decoder (best possible) · generated from frame 0 only.</figcaption></figure>')
        out.append(f'<details class="cmp"><summary>Same clips at step {old:,}</summary><figure><video src="{o["file"]}" controls loop muted playsinline preload="none"></video>'
                   f'<figcaption>Step {old:,}, same rows.</figcaption></figure></details>')
        out.append(f'<div class="tw"><table><thead><tr><th>Clip</th><th>LPIPS</th><th>LPIPS at {old // 1000}k</th><th>Freeze</th><th>Decoded real</th><th>Error</th><th>Direction</th><th>Motion</th></tr></thead><tbody>')
        for i, (w, v) in enumerate(zip(r["windows"], o["windows"]), 1):
            assert w["video_id"] == v["video_id"]
            win = "win" if w["lpips"] < w["freeze_lpips"] else ""
            out.append(f'<tr><td>{i}. {w["video_id"]}</td><td class="{win}">{w["lpips"]:.3f}</td><td class="old">{v["lpips"]:.3f}</td><td>{w["freeze_lpips"]:.3f}</td><td>{w["truth_lpips"]:.3f}</td>'
                       f'<td>{w["geo_err"]:.1f}°</td><td>{w["dir_deg"]:.1f}°</td><td>{w["motion_ratio"]:.2f}×</td></tr>')
        out.append('</tbody></table></div>')
    out.append('</section>')
    return "\n".join(out), S, P, len(ws)


seen = round(step * a.clips_per_step / a.train_clips, -1)
tr, St, Pt, nt = sec("train", "Training clips", f"Random clips from the {a.train_clips:,} the model trains on (no scene cuts). By step {step:,} it has seen each one roughly {seen:,.0f} times ({a.clips_per_step} clips per step).")
te, Se, Pe, ne = sec("test", "Test clips", "Random clips from the test split. The model has never seen them, not even during validation.")
chg = (f'<p>What changed from step {old:,} to {step:,}, averaged over these clips: LPIPS {Pt["lpips"]:.3f} to {St["lpips"]:.3f} on training clips and {Pe["lpips"]:.3f} to {Se["lpips"]:.3f} on test clips; '
       f'direction {Pt["dir_deg"]:.1f}° to {St["dir_deg"]:.1f}° (train) and {Pe["dir_deg"]:.1f}° to {Se["dir_deg"]:.1f}° (test). This is a small sample, so read these as a sanity check; the validation curve is the reliable trend.</p>')
html = open(osp.join(osp.dirname(osp.abspath(__file__)), "ak_compare_page.html")).read()
html = html.replace("{{STEP}}", f"{step:,}").replace("{{OLD}}", f"{old:,}").replace("{{TRAIN}}", tr).replace("{{TEST}}", te)
html = html.replace("{{CHANGE}}", chg).replace("{{NT}}", str(nt)).replace("{{NE}}", str(ne))
open(out_path, "w").write(html)
print("ok", out_path, nt, ne)
