"""SE2 encode -> decode of a mel image, and a latent fit (the handover's P2 recipe, se3d/probes/p2_free_latent.py):
optimise a free latent u, z = spherify(u), so that the FROZEN decoder D(z, null, angle 0) matches the input image.
Loss LPIPS(vgg) + L1, Adam lr 1e-2 on u, init u = E(x), --steps steps. Only the latent changes; no weights.
Runs for the released SE2 ("base") and the audio-fine-tuned SE2 (text25c_20k EMA) on the first held-out
test clip of each of the 25 classes. Writes <out>/metrics.json and wav/ (true mel, recon, fit; all vocoded).
With --models name=ckpt,... any set of SE2 checkpoints can be compared ('base' = released SE2), and --per_class
picks more test clips per class (sbatch_events15.sh uses data15, 2 per class, base/frozen/trained).

metrics.json per model: recon_db / fit_db = mean |log-mel error| in dB per clip (DB = 20/ln 10),
angle_deg = angle between the fitted latent and E(x) on the sphere, curve = mean fit error every 50 steps.
Usage: python scripts/latent_fit.py --steps 1000 --out runs/latent_fit   (see sbatch_latent_fit.sh, sbatch_events15.sh)"""
import argparse, json, os, os.path as osp, sys

import numpy as np, soundfile as sf, torch

sys.path.insert(0, osp.dirname(__file__))
from audiomel import FRAMES, SR, DB, LO, to_img, from_img  # noqa
from textse2 import build, load_run, ROOT  # noqa
from evaluate import load_vocoder  # noqa
sys.path.insert(0, "/fs/gamma-projects/audio/kajayaku/sphere_encoder_2/sphere2-test")
from sphere.lpips import LPIPS  # noqa


def main():
    """Encode/decode and latent-fit the selected test clips with each requested SE2; write wavs and metrics.json."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"{ROOT}/runs/latent_fit")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--batch", type=int, default=5)
    ap.add_argument("--ft_ckpt", default=f"{ROOT}/runs/text25c_20k/ckpt_last.pt")
    ap.add_argument("--data", default=f"{ROOT}/data25")
    ap.add_argument("--models", default="", help="name=ckpt,... ('base' = released SE2); default base + finetuned=--ft_ckpt")
    ap.add_argument("--per_class", type=int, default=1)
    a = ap.parse_args()
    dev = torch.device("cuda")
    os.makedirs(osp.join(a.out, "wav"), exist_ok=True)
    meta = json.load(open(f"{a.data}/meta.json")); hi = meta["hi"]
    mels = torch.load(f"{a.data}/mels.pt").float()
    clips = meta["clips"]
    ts = [i for i, c in enumerate(clips) if c["split"] == "test"]
    pick = []
    for i in ts:  # first test clip of each class (the same clips as the comparison page's real recordings)
        if [clips[j]["cls"] for j in pick].count(clips[i]["cls"]) < a.per_class:
            pick.append(i)
    tm = mels[pick][..., :FRAMES].clamp(LO, hi).to(dev)  # target mels [n, 80, 768], clamped to the image range
    x01 = to_img(tm, hi)  # [n, 3, 256, 256] in [0, 1]
    lp = LPIPS(ckpt_pth=f"{ROOT}/workspace/pretrained/lpips").to(dev).eval()
    voc = load_vocoder(dev)

    def vocode(m):
        """mel [80, T] (natural log) -> numpy waveform in [-1, 1] at 22.05 kHz via BigVGAN."""
        with torch.inference_mode():
            return voc(m[None]).squeeze().clamp(-1, 1).float().cpu().numpy()

    res = {"clips": [{"id": clips[i]["id"], "cls": clips[i]["cls"]} for i in pick], "steps": a.steps, "lr": a.lr,
           "recipe": "LPIPS(vgg) + L1, Adam on u, z = spherify(u), init E(x), decoder at angle 0 with the null class"}
    # file tag per clip: class name, plus _0, _1, ... when several clips per class are fitted
    tag = [f"{clips[i]['cls']}" + (f"_{[clips[j]['cls'] for j in pick[:k]].count(clips[i]['cls'])}" if a.per_class > 1 else "")
           for k, i in enumerate(pick)]
    res["tags"] = tag
    for k, i in enumerate(pick):
        sf.write(osp.join(a.out, "wav", f"true_{tag[k]}.wav"), vocode(tm[k]), SR, subtype="PCM_16")

    models = dict(x.split("=", 1) for x in a.models.split(",")) if a.models else {"base": "base", "finetuned": a.ft_ckpt}
    for name, ck in models.items():
        if ck == "base":
            m, _ = build(for_train=False, load_released=True); m = m.to(dev).eval()
        else:
            m, _ = load_run(ck, use_ema=True, device=dev)
        m.requires_grad_(False)
        g1 = m.g1
        null = m.tc.null.detach()[None, None]  # learned "no caption" conditioning vector, [1, 1, D]

        def dec(z):
            """Frozen SE2 decoder: latent z [B, 256, 384] (on the sphere) -> image [B, 3, 256, 256] roughly in [0, 1].
            Uses the null class / null caption and noise angle 0 (clean decode)."""
            B = z.shape[0]
            y = torch.full((B,), g1.num_classes, dtype=torch.long, device=dev)  # class id num_classes = null class
            with torch.autocast("cuda", dtype=torch.bfloat16):
                x = g1.decoder(z, y, alpha=g1._dec_angle(B, 0.0, dev), cond_embed=null.expand(B, -1, -1).to(torch.bfloat16))
            return x.float() * 0.5 + 0.5  # unclamped so gradients pass

        with torch.no_grad():
            y = torch.full((len(x01),), g1.num_classes, dtype=torch.long, device=dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z0 = g1.f(g1.encoder(x01 * 2 - 1, y).float())  # encoder takes [-1, 1]; f = spherify (project to sphere)
            # plain encode -> decode reconstruction, in mini-batches
            rec = torch.cat([dec(z0[s:s + a.batch]).clamp(0, 1) for s in range(0, len(x01), a.batch)])
        fits, curves, angles = [], [], []
        for s in range(0, len(x01), a.batch):
            xb = x01[s:s + a.batch]
            u = z0[s:s + a.batch].clone().requires_grad_(True)  # free latent, initialised at E(x); z = f(u)
            opt = torch.optim.Adam([u], lr=a.lr)
            curve = []
            for st in range(a.steps + 1):
                xh = dec(g1.f(u))
                if st % 50 == 0 or st == a.steps:  # log mean mel error (dB) every 50 steps
                    with torch.no_grad():
                        mm = from_img(xh.clamp(0, 1), hi)
                        curve.append([st, float((DB * (mm - tm[s:s + a.batch]).abs()).mean())])
                if st == a.steps:
                    break
                loss = lp(xh * 2 - 1, xb * 2 - 1).mean() + (xh - xb).abs().mean()  # LPIPS on [-1, 1] + pixel L1
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            with torch.no_grad():
                zf = g1.f(u.detach())
                fits.append(dec(zf).clamp(0, 1))
                # how far the fit moved from the encoder's latent: angle (deg) between the flattened latents
                cos = (zf.flatten(1) * z0[s:s + a.batch].flatten(1)).sum(1) / (zf.flatten(1).norm(dim=1) * z0[s:s + a.batch].flatten(1).norm(dim=1))
                angles += torch.rad2deg(torch.acos(cos.clamp(-1, 1))).tolist()
            curves.append(curve)
            print(name, "batch", s, "mel dB", curve[0][1], "->", curve[-1][1], flush=True)
        fit = torch.cat(fits)
        rm, fm = from_img(rec, hi), from_img(fit, hi)
        # per-clip mean absolute log-mel error converted to dB
        e_rec = (DB * (rm - tm).abs().mean((1, 2))).tolist(); e_fit = (DB * (fm - tm).abs().mean((1, 2))).tolist()
        res[name] = {"recon_db": e_rec, "fit_db": e_fit, "angle_deg": angles,
                     "recon_db_mean": float(np.mean(e_rec)), "fit_db_mean": float(np.mean(e_fit)),
                     "angle_deg_mean": float(np.mean(angles)),
                     "curve": [[curves[0][t][0], float(np.mean([c[t][1] for c in curves]))] for t in range(len(curves[0]))]}
        for k, i in enumerate(pick):
            c = tag[k]
            sf.write(osp.join(a.out, "wav", f"{name}_recon_{c}.wav"), vocode(rm[k]), SR, subtype="PCM_16")
            sf.write(osp.join(a.out, "wav", f"{name}_fit_{c}.wav"), vocode(fm[k]), SR, subtype="PCM_16")
        print(name, "recon", res[name]["recon_db_mean"], "fit", res[name]["fit_db_mean"], "angle", res[name]["angle_deg_mean"], flush=True)
        json.dump(res, open(osp.join(a.out, "metrics.json"), "w"), indent=1)  # rewritten after each model
        del m, g1; torch.cuda.empty_cache()
    print("FIT_DONE", flush=True)


if __name__ == "__main__":
    main()
