"""Images-that-sound: sampling-side improvements + one standard metric set, teacher and students scored identically.

Guidance modes for the canvas DiT (conditions: a = CLAP sound prompt, i = CLIP image prompt; 0 = both learned nulls):
  old:s        v = v_u + s (v_ai - v_u), v_u = the generic `null` vector (never trained here: the original eval)
  joint:s      v = v_0 + s (v_ai - v_0)                       (properly trained unconditional)
  dual:sa:si   v = v_0 + sa (v_a - v_0) + si (v_i - v_0)      (separate sound / image guidance, like the teacher)
Seam fix: re-encode/decode a window shifted by half a tile (columns 128-896) with the frozen SE2 and cross-fade it
in over +-64 px around the three tile seams.
Metrics per sample (image = grey canvas minus the last 32 px, audio = Auffusion vocoder):
  CLIP score (image vs its image prompt), CLAP score (audio vs its sound prompt),
  14-way CLIP accuracy (image prompt of the right class ranks first among the 14 classes' prompts of that kind),
  14-way CLAP accuracy (same for sound), both-correct rate (one canvas right for both senses),
  FD-CLAP / FD-CLIP: Frechet distance between the set's CLAP-audio / CLIP-image embeddings and the teacher's.
Pairs: 14 seen (painting prompt + first sound prompt) + 14 held-out (unused image prompt + unused sound prompt).
Usage: python scripts/its_eval2.py --run runs/its_distill --out runs/its_eval2/base [--teacher] [--configs joint:3,dual:3:5]
The teacher's embeddings are cached in --teacher_npz (computed when missing or with --teacher); FD needs them.
Best-of-n: per pair, the sample with the best CLIP rank + CLAP rank, chosen with the same models that score it
(an optimistic number). Writes <out>/metrics.json and, per config, one held-out sample per class (seam-fixed) to img/, wav/."""
import argparse, glob, json, os, os.path as osp, sys, time

import numpy as np, soundfile as sf, torch, torch.nn.functional as F
from PIL import Image
from scipy import linalg
from scipy.signal import resample_poly

sys.path.insert(0, osp.dirname(__file__))
from its_distill import CanvasDiT, frozen_ae, enc, dec, tiles, untile, text_models, embed_texts  # noqa
from latent_dit import shift_t  # noqa
from its_pairs import pair_list  # noqa
from its_teacher import AUF  # noqa

ROOT = "/fs/gamma-projects/audio/kajayaku/sphere_encoder_2/se2_audio_text"


def fd(a, b):
    """Frechet distance between Gaussians fitted to embedding sets a [n, d] and b [m, d] (as in FID)."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        return float("nan")  # diverged samples (NaN) would make sqrtm hang
    m1, m2 = a.mean(0), b.mean(0); s1, s2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    cs, _ = linalg.sqrtm(s1 @ s2, disp=False)
    return float(((m1 - m2) ** 2).sum() + np.trace(s1 + s2 - 2 * cs.real))


def main():
    """Score the teacher (or load its cached embeddings), then sample the student with every guidance config,
    with and without the seam fix, and write the summaries."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=f"{ROOT}/runs/its_distill")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--steps", type=int, default=50)
    # comma-separated guidance configs, each mode:scale[:scale] (see module docstring)
    ap.add_argument("--configs", default="old:3,joint:3,joint:5,dual:3:3,dual:3:5,dual:3:8,dual:5:5")
    ap.add_argument("--teacher", action="store_true", help="also score the teacher's canvases")
    ap.add_argument("--max_pairs", type=int, default=0, help="smoke test: use only the first k pairs of each split")
    ap.add_argument("--teacher_npz", default=f"{ROOT}/runs/its_eval2/teacher_scores.npz")
    a = ap.parse_args()
    dev = torch.device("cuda")
    os.makedirs(f"{a.out}/img", exist_ok=True); os.makedirs(f"{a.out}/wav", exist_ok=True)
    sys.path.insert(0, f"{ROOT}/its_repo")
    from src.models.components.auffusion_converter import Generator, denormalize_spectrogram
    voc = Generator.from_pretrained(AUF, subfolder="vocoder").to(dev).half()
    tm = text_models(dev); clap, cp, clip, vp = tm
    tr, te = pair_list()
    # prompt sets
    # seen pair per class = the "a painting ..." image prompt + the first sound prompt; held-out = the test pair
    seen_img = {p["cls"]: p["image_prompt"] for p in tr if p["image_prompt"].startswith("a painting")}
    seen_snd = {}
    for p in tr:
        seen_snd.setdefault(p["cls"], p["audio_prompt"])
    held_img = {p["cls"]: p["image_prompt"] for p in te}; held_snd = {p["cls"]: p["audio_prompt"] for p in te}
    classes = list(seen_img)
    pairs = []
    for c in classes:
        pid = next(k for k, p in enumerate(tr) if p["cls"] == c and p["image_prompt"] == seen_img[c] and p["audio_prompt"] == seen_snd[c])
        pairs.append(dict(cls=c, split="seen", pid=pid, image_prompt=seen_img[c], audio_prompt=seen_snd[c]))
    for k, p in enumerate(te):
        pairs.append(dict(cls=p["cls"], split="held_out", pid=len(tr) + k, image_prompt=p["image_prompt"], audio_prompt=p["audio_prompt"]))
    if a.max_pairs:  # first max_pairs seen pairs + first max_pairs held-out pairs
        pairs = [p for sp in ("seen", "held_out") for p in pairs if p["split"] == sp][:a.max_pairs] + \
                [p for p in pairs if p["split"] == "held_out"][:a.max_pairs]

    with torch.no_grad():
        def txt(prompts_a, prompts_i):
            return embed_texts(tm, prompts_a, prompts_i, dev)
        # cand[split] = (CLAP emb of the 14 sound prompts, CLIP emb of the 14 image prompts) of that split,
        # in `classes` order: the candidate sets for the 14-way accuracies
        cand = {}
        for split, si, ss in (("seen", seen_img, seen_snd), ("held_out", held_img, held_snd)):
            ea, ei = txt([ss[c] for c in classes], [si[c] for c in classes]); cand[split] = (ea, ei)

    @torch.no_grad()
    def vocode(canv):  # [n, 256, 1024] in [0,1] -> list of 16 kHz wavs (992/1024 of the length)
        spec3 = canv[:, None].expand(-1, 3, -1, -1).half()
        w = np.asarray(voc.inference(torch.stack([denormalize_spectrogram(s) for s in spec3])), dtype=np.float32).reshape(len(canv), -1)
        return [x[:int(len(x) * 992 / 1024)] for x in w]

    @torch.no_grad()
    def score(canv, wavs, p):
        """canv [n, 256, 1024] in [0, 1], wavs = n 16 kHz arrays, p = pair dict. Returns per-sample numpy arrays:
        clip / clap = cosine with the pair's own prompts, clip_acc / clap_acc = 1 if the right class wins among the
        14 prompts of p's split, ie [n, 512] / ae [n, 512] = normalised CLIP image / CLAP audio embeddings (for FD)."""
        im = (canv[..., :-32].clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()  # [n, 256, 992] uint8
        o = clip.get_image_features(**vp(images=[np.stack([x] * 3, -1) for x in im], return_tensors="pt").to(dev))
        ie = F.normalize(getattr(o, "pooler_output", o).float(), dim=-1)
        # 16 kHz -> 48 kHz for CLAP
        o = clap.get_audio_features(**cp(audio=[resample_poly(w, 3, 1).astype(np.float32) for w in wavs], sampling_rate=48000,
                                           return_tensors="pt").to(dev))
        ae = F.normalize(getattr(o, "pooler_output", o).float(), dim=-1)
        ea, ei = cand[p["split"]]; k = classes.index(p["cls"])
        si, sa = ie @ ei.T, ae @ ea.T  # [n, 14] cosine similarities with the 14 classes' prompts
        return dict(clip=si[:, k].cpu().numpy(), clap=sa[:, k].cpu().numpy(),
                    clip_acc=(si.argmax(1) == k).float().cpu().numpy(), clap_acc=(sa.argmax(1) == k).float().cpu().numpy(),
                    ie=ie.cpu().numpy(), ae=ae.cpu().numpy())

    def summarise(per_pair, tea_emb=None):
        """Aggregate score() outputs per split ('seen', 'held_out', 'all'): means of the scores / accuracies,
        both_acc (CLIP and CLAP both correct on the same sample), best-of-n, n, and FD to the teacher if tea_emb given."""
        out = {}
        for split in ("seen", "held_out", "all"):
            rs = [r for r in per_pair if split == "all" or r["split"] == split]
            cat = lambda k: np.concatenate([r[k] for r in rs])  # noqa
            both = np.concatenate([r["clip_acc"] * r["clap_acc"] for r in rs])
            best = []
            for r in rs:  # best-of-n by CLIP + CLAP rank (reranking with the eval models: optimistic)
                j = np.argmin(np.argsort(np.argsort(-r["clip"])) + np.argsort(np.argsort(-r["clap"])))
                best.append((r["clip"][j], r["clap"][j], r["clip_acc"][j] * r["clap_acc"][j]))
            d = dict(clip=float(cat("clip").mean()), clap=float(cat("clap").mean()), clip_acc=float(cat("clip_acc").mean()),
                     clap_acc=float(cat("clap_acc").mean()), both_acc=float(both.mean()),
                     best_of_n=dict(clip=float(np.mean([b[0] for b in best])), clap=float(np.mean([b[1] for b in best])),
                                    both_acc=float(np.mean([b[2] for b in best]))), n=int(len(both)))
            if tea_emb is not None:
                d["fd_clap_to_teacher"] = fd(cat("ae"), tea_emb[split]["ae"]); d["fd_clip_to_teacher"] = fd(cat("ie"), tea_emb[split]["ie"])
            out[split] = d
        return out

    res = {"pairs": [{k: v for k, v in p.items()} for p in pairs], "configs": {}}
    # ---------------- teacher ----------------
    tea_emb = None
    tpath = a.teacher_npz
    if a.teacher or not osp.exists(tpath):
        # score every saved teacher sample of each eval pair (its_data/pairXXX/*.png + .wav)
        per = []
        for p in pairs:
            fs = sorted(glob.glob(f"{ROOT}/its_data/pair{p['pid']:03d}/*.png"))
            canv = torch.stack([torch.from_numpy(np.asarray(Image.open(f).convert("L"), dtype=np.float32) / 255) for f in fs]).to(dev)
            wavs = [sf.read(f.replace(".png", ".wav"), dtype="float32")[0] for f in fs]
            r = {"split": p["split"]}
            for s in range(0, len(fs), 16):
                sc = score(canv[s:s + 16], wavs[s:s + 16], p)
                for k, v in sc.items():
                    r[k] = np.concatenate([r[k], v]) if k in r else v
            per.append(r); print("teacher", p["split"], p["cls"], len(fs), flush=True)
        tea_emb = {sp: {k: np.concatenate([r[k] for r in per if sp == "all" or r["split"] == sp]) for k in ("ae", "ie")}
                   for sp in ("seen", "held_out", "all")}
        os.makedirs(osp.dirname(tpath), exist_ok=True)
        np.savez(tpath, **{f"{sp}_{k}": v for sp, d in tea_emb.items() for k, v in d.items()})
        res["teacher"] = summarise(per, tea_emb)
        print("TEACHER", json.dumps(res["teacher"]), flush=True)
    else:
        z = np.load(tpath); tea_emb = {sp: {k: z[f"{sp}_{k}"] for k in ("ae", "ie")} for sp in ("seen", "held_out", "all")}

    # ---------------- student ----------------
    if a.run:
        ck = torch.load(f"{a.run}/ckpt_last.pt", map_location="cpu", weights_only=False); ra = ck["args"]
        D = torch.load(f"{ra['data']}/distill.pt", map_location="cpu")
        model = CanvasDiT(hidden=ra["hidden"], depth=ra["depth"], heads=ra["heads"]).to(dev)
        model.load_state_dict(ck["ema"]); model.eval()
        m = frozen_ae(D["ae"], dev)
        res["run"], res["ae"], res["step"] = a.run, D["ae"], ck["step"]
        noise = torch.randn(a.n, 1024, 384, generator=torch.Generator().manual_seed(7)).to(dev)

        @torch.no_grad()
        def sample2(eA, eI, cfgs):
            """Euler flow sampling (shift 3, a.steps steps, fixed seed-7 noise) with guidance cfgs = [mode, scale(s)]
            as strings. eA / eI: [1, 512] prompt embeddings. Returns the normalised latent [n, 1024, 384]."""
            n = a.n; eA, eI = eA.expand(n, -1), eI.expand(n, -1)
            T, F_ = torch.ones(n, dtype=torch.bool, device=dev), torch.zeros(n, dtype=torch.bool, device=dev)
            # hidden-size condition vectors: both prompts / both nulls / sound only / image only
            c_ai = model.cond(model.make_cond(eA, eI)); c_0 = model.cond(model.make_cond(eA, eI, T, T))
            c_a = model.cond(model.make_cond(eA, eI, F_, T)); c_i = model.cond(model.make_cond(eA, eI, T, F_))
            c_u = model.null.expand_as(c_ai)  # LatentDiT's generic null (untrained in its_distill), for "old"
            mode, s = cfgs[0], [float(x) for x in cfgs[1:]]
            conds = {"old": [c_ai, c_u], "joint": [c_ai, c_0], "dual": [c_0, c_a, c_i]}[mode]
            x = noise.clone(); ts = shift_t(torch.linspace(1, 0, a.steps + 1, device=dev), 3.0)
            for k in range(a.steps):
                t = ts[k].expand(n * len(conds))
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    # one batched forward for all conditions, split back per condition
                    v = model(torch.cat([x] * len(conds)), t, torch.cat(conds)).float().chunk(len(conds))
                if mode == "dual":
                    v = v[0] + s[0] * (v[1] - v[0]) + s[1] * (v[2] - v[0])
                else:
                    v = v[1] + s[0] * (v[0] - v[1])
                x = x + (ts[k + 1] - ts[k]) * v  # Euler step from t = 1 (noise) towards 0 (data)
            return x

        @torch.no_grad()
        def decode(x):
            """Normalised latent [n, 1024, 384] -> canvas [n, 256, 1024] in [0, 1] (frozen SE2 decoder, 16 tiles per batch)."""
            # nan_to_num: a diverged sample (very strong guidance) becomes a black canvas instead of NaN
            return untile(torch.cat([dec(m, xx) for xx in model.denorm(x).view(-1, 256, 384).split(16)])).nan_to_num(0.0)

        @torch.no_grad()
        def seamfix(canv):
            """canv [n, 256, 1024] -> same shape with the tile seams (x = 256, 512, 768) smoothed: the columns
            128-896 are cut into 3 tiles centred on the seams, passed through frozen SE2 encode -> decode, and
            blended back with a triangular weight that is 1 at each seam and 0 at +-64 px."""
            win = canv[:, :, 128:896].contiguous()  # 3 tiles centred on the seams
            t3 = win.view(len(canv), 256, 3, 256).permute(0, 2, 1, 3).reshape(-1, 1, 256, 256).expand(-1, 3, -1, -1)  # [3n, 3, 256, 256]
            rec = torch.cat([dec(m, enc(m, tt.contiguous())) for tt in t3.split(16)]).mean(1).view(len(canv), 3, 256, 256)
            rec = rec.permute(0, 2, 1, 3).reshape(len(canv), 256, 768)  # tiles back side by side
            full = canv.clone(); full[:, :, 128:896] = rec
            xs = torch.arange(1024, device=dev).float()
            # blend weight per column [1024]: max over the 3 seams of a 64-px triangle
            w = torch.stack([(1 - (xs - s).abs() / 64).clamp(min=0) for s in (256, 512, 768)]).amax(0)
            return canv * (1 - w) + full * w

        for cfg in a.configs.split(","):
            parts = cfg.split(":")
            per_raw, per_fix, secs = [], [], []
            for p in pairs:
                eA, eI = embed_texts(tm, [p["audio_prompt"]], [p["image_prompt"]], dev)
                torch.cuda.synchronize(); t0 = time.time()
                x = sample2(eA, eI, parts); canv = decode(x)
                torch.cuda.synchronize(); secs.append((time.time() - t0) / a.n)
                fix = seamfix(canv)
                for cv, per in ((canv, per_raw), (fix, per_fix)):  # score both the raw and the seam-fixed canvases
                    wavs = vocode(cv); sc = score(cv, wavs, p); sc["split"] = p["split"]; per.append(sc)
                if p["split"] == "held_out":
                    tag = cfg.replace(":", "_")
                    Image.fromarray((fix[0].cpu().numpy() * 255).round().astype(np.uint8)).save(f"{a.out}/img/{tag}_{p['cls']}.png")
                    sf.write(f"{a.out}/wav/{tag}_{p['cls']}.wav", vocode(fix[:1])[0], 16000, subtype="PCM_16")
            r = {"raw": summarise(per_raw, tea_emb), "seamfix": summarise(per_fix, tea_emb), "sec_per_sample": float(np.mean(secs))}
            res["configs"][cfg] = r
            h = r["seamfix"]["held_out"]
            print(f"CFG {cfg:12s} held-out seamfix: CLIP {h['clip']:.3f} CLAP {h['clap']:.3f} clip_acc {h['clip_acc']:.2f} "
                  f"clap_acc {h['clap_acc']:.2f} both {h['both_acc']:.2f} FD-CLAP {h['fd_clap_to_teacher']:.3f} "
                  f"FD-CLIP {h['fd_clip_to_teacher']:.3f}  raw CLIP {r['raw']['held_out']['clip']:.3f}", flush=True)
            json.dump(res, open(f"{a.out}/metrics.json", "w"), indent=1)
    json.dump(res, open(f"{a.out}/metrics.json", "w"), indent=1)
    print("EVAL2_DONE", flush=True)


if __name__ == "__main__":
    main()
