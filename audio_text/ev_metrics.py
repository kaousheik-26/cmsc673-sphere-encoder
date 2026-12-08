"""Standard audio-quality metrics for the 14 event classes (Strategy 1 = ev15_frozen, Strategy 2 = ev15_trained).
For each run: n samples per class from the training caption and the unseen caption, 50 Euler steps, CFG s.
  CLAP score   cosine(CLAP audio, CLAP text "the sound of <caption>")         higher = better text match
  CLAP acc     14-way: the right class's text ranks first                         higher = better
  FAD-CLAP     Frechet distance between CLAP-audio embeddings of the generated set and of real training clips
               (lower = closer to real audio; real held-out test clips give the floor)
References: real test clips, and the same clips encoded+decoded by each frozen SE2 (reconstruction ceiling).
Usage: python scripts/ev_metrics.py --out runs/ev_metrics [--runs ev15_frozen,ev15_trained --cfg 3,5 --n 32]
All audio (references and generations) is BigVGAN-vocoded from 768-frame mels, except real_test_raw (the original
test wavs, first 768*256 samples). CLAP is fed 48 kHz audio (resampled from 22.05 kHz).
Writes <out>/metrics_<run>.json after every setting and <out>/metrics.json at the end."""
import argparse, json, os, os.path as osp, random, sys

import numpy as np, soundfile as sf, torch, torch.nn.functional as F
from scipy import linalg
from scipy.signal import resample_poly

sys.path.insert(0, osp.dirname(__file__))
from audiomel import FRAMES, SR, LO, to_img, from_img  # noqa
from evaluate import load_vocoder  # noqa
from latent_dit import LatentDiT, sample  # noqa
from train_latent import Frozen  # noqa

ROOT = "/fs/gamma-projects/audio/kajayaku/sphere_encoder_2/se2_audio_text"


def fd(a, b):
    """Frechet distance between Gaussians fitted to embedding sets a [n, d] and b [m, d] (as in FID / FAD)."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    m1, m2 = a.mean(0), b.mean(0); s1, s2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    cs, _ = linalg.sqrtm(s1 @ s2, disp=False)
    return float(((m1 - m2) ** 2).sum() + np.trace(s1 + s2 - 2 * cs.real))


def main():
    """Compute the reference metrics, then for each run the SE2-reconstruction and generation metrics."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"{ROOT}/runs/ev_metrics")
    ap.add_argument("--runs", default="ev15_frozen,ev15_trained")
    ap.add_argument("--n", type=int, default=32)  # generated samples per class and caption kind
    ap.add_argument("--cfg", default="3,5")  # CFG scales to evaluate
    ap.add_argument("--n_ref", type=int, default=60, help="real training clips per class for the FAD reference")
    a = ap.parse_args()
    dev = torch.device("cuda"); os.makedirs(a.out, exist_ok=True)
    DATA = f"{ROOT}/data15"
    meta = json.load(open(f"{DATA}/meta.json")); hi = meta["hi"]; clips = meta["clips"]; keep = sorted(meta["classes"])
    te = torch.load(f"{DATA}/text_emb.pt"); t2i = {t: i for i, t in enumerate(te["texts"])}; temb_all = te["emb"].to(dev)
    mels = torch.load(f"{DATA}/mels.pt", mmap=True)  # [N, 80, 861] fp16, memory-mapped (only a few rows are read)
    voc = load_vocoder(dev)
    from transformers import ClapModel, ClapProcessor
    clap = ClapModel.from_pretrained("laion/clap-htsat-unfused").to(dev).eval(); proc = ClapProcessor.from_pretrained("laion/clap-htsat-unfused")

    @torch.no_grad()
    def text_emb(ts):
        """List of texts -> L2-normalised CLAP text embeddings [len(ts), 512]."""
        t = clap.get_text_features(**proc(text=ts, return_tensors="pt", padding=True).to(dev))
        return F.normalize(getattr(t, "pooler_output", t).float(), dim=-1)

    @torch.no_grad()
    def audio_emb(ws):
        """List of 22.05 kHz waveforms -> L2-normalised CLAP audio embeddings [len(ws), 512] (batches of 16)."""
        out = []
        for s in range(0, len(ws), 16):
            o = clap.get_audio_features(**proc(audio=[resample_poly(w, 48000, SR).astype(np.float32) for w in ws[s:s + 16]],
                                               sampling_rate=48000, return_tensors="pt").to(dev))
            out.append(F.normalize(getattr(o, "pooler_output", o).float(), dim=-1))
        return torch.cat(out)

    # 14-way classifier texts per caption kind: "the sound of <training caption 0>" or "the sound of <unseen caption>"
    cls_text = {kind: text_emb([f"the sound of {(meta['classes'][c][0] if kind == 'train_caption' else meta['unseen'][c])}" for c in keep])
                for kind in ("train_caption", "unseen_caption")}

    def stats(emb, lab, kind):
        """emb [n, 512] audio embeddings, lab [n] class indices -> mean CLAP score with the own class text and 14-way accuracy."""
        sim = emb @ cls_text[kind].T  # [n, 14]
        return dict(clap=float(sim[torch.arange(len(lab)), lab].mean()), clap_acc=float((sim.argmax(1) == lab).float().mean()))

    @torch.no_grad()
    def vocode(ms):
        """Iterable of mels [80, T] (natural log) -> list of numpy waveforms in [-1, 1] at 22.05 kHz (BigVGAN)."""
        return [voc(m[None].to(dev)).squeeze().clamp(-1, 1).float().cpu().numpy() for m in ms]

    res = {"n": a.n, "classes": keep}
    # ---- references ----
    random.seed(0)
    # FAD reference set: up to n_ref random training clips per class
    ref = []
    for c in keep:
        ids = [i for i, c_ in enumerate(clips) if c_["split"] == "train" and c_["cls"] == c]
        ref += random.sample(ids, min(a.n_ref, len(ids)))
    # reference = real training clips passed through the same vocoder (BigVGAN) as every generated clip
    ref_emb = audio_emb(vocode([mels[i][:, :FRAMES].float().clamp(LO, hi) for i in ref])).cpu().numpy()
    ts_idx = [i for i, c in enumerate(clips) if c["split"] == "test"]
    ts_lab = torch.tensor([keep.index(clips[i]["cls"]) for i in ts_idx], device=dev)
    tm = torch.stack([mels[i][:, :FRAMES].float() for i in ts_idx]).clamp(LO, hi).to(dev)  # test mels [n_test, 80, 768]
    real_emb = audio_emb(vocode(tm))  # real test clips through BigVGAN
    # real test wavs as stored (no vocoder), cut to the same 768 frames x 256 hop samples
    raw_emb = audio_emb([sf.read(f"{DATA}/wav/{clips[i]['id']}.wav", dtype="float32")[0][:FRAMES * 256] for i in ts_idx])
    res["real_test_vocoded"] = dict(**stats(real_emb, ts_lab, "train_caption"), fad_clap=fd(real_emb.cpu().numpy(), ref_emb), n=len(ts_idx))
    res["real_test_raw"] = dict(**stats(raw_emb, ts_lab, "train_caption"), fad_clap=fd(raw_emb.cpu().numpy(), ref_emb), n=len(ts_idx))
    print("REAL_TEST", res["real_test_vocoded"], res["real_test_raw"], flush=True)

    # ---- runs ----
    for run in a.runs.split(","):
        ck = torch.load(f"{ROOT}/runs/{run}/ckpt_last.pt", map_location="cpu", weights_only=False); ra = ck["args"]
        model = LatentDiT(hidden=ra["hidden"], depth=ra["depth"], heads=ra["heads"]).to(dev)
        model.load_state_dict(ck["ema"]); model.eval()
        ae = Frozen(ra["ae_ckpt"], dev)  # the frozen SE2 this DiT was trained on
        rr = {"ae": ra["ae_ckpt"]}
        # reconstruction ceiling: test mels -> image -> SE2 encode -> decode -> mel -> vocoder
        rec = torch.cat([ae.decode(ae.encode(to_img(tm[i:i + 16], hi))) for i in range(0, len(tm), 16)])
        rec_emb = audio_emb(vocode(from_img(rec, hi)))
        rr["se2_reconstruction"] = dict(**stats(rec_emb, ts_lab, "train_caption"), fad_clap=fd(rec_emb.cpu().numpy(), ref_emb))
        print(run, "RECON", rr["se2_reconstruction"], flush=True)
        # same starting noise [n, 256, 384] for every class, caption kind and CFG scale
        noise = torch.randn(a.n, 256, 384, device=dev, generator=torch.Generator(device=dev).manual_seed(11))
        for cf in [float(x) for x in a.cfg.split(",")]:
            for kind in ("train_caption", "unseen_caption"):
                embs, labs = [], []
                for c in keep:
                    # the DiT is conditioned on the plain caption (no "the sound of" prefix); its CLAP emb is in text_emb.pt
                    p = meta["classes"][c][0] if kind == "train_caption" else meta["unseen"][c]
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        x = sample(model, temb_all[t2i[p]][None].expand(a.n, -1), steps=50, cfg=cf, shift=ra["shift"], noise=noise)
                    gm = from_img(ae.decode(model.denorm(x)), hi)  # latent -> SE2 image -> mel [n, 80, 768]
                    embs.append(audio_emb(vocode(gm))); labs += [keep.index(c)] * a.n
                e = torch.cat(embs); lab = torch.tensor(labs, device=dev)
                rr[f"cfg{cf:g}_{kind}"] = dict(**stats(e, lab, kind), fad_clap=fd(e.cpu().numpy(), ref_emb), n=len(lab))
                print(run, f"cfg{cf:g}", kind, rr[f"cfg{cf:g}_{kind}"], flush=True)
                json.dump(res | {run: rr}, open(f"{a.out}/metrics_{run}.json", "w"), indent=1)
        res[run] = rr
        del model, ae; torch.cuda.empty_cache()
    json.dump(res, open(f"{a.out}/metrics.json", "w"), indent=1)
    print("EVM_DONE", flush=True)


if __name__ == "__main__":
    main()
