"""Distil 'images that sound' into SE2: a text-conditioned flow DiT on a FROZEN SE2 learns the teacher's spectrogram
canvases (SD1.5 + Auffusion, scripts/its_teacher.py) from the two prompts.
Canvas 256 x 1024 (Auffusion log-mel, grey) -> four 256 x 256 tiles -> frozen SE2 encoder -> 4 x 256 tokens x 384
(1,024 tokens, 16 x 64 grid). Conditioning: concat(CLAP text of the sound prompt, CLIP text of the image prompt),
each half replaced by its own learned null with prob. --drop (for CFG). Sampling: Euler + CFG -> 4 tiles -> frozen SE2
decoder -> canvas -> Auffusion HiFi-GAN -> 16 kHz audio; the canvas itself is the picture.
Usage (from se2_audio_text; see sbatch_its.sh / sbatch_its2.sh):
  prep : python scripts/its_distill.py prep  --teacher its_data --keep 0.5   (top half of each train pair by CLIP + CLAP rank)
  train: torchrun --nproc_per_node 4 scripts/its_distill.py train --out runs/its_distill
  eval : python scripts/its_distill.py eval --out runs/its_distill
Files: <data>/distill.pt = {lat: fp16 [N, 1024, 384] frozen-SE2 latents of the kept canvases, ea / ei: [N, 512]
L2-normalised CLAP / CLIP text embeddings, rows: kept teacher score rows, ae: which SE2, recon_err_*}.
Train writes <out>/ckpt_last.pt (model, ema, opt, step, args) and log.jsonl; eval writes <out>/eval/{metrics.json, img, wav}.
(its_eval2.py is the later, more complete evaluation of the same checkpoints.)"""
import argparse, copy, datetime, glob, json, math, os, os.path as osp, sys, time

import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image

sys.path.insert(0, osp.dirname(__file__))
from latent_dit import LatentDiT, fm_loss, sample  # noqa
from textse2 import build, load_run, ROOT  # noqa
from its_teacher import CLIP, AUF  # noqa
from its_pairs import pair_list  # noqa


def pos_grid(h, w, dim):
    """2D sin-cos position embedding for an h x w token grid, row-major: [1, h*w, dim].
    dim/4 frequencies each for sin(x), cos(x), sin(y), cos(y)."""
    y, x = torch.meshgrid(torch.arange(h, dtype=torch.float32), torch.arange(w, dtype=torch.float32), indexing="ij")
    om = 1.0 / 10000 ** (torch.arange(dim // 4, dtype=torch.float32) / (dim // 4))
    return torch.cat([torch.sin(x.flatten()[:, None] * om), torch.cos(x.flatten()[:, None] * om),
                      torch.sin(y.flatten()[:, None] * om), torch.cos(y.flatten()[:, None] * om)], 1)[None]


class CanvasDiT(LatentDiT):
    """LatentDiT over 4 tiles (token order: tile-major, 16 x 16 inside a tile) with 2D positions on the 16 x 64 canvas."""

    def __init__(self, **kw):
        # 4 tiles x 256 tokens; condition = 512-d CLAP text + 512-d CLIP text
        super().__init__(tokens=1024, text_dim=1024, **kw)
        # canvas grid is 16 rows x 64 columns of tokens; view as (row, tile, col-in-tile) and reorder to
        # (tile, row, col) so the positions match the tile-major token order
        g = pos_grid(16, 64, self.pos.shape[-1])[0].view(16, 4, 16, -1).permute(1, 0, 2, 3).reshape(1, 1024, -1)
        self.pos = g
        # learned null embeddings for the sound half and the image half (CFG dropout is done here, not via LatentDiT.null)
        self.null_a = nn.Parameter(torch.zeros(512)); self.null_i = nn.Parameter(torch.zeros(512))

    def make_cond(self, ea, ei, drop_a=None, drop_i=None):
        """ea [B, 512] CLAP sound-prompt emb, ei [B, 512] CLIP image-prompt emb -> [B, 1024] DiT text input.
        drop_a / drop_i: bool [B]; True replaces that half with its learned null (both must be given together)."""
        if drop_a is not None:
            ea = torch.where(drop_a[:, None], self.null_a.expand_as(ea), ea)
            ei = torch.where(drop_i[:, None], self.null_i.expand_as(ei), ei)
        return torch.cat([ea, ei], -1)


def frozen_ae(name, dev):
    """Load a frozen SE2: 'released' = the released ImageNet SE2, otherwise a text-SE2 run checkpoint (EMA weights)."""
    if name == "released":
        m, _ = build(for_train=False, load_released=True); m = m.to(dev).eval()
    else:
        m, _ = load_run(name, use_ema=True, device=dev)
    return m.requires_grad_(False)


@torch.no_grad()
def enc(m, x01):  # [B, 3, 256, 256] -> [B, 256, 384]
    """Frozen SE2 encode: image in [0, 1] -> spherified latent, null class."""
    g1 = m.g1; y = torch.full((x01.shape[0],), g1.num_classes, dtype=torch.long, device=x01.device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return g1.f(g1.encoder(x01 * 2 - 1, y).float())


@torch.no_grad()
def dec(m, z):
    """Frozen SE2 decode: latent [B, 256, 384] (re-spherified first) -> image [B, 3, 256, 256] in [0, 1].
    Null class, null caption, noise angle 0."""
    g1 = m.g1; B = z.shape[0]; y = torch.full((B,), g1.num_classes, dtype=torch.long, device=z.device)
    null = m.tc.null[None, None].expand(B, -1, -1).to(torch.bfloat16)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        x = g1.decoder(g1.f(z.float()), y, alpha=g1._dec_angle(B, 0.0, z.device), cond_embed=null)
    return (x.float() * 0.5 + 0.5).clamp(0, 1)


def tiles(c):  # [B, 256, 1024] -> [4B, 3, 256, 256]
    """Cut grey canvases into 4 left-to-right 256-px tiles (tile index fastest), grey copied to RGB."""
    return c.view(c.shape[0], 256, 4, 256).permute(0, 2, 1, 3).reshape(-1, 1, 256, 256).expand(-1, 3, -1, -1)


def untile(t):  # [4B, 3, 256, 256] -> [B, 256, 1024]
    """Inverse of tiles(): average RGB to grey and put the 4 tiles side by side."""
    g = t.mean(1).view(-1, 4, 256, 256)
    return g.permute(0, 2, 1, 3).reshape(g.shape[0], 256, 1024)


def text_models(dev):
    """(CLAP model, CLAP processor, CLIP ViT-B/16 model, CLIP processor) on dev, eval mode."""
    from transformers import ClapModel, ClapProcessor, CLIPModel, CLIPProcessor
    return (ClapModel.from_pretrained("laion/clap-htsat-unfused").to(dev).eval(), ClapProcessor.from_pretrained("laion/clap-htsat-unfused"),
            CLIPModel.from_pretrained(CLIP).to(dev).eval(), CLIPProcessor.from_pretrained(CLIP))


@torch.no_grad()
def embed_texts(tm, sounds, images, dev):
    """Sound prompts -> CLAP text emb [n, 512], image prompts -> CLIP text emb [n, 512]; both L2-normalised."""
    clap, cp, clip, vp = tm
    a = clap.get_text_features(**cp(text=sounds, return_tensors="pt", padding=True).to(dev)); a = getattr(a, "pooler_output", a)
    i = clip.get_text_features(**vp(text=images, return_tensors="pt", padding=True).to(dev)); i = getattr(i, "pooler_output", i)
    return F.normalize(a.float(), dim=-1), F.normalize(i.float(), dim=-1)


# ------------------------------------------------------------------ prep
def prep(a):
    """Keep the best --keep fraction of each train pair's teacher samples (sum of CLIP and CLAP ranks), encode the
    canvases with the frozen SE2 (--ae) as 4 tiles, embed the prompts, and save <data>/distill.pt."""
    dev = torch.device("cuda")
    rows = [json.loads(l) for f in sorted(glob.glob(f"{a.teacher}/scores_*.jsonl")) for l in open(f)]
    keep = []
    for pid in sorted({r["pair"] for r in rows}):
        rs = [r for r in rows if r["pair"] == pid]
        if rs[0]["split"] != "train":
            continue
        # 0-based ranks (0 = best) of each sample by CLIP and by CLAP score
        ci = np.argsort(np.argsort([-r["clip"] for r in rs])); ca = np.argsort(np.argsort([-r["clap"] for r in rs]))
        order = np.argsort(ci + ca)  # their re-ranking: sum of the two ranks
        keep += [rs[j] for j in order[:max(1, int(round(a.keep * len(rs))))]]
    print("teacher rows", len(rows), "kept", len(keep), flush=True)
    m = frozen_ae(a.ae, dev)
    lat, err = [], []
    for s in range(0, len(keep), 16):
        # batch of 16 grey canvases [16, 256, 1024] in [0, 1]
        c = torch.stack([torch.from_numpy(np.asarray(Image.open(f"{a.teacher}/pair{r['pair']:03d}/{r['k']:03d}.png"), dtype=np.float32) / 255)
                         for r in keep[s:s + 16]]).to(dev)
        z = enc(m, tiles(c))  # [4B, 256, 384]
        lat.append(z.view(-1, 1024, 384).half().cpu())  # [B, 1024, 384], tile-major tokens
        if s < 160:  # reconstruction check of the frozen SE2 on teacher canvases (first 10 batches = 160 canvases)
            err.append((untile(dec(m, z)) - c).abs().mean().item())
    tm = text_models(dev)
    ea, ei = embed_texts(tm, [r["audio_prompt"] for r in keep], [r["image_prompt"] for r in keep], dev)
    os.makedirs(a.data, exist_ok=True)
    rng = 146.0  # dB span of Auffusion's [0, 1] scale: 20/ln10 * (ln 200 - ln 1e-5)
    torch.save({"lat": torch.cat(lat), "ea": ea.cpu(), "ei": ei.cpu(), "rows": keep, "ae": a.ae,
                "recon_err_01": float(np.mean(err)), "recon_err_db": float(np.mean(err)) * rng}, f"{a.data}/distill.pt")
    print(f"PREP_DONE {len(keep)} canvases; frozen SE2 ({a.ae}) recon err {np.mean(err):.4f} (x146 dB = {np.mean(err) * rng:.2f} dB)", flush=True)


# ------------------------------------------------------------------ train
def train(a):
    """DDP training (launch with torchrun) of CanvasDiT with flow matching on distill.pt; resumes from ckpt_last.pt."""
    dist = torch.distributed
    dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=60))
    rank, world = dist.get_rank(), dist.get_world_size(); lr_ = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(lr_); dev = torch.device("cuda", lr_)
    D = torch.load(f"{a.data}/distill.pt")
    lat, ea, ei = D["lat"], D["ea"].to(dev), D["ei"].to(dev)
    model = CanvasDiT(hidden=a.hidden, depth=a.depth, heads=a.heads).to(dev)
    z = lat[:512].float().to(dev)
    # per-channel latent mean / std from the first 512 canvases; the DiT works on normalised latents
    model.mu.copy_(z.mean((0, 1))); model.sd.copy_(z.std((0, 1)).clamp_min(1e-4))
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.99), weight_decay=0.0)
    step = 0; ck = f"{a.out}/ckpt_last.pt"; os.makedirs(a.out, exist_ok=True)
    if osp.exists(ck):
        c = torch.load(ck, map_location="cpu", weights_only=False)
        model.load_state_dict(c["model"]); ema.load_state_dict(c["ema"]); opt.load_state_dict(c["opt"]); step = c["step"]
    ddp = nn.parallel.DistributedDataParallel(model, device_ids=[lr_])
    g = torch.Generator().manual_seed(1000 * rank + step)  # per-rank batch sampling, reseeded on resume
    log = open(f"{a.out}/log.jsonl", "a"); t0 = time.time()
    if rank == 0:
        print(f"canvases {len(lat)}, DiT {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M, steps {a.steps}", flush=True)
        json.dump(vars(a), open(f"{a.out}/args.json", "w"))

    class Wrap(nn.Module):  # so the conditioning is inside the DDP forward (note: not used below; DDP wraps model directly)
        def __init__(s, m):
            super().__init__(); s.m = m

        def forward(s, x, t, temb=None, drop=None):
            return s.m(x, t, temb=temb, drop=drop)

    while step < a.steps:
        lr = a.lr * min(1.0, (step + 1) / a.warmup)  # linear warm-up, then constant
        for gr in opt.param_groups:
            gr["lr"] = lr
        k = torch.randint(len(lat), (a.bs,), generator=g)  # random canvases (with replacement), per-GPU batch a.bs
        x0 = model.norm(lat[k].float().to(dev))  # [bs, 1024, 384]
        # independent CFG dropout of the sound half and the image half
        da = torch.rand(a.bs, device=dev) < a.drop; di = torch.rand(a.bs, device=dev) < a.drop
        with torch.autocast("cuda", dtype=torch.bfloat16):
            temb = model.make_cond(ea[k.to(dev)], ei[k.to(dev)], da, di)
            # drop = all False: LatentDiT's own `null` is never used in training (dropout already applied above);
            # 3.0 = time-schedule shift
            loss = fm_loss(ddp, x0, temb, torch.zeros(a.bs, dtype=torch.bool, device=dev), 3.0)
        opt.zero_grad(set_to_none=True); loss.backward()
        gn = nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        with torch.no_grad():
            d = min(a.ema, (1 + step) / (10 + step))  # EMA decay with warm-up, capped at --ema
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm.detach(), 1 - d)
        step += 1
        if step % 100 == 0 and rank == 0:
            r = dict(step=step, loss=round(loss.item(), 5), gn=round(gn.item(), 3), lr=lr, hours=round((time.time() - t0) / 3600, 3))
            print(json.dumps(r), flush=True); log.write(json.dumps(r) + "\n"); log.flush()
        if rank == 0 and (step % 2000 == 0 or step == a.steps):  # atomic checkpoint (write .tmp then rename)
            torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "step": step, "args": vars(a)}, ck + ".tmp")
            os.replace(ck + ".tmp", ck)
    if rank == 0:
        print("TRAIN_DONE", step, flush=True)
    dist.destroy_process_group()


# ------------------------------------------------------------------ eval
def evaluate(a):
    """Original eval: sample n canvases per pair (1 seen + 1 held-out pair per class) for each CFG scale, decode
    with the frozen SE2, vocode, and compare CLIP / CLAP scores with the teacher's. Saves the 2 best samples at main_cfg.
    Note: latent_dit.sample() uses LatentDiT.null as the unconditional branch, which is never trained here
    (see the 'old' mode in its_eval2.py)."""
    import soundfile as sf
    from scipy.signal import resample_poly
    sys.path.insert(0, f"{ROOT}/its_repo")
    from src.models.components.auffusion_converter import Generator, denormalize_spectrogram
    dev = torch.device("cuda")
    c = torch.load(f"{a.out}/ckpt_last.pt", map_location="cpu", weights_only=False); ra = c["args"]
    D = torch.load(f"{ra['data']}/distill.pt")
    model = CanvasDiT(hidden=ra["hidden"], depth=ra["depth"], heads=ra["heads"]).to(dev)
    model.load_state_dict(c["ema"]); model.eval()
    m = frozen_ae(D["ae"], dev)
    voc = Generator.from_pretrained(AUF, subfolder="vocoder").to(dev).half()
    tm = text_models(dev); clap, cp, clip, vp = tm
    tr, te = pair_list()
    p_first = {}
    for p in tr:
        p_first.setdefault(p["cls"], p["audio_prompt"])
    pairs = [p for p in tr if p["image_prompt"].startswith("a painting") and p["audio_prompt"] == p_first[p["cls"]]] + te  # 1 seen + 1 held-out pair per class
    if a.max_pairs:
        pairs = pairs[:a.max_pairs]
    trows = [json.loads(l) for f in sorted(glob.glob(f"{a.teacher}/scores_*.jsonl")) for l in open(f)]
    os.makedirs(f"{a.out}/eval/wav", exist_ok=True); os.makedirs(f"{a.out}/eval/img", exist_ok=True)
    res = {"step": c["step"], "pairs": []}
    noise = torch.randn(a.n, 1024, 384, generator=torch.Generator().manual_seed(7)).to(dev)  # same seeds for every pair / cfg
    for p in pairs:
        eA, eI = embed_texts(tm, [p["audio_prompt"]], [p["image_prompt"]], dev)
        temb = model.make_cond(eA, eI).expand(a.n, -1)
        out = {}
        for cfg in [float(x) for x in a.cfg.split(",")]:
            t0 = time.time()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                x = sample(model, temb, steps=a.sample_steps, cfg=cfg, shift=3.0, noise=noise)
            canv = untile(torch.cat([dec(m, xx) for xx in model.denorm(x).view(-1, 256, 384).split(16)]))  # [n, 256, 1024]
            secs = (time.time() - t0) / a.n
            spec3 = canv[:, None].expand(-1, 3, -1, -1)  # grey canvas -> 3-channel spectrogram image for the vocoder
            wav = np.asarray(voc.inference(torch.stack([denormalize_spectrogram(s) for s in spec3.half()])), dtype=np.float32).reshape(a.n, -1)
            # as in the teacher: drop the last 32 px (and the matching 992/1024 of the audio)
            wav = wav[:, :int(wav.shape[1] * 992 / 1024)]; im = spec3[..., :-32]
            with torch.no_grad():
                o = clip(**vp(text=[p["image_prompt"]], images=[(q.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8) for q in im], return_tensors="pt", padding=True).to(dev))
                cs = F.cosine_similarity(o.image_embeds, o.text_embeds).cpu().tolist()
                o = clap(**cp(text=[p["audio_prompt"]], audio=[resample_poly(w, 3, 1).astype(np.float32) for w in wav], sampling_rate=48000, return_tensors="pt", padding=True).to(dev))
                ss = F.cosine_similarity(o.audio_embeds, o.text_embeds).cpu().tolist()
            out[str(cfg)] = dict(clip=float(np.mean(cs)), clap=float(np.mean(ss)), clip_each=cs, clap_each=ss, sec_per_sample=secs)
            if cfg == a.main_cfg:
                # 2 best samples by (CLIP rank + CLAP rank)
                best = np.argsort(np.argsort([-v for v in cs]) + np.argsort(np.argsort([-v for v in ss])))[:2]
                tag = f"{p['split']}_{p['cls']}"
                for j in best:
                    Image.fromarray((canv[j].cpu().numpy() * 255).round().astype(np.uint8)).save(f"{a.out}/eval/img/{tag}_{j}.png")
                    sf.write(f"{a.out}/eval/wav/{tag}_{j}.wav", wav[j], 16000, subtype="PCM_16")
                out["saved"] = [int(j) for j in best]
        # teacher reference: mean scores of all its samples for the same prompt pair
        tt = [r for r in trows if r["image_prompt"] == p["image_prompt"] and r["audio_prompt"] == p["audio_prompt"]]
        res["pairs"].append(dict(**p, distilled=out, teacher=dict(clip=float(np.mean([r["clip"] for r in tt])) if tt else None,
                                                                   clap=float(np.mean([r["clap"] for r in tt])) if tt else None, n=len(tt))))
        print(p["split"], p["cls"], {k: (round(v["clip"], 3), round(v["clap"], 3)) for k, v in out.items() if k != "saved"},
              "teacher", res["pairs"][-1]["teacher"], flush=True)
        json.dump(res, open(f"{a.out}/eval/metrics.json", "w"), indent=1)
    print("EVAL_DONE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["prep", "train", "eval"])
    ap.add_argument("--teacher", default=f"{ROOT}/its_data")
    ap.add_argument("--data", default=f"{ROOT}/its_distill_data")
    ap.add_argument("--ae", default=f"{ROOT}/runs/text25c_20k/ckpt_last.pt", help="'released' or a run ckpt for the frozen SE2")
    ap.add_argument("--keep", type=float, default=0.5)  # prep: fraction of each train pair's teacher samples kept
    ap.add_argument("--out", default=f"{ROOT}/runs/its_distill")
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--bs", type=int, default=32)  # per-GPU batch
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--drop", type=float, default=0.1)  # CFG dropout prob., applied to each prompt half independently
    ap.add_argument("--hidden", type=int, default=768)
    ap.add_argument("--depth", type=int, default=16)
    ap.add_argument("--heads", type=int, default=12)
    ap.add_argument("--n", type=int, default=8)  # eval: samples per pair
    ap.add_argument("--cfg", default="1,3,5")  # eval: CFG scales
    ap.add_argument("--main_cfg", type=float, default=3.0)
    ap.add_argument("--sample_steps", type=int, default=50)
    ap.add_argument("--max_pairs", type=int, default=0)
    a = ap.parse_args()
    {"prep": prep, "train": train, "eval": evaluate}[a.mode](a)
