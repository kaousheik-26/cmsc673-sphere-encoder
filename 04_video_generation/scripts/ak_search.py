"""Animal Kingdom latent SEARCH cache: for every manifest window (33 frames = 4 s at 8 fps), find per-frame latents that
the (frozen) SE2 decoder reconstructs better than the encoder's own output (LPIPS + L1, on the sphere), anchored to a
temporally smoothed encoder path so trajectories stay smooth.

Causality: the conditioning frame (window frame 0) is searched from that one image alone (init = anchor = its own encoder
latent, no smoothing over neighbours), exactly what can be done at test time from a single input image.

Output (one dir per rank): <out>/sw<rank>/latents.f16 [n_win*33, 256, 384] (windows contiguous), done.npy, stats.jsonl.
<out>/windows.csv (after --merge): video_id, split, chunk_idx, f0, shard, offset (rows into the new shards).

  python 04_video_generation/scripts/ak_search.py --out DIR --rank R --world W [--splits train,val,test] [--limit N]
  python 04_video_generation/scripts/ak_search.py --out DIR --merge --world W
"""
import argparse
import csv
import json
import math
import os
import os.path as osp
import sys
import time

import numpy as np
import torch

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
from halfsphere.backbone import SE2Backbone
from halfsphere.geometry import angle_deg, f as sph
from halfsphere.metrics import HalfLPIPS
from halfsphere.geometry import bdot, bnorm
from halfsphere.geometry import f as fsph


def search(bb, x_tgt, z_init, lpips_fn, steps=60, lr=1e-2, mu=1.0, z_anchor=None):
    """spherevideo.predict.search with the LPIPS net under bf16 autocast (--amp_lpips) -> (best z, best LPIPS) per frame."""
    z_anchor = z_init if z_anchor is None else z_anchor
    u = z_init.detach().clone().requires_grad_(True)
    opt = torch.optim.Adam([u], lr=lr)
    best = z_init.detach().clone()
    best_l = torch.full((x_tgt.shape[0],), float("inf"), device=x_tgt.device)
    for s in range(steps + 1):
        z = fsph(u)
        x = bb.decode(z, 0.0)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bool(args.amp_lpips)):
            lp = lpips_fn.fn(x, x_tgt).view(-1).float()
        l1 = 0.5 * (x.float() - x_tgt).abs().flatten(1).mean(1)
        cos = bdot(z, z_anchor) / (bnorm(z) * bnorm(z_anchor))
        per = lp + l1 + mu * 2 * (1 - cos)
        with torch.no_grad():
            better = lp < best_l
            best_l = torch.where(better, lp, best_l)
            best[better] = z.detach()[better]
        if s == steps:
            break
        opt.zero_grad(set_to_none=True)
        per.sum().backward()
        opt.step()
    if args.amp_lpips:  # report the exact (fp32) LPIPS of the chosen latents
        with torch.no_grad():
            best_l = torch.cat([lpips_fn.full(bb.decode(best[i:i + 64], 0.0).float(), x_tgt[i:i + 64]) for i in range(0, best.shape[0], 64)])
    return best, best_l

AK = "/fs/gamma-projects/audio/aryanvib/datasets/animal_kingdom"
p = argparse.ArgumentParser()
p.add_argument("--latent_dir", default=f"{AK}/se2_base256_fps8")
p.add_argument("--manifest", default=f"{AK}/se2_base256_fps8/manifest_final.csv")
p.add_argument("--frames_dir", default=f"{AK}/frames256_fps8")
p.add_argument("--dec_job", default="sphere2-base-imagenet-256px")
p.add_argument("--dec_ckpt", default="ep0299.pth")
p.add_argument("--dec_dev_dir", default="workspace")
p.add_argument("--dec_state", default="", help="checkpoint (.pt) whose 'dec' state dict replaces the decoder (e.g. a jointly fine-tuned one)")
p.add_argument("--out", required=True)
p.add_argument("--splits", default="train,val,test")
p.add_argument("--T", type=int, default=32)
p.add_argument("--steps", type=int, default=60)
p.add_argument("--lr", type=float, default=1e-2)
p.add_argument("--mu", type=float, default=1.0, help="anchor weight (2 mu (1 - cos) to the anchor)")
p.add_argument("--sigma", type=float, default=1.5, help="Gaussian sigma (frames) of the smoothed encoder anchor; 0 = own latent")
p.add_argument("--causal_z0", type=int, default=1)
p.add_argument("--bs", type=int, default=64)
p.add_argument("--rank", type=int, default=0)
p.add_argument("--world", type=int, default=1)
p.add_argument("--limit", type=int, default=0, help="pilot: only the first N windows of this rank")
p.add_argument("--stride", type=int, default=1, help="pilot: take every k-th window (spread over videos)")
p.add_argument("--enc_lpips", type=int, default=0, help="also log the encoder latent's LPIPS (one extra decode)")
p.add_argument("--workers", type=int, default=6)
p.add_argument("--amp_lpips", type=int, default=1)
p.add_argument("--dec_sdpa", default="sdpa")
p.add_argument("--lpips_cl", type=int, default=1)
p.add_argument("--merge", action="store_true")
p.add_argument("--partial", type=int, default=0, help="--merge: only finished chunks (-> windows_partial.csv)")
p.add_argument("--merge_name", default="")
p.add_argument("--queue", type=int, default=0, help="1 = shared work queue over chunks (full run; any number of workers)")
p.add_argument("--chunk", type=int, default=32, help="windows per queue chunk")
p.add_argument("--stale_min", type=float, default=30.0)
args = p.parse_args()
W = args.T + 1
N, D = 256, 384


def windows():
    rows = [r for r in csv.DictReader(open(args.manifest)) if r["split"].strip().lower() in args.splits.split(",")]
    blocks = {}
    for s in sorted({r["shard"] for r in rows}):
        for v in json.load(open(osp.join(args.latent_dir, s, "index.json")))["videos"]:
            blocks[v["video_id"]] = (v["start"], v["n_frames"])
    out = []
    for r in rows:
        st, n = blocks[r["video_id"]]
        off = int(r["offset"])
        assert st <= off and off + W <= st + n, r
        out.append({"video_id": r["video_id"], "split": r["split"].strip().lower(), "chunk_idx": int(r["chunk_idx"]), "shard": r["shard"],
                    "offset": off, "f0": off - st, "bstart": st, "bn": n})
    out.sort(key=lambda w: (w["split"], w["video_id"], w["chunk_idx"]))
    return out[::args.stride]


def smooth_weights(L, sigma, dev):
    t = torch.arange(L, device=dev).float()
    d = t[:, None] - t[None]
    w = torch.exp(-0.5 * (d / sigma) ** 2) * (d.abs() <= math.ceil(2.5 * sigma))
    return w / w.sum(1, keepdim=True)


class WinSet(torch.utils.data.Dataset):
    """window k -> (k, frames uint8 [W,3,256,256], encoder latents of the window padded by +-P neighbours [W+2P?,N,D], pad lo, pad hi)."""

    def __init__(self, wins, idx):
        self.wins, self.idx, self.mm = wins, idx, {}
        self.P = math.ceil(2.5 * args.sigma) if args.sigma > 0 else 0

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        from ak_frames import load_window
        k = self.idx[i]
        w = self.wins[k]
        if w["shard"] not in self.mm:
            path = osp.join(args.latent_dir, w["shard"], "latents.f16")
            self.mm[w["shard"]] = np.memmap(path, dtype=np.float16, mode="r", shape=(osp.getsize(path) // (N * D * 2), N, D))
        lo = max(w["bstart"], w["offset"] - self.P)
        hi = min(w["bstart"] + w["bn"], w["offset"] + W + self.P)
        e = torch.from_numpy(np.ascontiguousarray(self.mm[w["shard"]][lo:hi]))
        x = load_window(w["video_id"], w["f0"], range(W), root=args.frames_dir)
        return k, x, e, w["offset"] - lo


def load_models(dev):
    bb = SE2Backbone.from_checkpoint(args.dec_job, ckpt_fname=args.dec_ckpt, dev_dir=args.dec_dev_dir, device=dev, compute_dtype=torch.bfloat16)
    bb.g.encoder = None
    if args.dec_state:
        sd = torch.load(args.dec_state, map_location="cpu", weights_only=False)["dec"]
        bb.g.decoder.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()}, strict=True)
    bb.g.requires_grad_(False).eval()
    if args.dec_sdpa != "keep":
        for m in bb.g.decoder.modules():
            if hasattr(m, "sdpa_mode"):
                m.sdpa_mode = args.dec_sdpa
    lp = HalfLPIPS(dev)
    lp.fn.requires_grad_(False)
    if args.lpips_cl:
        lp.fn.to(memory_format=torch.channels_last)
    return bb, lp


def run_windows(bb, lp, wins, todo, dev, on_batch):
    """search every window k in todo; on_batch(list of (k, z [W,N,D] f16 cpu, stats dict)) after each search batch."""
    dl = torch.utils.data.DataLoader(WinSet(wins, todo), batch_size=None, shuffle=False, num_workers=args.workers, prefetch_factor=4)
    per_batch = max(1, args.bs // W)
    buf = []

    def flush(buf):
        X = torch.cat([b[1] for b in buf]).to(dev).float() / 127.5 - 1
        E, A = [], []
        for _, _, e, a in buf:
            e = e.to(dev).float()
            s = sph(torch.einsum("ij,jnd->ind", smooth_weights(e.shape[0], args.sigma, dev), e)) if args.sigma > 0 else e
            ew, sw = e[a:a + W], s[a:a + W].clone()
            if args.causal_z0:
                sw[0] = ew[0]
            E.append(ew)
            A.append(sw)
        E, A = torch.cat(E), torch.cat(A)
        Z = torch.empty_like(E)
        LP = torch.empty(E.shape[0], device=dev)
        for i in range(0, E.shape[0], args.bs):
            zs, ls = search(bb, X[i:i + args.bs], A[i:i + args.bs], lp, steps=args.steps, lr=args.lr, mu=args.mu, z_anchor=A[i:i + args.bs])
            Z[i:i + args.bs], LP[i:i + args.bs] = zs, ls
        if args.enc_lpips:
            with torch.no_grad():
                LE = torch.cat([lp.full(bb.decode(E[i:i + args.bs], 0.0).float(), X[i:i + args.bs]) for i in range(0, E.shape[0], args.bs)])
        res = []
        for j, (k, _, _, _) in enumerate(buf):
            z, e = Z[j * W:(j + 1) * W], E[j * W:(j + 1) * W]
            st = {"k": k, "video_id": wins[k]["video_id"], "split": wins[k]["split"], "lpips": float(LP[j * W:(j + 1) * W].mean()),
                  "lpips0": float(LP[j * W]), "step": float(angle_deg(z[:-1], z[1:]).mean()), "enc_step": float(angle_deg(e[:-1], e[1:]).mean()),
                  "from_enc": float(angle_deg(z, e).mean()), "from_enc0": float(angle_deg(z[:1], e[:1]).mean())}
            if args.enc_lpips:
                st["enc_lpips"] = float(LE[j * W:(j + 1) * W].mean())
            res.append((k, z.half().cpu(), st))
        on_batch(res)

    for item in dl:
        buf.append(item)
        if len(buf) == per_batch:
            flush(buf)
            buf = []
    if buf:
        flush(buf)


def worker():
    """static split (pilot): windows rank::world -> <out>/sw<rank>/"""
    dev = torch.device("cuda")
    wins = windows()
    mine = list(range(args.rank, len(wins), args.world))
    if args.limit:
        mine = mine[:args.limit]
    d = osp.join(args.out, f"sw{args.rank:02d}")
    os.makedirs(d, exist_ok=True)
    json.dump(vars(args) | {"n_windows_total": len(wins), "n_mine": len(mine)}, open(osp.join(d, "args.json"), "w"))
    path = osp.join(d, "latents.f16")
    mm = np.memmap(path, dtype=np.float16, mode="r+" if osp.exists(path) else "w+", shape=(len(mine) * W, N, D))
    dpath = osp.join(d, "done.npy")
    done = np.load(dpath) if osp.exists(dpath) else np.zeros(len(mine), bool)
    pos = {k: i for i, k in enumerate(mine)}
    todo = [k for k in mine if not done[pos[k]]]
    print(f"rank {args.rank}: {len(mine)} windows, {len(todo)} to do", flush=True)
    bb, lp = load_models(dev)
    sf = open(osp.join(d, "stats.jsonl"), "a")
    t0, cnt = time.time(), [0]

    def on_batch(res):
        for k, z, st in res:
            mm[pos[k] * W:(pos[k] + 1) * W] = z.numpy()
            sf.write(json.dumps(st) + "\n")
            done[pos[k]] = True
        sf.flush()
        mm.flush()
        np.save(dpath + ".tmp.npy", done)
        os.replace(dpath + ".tmp.npy", dpath)
        cnt[0] += len(res)
        el = time.time() - t0
        print(f"rank {args.rank}: {cnt[0]}/{len(todo)} win, {el:.0f}s, {cnt[0] * W / el:.1f} frames/s | last "
              + " ".join(f"{a}={b:.3f}" for a, b in res[-1][2].items() if isinstance(b, float)), flush=True)

    run_windows(bb, lp, wins, todo, dev, on_batch)
    print(f"rank {args.rank}: DONE {len(todo)} windows in {time.time() - t0:.0f}s", flush=True)


def queue_worker():
    """work queue over chunks of --chunk windows: claim by atomic mkdir <out>/claims/cXXXXX, write <out>/cXXXXX/latents.f16 +
    stats.jsonl + DONE. A claim whose heartbeat is older than --stale_min minutes is stolen (preempted node)."""
    dev = torch.device("cuda")
    wins = windows()
    nch = (len(wins) + args.chunk - 1) // args.chunk
    os.makedirs(osp.join(args.out, "claims"), exist_ok=True)
    if not osp.exists(osp.join(args.out, "args.json")):
        json.dump(vars(args) | {"n_windows_total": len(wins), "n_chunks": nch}, open(osp.join(args.out, "args.json"), "w"))
    order = sorted(range(nch), key=lambda c: (wins[c * args.chunk]["split"] == "train", c))  # test/val chunks first
    me = f"{os.uname().nodename}:{os.getpid()}:{os.environ.get('CUDA_VISIBLE_DEVICES', '')}"
    bb, lp = load_models(dev)
    t0, nfr = time.time(), 0

    def claim(c):
        cd = osp.join(args.out, "claims", f"c{c:05d}")
        if osp.exists(osp.join(args.out, f"c{c:05d}", "DONE")):
            return None
        try:
            os.mkdir(cd)
        except FileExistsError:
            try:
                age = time.time() - osp.getmtime(cd)
            except FileNotFoundError:
                return None
            if age < 60 * args.stale_min:
                return None
            try:
                os.rename(cd, cd + f".stale{int(time.time())}.{os.getpid()}")
                os.mkdir(cd)
            except OSError:
                return None
        open(osp.join(cd, "owner"), "w").write(me)
        return cd

    while True:
        got = None
        for c in order:
            cd = claim(c)
            if cd:
                got = (c, cd)
                break
        if got is None:
            print(f"{me}: no chunk left to claim; exit after {time.time() - t0:.0f}s", flush=True)
            return
        c, cd = got
        ks = list(range(c * args.chunk, min(len(wins), (c + 1) * args.chunk)))
        od = osp.join(args.out, f"c{c:05d}")
        os.makedirs(od, exist_ok=True)
        arr = np.zeros((len(ks) * W, N, D), np.float16)
        stats = []
        pos = {k: i for i, k in enumerate(ks)}
        tc = time.time()

        def on_batch(res):
            for k, z, st in res:
                arr[pos[k] * W:(pos[k] + 1) * W] = z.numpy()
                stats.append(st)
            try:
                os.utime(cd)  # heartbeat
            except OSError:
                os.makedirs(cd, exist_ok=True)

        run_windows(bb, lp, wins, ks, dev, on_batch)
        with open(osp.join(od, "latents.f16.tmp"), "wb") as fh:
            fh.write(arr.tobytes())
        os.replace(osp.join(od, "latents.f16.tmp"), osp.join(od, "latents.f16"))
        with open(osp.join(od, "stats.jsonl"), "w") as fh:
            fh.write("".join(json.dumps(s) + "\n" for s in stats))
        json.dump({"chunk": c, "windows": ks, "by": me, "s": round(time.time() - tc)}, open(osp.join(od, "DONE"), "w"))
        nfr += len(ks) * W
        m = lambda key: sum(s[key] for s in stats) / len(stats)
        print(f"{me}: chunk {c} ({len(ks)} win) in {time.time() - tc:.0f}s; total {nfr / (time.time() - t0):.2f} frames/s | "
              f"lpips {m('lpips'):.3f} lpips0 {m('lpips0'):.3f} step {m('step'):.2f} (enc {m('enc_step'):.2f})", flush=True)


def merge():
    """queue output -> <out>/windows.csv (shard = cXXXXX, offset = row of the window's frame 0 in that chunk)."""
    wins = windows()
    nch = (len(wins) + args.chunk - 1) // args.chunk
    miss = [c for c in range(nch) if not osp.exists(osp.join(args.out, f"c{c:05d}", "DONE"))]
    assert args.partial or not miss, f"{len(miss)} chunks missing, e.g. {miss[:10]}"
    miss = set(miss)
    out = []
    for k, w in enumerate(wins):
        c = k // args.chunk
        if c in miss:
            continue
        out.append({"video_id": w["video_id"], "split": w["split"], "chunk_idx": w["chunk_idx"], "f0": w["f0"], "shard": f"c{c:05d}",
                    "offset": (k - c * args.chunk) * W, "enc_shard": w["shard"], "enc_offset": w["offset"]})
    name = args.merge_name or ("windows_partial.csv" if args.partial else "windows.csv")
    with open(osp.join(args.out, name + ".tmp"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(out[0]))
        wr.writeheader()
        wr.writerows(out)
    os.replace(osp.join(args.out, name + ".tmp"), osp.join(args.out, name))
    print("merged", len(out), "windows", {s_: sum(o["split"] == s_ for o in out) for s_ in ("train", "val", "test")}, "->", osp.join(args.out, name))


if __name__ == "__main__":
    merge() if args.merge else (queue_worker() if args.queue else worker())
