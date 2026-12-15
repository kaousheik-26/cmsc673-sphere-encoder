"""Animal Kingdom big runs on the trajectory page: sphere paths of real vs predicted latents, window by window.

Windows: the 10 showcase windows (_setup/ucf/paper/review/ak_showcase/showcase.json, 5 train + 5 test) plus 4 val
windows drawn with random.Random(0).sample(rows with split == 'val', 4) from manifest_final.csv.
Trajectories per window (k = 0..32, frame 0 = the encoder latent z0 for all):
  real (encoder latents z_k), FrameNet final, FrameNet best (val-best, step 4000), FrameFlow samples 1-4, freeze (z0 repeated).
FrameNet = one deterministic pass (ff.sample under bf16 autocast, as train_ak.sample_clip). FrameFlow = train_ak.sample_clip:
x0 = sigma * ff.noise(z0, T, generators), net wrapped in XPred(clamp 0.05), 25 Euler steps, guidance 1, temp 1;
sample j uses the generator seed crc32(video_id) + j (j = 0 is the seed the trainer's val uses for that video).
Projection: scripts/review/overfit_viz.embed (polar angle = exact geodesic angle from z0, azimuth = joint top-2 PCA of the
log-map tangents of all paths of the window), so every trajectory of a window shares one 3D frame.
Per path: 'angle' = geo_deg(z0, z_k) for k = 0..32, 'err' = geo_deg(path_k, real_k) for k = 0..32 (0 at k = 0).
Videos (256 px, 8 fps, 33 frames): real frames (JPEG cache), decoded FrameNet final / FrameNet best / FrameFlow sample 1.
Writes _setup/ucf/traj/ak_bigruns.json and _setup/ucf/traj/videos/ak_<id>_{real,fnf,fnb,ff1}.mp4.
"""
import argparse, csv, json, os, os.path as osp, random, sys, time, zlib
import numpy as np
import torch

VID = osp.dirname(osp.dirname(osp.dirname(osp.abspath(__file__))))  # <repo>/04_video_generation: spherevideo/, halfsphere/, scripts/
ROOT = osp.dirname(VID)  # repository root: sphere/, workspace/, _setup/ (repo-relative paths resolve here)
sys.path[:0] = [VID, ROOT, osp.join(VID, "scripts"), osp.join(VID, "scripts", "review")]
from spherevideo.frameflow import FrameFlow, XPred  # noqa: E402
from spherevideo.baselines import geo_deg  # noqa: E402
from spherevideo.clips import write_mp4  # noqa: E402
from overfit_viz import embed  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--fn_final", default="/fs/gamma-projects/audio/aryanvib/ak_runs/framenet_st/ckpt/final.pt")
p.add_argument("--fn_best", default="/fs/gamma-projects/audio/aryanvib/ak_runs/framenet_st/ckpt/top/step_00004000.pt")
p.add_argument("--fn_best_fallback", default="/fs/gamma-projects/audio/aryanvib/ak_runs/_evalcopy/framenet_step4000.pt")
p.add_argument("--ff", default="/fs/gamma-projects/audio/aryanvib/ak_runs/_evalcopy/frameflow_step6000.pt")
p.add_argument("--out", default="_setup/ucf/traj")
p.add_argument("--videos", type=int, default=1)
p.add_argument("--n_samples", type=int, default=4)
a = p.parse_args()
dev = "cuda"
B = "/fs/gamma-projects/audio/aryanvib/datasets/animal_kingdom/se2_base256_fps8"
FR = "/fs/gamma-projects/audio/aryanvib/datasets/animal_kingdom/frames256_fps8"
T = 32
STEPS, GUID, TEMP, CLAMP = 25, 1.0, 1.0, 0.05
t_start = time.time()


def load(path):  # as scripts/review/ak_flow_diag.py load()
    ck = torch.load(path, map_location="cpu", weights_only=False)
    ar = ck["args"]
    ff = FrameFlow(ck["s_k"], aug_max=0.0, cond_drop=0.0, tau_mode="logit", noise_rho=ar["noise_rho"], cons_w=0.0,
                   mode=ar["model"], tau_uniform_frac=ar["tau_uniform_frac"], grad_ckpt=False, patch=ar["patch"],
                   width=ar["width"], depth=ar["depth"], heads=ar["heads"], dropout=0.0)
    ff.load_state_dict({k: v.float() for k, v in ck["net"].items()})
    return ff.to(dev).eval(), ar, ck.get("step")


# ---- windows
rows = list(csv.DictReader(open(osp.join(B, "manifest_final.csv"))))
show = json.load(open(osp.join(ROOT, "_setup/ucf/paper/review/ak_showcase/showcase.json")))
key = {(r["video_id"], r["chunk_idx"]): r for r in rows}
W = []
for s in show:
    r = key[(s["video_id"], str(s["chunk_idx"]))]
    assert r["shard"] == s["shard"] and r["offset"] == str(s["offset"]) and r["split"] == s["split"], s["id"]
    W.append({"id": s["id"], "split": s["split"], "desc": s["desc"], "row": r})
val = random.Random(0).sample([r for r in rows if r["split"] == "val"], 4)
for j, r in enumerate(val):
    W.append({"id": f"va{j}", "split": "val", "desc": f"{r['video_id']} window {r['chunk_idx']}", "row": r})
starts = {}
for sh in sorted({w["row"]["shard"] for w in W}):
    for v in json.load(open(osp.join(B, sh, "index.json")))["videos"]:
        starts[v["video_id"]] = v["start"]
mm = {}


def lat(r):
    sh = r["shard"]
    if sh not in mm:
        f = osp.join(B, sh, "latents.f16")
        mm[sh] = np.memmap(f, dtype=np.float16, mode="r", shape=(osp.getsize(f) // (256 * 384 * 2), 256, 384))
    o = int(r["offset"])
    return torch.from_numpy(np.array(mm[sh][o:o + T + 1])).float()


Z = torch.stack([lat(w["row"]) for w in W])  # [n, 33, 256, 384] fp32 on CPU
print(f"{len(W)} windows:", [(w["id"], w["split"], w["row"]["video_id"], w["row"]["chunk_idx"], w["row"].get("has_jump")) for w in W], flush=True)

# ---- predictions (one model on the GPU at a time)
preds = {}  # name -> [n, T, 256, 384] CPU fp32 (frames 1..32)
info = {}
fn_best = a.fn_best if osp.exists(a.fn_best) else a.fn_best_fallback
for name, path in (("fnf", a.fn_final), ("fnb", fn_best)):
    ff, ar, step = load(path)
    assert ar["model"] == "framenet", (path, ar["model"])
    out = []
    with torch.no_grad():
        for i in range(len(W)):
            z0 = Z[i:i + 1, 0].to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out.append(ff.sample(z0, T).float().cpu())
    preds[name] = torch.cat(out)
    info[name] = {"ckpt": path, "step": step}
    print(name, "step", step, f"{time.time() - t_start:.0f}s", flush=True)
    del ff
    torch.cuda.empty_cache()

ff, far, fstep = load(a.ff)
assert far["model"] == "flow", far["model"]
sigma = far["sigma"]
info["ff"] = {"ckpt": a.ff, "step": fstep, "sigma": sigma, "steps": STEPS, "guidance": GUID, "temp": TEMP, "clamp": CLAMP,
              "noise_rho": far["noise_rho"], "seeds": "crc32(video_id) + j, j = 0..3"}
print("ff step", fstep, "sigma", sigma, "args clamp/steps/guid/temp:", far.get("clamp"), far.get("val_steps"), far.get("val_guidance"), far.get("val_temp"), flush=True)
ffs = []
net = ff.net
ff.net = XPred(net, CLAMP)
with torch.no_grad():
    for i, w in enumerate(W):
        z0 = Z[i:i + 1, 0].to(dev).expand(a.n_samples, -1, -1).contiguous()
        seeds = [zlib.crc32(w["row"]["video_id"].encode()) + j for j in range(a.n_samples)]
        w["seeds"] = seeds
        gens = [torch.Generator(device=dev).manual_seed(int(s)) for s in seeds]
        x0 = sigma * ff.noise(z0, T, gens)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ffs.append(ff.sample(z0, T, steps=STEPS, guidance=GUID, x0=x0, temp=TEMP).float().cpu())
ff.net = net
preds["ff"] = torch.stack(ffs)  # [n, S, T, 256, 384]
print("ff sampled", f"{time.time() - t_start:.0f}s", "peak GB", round(torch.cuda.max_memory_allocated() / 2**30, 2), flush=True)
del ff, net
torch.cuda.empty_cache()

# ---- paths, embedding, angles, errors
KR, KF, KB, KZ = "real (encoder latents)", "FrameNet final", "FrameNet best (val)", "freeze (frame 0 repeated)"
KS = [f"FrameFlow sample {j + 1}" for j in range(a.n_samples)]
rec = {"meta": {"title": "Animal Kingdom big runs", "T": T, "fps": 8, "models": info,
                "windows": "10 showcase windows (5 train, 5 test) + 4 val windows, random.Random(0)",
                "keys": [KR, KF, KB] + KS + [KZ]},
       "clips": {"train": [], "val": [], "test": []}}
for i, w in enumerate(W):
    z = Z[i].to(dev)
    z0, zk = z[0], z[1:]
    paths = {KR: z, KF: torch.cat([z0[None], preds["fnf"][i].to(dev)]), KB: torch.cat([z0[None], preds["fnb"][i].to(dev)])}
    for j, k in enumerate(KS):
        paths[k] = torch.cat([z0[None], preds["ff"][i, j].to(dev)])
    paths[KZ] = z0[None].expand(T + 1, -1, -1).clone()
    xyz, cap = embed(z0, paths)
    ang = {k: [round(float(x), 2) for x in geo_deg(z0[None].expand_as(v), v)] for k, v in paths.items()}
    err = {k: [round(float(x), 2) for x in geo_deg(v, z)] for k, v in paths.items() if k != KR}
    r = w["row"]
    rec["clips"][w["split"]].append({"clip": w["desc"], "id": w["id"], "trio": {
        "xyz": xyz, "captured": round(cap, 3), "angle": ang, "err": err, "videos": {},
        "meta": {"video_id": r["video_id"], "chunk_idx": int(r["chunk_idx"]), "shard": r["shard"], "offset": int(r["offset"]),
                 "split": w["split"], "desc": w["desc"], "has_jump": r.get("has_jump"), "ff_seeds": w["seeds"]}}})
    print(w["id"], w["split"], f"cap {cap:.2f}", "real@32 %.1f" % ang[KR][-1], "fnf@32 %.1f" % ang[KF][-1], "ff1@32 %.1f" % ang[KS[0]][-1],
          "err fnf %.2f fnb %.2f ff %.2f freeze %.2f" % tuple(np.mean(err[k][1:]) for k in (KF, KB, KS[0], KZ)), flush=True)

# ---- videos
if a.videos:
    from halfsphere.backbone import SE2Backbone
    from ak_frames import load_window
    bb = SE2Backbone.from_checkpoint("sphere2-dinov3-vits16plus-pretrain-lvd1689m-base-imagenet-256px-ucf1", ckpt_fname="ep0015.pth",
                                     dev_dir="workspace/decft", device=dev, compute_dtype=torch.bfloat16)
    bb.g.requires_grad_(False)
    bb.g.encoder = None
    dec = lambda zz: torch.cat([bb.decode(zz[c:c + 11].to(dev), 0.0).float() for c in range(0, zz.shape[0], 11)]).clamp(-1, 1).cpu()
    os.makedirs(osp.join(a.out, "videos"), exist_ok=True)
    for i, w in enumerate(W):
        r = w["row"]
        C = rec["clips"][w["split"]][[c["id"] for c in rec["clips"][w["split"]]].index(w["id"])]
        V = C["trio"]["videos"]
        f0 = int(r["offset"]) - starts[r["video_id"]]
        try:
            real = load_window(r["video_id"], f0, range(T + 1), root=FR).float() / 127.5 - 1
        except Exception as e:  # noqa: BLE001
            print("no real frames for", w["id"], e, flush=True)
            real = None
        if real is not None:
            f = f"videos/ak_{w['id']}_real.mp4"; write_mp4(real, osp.join(a.out, f)); V["real"] = f
        z0 = Z[i, :1]
        with torch.no_grad():
            for k, src in (("fnf", preds["fnf"][i]), ("fnb", preds["fnb"][i]), ("ff1", preds["ff"][i, 0])):
                f = f"videos/ak_{w['id']}_{k}.mp4"; write_mp4(dec(torch.cat([z0, src])), osp.join(a.out, f)); V[k] = f
        print("videos", w["id"], f"{time.time() - t_start:.0f}s", flush=True)

json.dump(rec, open(osp.join(a.out, "ak_bigruns.json"), "w"))
print("wrote", osp.join(a.out, "ak_bigruns.json"), f"{time.time() - t_start:.0f}s", "peak GB", round(torch.cuda.max_memory_allocated() / 2**30, 2))
