"""FrameNet-PF on the trajectory page: sphere paths of real vs predicted latents (view "FrameNet-PF overfit + full run").

Windows (Animal Kingdom, se2_base256_fps8, 33 frames = z_0..z_32 at 8 fps):
  train10: the 10 fixed training windows of the 10-clip overfit test (ak_runs/pf_overfit/old_ref.json "windows" =
           final_n10/args.json data.overfit, [video_id, start frame within the video]);
  train1 : the 1 window of the 1-clip test (final_n1/args.json data.overfit = CSTTUESP @ 75, the first of the 10);
  val    : 6 val windows, random.Random(0).sample(rows with split == 'val', 6) from manifest_final.csv.
Paths per window (frame 0 = the encoder latent z0 for all):
  real (encoder latents z_k), FrameNet-PF 10-clip overfit (final_n10/ckpt/latest.pt), FrameNet-PF 1-clip overfit
  (final_n1/ckpt/latest.pt), FrameNet-PF full-data head-start run (framenet_pf/ckpt/latest.pt, read-only), old FrameNet-ST
  best (framenet_st top step 4000), old FrameFlow-ST best (frameflow_st/ckpt/top.json, 1 sample with its trained val sampler:
  x-pred clamp, val_steps Euler steps, val_guidance, val_temp, seed crc32(video_id)), freeze (z0 repeated).
PF models: FrameNetPF.sample (all k = 1..32 of a window as one batch, bf16 autocast, tangent exp-map in fp32), EMA weights.
Projection: overfit_viz.embed (polar angle = exact geodesic angle from z0, azimuth = joint top-2 PCA of the log-map tangents
of all paths of the window). Per path: 'angle' = geo_deg(z0, z_k), 'err' = geo_deg(path_k, real_k), k = 0..32.
Video: the real frames of each window (JPEG cache) only. Writes _setup/ucf/traj/pf_traj.json + videos/pf_<id>_real.mp4.
"""
import argparse, csv, json, os, os.path as osp, random, sys, time, zlib
import numpy as np
import torch

VID = osp.dirname(osp.dirname(osp.dirname(osp.abspath(__file__))))  # <repo>/04_video_generation: spherevideo/, halfsphere/, scripts/
ROOT = osp.dirname(VID)  # repository root: sphere/, workspace/, _setup/ (repo-relative paths resolve here)
sys.path[:0] = [VID, ROOT, osp.join(VID, "scripts"), osp.join(VID, "scripts", "review")]
from spherevideo.frameflow import FrameFlow, XPred  # noqa: E402
from spherevideo.framenet_pf import FrameNetPF  # noqa: E402
from spherevideo.baselines import geo_deg  # noqa: E402
from spherevideo.clips import write_mp4  # noqa: E402
from overfit_viz import embed  # noqa: E402

R = "/fs/gamma-projects/audio/aryanvib/ak_runs"
p = argparse.ArgumentParser()
p.add_argument("--pf10", default=f"{R}/pf_overfit/final_n10/ckpt/latest.pt")
p.add_argument("--pf1", default=f"{R}/pf_overfit/final_n1/ckpt/latest.pt")
p.add_argument("--pff", default=f"{R}/framenet_pf/ckpt/latest.pt")
p.add_argument("--fn", default=f"{R}/framenet_st/ckpt/top/step_00004000.pt")
p.add_argument("--ff_top", default=f"{R}/frameflow_st/ckpt/top.json")
p.add_argument("--out", default="_setup/ucf/traj")
p.add_argument("--n_val", type=int, default=6)
p.add_argument("--videos", type=int, default=1)
a = p.parse_args()
dev = "cuda"
B = "/fs/gamma-projects/audio/aryanvib/datasets/animal_kingdom/se2_base256_fps8"
FR = "/fs/gamma-projects/audio/aryanvib/datasets/animal_kingdom/frames256_fps8"
T = 32
t_start = time.time()

# ---- windows
rows = list(csv.DictReader(open(osp.join(B, "manifest_final.csv"))))
blocks = {}
for sh in sorted({r["shard"] for r in rows}):
    for v in json.load(open(osp.join(B, sh, "index.json")))["videos"]:
        blocks[v["video_id"]] = (sh, v["start"], v["n_frames"])
split_of = {}
for r in rows:
    split_of.setdefault(r["video_id"], r["split"].strip().lower())
ref10 = [tuple(w) for w in json.load(open(f"{R}/pf_overfit/old_ref.json"))["windows"]]
a10 = [tuple(w) for w in json.load(open(f"{R}/pf_overfit/final_n10/args.json"))["data"]["overfit"]]
a1 = [tuple(w) for w in json.load(open(f"{R}/pf_overfit/final_n1/args.json"))["data"]["overfit"]]
assert ref10 == a10 and len(a1) == 1 and a1[0] == a10[0], (ref10, a10, a1)
W = []
for grp, lst, pre in (("train10", a10, "t"), ("train1", a1, "o")):
    for j, (vid, f0) in enumerate(lst):
        sh, st, n = blocks[vid]
        assert split_of[vid] == "train" and 0 <= f0 and f0 + T < n, (vid, f0, n)
        W.append({"id": f"{pre}{j}", "grp": grp, "video_id": vid, "shard": sh, "offset": st + f0, "f0": f0,
                  "desc": f"{vid} @ frame {f0}"})
val = random.Random(0).sample([r for r in rows if r["split"] == "val"], a.n_val)
for j, r in enumerate(val):
    sh, st, n = blocks[r["video_id"]]
    assert sh == r["shard"]
    W.append({"id": f"v{j}", "grp": "val", "video_id": r["video_id"], "shard": sh, "offset": int(r["offset"]),
              "f0": int(r["offset"]) - st, "chunk_idx": int(r["chunk_idx"]), "has_jump": r.get("has_jump"),
              "desc": f"{r['video_id']} window {r['chunk_idx']}"})
mm = {}


def lat(w):
    sh = w["shard"]
    if sh not in mm:
        f = osp.join(B, sh, "latents.f16")
        mm[sh] = np.memmap(f, dtype=np.float16, mode="r", shape=(osp.getsize(f) // (256 * 384 * 2), 256, 384))
    o = w["offset"]
    return torch.from_numpy(np.array(mm[sh][o:o + T + 1])).float()


Z = torch.stack([lat(w) for w in W])  # [n, 33, 256, 384] fp32 CPU
print(f"{len(W)} windows:", [(w["id"], w["grp"], w["video_id"], w["f0"]) for w in W], flush=True)

# ---- predictions (one model on the GPU at a time)
preds, info = {}, {}


def load_pf(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    ar = ck["args"]
    assert ck.get("model") == "framenet_pf", (path, ck.get("model"))
    net = FrameNetPF(ck["s_k"], width=ar["width"], depth=ar["depth"], heads=ar["heads"], param=ar["param"], head_init=ar["head_init"])
    net.load_state_dict({k: v.float() for k, v in ck["net"].items()})
    return net.to(dev).eval(), ar, ck.get("step")


for name, path in (("pf10", a.pf10), ("pf1", a.pf1), ("pff", a.pff)):
    net, ar, step = load_pf(path)
    out = []
    with torch.no_grad():
        for i in range(len(W)):
            out.append(net.sample(Z[i:i + 1, 0].to(dev), T, chunk=T).float().cpu())  # all k = 1..32 as one batch
    preds[name] = torch.cat(out)
    info[name] = {"ckpt": path, "step": step, "overfit": ar.get("overfit"), "weights": "EMA (save_weights)"}
    print(name, "step", step, f"{time.time() - t_start:.0f}s", flush=True)
    del net
    torch.cuda.empty_cache()


def load_ff(path):  # as scripts/review/ak_bigruns_traj.py load()
    ck = torch.load(path, map_location="cpu", weights_only=False)
    ar = ck["args"]
    ff = FrameFlow(ck["s_k"], aug_max=0.0, cond_drop=0.0, tau_mode="logit", noise_rho=ar["noise_rho"], cons_w=0.0,
                   mode=ar["model"], tau_uniform_frac=ar["tau_uniform_frac"], grad_ckpt=False, patch=ar["patch"],
                   width=ar["width"], depth=ar["depth"], heads=ar["heads"], dropout=0.0)
    ff.load_state_dict({k: v.float() for k, v in ck["net"].items()})
    return ff.to(dev).eval(), ar, ck.get("step")


ff, ar, step = load_ff(a.fn)
assert ar["model"] == "framenet", ar["model"]
out = []
with torch.no_grad():
    for i in range(len(W)):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(ff.sample(Z[i:i + 1, 0].to(dev), T).float().cpu())
preds["fn"] = torch.cat(out)
info["fn"] = {"ckpt": a.fn, "step": step}
print("fn step", step, f"{time.time() - t_start:.0f}s", flush=True)
del ff
torch.cuda.empty_cache()

top = json.load(open(a.ff_top))[0]
ff, ar, step = load_ff(top["path"])
assert ar["model"] == "flow", ar["model"]
S = dict(sigma=ar["sigma"], clamp=ar["clamp"], steps=ar["val_steps"], guidance=ar["val_guidance"], temp=ar["val_temp"])
out = []
net0 = ff.net
ff.net = XPred(net0, S["clamp"])
with torch.no_grad():
    for i, w in enumerate(W):
        z0 = Z[i:i + 1, 0].to(dev)
        w["ff_seed"] = zlib.crc32(w["video_id"].encode())
        x0 = S["sigma"] * ff.noise(z0, T, [torch.Generator(device=dev).manual_seed(int(w["ff_seed"]))])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(ff.sample(z0, T, steps=S["steps"], guidance=S["guidance"], x0=x0, temp=S["temp"]).float().cpu())
ff.net = net0
preds["ff"] = torch.cat(out)
info["ff"] = {"ckpt": top["path"], "step": step, "sampler": S, "noise_rho": ar["noise_rho"], "seed": "crc32(video_id)"}
print("ff step", step, S, f"{time.time() - t_start:.0f}s", "peak GB", round(torch.cuda.max_memory_allocated() / 2**30, 2), flush=True)
del ff, net0
torch.cuda.empty_cache()

# ---- paths, embedding, angles, errors
KR = "real (encoder latents)"
K = {"pf10": "FrameNet-PF 10-clip overfit", "pf1": "FrameNet-PF 1-clip overfit",
     "pff": f"FrameNet-PF full data (step {info['pff']['step']})", "fn": "FrameNet-ST best (step 4000)",
     "ff": f"FrameFlow-ST best (step {info['ff']['step']}, 1 sample)"}
KZ = "freeze (frame 0 repeated)"
GN = {"train10": "10-clip overfit train windows", "train1": "1-clip overfit train window", "val": "val windows"}
rec = {"meta": {"title": "FrameNet-PF overfit + full run", "T": T, "fps": 8, "models": info, "groups": GN,
                "keys": [KR] + list(K.values()) + [KZ], "key_ids": {"real": KR, **K, "freeze": KZ},
                "windows": "train10 = pf_overfit/old_ref.json windows; train1 = final_n1 data.overfit; "
                           f"val = random.Random(0).sample(manifest_final.csv split == 'val', {a.n_val})"},
       "clips": {g: [] for g in GN}}
for i, w in enumerate(W):
    z = Z[i].to(dev)
    z0 = z[0]
    paths = {KR: z}
    for n, k in K.items():
        paths[k] = torch.cat([z0[None], preds[n][i].to(dev)])
    paths[KZ] = z0[None].expand(T + 1, -1, -1).clone()
    xyz, cap = embed(z0, paths)
    ang = {k: [round(float(x), 2) for x in geo_deg(z0[None].expand_as(v), v)] for k, v in paths.items()}
    err = {k: [round(float(x), 2) for x in geo_deg(v, z)] for k, v in paths.items() if k != KR}
    rec["clips"][w["grp"]].append({"clip": w["desc"], "id": w["id"], "trio": {
        "xyz": xyz, "captured": round(cap, 3), "angle": ang, "err": err, "videos": {},
        "meta": {k: w.get(k) for k in ("video_id", "shard", "offset", "f0", "chunk_idx", "has_jump", "ff_seed", "desc")} | {"group": w["grp"]}}})
    print(w["id"], w["grp"], f"cap {cap:.2f}", "real@32 %.1f" % ang[KR][-1],
          " ".join(f"{n}@32 %.1f err %.2f" % (ang[k][-1], np.mean(err[k][1:])) for n, k in K.items()),
          "freeze err %.2f" % np.mean(err[KZ][1:]), flush=True)

# ---- real-frame videos
if a.videos:
    from ak_frames import load_window
    os.makedirs(osp.join(a.out, "videos"), exist_ok=True)
    for i, w in enumerate(W):
        C = next(c for c in rec["clips"][w["grp"]] if c["id"] == w["id"])
        try:
            real = load_window(w["video_id"], w["f0"], range(T + 1), root=FR).float() / 127.5 - 1
        except Exception as e:  # noqa: BLE001
            print("no real frames for", w["id"], e, flush=True)
            continue
        f = f"videos/pf_{w['id']}_real.mp4"
        write_mp4(real, osp.join(a.out, f))
        C["trio"]["videos"]["real"] = f
    print("videos", f"{time.time() - t_start:.0f}s", flush=True)

json.dump(rec, open(osp.join(a.out, "pf_traj.json"), "w"))
print("wrote", osp.join(a.out, "pf_traj.json"), f"{time.time() - t_start:.0f}s")
