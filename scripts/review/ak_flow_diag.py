"""Diagnose 'no motion' in the AK big runs: FrameFlow one-step x-predictions at several tau vs its full sampler, and FrameNet.

For train and val windows (latents only):
  - FrameNet: one pass -> error / norm ratio / motion ratio.
  - FrameFlow: for tau in TAUS, x_tau = (1-tau) x0 + tau y with the training noise (sigma * correlated tangent noise),
    y^ = net(x_tau, tau, z0) -> tangent MSE (= training loss), geodesic error, ||y^||/||y||, motion ratio;
    then the full 25-step Euler x-pred sampler from x0 (as train_ak.sample_clip), tracking y^ and x at every step.
Metrics: err = mean_k geo(z^_k, z_k) [deg]; motion = sum_k geo(z^_k, z0) / sum_k geo(z_k, z0); norm = ||y^|| / ||y||.
"""
import argparse, csv, json, os, os.path as osp, random, sys
import numpy as np
import torch

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))
from spherevideo.frameflow import FrameFlow, XPred  # noqa: E402
from spherevideo.baselines import geo_deg  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--ff", required=True)
p.add_argument("--fn", required=True)
p.add_argument("--n", type=int, default=32, help="windows per split")
p.add_argument("--out", required=True)
a = p.parse_args()
dev = "cuda"
B = "/fs/gamma-projects/audio/aryanvib/datasets/animal_kingdom/se2_base256_fps8"
TAUS = [0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 0.97]


def load(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    ar = ck["args"]
    ff = FrameFlow(ck["s_k"], aug_max=0.0, cond_drop=0.0, tau_mode="logit", noise_rho=ar["noise_rho"], cons_w=0.0,
                   mode=ar["model"], tau_uniform_frac=ar["tau_uniform_frac"], grad_ckpt=False, patch=ar["patch"],
                   width=ar["width"], depth=ar["depth"], heads=ar["heads"], dropout=0.0)
    ff.load_state_dict({k: v.float() for k, v in ck["net"].items()})
    return ff.to(dev).eval(), ar, ck.get("step")


rows = [r for r in csv.DictReader(open(osp.join(B, "manifest_final.csv")))]
rng = random.Random(0)
sets = {s: rng.sample([r for r in rows if r["split"] == s], a.n) for s in ("train", "val")}
mm = {}


def lat(r):
    sh = r["shard"]
    if sh not in mm:
        f = osp.join(B, sh, "latents.f16")
        mm[sh] = np.memmap(f, dtype=np.float16, mode="r", shape=(osp.getsize(f) // (256 * 384 * 2), 256, 384))
    o = int(r["offset"])
    return torch.from_numpy(np.array(mm[sh][o:o + 33])).float()


def metrics(ff, z0, zk, yh, y):
    T = zk.shape[1]
    s = ff.s_k[:T].view(1, T, 1, 1)
    from spherevideo.frameflow import exp_map
    Bn = z0.shape[0]
    zz = z0[:, None].expand_as(zk).reshape(Bn * T, *z0.shape[1:])
    zhat = exp_map(zz, ff._tan(z0, yh) .mul(s).reshape(Bn * T, *z0.shape[1:])).view_as(zk)
    err = geo_deg(zhat.reshape(Bn * T, -1), zk.reshape(Bn * T, -1)).view(Bn, T)
    mh = geo_deg(zhat.reshape(Bn * T, -1), zz.reshape(Bn * T, -1)).view(Bn, T)
    mr = geo_deg(zk.reshape(Bn * T, -1), zz.reshape(Bn * T, -1)).view(Bn, T)
    return {"mse": float((yh - y).square().mean()), "err": float(err.mean()), "motion": float(mh.sum() / mr.sum()),
            "norm": float(yh.flatten(1).norm(dim=1).mean() / y.flatten(1).norm(dim=1).mean()),
            "err_k1": float(err[:, 0].mean()), "err_k32": float(err[:, -1].mean())}


ffw, far, fstep = load(a.ff)
fnw, nar, nstep = load(a.fn)
res = {"ff_ckpt": a.ff, "ff_step": fstep, "fn_ckpt": a.fn, "fn_step": nstep, "sigma": far["sigma"], "splits": {}}
torch.manual_seed(0)
for split, rs in sets.items():
    out = {"framenet": [], "ff_onestep": {t: [] for t in TAUS}, "ff_sample": [], "freeze": [], "traj": None}
    traj_acc = None
    for i in range(0, len(rs), 4):
        Z = torch.stack([lat(r) for r in rs[i:i + 4]]).to(dev)
        z0, zk = Z[:, 0], Z[:, 1:]
        T = zk.shape[1]
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            y = ffw.target(z0, zk).float()
            out["freeze"].append(metrics(ffw, z0, zk, torch.zeros_like(y), y))
            yn = fnw._regress(z0, T).float()
            out["framenet"].append(metrics(fnw, z0, zk, yn, y))
            g = torch.Generator(device=dev).manual_seed(1234 + i)
            x0 = far["sigma"] * ffw.noise(z0, T, g)
            Bn = z0.shape[0]
            no = torch.zeros(Bn, dtype=torch.bool, device=dev)
            sig = torch.zeros(Bn, device=dev)
            for t in TAUS:
                tau = torch.full((Bn,), t, device=dev)
                xt = (1 - t) * x0 + t * y
                yh = ffw.net(xt, tau, z0, sig, no).float()
                out["ff_onestep"][t].append(metrics(ffw, z0, zk, yh, y))
            # full sampler, tracking y^ at each Euler step
            x = x0.clone()
            steps, dt, tr = far.get("val_steps", 25), None, []
            dt = 1.0 / steps
            for s in range(steps):
                tau = torch.full((Bn,), s * dt, device=dev)
                yh = ffw.net(x, tau, z0, sig, no).float()
                v = (yh - x) / (1 - tau.view(-1, 1, 1, 1)).clamp_min(far["clamp"])
                m = metrics(ffw, z0, zk, yh, y)
                m["x_norm"] = float(x.flatten(1).norm(dim=1).mean() / y.flatten(1).norm(dim=1).mean())
                tr.append(m)
                x = ffw._tan(z0, x + v * dt)
            out["ff_sample"].append(metrics(ffw, z0, zk, x, y))
            traj_acc = tr if traj_acc is None else [{k: traj_acc[j][k] + tr[j][k] for k in tr[j]} for j in range(len(tr))]
    nb = (len(rs) + 3) // 4
    avg = lambda L: {k: round(float(np.mean([d[k] for d in L])), 4) for k in L[0]}
    res["splits"][split] = {"freeze": avg(out["freeze"]), "framenet": avg(out["framenet"]),
                            "ff_onestep": {str(t): avg(v) for t, v in out["ff_onestep"].items()},
                            "ff_sample": avg(out["ff_sample"]),
                            "ff_traj": [{k: round(v / nb, 4) for k, v in d.items()} for d in traj_acc]}
    print(split, json.dumps({k: v for k, v in res["splits"][split].items() if k != "ff_traj"}, indent=None), flush=True)
os.makedirs(osp.dirname(a.out), exist_ok=True)
json.dump(res, open(a.out, "w"), indent=1)
for split in res["splits"]:
    print(split, "traj (step: err, motion, norm(y^), norm(x))")
    for j, d in enumerate(res["splits"][split]["ff_traj"]):
        if j % 4 == 0 or j == len(res["splits"][split]["ff_traj"]) - 1:
            print(f"  {j:2d} tau={j / 25:.2f}: err {d['err']:.2f} motion {d['motion']:.3f} norm {d['norm']:.3f} xnorm {d['x_norm']:.3f}")
