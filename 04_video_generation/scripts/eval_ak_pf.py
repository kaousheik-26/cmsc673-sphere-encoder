"""FINAL evaluation of FrameNet-PF (scripts/train_ak_pf.py) on ONE Animal Kingdom split, same metrics / protocol as
scripts/eval_ak_test.py, with the old FrameNet-ST best as a baseline row.

The TEST split is scored exactly once, at the end, with the val-selected checkpoint (ckpt/best.pt of the finished run):
--split test needs --i_am_final_test, refuses --max_windows, needs <run>/DONE (unless --allow_unfinished_run), and a
single-use lock (<out>/TEST_STARTED.json + the global _setup/ucf/paper/review/AK_PF_TEST_LOCK.json) refuses a second
test scoring or a test run with different checkpoints / settings. Smoke tests and pre-checks use --split val.

Reuse (read-only imports, never edited): eval_ak_test (metrics: pix_metrics = LPIPS/PSNR/SSIM/move/flicker, lat_metrics,
traj_feat, Boot = seeded percentile bootstrap over windows, fd_block = FD-DINOv3 + FD-dyn, split_rows, load_model,
Role, write_video), train_ak (window loader AKWindows 'val', sample_clip for the old FrameNet, DinoFeats, frechet) and
train_ak_pf (pair_angles / unit for the trajectory metrics, and --val_protocol runs train_ak_pf.evaluate() itself on
the same windows = the exact numbers the PF trainer's validation prints for these windows).

Windows: manifest_final.csv rows of the split with chunk_idx 0 (has_jump 0; every window 0 is clean), sorted by
video_id (val = 151 = the PF trainer's val list, asserted; test = 150).
Methods:
  framenet_pf   FrameNet-PF EMA net, FrameNetPF.sample (all k = 1..32 of a window as one batch, bf16 autocast,
                tangent exp-map in fp32), deterministic.
  framenet_old  old FrameNet-ST best (ak_runs/framenet_st/ckpt/top/step_00004000.pt), train_ak.sample_clip (one pass).
  freeze        decoded z0 repeated;  truth  decoded encoder latents of frames 1..32 (reconstruction ceiling).
Decoders: 'pf'   = the PF run's jointly fine-tuned SE2 decoder from the same checkpoint (attention kernel as the run's
                   --dec_sdpa, i.e. as the trainer's validation);
          'base' = the original base SE2 decoder (sphere2-base-imagenet-256px/ep0299.pth = old FrameNet-ST's decoder,
                   attention kernel as stored, as eval_ak_test).
Every method is decoded with BOTH decoders. Headline rows: FrameNet-PF / truth / freeze with the PF decoder, old
FrameNet with its own (base) decoder; the rest are reference rows (e.g. FrameNet-PF through the base decoder isolates
the predictor from the decoder fine-tune).
Metrics (horizon k = 1..32; mean over k, then windows; 95% CI = percentile bootstrap over windows, seeded):
  decoded vs REAL  LPIPS, PSNR, SSIM (+ per k), pixel flicker, pixel-motion ratio (sum_k mean|x_k - x_0|/2 over real;
                   frame 0 = decoded z0, as the trainers), FD-DINOv3 (+ bootstrap CI on headline rows), FD-dyn.
  latent (sphere)  geodesic error to the encoder latent (+ per k), latent motion ratio angle(z0, z^_k) / angle(z0, z_k)
                   (+ per k), latent flicker, step-direction cosine (consecutive steps of log_z0 trajectories, pred vs
                   real, as train_ak_pf.evaluate), distance-profile error |A^_0k - A_0k| (deg) and pairwise shape error
                   (sum (A^ - A)^2 / sum mean(A)^2), latent FD proxy (token-mean trajectories, PCA-32 on seeded train
                   windows).
  paired           per-window bootstrap differences (PF - old, PF - freeze, decoder effects).
Outputs (--out): results_<split>.json, per_window_<split>.npz, charts/*.png, videos/*.mp4 (8 windows, real | decoded
truth (PF dec) | FrameNet-PF (PF dec) | old FrameNet (base dec), 256 px, 8 fps, labelled).

  python 04_video_generation/scripts/eval_ak_pf.py --split val --max_windows 16 --pf_ckpt latest --out /tmp/x          # smoke
  python 04_video_generation/scripts/eval_ak_pf.py --split val --pf_ckpt best                                          # full val
  python 04_video_generation/scripts/eval_ak_pf.py --split test --i_am_final_test --pf_ckpt best                       # ONCE, at the end
"""
import argparse
import csv
import gc
import hashlib
import io
import json
import os
import os.path as osp
import sys
import time

import numpy as np
import torch
import torch.nn.functional as Fn

VID = osp.dirname(osp.dirname(osp.abspath(__file__)))  # <repo>/04_video_generation: spherevideo/, halfsphere/, scripts/
REPO = osp.dirname(VID)  # repository root: sphere/, workspace/, _setup/ (repo-relative paths resolve here)
sys.path.insert(0, REPO)
sys.path.insert(0, VID)
sys.path.insert(0, osp.join(VID, "scripts"))
_argv = sys.argv
sys.argv = [_argv[0], "--fn_run", "/nonexistent", "--ff_run", "/nonexistent", "--split", "val"]
import eval_ak_test as EV  # noqa: E402  (read-only reuse; it imports train_ak the same way)
TA = EV.TA
sys.argv = [_argv[0], "--out", "/nonexistent/eval_ak_pf_unused"]
import train_ak_pf as TP  # noqa: E402  (read-only reuse; parses its args at import time)
sys.argv = _argv
from spherevideo.framenet_pf import FrameNetPF  # noqa: E402
from spherevideo.predict import log_map  # noqa: E402

RUNS = "/fs/gamma-projects/audio/aryanvib/ak_runs"
DEFAULT_OUT = osp.join(REPO, "_setup/ucf/paper/review/ak_pf_final")
GLOBAL_LOCK = osp.join(REPO, "_setup/ucf/paper/review/AK_PF_TEST_LOCK.json")
p = argparse.ArgumentParser()
p.add_argument("--run", default=f"{RUNS}/framenet_pf8", help="FrameNet-PF run dir (read-only)")
p.add_argument("--pf_ckpt", default="best", help="'best' / 'latest' (= <run>/ckpt/<x>.pt) or a path")
p.add_argument("--old_fn_ckpt", default=f"{RUNS}/framenet_st/ckpt/top/step_00004000.pt", help="old FrameNet-ST baseline")
p.add_argument("--split", required=True, choices=["val", "test"])
p.add_argument("--i_am_final_test", action="store_true", help="required for --split test (scored exactly once)")
p.add_argument("--allow_unfinished_run", action="store_true", help="test only: allow scoring although <run>/DONE is missing")
p.add_argument("--max_windows", type=int, default=0, help="val only: evenly strided subset (trainer --val_max rule); 0 = all")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--bs", type=int, default=2, help="windows per data batch")
p.add_argument("--workers", type=int, default=3)
p.add_argument("--base_decoder", type=int, default=1, help="also decode everything with the original base decoder")
p.add_argument("--pf_dec_sdpa", default="run", help="attention kernel of the PF decoder: 'run' = the run's --dec_sdpa "
               "(as its validation), or keep / sdpa / sdpa_fp32 / manual")
p.add_argument("--val_protocol", type=int, default=1, help="also run train_ak_pf.evaluate() on these windows")
p.add_argument("--videos", type=int, default=8)
p.add_argument("--n_boot", type=int, default=10000)
p.add_argument("--n_boot_k", type=int, default=2000)
p.add_argument("--fd_boot", type=int, default=200, help="bootstrap resamples for FD-DINO CIs on the headline rows (0 = off)")
p.add_argument("--latent_fd_train", type=int, default=2048, help="train windows for the latent-FD PCA; 0 = off")
p.add_argument("--retries", type=int, default=30, help="reads of a live checkpoint (replaced atomically by the trainer)")
p.add_argument("--out", default="", help=f"default: {DEFAULT_OUT} (test) or {DEFAULT_OUT}/val (val)")
args = p.parse_args()
EV.args.n_boot, EV.args.n_boot_k, EV.args.seed = args.n_boot, args.n_boot_k, args.seed
T = 32
os.chdir(REPO)  # decoder / LPIPS paths are relative to the repo


# ============================================================================================================ checkpoints
def read_bytes(path):
    """whole file into memory (the trainer os.replace()s ckpt/*.pt; NFS can give ESTALE / short reads): retry."""
    last = None
    for i in range(args.retries):
        try:
            st = os.stat(path)
            with open(path, "rb") as fh:
                buf = fh.read()
            if len(buf) != st.st_size:
                raise IOError(f"short read {len(buf)} / {st.st_size}")
            return buf
        except Exception as ex:  # noqa: BLE001
            last = ex
            print(f"read {path} failed ({ex!r}); retry {i + 1}/{args.retries} in 20 s", flush=True)
            time.sleep(20)
    raise SystemExit(f"could not read {path}: {last!r}")


def resolve_pf(spec):
    path = osp.join(args.run, "ckpt", f"{spec}.pt") if spec in ("best", "latest") else spec
    if not osp.exists(path):
        raise SystemExit(f"checkpoint not found: {path}")
    return osp.abspath(path)


def load_pf(path, dev):
    """-> EMA net (fp32), fine-tuned decoder state (fp32), run args, info. Digest = sha1 of the exact bytes loaded."""
    buf = read_bytes(path)
    digest = hashlib.sha1(buf).hexdigest()
    ck = torch.load(io.BytesIO(buf), map_location="cpu", weights_only=False)
    del buf
    assert ck.get("model") == "framenet_pf", (path, ck.get("model"))
    a = dict(ck["args"])
    net = FrameNetPF(ck["s_k"], width=a["width"], depth=a["depth"], heads=a["heads"], param=a["param"], head_init=a["head_init"])
    net.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in ck["net"].items()})
    dec_sd = {k: (v.float() if v.is_floating_point() else v) for k, v in ck["dec"].items()}
    vm = ck.get("val_metrics") or {}
    info = {"path": path, "digest_sha1": digest, "step": ck.get("step"), "params": sum(q.numel() for q in net.parameters()),
            "arch": {k: a.get(k) for k in ("param", "head_init", "width", "depth", "heads")},
            "decoder": f"{a['dec_job']}/{a['dec_ckpt']} fine-tuned jointly (lr_dec {a.get('lr_dec')}), weights from this checkpoint",
            "run_val_metrics": {k: v for k, v in vm.items() if k != "lpips_k"}}
    del ck
    gc.collect()
    return net.to(dev).eval().requires_grad_(False), dec_sd, a, info


# ============================================================================================================ guards
def guard(out, pf_info, old_info):
    if args.split != "test":
        return None
    if not args.i_am_final_test:
        raise SystemExit("--split test is scored exactly once, at the end: pass --i_am_final_test to confirm")
    if args.max_windows:
        raise SystemExit("--max_windows is a smoke-test option, refused with --split test")
    if not osp.exists(osp.join(args.run, "DONE")) and not args.allow_unfinished_run:
        raise SystemExit(f"{args.run}/DONE missing: the run has not finished (test is scored once, with the final val-selected "
                         f"checkpoint); --allow_unfinished_run overrides")
    if osp.exists(osp.join(out, "results_test.json")):
        raise SystemExit(f"{out}/results_test.json exists: the test split has already been scored (delete it by hand only if that run was invalid)")
    me = {"pf_ckpt": pf_info["path"], "pf_digest": pf_info["digest_sha1"], "old_fn_ckpt": old_info["path"],
          "old_fn_digest": old_info["digest"], "seed": args.seed, "base_decoder": args.base_decoder, "out": osp.abspath(out)}
    for lock in (osp.join(out, "TEST_STARTED.json"), GLOBAL_LOCK):
        if osp.exists(lock):
            prev = json.load(open(lock))
            if prev.get("finished"):
                raise SystemExit(f"{lock}: the FrameNet-PF test split was already scored ({prev}); refusing a second scoring")
            if {k: prev.get(k) for k in me} != me:
                raise SystemExit(f"{lock} records a test run with different checkpoints/settings {prev}: refusing to score test with {me}")
            print(f"WARNING: resuming an unfinished test run with identical checkpoints/settings ({lock})", flush=True)
    os.makedirs(out, exist_ok=True)
    me["started"] = time.strftime("%F %T")
    for lock in (osp.join(out, "TEST_STARTED.json"), GLOBAL_LOCK):
        json.dump(me, open(lock, "w"), indent=1)
    return me


# ============================================================================================================ metrics
def traj_metrics(zh, z0, zk, ii, jj):
    """train_ak_pf.evaluate's trajectory metrics for one window. zh / zk [T,N,D], z0 [N,D] ->
    step_cos (mean over k of cos(consecutive log_z0 steps pred, real)), prof_err (deg), shape_mse, shape_ref (rad^2).
    log_z0(z^_k) / s_k = P(y^) for the tangent parameterisation, so this equals the trainer's tangent-based value."""
    z0e = z0[None].expand(T, -1, -1)
    th, tr = log_map(z0e, zh).reshape(T, -1), log_map(z0e, zk).reshape(T, -1)
    dh, dr = torch.cat([th[:1], th[1:] - th[:-1]]), torch.cat([tr[:1], tr[1:] - tr[:-1]])
    step_cos = float(Fn.cosine_similarity(dh, dr, dim=-1).mean())
    Ah = TP.pair_angles(TP.unit(torch.cat([z0[None], zh]))[None], ii, jj)[0]
    Ar = TP.pair_angles(TP.unit(torch.cat([z0[None], zk]))[None], ii, jj)[0]
    pr = ii == 0
    return {"step_cos": step_cos, "prof_err": float(torch.rad2deg((Ah[pr] - Ar[pr]).abs()).mean()),
            "shape_mse": float((Ah - Ar).square().mean()), "shape_ref": float(Ar.mean().square())}


# ============================================================================================================ charts
COL = {"real": "#0b0b0b", "truth": "#1baf7a", "freeze": "#eda100", "framenet_pf": "#2a78d6", "framenet_old": "#eb6834"}
NAME = {"truth": "decoded truth", "freeze": "freeze", "framenet_pf": "FrameNet-PF", "framenet_old": "old FrameNet-ST"}


def charts(res, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(osp.join(out, "charts"), exist_ok=True)
    ks = np.arange(1, T + 1)
    D, L = res["decoded"], res["latent"]
    has_base = "base" in D

    def plot(fname, title, ylabel, series, hline=None):
        fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=150)
        for name, blk, col, ls, lw in series:
            if blk is None:
                continue
            ax.plot(ks, np.asarray(blk["k"]), color=col, lw=lw, ls=ls, label=name)
            if "k_lo" in blk and lw >= 2:
                ax.fill_between(ks, blk["k_lo"], blk["k_hi"], color=col, alpha=0.10, lw=0)
        if hline is not None:
            ax.axhline(hline, color="#888888", lw=1, ls=":")
        ax.set_xlabel("horizon k (frames at 8 fps)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=11, loc="left")
        ax.grid(alpha=0.25, lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_xlim(1, T)
        ax.legend(frameon=False, fontsize=7)
        fig.tight_layout()
        fig.savefig(osp.join(out, "charts", fname))
        plt.close(fig)
        return f"charts/{fname}"

    files = {}
    for m, lab in (("lpips", "LPIPS vs real (lower is better)"), ("psnr", "PSNR vs real, dB (higher is better)"),
                   ("ssim", "SSIM vs real (higher is better)")):
        ser = [("decoded truth (PF dec)", D["pf"]["truth"][f"{m}_k"], COL["truth"], "--", 2),
               ("freeze (PF dec)", D["pf"]["freeze"][f"{m}_k"], COL["freeze"], ":", 2),
               ("FrameNet-PF (PF dec)", D["pf"]["framenet_pf"][f"{m}_k"], COL["framenet_pf"], "-", 2)]
        if has_base:
            ser += [("old FrameNet-ST (base dec)", D["base"]["framenet_old"][f"{m}_k"], COL["framenet_old"], "-", 2),
                    ("FrameNet-PF (base dec)", D["base"]["framenet_pf"][f"{m}_k"], COL["framenet_pf"], "-.", 1),
                    ("decoded truth (base dec)", D["base"]["truth"][f"{m}_k"], COL["truth"], "-.", 1)]
        else:
            ser += [("old FrameNet-ST (PF dec)", D["pf"]["framenet_old"][f"{m}_k"], COL["framenet_old"], "-", 2)]
        files[m] = plot(f"{m}_k.png", f"Decoded {lab}", m.upper(), ser)
    files["geo_err"] = plot("geo_err_k.png", "Latent geodesic error to the encoder latent (deg)", "degrees", [
        ("freeze (= real motion)", L["freeze"]["err_k"], COL["freeze"], ":", 2), ("FrameNet-PF", L["framenet_pf"]["err_k"], COL["framenet_pf"], "-", 2),
        ("old FrameNet-ST", L["framenet_old"]["err_k"], COL["framenet_old"], "-", 2)])
    files["motion"] = plot("motion_k.png", "Latent motion: angle(z0, z_k) (deg)", "degrees", [
        ("real", L["real"]["move_k"], COL["real"], "-", 2), ("FrameNet-PF", L["framenet_pf"]["move_k"], COL["framenet_pf"], "-", 2),
        ("old FrameNet-ST", L["framenet_old"]["move_k"], COL["framenet_old"], "-", 2)])
    files["motion_ratio"] = plot("motion_ratio_k.png", "Latent motion ratio predicted / real", "ratio", [
        ("FrameNet-PF", L["framenet_pf"]["move_ratio_k"], COL["framenet_pf"], "-", 2),
        ("old FrameNet-ST", L["framenet_old"]["move_ratio_k"], COL["framenet_old"], "-", 2)], hline=1.0)
    dold = D["base"]["framenet_old"] if has_base else D["pf"]["framenet_old"]
    files["pix_motion"] = plot("pix_motion_k.png", "Pixel motion mean|x_k - x_0| (0..1)", "mean abs diff", [
        ("real", D["real"]["move_k"], COL["real"], "-", 2), ("decoded truth (PF dec)", D["pf"]["truth"]["move_k"], COL["truth"], "--", 2),
        ("FrameNet-PF (PF dec)", D["pf"]["framenet_pf"]["move_k"], COL["framenet_pf"], "-", 2),
        (f"old FrameNet-ST ({'base' if has_base else 'PF'} dec)", dold["move_k"], COL["framenet_old"], "-", 2)])
    files["pix_motion_ratio"] = plot("pix_motion_ratio_k.png", "Pixel motion ratio predicted / real", "ratio", [
        ("decoded truth (PF dec)", D["pf"]["truth"]["pix_move_ratio_k"], COL["truth"], "--", 2),
        ("FrameNet-PF (PF dec)", D["pf"]["framenet_pf"]["pix_move_ratio_k"], COL["framenet_pf"], "-", 2),
        (f"old FrameNet-ST ({'base' if has_base else 'PF'} dec)", dold["pix_move_ratio_k"], COL["framenet_old"], "-", 2)], hline=1.0)
    return files


# ============================================================================================================ main
@torch.no_grad()
def main():
    t_start = time.time()
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    out = args.out or (DEFAULT_OUT if args.split == "test" else osp.join(DEFAULT_OUT, "val"))
    tm = {}

    def tick(k, t0):
        torch.cuda.synchronize()
        tm[k] = tm.get(k, 0.0) + time.time() - t0

    t0 = time.time()
    pf_path = resolve_pf(args.pf_ckpt)
    pf, pf_dec_sd, pa, pf_info = load_pf(pf_path, dev)
    old, oa, old_info = EV.load_model(osp.abspath(args.old_fn_ckpt), "framenet", dev)
    tick("load_models", t0)
    lock = guard(out, pf_info, old_info)
    os.makedirs(out, exist_ok=True)
    for k in ("latent_dir", "frames_dir", "T"):
        if pa.get(k) != oa.get(k):
            raise SystemExit(f"PF run and old FrameNet disagree on {k}: {pa.get(k)} vs {oa.get(k)}")
    if (pa["dec_job"], pa["dec_ckpt"]) != (oa["dec_job"], oa["dec_ckpt"]):
        print(f"WARNING: PF base decoder {pa['dec_job']}/{pa['dec_ckpt']} != old FrameNet decoder {oa['dec_job']}/{oa['dec_ckpt']}", flush=True)
    # train_ak's data settings (window loader, split rows, train rows for the PCA) from the old run, frames / latents = PF run
    for k in ("latent_dir", "manifest", "split_col", "drop_jump", "cuts_manifest"):
        setattr(TA.args, k, oa.get(k, getattr(TA.args, k)))
    TA.args.latent_dir, TA.args.frames_dir = pa["latent_dir"], pa["frames_dir"]
    TA.args.temp_split, TA.args.val_max, TA.args.T, TA.args.workers = 0, 0, T, args.workers
    # train_ak_pf's settings for --val_protocol (its evaluate() / ValSet read these module args)
    for k in ("latent_dir", "frames_dir", "split_col"):
        setattr(TP.args, k, pa[k])
    TP.args.T, TP.args.val_bs, TP.args.workers, TP.args.render = T, args.bs, args.workers, 0

    rows, man = EV.split_rows(args.split, TA.args)
    if args.split == "val":  # = train_ak_pf.load_data's val rule (split == val, chunk_idx 0, sorted by video_id)
        pf_man = pa.get("manifest") or osp.join(pa["latent_dir"], "manifest_final.csv")
        pv = sorted((r["video_id"] for r in csv.DictReader(open(pf_man))
                     if r[pa["split_col"]].strip().lower() == "val" and int(r["chunk_idx"]) == 0))
        assert [r["video_id"] for r in rows] == pv, "val selection differs from train_ak_pf"
        if args.max_windows:
            rows = rows[::max(1, len(rows) // args.max_windows)][:args.max_windows]
    W = len(rows)
    vids = [r["video_id"] for r in rows]
    print(f"{args.split}: {W} windows from {man}; FrameNet-PF {pf_path} (step {pf_info['step']}), old FrameNet {old_info['path']} "
          f"(step {old_info['step']}); out {out}", flush=True)

    # decoders (+ LPIPS, DINO) as the trainers
    t0 = time.time()
    from halfsphere.backbone import SE2Backbone
    from halfsphere.metrics import HalfLPIPS
    decs = {}
    bb_pf = SE2Backbone.from_checkpoint(pa["dec_job"], ckpt_fname=pa["dec_ckpt"], dev_dir=pa["dec_dev_dir"], device=dev,
                                        compute_dtype=torch.bfloat16)
    bb_pf.g.encoder = None
    bb_pf.g.decoder.load_state_dict(pf_dec_sd, strict=True)
    del pf_dec_sd
    sd_mode = pa.get("dec_sdpa", "keep") if args.pf_dec_sdpa == "run" else args.pf_dec_sdpa
    if sd_mode != "keep":
        for m in bb_pf.g.decoder.modules():
            if hasattr(m, "sdpa_mode"):
                m.sdpa_mode = sd_mode
    bb_pf.g.requires_grad_(False).eval()
    decs["pf"] = bb_pf
    if args.base_decoder:
        bb_b = SE2Backbone.from_checkpoint(oa["dec_job"], ckpt_fname=oa["dec_ckpt"], dev_dir=oa["dec_dev_dir"], device=dev,
                                           compute_dtype=torch.bfloat16 if oa.get("pix_bf16", 1) else torch.float32)
        bb_b.g.encoder = None
        bb_b.g.requires_grad_(False).eval()
        decs["base"] = bb_b
    lp = HalfLPIPS(dev)
    lp.fn.requires_grad_(False)
    dino = TA.DinoFeats(dev)
    dec = {k: (lambda z, _b=b: torch.cat([_b.decode(z[i:i + 33], 0.0) for i in range(0, z.shape[0], 33)]).float().clamp(-1, 1))
           for k, b in decs.items()}
    tick("load_decoders", t0)

    res = {"split": args.split, "windows": W, "video_ids": vids, "manifest": man, "seed": args.seed,
           "seeds": {"framenet_pf": "deterministic", "framenet_old": "deterministic", "bootstrap": args.seed + 12345,
                     "videos": args.seed + 7, "latent_fd_train": 12345 + args.seed},
           "models": {"framenet_pf": pf_info, "framenet_old": old_info},
           "decoders": {"pf": f"{pa['dec_job']}/{pa['dec_ckpt']} fine-tuned (weights of {pf_path}, step {pf_info['step']}), attention {sd_mode}",
                        **({"base": f"{oa['dec_job']}/{oa['dec_ckpt']} (original; old FrameNet-ST's decoder)"} if args.base_decoder else {})},
           "headline": {"framenet_pf": "decoded.pf.framenet_pf", "truth": "decoded.pf.truth", "freeze": "decoded.pf.freeze",
                        "framenet_old": "decoded.base.framenet_old" if args.base_decoder else "decoded.pf.framenet_old"},
           "smoke": bool(args.split != "test"), "run_best": (json.load(open(osp.join(args.run, "ckpt", "best.json")))
                                                           if osp.exists(osp.join(args.run, "ckpt", "best.json")) else None),
           "window_fp": hashlib.md5(json.dumps([(r["video_id"], r["chunk_idx"]) for r in rows]).encode()).hexdigest()}

    # ---------------- latent-FD PCA, fit on seeded train windows (as eval_ak_test)
    pca = None
    if args.latent_fd_train:
        t0 = time.time()
        tr, _ = EV.split_rows("train", TA.args)
        g = torch.Generator().manual_seed(12345 + args.seed)
        sub = torch.randperm(len(tr), generator=g)[:args.latent_fd_train].tolist()
        dl = TA.loader(TA.AKWindows(tr, "latents", T), TA.ListSampler(sub), 32, args.workers)
        Fx = torch.cat([EV.traj_feat(z[:, 1:].to(dev).float()).cpu() for z, _ in dl]).double()
        mu = Fx.mean(0)
        _, _, Vh = torch.linalg.svd(Fx - mu, full_matrices=False)
        V = Vh[:32].T
        pca = lambda x: ((x.double().cpu() - mu) @ V).numpy()
        res["latent_fd_pca"] = {"train_windows": len(sub), "dims": 32}
        del Fx
        tick("latent_fd_pca", t0)

    # ---------------- main pass
    METH = ("truth", "freeze", "framenet_pf", "framenet_old")
    rng = np.random.default_rng(args.seed + 7)
    vid_set = set(sorted(rng.choice(W, min(args.videos, W), replace=False).tolist())) if args.videos else set()
    P = {d: {m: {k: [] for k in ("lpips", "psnr", "ssim", "move", "flicker")} for m in METH} for d in decs}
    P_real = {"move": [], "flicker": []}
    Lt = {m: {k: [] for k in ("err", "move", "flicker")} for m in ("freeze", "framenet_pf", "framenet_old")}
    Lt["real"] = {"move": [], "flicker": []}
    TJ = {m: {k: [] for k in ("step_cos", "prof_err", "shape_mse", "shape_ref")} for m in ("freeze", "framenet_pf", "framenet_old")}
    Fd = {"real": [], **{f"{d}/{m}": [] for d in decs for m in METH}}
    Tr = {m: [] for m in ("real", "freeze", "framenet_pf", "framenet_old")}
    videos = []
    M_ = T + 1
    ii, jj = torch.triu_indices(M_, M_, 1, device=dev)
    dl = TA.loader(TA.AKWindows(rows, "val", T), TA.ListSampler(list(range(W))), args.bs, args.workers)
    for z, fr, wi_ in dl:
        z = z.to(dev).float()
        real = fr.to(dev).float() / 127.5 - 1  # [B,33,3,H,W]
        z0, zk = z[:, 0], z[:, 1:]
        B = z.shape[0]
        wv = [vids[int(i)] for i in wi_]
        t0 = time.time()
        zpf = torch.stack([pf.sample(z0[b:b + 1], T, chunk=T)[0] for b in range(B)]).float()  # one batch of k = 1..32 per window
        tick("gen_framenet_pf", t0)
        t0 = time.time()
        with EV.Role(oa):
            zold = TA.sample_clip(old, z0, [0] * B, T)
        tick("gen_framenet_old", t0)
        t0 = time.time()
        for b in range(B):
            zfz = z0[b][None].expand(T, -1, -1)
            rm = EV.lat_metrics(zk[b], z0[b], zk[b])
            Lt["real"]["move"].append(rm["move"].cpu().numpy())
            Lt["real"]["flicker"].append(rm["flicker"].cpu().numpy())
            for m, zh in (("freeze", zfz), ("framenet_pf", zpf[b]), ("framenet_old", zold[b])):
                lm = EV.lat_metrics(zh, z0[b], zk[b])
                for k in ("err", "move", "flicker"):
                    Lt[m][k].append(lm[k].cpu().numpy())
                for k, v in traj_metrics(zh, z0[b], zk[b], ii, jj).items():
                    TJ[m][k].append(v)
                Tr[m].append(EV.traj_feat(zh).cpu())
            Tr["real"].append(EV.traj_feat(zk[b]).cpu())
            xr = real[b]
            P_real["move"].append(((xr[1:T + 1] - xr[:1]).abs().mean(dim=(1, 2, 3)) / 2).cpu().numpy())
            P_real["flicker"].append(float((xr[1:] - xr[:-1]).abs().mean() / 2))
            Fd["real"].append(dino(xr[1:]).numpy())
            X = {}
            for d in decs:
                xt = dec[d](z[b])
                xpf = dec[d](torch.cat([z0[b:b + 1], zpf[b]]))
                xold = dec[d](torch.cat([z0[b:b + 1], zold[b]]))
                xfz = xpf[:1].expand(T + 1, -1, -1, -1)  # freeze = decoded z0 (frame 0 of the generated path, as the trainers)
                X[d] = {"truth": xt, "framenet_pf": xpf, "framenet_old": xold}
                for m, x in (("truth", xt), ("freeze", xfz), ("framenet_pf", xpf), ("framenet_old", xold)):
                    for k, v in EV.pix_metrics(x, xr, lp).items():
                        P[d][m][k].append(v.cpu().numpy())
                    Fd[f"{d}/{m}"].append(dino(x[:1]).expand(T, -1).numpy() if m == "freeze" else dino(x[1:]).numpy())
            wi = int(wi_[b])
            if wi in vid_set:
                ob = "base" if "base" in X else "pf"
                names = ["real", "decoded truth (PF dec)", "FrameNet-PF", f"old FrameNet ({ob} dec)"]
                fname = f"{args.split}_{wi:03d}_{wv[b]}.mp4"
                EV.write_video([xr, X["pf"]["truth"], X["pf"]["framenet_pf"], X[ob]["framenet_old"]], names, osp.join(out, "videos", fname))
                videos.append({"file": f"videos/{fname}", "window": wi, "video_id": wv[b], "panels": names,
                               "lpips": {"truth_pf_dec": float(P["pf"]["truth"]["lpips"][-1].mean()),
                                         "framenet_pf": float(P["pf"]["framenet_pf"]["lpips"][-1].mean()),
                                         "framenet_old": float(P[ob]["framenet_old"]["lpips"][-1].mean())}})
            del X
        tick("decode_metrics", t0)
        print(f"  {len(Lt['real']['move'])}/{W} windows  {time.time() - t_start:.0f} s", flush=True)

    # ---------------- aggregate
    t0 = time.time()
    bt = EV.Boot(W, args.seed + 12345)
    A = lambda L: np.stack(L).astype(np.float64)
    rmv = A(P_real["move"])
    D = {"real": {"pix_flicker": bt.mean(A(P_real["flicker"])), "move_k": bt.mean_k(rmv)}}
    per_window = {"video_id": vids}
    Fr = np.stack(Fd["real"])  # [W,T,384]
    fdr = np.random.default_rng(args.seed + 12345)
    fidx = [fdr.integers(0, W, W) for _ in range(args.fd_boot)] if args.fd_boot else None
    head = {("pf", "framenet_pf"), ("pf", "truth"), ("pf", "freeze"), ("base" if args.base_decoder else "pf", "framenet_old")}
    for d in decs:
        D[d] = {}
        for m in METH:
            q = {k: A(v) for k, v in P[d][m].items()}
            blk = {}
            for k in ("lpips", "psnr", "ssim"):
                blk[k] = bt.mean(q[k].mean(1))
                blk[f"{k}_k"] = bt.mean_k(q[k])
                per_window[f"{d}_{m}_{k}"] = EV.r4(q[k].mean(1))
            blk["pix_flicker"] = bt.mean(q["flicker"])
            blk["pix_move_ratio"] = bt.ratio(q["move"].sum(1), rmv.sum(1))
            blk["pix_move_ratio_k"] = bt.ratio_k(q["move"], rmv)
            blk["move_k"] = bt.mean_k(q["move"])
            blk.update(EV.fd_block(np.stack(Fd[f"{d}/{m}"]), Fr, fidx if (d, m) in head else None))
            D[d][m] = blk
    h = Fr[0::2].reshape(-1, 384), Fr[1::2].reshape(-1, 384)
    D["real_halves"] = {"fd_dino": TA.frechet(*h), "fd_dyn": TA.frechet(EV.fd_dyn(Fr[0::2]), EV.fd_dyn(Fr[1::2]))}
    D["frames_per_set"] = int(Fr.shape[0] * Fr.shape[1])
    res["decoded"] = D
    rmo = A(Lt["real"]["move"])
    Lres = {"real": {"move_k": bt.mean_k(rmo), "flicker_k": bt.mean_k(A(Lt["real"]["flicker"])),
                     "move": bt.mean(rmo.mean(1)), "flicker": bt.mean(A(Lt["real"]["flicker"]).mean(1))}}
    for m in ("freeze", "framenet_pf", "framenet_old"):
        q = {k: A(v) for k, v in Lt[m].items()}
        blk = {"err": bt.mean(q["err"].mean(1)), "err_k": bt.mean_k(q["err"]), "move_k": bt.mean_k(q["move"]),
               "move_ratio": bt.ratio(q["move"].sum(1), rmo.sum(1)), "move_ratio_k": bt.ratio_k(q["move"], rmo),
               "flicker": bt.mean(q["flicker"].mean(1)), "flicker_k": bt.mean_k(q["flicker"])}
        mk = np.asarray(blk["move_ratio_k"]["k"])
        blk["move_ratio_k_min"], blk["move_ratio_k_max"] = float(mk.min()), float(mk.max())
        blk["move_ratio_k_frac_within_20pct"] = float((np.abs(mk - 1) <= 0.2).mean())
        tj = {k: np.asarray(v, dtype=np.float64) for k, v in TJ[m].items()}
        blk["prof_err_deg"] = bt.mean(tj["prof_err"])
        blk["shape_mse_rel"] = bt.ratio(tj["shape_mse"], tj["shape_ref"])
        blk["step_cos"] = bt.mean(tj["step_cos"]) if m != "freeze" else None  # freeze: zero steps, direction undefined
        per_window[f"{m}_geo_err"] = EV.r4(q["err"].mean(1))
        per_window[f"{m}_prof_err"] = EV.r4(tj["prof_err"])
        per_window[f"{m}_step_cos"] = EV.r4(tj["step_cos"])
        Lres[m] = blk
    if pca is not None:
        fr_ = pca(torch.stack(Tr["real"]))
        Lres["fd_proxy"] = {m: TA.frechet(pca(torch.stack(Tr[m])), fr_) for m in ("freeze", "framenet_pf", "framenet_old")}
        Lres["fd_proxy"]["real_halves"] = TA.frechet(fr_[0::2], fr_[1::2])
    res["latent"] = Lres
    pw = lambda k: np.asarray(per_window[k], dtype=np.float64)
    ob = "base" if args.base_decoder else "pf"
    pr = {}
    for k in ("lpips", "psnr", "ssim"):
        pr[f"{k}: pf[pf dec] - old[{ob} dec]"] = bt.paired(pw(f"pf_framenet_pf_{k}"), pw(f"{ob}_framenet_old_{k}"))
    pr["lpips: pf[pf dec] - freeze[pf dec]"] = bt.paired(pw("pf_framenet_pf_lpips"), pw("pf_freeze_lpips"))
    if args.base_decoder:
        pr["lpips: old[base dec] - freeze[base dec]"] = bt.paired(pw("base_framenet_old_lpips"), pw("base_freeze_lpips"))
        pr["lpips: pf[base dec] - old[base dec] (same decoder)"] = bt.paired(pw("base_framenet_pf_lpips"), pw("base_framenet_old_lpips"))
        pr["lpips: pf[pf dec] - pf[base dec] (decoder fine-tune)"] = bt.paired(pw("pf_framenet_pf_lpips"), pw("base_framenet_pf_lpips"))
        pr["lpips: truth[pf dec] - truth[base dec] (decoder fine-tune)"] = bt.paired(pw("pf_truth_lpips"), pw("base_truth_lpips"))
    pr["pix_flicker: pf[pf dec] - truth[pf dec]"] = bt.paired(A(P["pf"]["framenet_pf"]["flicker"]), A(P["pf"]["truth"]["flicker"]))
    pr["geo_err: pf - old"] = bt.paired(pw("framenet_pf_geo_err"), pw("framenet_old_geo_err"))
    pr["geo_err: pf - freeze"] = bt.paired(pw("framenet_pf_geo_err"), pw("freeze_geo_err"))
    pr["prof_err: pf - old"] = bt.paired(pw("framenet_pf_prof_err"), pw("framenet_old_prof_err"))
    pr["step_cos: pf - old"] = bt.paired(pw("framenet_pf_step_cos"), pw("framenet_old_step_cos"))
    res["paired"] = pr
    res["per_window"] = per_window
    res["videos"] = videos
    tick("aggregate", t0)
    np.savez_compressed(osp.join(out, f"per_window_{args.split}.npz"), video_ids=np.array(vids),
                        **{f"pix_{d}_{m}_{k}": A(v) for d in P for m in P[d] for k, v in P[d][m].items()},
                        **{f"pix_real_{k}": A(v) for k, v in P_real.items()},
                        **{f"lat_{m}_{k}": A(v) for m in Lt for k, v in Lt[m].items()},
                        **{f"traj_{m}_{k}": np.asarray(v) for m in TJ for k, v in TJ[m].items()})

    # ---------------- the PF trainer's own validation function on these windows (exact val-protocol numbers)
    if args.val_protocol:
        t0 = time.time()
        vp = TP.evaluate(pf, rows, bb_pf, lp, dino, 0, 1, dev, base=True)
        pf.eval()
        Dp = D["pf"]
        vp_c = {"framenet_pf_lpips_diff": vp["lpips"] - Dp["framenet_pf"]["lpips"]["mean"],
                "freeze_lpips_diff": vp["freeze_lpips"] - Dp["freeze"]["lpips"]["mean"],
                "truth_lpips_diff": vp["truth_lpips"] - Dp["truth"]["lpips"]["mean"],
                "pix_move_ratio_diff": vp["pix_move_ratio"] - Dp["framenet_pf"]["pix_move_ratio"]["mean"],
                "lat_err_deg_diff": vp["lat_err_deg"] - Lres["framenet_pf"]["err"]["mean"],
                "lat_move_ratio_diff": vp["lat_move_ratio"] - Lres["framenet_pf"]["move_ratio"]["mean"],
                "step_cos_diff": vp["step_cos"] - Lres["framenet_pf"]["step_cos"]["mean"],
                "prof_err_deg_diff": vp["prof_err_deg"] - Lres["framenet_pf"]["prof_err_deg"]["mean"]}
        res["val_protocol"] = {"framenet_pf": {k: v for k, v in vp.items() if k != "lpips_k"}, "consistency": vp_c}
        tick("val_protocol", t0)

    res["charts"] = charts(res, out)
    res["timing_s"] = {k: round(v, 1) for k, v in tm.items()} | {"total": round(time.time() - t_start, 1)}
    path = osp.join(out, f"results_{args.split}.json")
    json.dump(res, open(path + ".tmp", "w"), indent=1)
    os.replace(path + ".tmp", path)
    if lock is not None:
        lock |= {"finished": time.strftime("%F %T"), "results": path}
        for lk in (osp.join(out, "TEST_STARTED.json"), GLOBAL_LOCK):
            json.dump(lock, open(lk, "w"), indent=1)

    # ---------------- summary
    print(f"\n== {args.split} ({W} windows) ==", flush=True)
    for d in decs:
        for m in METH:
            q = D[d][m]
            star = "*" if (d, m) in head else " "
            print(f"{star}{m:13s}[{d:4s} dec] LPIPS {q['lpips']['mean']:.4f} [{q['lpips']['ci'][0]:.4f},{q['lpips']['ci'][1]:.4f}] "
                  f"PSNR {q['psnr']['mean']:.2f} SSIM {q['ssim']['mean']:.4f} flicker {q['pix_flicker']['mean']:.4f} "
                  f"pix-motion {q['pix_move_ratio']['mean']:.3f} FD-DINO {q['fd_dino']:.2f}", flush=True)
    print(f" real                  flicker {D['real']['pix_flicker']['mean']:.4f}; FD-DINO real halves {D['real_halves']['fd_dino']:.2f}", flush=True)
    for m in ("freeze", "framenet_pf", "framenet_old"):
        q = Lres[m]
        sc = f"{q['step_cos']['mean']:.3f}" if q["step_cos"] else "  -  "
        print(f"latent {m:13s} err {q['err']['mean']:.3f} deg  motion ratio {q['move_ratio']['mean']:.3f} "
              f"(k {q['move_ratio_k_min']:.2f}-{q['move_ratio_k_max']:.2f})  step cos {sc}  profile err {q['prof_err_deg']['mean']:.3f} deg  "
              f"shape {q['shape_mse_rel']['mean']:.4f}  FD-proxy {Lres.get('fd_proxy', {}).get(m, float('nan')):.2f}", flush=True)
    for k, v in res["paired"].items():
        print(f"paired {k:58s} {v['mean_diff']:+.4f} [{v['ci'][0]:+.4f},{v['ci'][1]:+.4f}]", flush=True)
    if "val_protocol" in res:
        print(f"val_protocol consistency {json.dumps({k: round(v, 5) for k, v in res['val_protocol']['consistency'].items()})}", flush=True)
    print(f"timing {json.dumps(res['timing_s'])}\nwrote {path}", flush=True)
    os._exit(0)  # DataLoader workers


if __name__ == "__main__":
    main()
