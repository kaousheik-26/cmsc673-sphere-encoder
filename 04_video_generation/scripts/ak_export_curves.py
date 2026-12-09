import json, csv, sys, os, datetime
O = sys.argv[1]
D = sys.argv[2] if len(sys.argv) > 2 else O
os.makedirs(D, exist_ok=True)
BIN = 100
tr, va = {}, []
for line in open(os.path.join(O, "log.jsonl")):
    try: r = json.loads(line)
    except Exception: continue
    if "val_lpips" in r: va.append(r); continue
    if "loss" not in r: continue
    b = ((r["step"] - 1) // BIN + 1) * BIN
    tr.setdefault(b, []).append(r)
mt = os.path.getmtime(os.path.join(O, "log.jsonl"))
last_el = max(rs[-1]["elapsed_s"] for rs in tr.values()) if tr else 0
utc = lambda e: datetime.datetime.fromtimestamp(mt - (last_el - e), datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
cols = ["loss", "flow", "lpips_raw", "lat_raw", "dir_cos", "move_ratio", "gnorm", "lr"]
with open(os.path.join(D, "train.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["step"] + cols + ["elapsed_h", "at_utc"])
    for b in sorted(tr):
        rs = tr[b]
        w.writerow([rs[-1]["step"]] + [f"{sum(x[c] for x in rs)/len(rs):.5g}" for c in cols] + [f"{rs[-1]['elapsed_s']/3600:.4f}", utc(rs[-1]['elapsed_s'])])
vm = [("lpips", "val_lpips"), ("freeze_lpips", "val_freeze_lpips"), ("truth_lpips", "val_truth_lpips"),
      ("fd_dino", "val_fd_dino"), ("freeze_fd_dino", "val_freeze_fd_dino"),
      ("lat_err_deg", "val_lat_err_deg"), ("best2_err_deg", "val_best2_lat_err_deg"), ("dir_deg", "val_dir_deg"),
      ("motion", "val_pix_move_ratio"), ("truth_motion", "val_truth_pix_move_ratio"),
      ("flicker", "val_pix_flicker"), ("real_flicker", "val_real_pix_flicker")]
with open(os.path.join(D, "val.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["step"] + [a for a, _ in vm])
    for r in va: w.writerow([r["step"]] + [f"{r[k]:.4f}" for _, k in vm])
print(len(tr), "train bins,", len(va), "val rows")
