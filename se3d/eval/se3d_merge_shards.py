"""merge genlab shard dirs <base>_sh{k}of{K} into <base> (samples.pt + eval.json objects, original item order)"""
import json, os, sys, torch
base, K = sys.argv[1], int(sys.argv[2])
sh = [base + f"_sh{k}of{K}" for k in range(K)]
X = [torch.load(f"{d}/samples.pt") for d in sh]; E = [json.load(open(f"{d}/eval.json")) for d in sh]
n = sum(len(x["x"]) for x in X); xs = [None] * n; objs = [None] * n
for k in range(K):
    for j in range(len(X[k]["x"])):
        xs[k + K * j] = X[k]["x"][j]; objs[k + K * j] = E[k]["objects"][j]
os.makedirs(base, exist_ok=True)
torch.save({"x": torch.stack(xs), "seeds": [o["seed"] for o in objs], "spec": X[0]["spec"], "ckpt": X[0]["ckpt"]}, f"{base}/samples.pt")
json.dump({"spec": E[0]["spec"], "ckpt": E[0]["ckpt"], "tau": E[0].get("tau"), "objects": objs, "merged_from": sh}, open(f"{base}/eval.json", "w"))
print("MERGED", n, base)
