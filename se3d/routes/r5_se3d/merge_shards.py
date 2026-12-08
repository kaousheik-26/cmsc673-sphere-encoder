"""
Merge the shard folders of one scoreboard method (<base>_sh{k}of{K}, written by scoreboard.py --shard k --nshard K)
into <base>: samples.pt and eval.json objects in the original item order (shard k holds items k, k + K, ...).

Command line:
    python -m se3d.routes.r5_se3d.merge_shards <base dir> <K>
"""
import argparse
import json
import os

import torch


def interleave(parts):
    """Lists of shard items (shard k holds items k, k + K, ...) -> one list in the original order."""
    K = len(parts); out = [None] * sum(len(q) for q in parts)
    for k, q in enumerate(parts):
        for j, v in enumerate(q):
            out[k + K * j] = v
    return out


def merge(base, K):
    """Merge the K shard folders of `base` into `base`. Returns the number of merged items."""
    sh = [base + f"_sh{k}of{K}" for k in range(K)]
    X = [torch.load(f"{d}/samples.pt") for d in sh]; E = [json.load(open(f"{d}/eval.json")) for d in sh]
    xs = interleave([list(x["x"]) for x in X]); objs = interleave([e["objects"] for e in E])
    os.makedirs(base, exist_ok=True)
    torch.save({"x": torch.stack(xs), "seeds": [o["seed"] for o in objs], "spec": X[0]["spec"], "ckpt": X[0]["ckpt"]}, f"{base}/samples.pt")
    json.dump({"spec": E[0]["spec"], "ckpt": E[0]["ckpt"], "tau": E[0].get("tau"), "objects": objs, "merged_from": sh}, open(f"{base}/eval.json", "w"))
    return len(xs)


def main(argv=None):
    """Command line: merge the shards of one scoreboard method."""
    p = argparse.ArgumentParser(description="Merge scoreboard shard folders <base>_sh{k}of{K} into <base>.")
    p.add_argument("base"); p.add_argument("K", type=int)
    a = p.parse_args(argv)
    print("MERGED", merge(a.base, a.K), a.base)


if __name__ == "__main__":
    main()
