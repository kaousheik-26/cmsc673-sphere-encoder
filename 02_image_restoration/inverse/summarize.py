"""
collect the result files into the readme tables and the website's data.

prints the markdown tables used in inverse/README.md and writes the json data
blocks of the results page (index.html), which the page's script turns into
its tables and charts. reads, under <dev_dir>/inverse/<job_dir>/:
    analysis/<task>/summary.csv   32 val images, every strength (the curves)
    <figure run>/summary.csv      the 10 val images shown in each figure
    latent/direct_summary.json    the one-step latent fix (shift_direct.py)
    latent/random_strength.json   the same fix at random strengths (shift_random.py)
    latent/random_ntrain.json     its direction from more training images
                                  (shift_random_ntrain.py)
and <dev_dir>/baselines/results_allinone/summary.json, the comparison with
PromptIR, DA-CLIP and InstructIR at 256px (baselines/compare.py).

usage:
    python 02_image_restoration/inverse/summarize.py
"""

import argparse
import csv
import json
import os.path as osp
import re
import sys
from collections import defaultdict

HERE = osp.dirname(osp.abspath(__file__))
GROUP = osp.dirname(HERE)  # 02_image_restoration: sphere_ir
REPO = osp.dirname(GROUP)  # repository root: the shared sphere package and workspace/
sys.path[:0] = [GROUP, REPO]

from sphere_ir.tasks import DAMAGES, STUDIED  # noqa: E402

# where each damage type's figure and its 10-image metrics run are
FIGURES = {
    "deblur": ("figures/deblur_12.jpg", "strong10/deblur_12"),
    "denoise": ("figures/denoise_0.5.jpg", "strong10/denoise_0.5"),
    "dehaze": ("figures/dehaze_0.1.jpg", "haze/val10_undo"),
    "overexpose": ("figures/overexpose_4.jpg", "exposure/over_val10"),
}
BASELINE_METHODS = ["degraded", "undo", "loop", "one-step", "promptir", "daclip", "instructir"]


def read_summary(path):
    """a run_inverse.py summary.csv as {level: {config: {step: (psnr, ssim,
    lpips, n)}}}"""
    out = defaultdict(lambda: defaultdict(dict))
    with open(path) as f:
        for row in csv.DictReader(f):
            out[float(row["level"])][row["config"]][int(row["step"])] = (
                float(row["psnr"]), float(row["ssim"]), float(row["lpips"]), int(row["n"]))
    return out


def point(v, step=None):
    """one (psnr, ssim, lpips, n) result, rounded for the page"""
    return {"step": step, "psnr": round(v[0], 2), "ssim": round(v[1], 3), "lpips": round(v[2], 3)}


def mu_of(config):
    """the anchor weight of a config: '10x5|mu=25' -> 25.0, references -> None"""
    m = re.search(r"\|mu=(.+)$", config)
    return float(m.group(1)) if m else None


def level_block(configs):
    """one strength for the page: the references plus the pass-by-pass curve of
    each anchor weight"""
    block = {"degraded": point(configs["degraded"][0]), "n": configs["degraded"][0][3]}
    if "undo-no-model" in configs:
        block["undo"] = point(configs["undo-no-model"][1])
    block["curves"] = {}
    for config, steps in configs.items():
        mu = mu_of(config)
        if mu is not None:
            block["curves"][f"{mu:g}"] = [point(steps[k], k) for k in sorted(steps)]
    return block


def best(curve):
    """the pass of a curve with the lowest lpips"""
    return min(curve, key=lambda p: p["lpips"])


def anchor_helps(task_data):
    """does the anchored loop beat the plain loop on lpips at every strength?"""
    mu = f"{task_data['mu']:g}"
    return all(best(lv["curves"][mu])["lpips"] < best(lv["curves"]["0"])["lpips"]
               for lv in task_data["levels"])


def compact(x):
    """a whole float as an int (12.0 -> 12), so the page's json stays short"""
    return int(x) if float(x).is_integer() else x


def fmt(q):
    """'psnr / lpips' as the tables show it"""
    return f"{q['psnr']:.1f} / {q['lpips']:.3f}"


def task_data(root, task):
    """everything the page shows about one damage type"""
    damage = DAMAGES[task]
    figure, figure_run = FIGURES[task]
    analysis = read_summary(osp.join(root, "analysis", task, "summary.csv"))
    shown = read_summary(osp.join(root, figure_run, "summary.csv"))
    levels = sorted(analysis, reverse=task == "dehaze")  # mild -> heavy
    return {
        "id": task, "name": damage.name, "what": damage.what, "unit": damage.unit,
        "figure": figure, "figure_level": compact(damage.figure.level),
        "figure_passes": list(damage.figure.passes), "mu": compact(damage.figure.weight),
        "levels": [{"level": lv, **level_block(analysis[lv])} for lv in levels],
        "figure_metrics": level_block(shown[float(damage.figure.level)]),
    }


def replace_data_blocks(html, blocks):
    """put each payload in the page's <script id=... type="application/json">
    block of that id. raises ValueError when a block is missing"""
    for block_id, payload in blocks:
        text = json.dumps(payload, separators=(",", ":"))
        html, n = re.subn(rf'(<script id="{block_id}" type="application/json">).*?(</script>)',
                          lambda m: m.group(1) + text + m.group(2), html, flags=re.S)
        if n != 1:
            raise ValueError(f'no "{block_id}" block found')
    return html


def print_tables(data, direct, rnd, ntrain, base):
    """the markdown tables of the readme. also adds each damage type's best
    restoration loop to direct (shown next to the one-step fix)"""
    for t in data:
        mu = f"{t['mu']:g}"
        undo = "undo" in t["levels"][0]
        print(f"\n### {t['name']} ({t['what']}), 32 val images\n")
        head = "| Strength | Degraded |" + (" Undo, no model |" if undo else "")
        head += " No anchor: best (pass) | Anchored: best (pass) |"
        print(head)
        print("|" + " --- |" * (head.count("|") - 1))
        for lv in t["levels"]:
            loop, anch = best(lv["curves"]["0"]), best(lv["curves"][mu])
            row = f"| {lv['level']:g}{t['unit']} | {fmt(lv['degraded'])} |"
            row += f" {fmt(lv['undo'])} |" if undo else ""
            row += f" {fmt(loop)} ({loop['step']}) | {fmt(anch)} ({anch['step']}) |"
            print(row)

    print("\n### One-step latent fix, heaviest strength, 32 val images\n")
    print("| Damage | Damaged | Encode, decode | Encode, subtract, decode | Best restoration loop |")
    print("| --- | --- | --- | --- | --- |")
    for t in data:
        r, heavy = direct[t["id"]], t["levels"][-1]
        assert r["level"] == heavy["level"], (t["id"], r["level"], heavy["level"])
        helps = anchor_helps(t)
        loop = best(heavy["curves"][f"{t['mu']:g}" if helps else "0"])
        r["best_loop"] = {**loop, "anchored": helps}
        print(f"| {t['name']} {heavy['level']:g}{t['unit']} | {fmt(r['damaged'])} | "
              f"{fmt(r['decode_without_subtraction'])} | {fmt(r['decode_with_subtraction'])} "
              f"(alpha {r['alpha']:g}) | {fmt(loop)} |")

    print("\n### One-step latent fix at random strengths, 96 val images\n")
    print("| Damage | Damaged | No fix | Random-strength direction | Heaviest-strength direction "
          "| Exact strength (oracle) |")
    print("| --- | --- | --- | --- | --- | --- |")
    for t in data:
        r = rnd[t["id"]]
        g = r["groups"]["all"]
        print(f"| {t['name']}, {r['range'][0]} to {r['range'][1]} | "
              + " | ".join(fmt(g[k]) for k in ["damaged", "none", "random", "heaviest", "exact"]) + " |")

    print("\n### Random-strength direction from more training images, 96 val images\n")
    print("| Training images | " + " | ".join(t["name"] for t in data) + " |")
    print("| --- |" + " --- |" * len(data))
    for n in [0] + ntrain[data[0]["id"]]["num_train"]:
        print(f"| {'none (no fix)' if n == 0 else f'{n:,}'} | "
              + " | ".join(fmt(ntrain[t["id"]]["val"][str(n)]["all"]) for t in data) + " |")

    print("\n### Comparison with baselines, 256px, 32 val images\n")
    print("| Damage | Strength | " + " | ".join(BASELINE_METHODS) + " |")
    print("|" + " --- |" * (len(BASELINE_METHODS) + 2))
    for task, levels in base["results"].items():
        for level, r in levels.items():
            print(f"| {task} | {level} | "
                  + " | ".join(fmt(r[m]) if m in r else "" for m in BASELINE_METHODS) + " |")


def main():
    """print the result tables and refresh the data blocks of index.html"""
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--dev_dir", default=osp.join(REPO, "workspace"))
    p.add_argument("--job_dir", default="sphere2-large-flowers-512px")
    p.add_argument("--html", default=osp.join(HERE, "index.html"))
    args = p.parse_args()
    root = osp.join(args.dev_dir, "inverse", args.job_dir)

    def load(*parts):
        """a json file under the joined path"""
        with open(osp.join(*parts)) as f:
            return json.load(f)

    data = [task_data(root, task) for task in STUDIED]
    direct = load(root, "latent", "direct_summary.json")
    rnd = load(root, "latent", "random_strength.json")
    ntrain = load(root, "latent", "random_ntrain.json")
    base = load(args.dev_dir, "baselines", "results_allinone", "summary.json")
    print_tables(data, direct, rnd, ntrain, base)

    with open(args.html) as f:
        html = f.read()
    html = replace_data_blocks(html, [("results", data), ("direct", direct), ("random", rnd),
                                      ("ntrain", ntrain), ("baselines", base)])
    with open(args.html, "w") as f:
        f.write(html)
    print(f"\nwrote the data blocks of {args.html}")


if __name__ == "__main__":
    main()
