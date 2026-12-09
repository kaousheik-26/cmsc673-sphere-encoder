"""Collect the 1-clip overfit runs into _setup/ucf/traj/overfit_all.json for the trajectory page (only finished runs)."""
import json
import os.path as osp

R = "_setup/ucf/paper/review/C_overfit_runs"  # ak_ runs use ../review/ak_overfit
P = "_setup/ucf/traj"
SPEC = {  # tag: (model, how it predicts, pixel loss)
    "fn": ("FrameNet", "frame 0 → all 32 frames", "no"), "flowV": ("Flow", "velocity, all 32 frames jointly", "no"),
    "flowX": ("Flow", "x-prediction, all 32 frames jointly", "no"), "fnPix": ("FrameNet", "frame 0 → all 32 frames", "yes (L1 + LPIPS vs real frames)"),
    "flowPix": ("Flow", "velocity, all 32 frames jointly", "yes (L1 + LPIPS vs real frames)"), "arFN": ("FrameNet", "autoregressive, frame n−1 → n", "no"),
    "arFlow": ("Flow", "autoregressive (velocity), frame n−1 → n", "no")}
RUNS = [  # tag, label, description, result json
    ("fn", "FrameNet, direct", "FrameNet mode: frame 0 → all 32 frames in one pass, latent loss.", "fn_N1_enc_viz.json"),
    ("flowV", "Flow, velocity", "Flow matching, network predicts the velocity (current FrameFlow), latent loss.", "flowV_N1_enc_viz.json"),
    ("flowX", "Flow, x-prediction", "Flow matching, network predicts the clean clip; velocity derived from it.", "flowX_N1_enc_3k.json"),
    ("fnPix", "FrameNet + pixel loss", "FrameNet mode + L1 + LPIPS of decoded frames vs the real frames.", "framenet_N1_enc_pix.json"),
    ("flowPix", "Flow + pixel loss", "Velocity flow + L1 + LPIPS of the decoded clean estimate vs the real frames.", "flow_N1_enc_pix.json"),
    ("arFN", "FrameNet, autoregressive", "Next-frame regression z(n-1) → z(n), rolled out 32 steps from frame 0.", "ar_framenet_N1.json"),
    ("arFlow", "Flow, autoregressive", "Next-frame flow matching z(n-1) → z(n), rolled out 32 steps from frame 0.", "ar_flow_N1.json"),
    ("ak_framenet", "AK wolf: FrameNet, final recipe", "Animal Kingdom clip ASPECCNX (white wolf, frames 3-35). FrameNet, all 32 frames jointly, loss = sphere + 0.3 pixel (16 frames) + 1 motion.", "../ak_overfit/framenet.json"),
    ("ak_flow", "AK wolf: FrameFlow, final recipe", "Animal Kingdom clip ASPECCNX. FrameFlow x-prediction, start frame 0 + 0.5 noise, same loss with pixel term weighted by tau.", "../ak_overfit/flow.json"),
]
clips = []
for tag, label, desc, rj in RUNS:
    vj = osp.join(P, f"overfit_{tag}.json")
    if not (osp.exists(vj) and osp.exists(osp.join(R, rj))):
        continue
    V, O = json.load(open(vj)), json.load(open(osp.join(R, rj)))
    d = O.get("decoded", {})
    if tag.startswith("ak_"):
        last = O["curve"][-1]
        meta = {"err": last["geo_mean"], "spread": last.get("spread"), "lp_target": d.get("pred_vs_decoded_target"), "lp_real": d.get("pred_vs_real"), "lp_ceiling": d.get("target_vs_real_ceiling")}
        desc2 = desc
        c = V["clips"][0]
        clips.append({"clip": label, "trio": {"xyz": c["xyz"], "captured": c["captured"], "angle": c["angle"], "videos": c["videos"], "meta": meta | {"desc": desc2, "model": "FrameNet" if "framenet" in tag else "Flow", "pred": "all 32 jointly" + (", x-prediction, start frame 0 + 0.5 noise" if "flow" in tag else ""), "pix": "yes (0.3, 16 frames)", "targets": "Animal Kingdom encoder latents", "ar": "no"}}})
        continue
    if tag.startswith("ar"):
        last = O["curve"][-1]
        meta = {"err": last["rollout_mean"], "spread": None, "lp_target": d.get("rollout_vs_decoded_target"), "lp_real": d.get("rollout_vs_real"),
                "lp_ceiling": d.get("target_vs_real_ceiling"), "tf": last["teacher_forced_mean"]}
        desc2 = desc + f" Teacher-forced one-step error {last['teacher_forced_mean']:.2f}°."
    else:
        g = O["final"]["bf16_2samples"] if "final" in O else O["curve"][-1]["geo"]
        meta = {"err": g["mean"], "spread": g.get("sample_spread_deg"), "lp_target": d.get("pred0_vs_decoded_target", {}).get("mean"),
                "lp_real": d.get("pred0_vs_real", {}).get("mean"), "lp_ceiling": d.get("target_vs_real_ceiling", {}).get("mean")}
        desc2 = desc
    c = V["clips"][0]
    clips.append({"clip": label, "trio": {"xyz": c["xyz"], "captured": c["captured"], "angle": c["angle"], "videos": c["videos"],
                                          "meta": meta | {"desc": desc2, "model": SPEC[tag][0], "pred": SPEC[tag][1], "pix": SPEC[tag][2], "targets": "actual frames (frozen-encoder latents)", "ar": ("yes: frame n−1 → n, rolled out from frame 0" if tag.startswith("arF") else "no: all 32 frames from frame 0")}| {"desc": desc2}}})
json.dump({"clips": {"train": clips, "test": []}}, open(osp.join(P, "overfit_all.json"), "w"))
print(len(clips), "runs:", [c["clip"] for c in clips])
