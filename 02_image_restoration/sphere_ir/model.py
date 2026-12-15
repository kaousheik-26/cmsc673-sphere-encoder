"""
loading a sphere encoder checkpoint, and moving images in and out of its
latent space.

images are [B, 3, H, W] in [0, 1]. the model works in [-1, 1] and in
bfloat16 (cfg.dtype), so every function here converts on the way in and out.

    load_model(...)        the EMA weights of a checkpoint folder, ready to run
    encode_raw(...)        image -> latent exactly as the encoder outputs it
    latent(...)            image -> latent scaled to unit norm
    decode(...)            latent -> image, optionally rotated toward noise
    project(...)           one pass of the loop: encode, rotate, decode
    null_labels(...)       the "no class" decoder label, for unconditional use

usage:
    model, cfg, ptdtype = load_model("workspace", "sphere2-large-flowers-512px", "cuda")
    z = encode_raw(model, x, ptdtype)
    x_hat = decode(model, z, null_labels(model, len(x), "cuda"), ptdtype)
"""

import glob
import json
import logging
import os.path as osp
from types import SimpleNamespace

import torch

logger = logging.getLogger("sphere_ir")

# parts that checkpointed / distributed / compiled training adds to names. the
# longest first: removing "module." first would mangle the checkpoint wrapper
_WRAPPER_PREFIXES = ("_checkpoint_wrapped_module.", "module.", "._orig_mod")


def clean_state_dict(state):
    """strip the wrapper prefixes training adds to parameter names, so the
    weights load into a plain model"""
    out = {}
    for k, v in state.items():
        for prefix in _WRAPPER_PREFIXES:
            k = k.replace(prefix, "")
        out[k] = v
    return out


def load_model(dev_dir, job_dir, device, ckpt_fname=None):
    """build the model of <dev_dir>/experiments/<job_dir>/cfg.json and load the
    EMA weights of its latest checkpoint (or ckpt_fname). returns the model in
    eval mode, its config and its compute dtype"""
    # imported here so the rest of this module works without the model code
    from sphere.builder import build_model

    exp_dir = osp.join(dev_dir, "experiments", job_dir)
    with open(osp.join(exp_dir, "cfg.json")) as f:
        cfg = SimpleNamespace(**json.load(f))
    model = build_model(cfg, for_train=False)

    ckpts = sorted(glob.glob(osp.join(exp_dir, "ckpt", "*.pth")))
    ckpt_path = osp.join(exp_dir, "ckpt", ckpt_fname) if ckpt_fname else ckpts[-1]
    logger.info(f"loading ema weights from {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", mmap=True, weights_only=False)
    state = clean_state_dict(ckpt["ema_model"] if "ema_model" in ckpt else ckpt["model"])
    msgs = model.load_state_dict(state, strict=False)
    if msgs.missing_keys or msgs.unexpected_keys:
        logger.warning(f"missing: {msgs.missing_keys} unexpected: {msgs.unexpected_keys}")

    ptdtype = {"float32": torch.float32, "bfloat16": torch.bfloat16}[cfg.dtype]
    model.to(device=device, dtype=ptdtype, memory_format=torch.channels_last)
    model.eval().requires_grad_(False)
    return model, cfg, ptdtype


def _autocast(x, ptdtype):
    """mixed precision on the tensor's device, on only for half-size dtypes"""
    return torch.autocast(device_type=x.device.type, dtype=ptdtype,
                          enabled=ptdtype in (torch.bfloat16, torch.float16))


def null_labels(model, n, device):
    """n copies of the decoder's "no class" label"""
    return torch.full((n,), model.num_classes, device=device)


@torch.no_grad()
def encode_raw(model, x, ptdtype):
    """the encoder's output as is, in float32, so that decoding it unchanged
    reproduces the restoration loop exactly"""
    with _autocast(x, ptdtype):
        return model.encode((x * 2 - 1).to(ptdtype)).float()


@torch.no_grad()
def latent(model, x, ptdtype):
    """the latent scaled to unit norm (the whole latent as one vector), as
    used for angles and shifts"""
    z = encode_raw(model, x, ptdtype)
    return z / z.flatten(1).norm(dim=1).view(-1, 1, 1)


@torch.no_grad()
def decode(model, z, labels, ptdtype, angle=0.0):
    """decode a latent to an image. the model first projects it onto its
    sphere and, for angle > 0, rotates it that many degrees toward random
    noise (one pass of the loop uses 10)"""
    with _autocast(z, ptdtype):
        zz, alpha = model.spherify(z.to(ptdtype), angle)
        x = model.decoder(zz, labels, alpha=alpha).float()
    return (x * 0.5 + 0.5).clamp(0, 1)


@torch.no_grad()
def project(model, x, labels, angle, ptdtype):
    """one pass of the loop: P(x) = decode(rotate(encode(x), angle))"""
    with _autocast(x, ptdtype):
        z = model.encode((x * 2 - 1).to(ptdtype))
        z, alpha = model.spherify(z, angle)
        x = model.decoder(z, labels, alpha=alpha).float()
    return (x * 0.5 + 0.5).clamp(0, 1)


def batched(fn, x, bs=8):
    """fn applied to x in batches of bs along the first dim, concatenated"""
    return torch.cat([fn(x[b:b + bs]) for b in range(0, len(x), bs)])
