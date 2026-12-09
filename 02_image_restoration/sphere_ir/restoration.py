"""
the two restoration methods.

restoration loop (SP^3, Man et al., arXiv 2606.16396, algorithm 1):
    x_0 = op.init(y)
    for each angle a_k of a schedule:
        x = op.prox(decode(rotate(encode(x), a_k)), y, mu)   # mu = 0: no anchor

one-step latent fix:
    x = decode(encode(y) - alpha * |z| * d)     # d: the damage direction

a schedule string gives the latent noise angle of each pass: "30" is one
pass at 30 degrees, "10x20" twenty passes at 10, "60-15x4" four passes going
linearly from 60 down to 15.

randomness (the latent noise of each pass) comes from torch's global
generator, so callers seed it with torch.manual_seed for repeatable runs.

usage:
    angles = parse_schedule("10x3")
    x, kept = restore(model, y, labels, angles, op, mu=25.0, init="adjoint", ptdtype=ptdtype)
    x = one_step_fix(model, y, d, labels, ptdtype)
"""

import torch

from sphere_ir.latents import corrected
from sphere_ir.model import decode, encode_raw, latent, project

PASS_ANGLE = 10.0  # latent noise angle (degrees) of one pass in every experiment


def parse_schedule(spec):
    """'30' -> [30], '30x3' -> [30, 30, 30], '60-15x4' -> [60, 45, 30, 15]"""
    head, _, steps = spec.partition("x")
    steps = int(steps) if steps else 1
    start, _, end = head.partition("-")
    start = float(start)
    end = float(end) if end else start
    if steps == 1:
        return [start]
    return [start + (end - start) * k / (steps - 1) for k in range(steps)]


@torch.no_grad()
def restore(model, y, labels, angles, op, mu, init, ptdtype, keep_steps=()):
    """the restoration loop from x_0 = op.init(y, init), one pass per angle,
    anchored when mu > 0. returns the final image and {step: image} for the
    1-indexed steps in keep_steps"""
    x, kept = op.init(y, init), {}
    for k, angle in enumerate(angles, start=1):
        x = op.prox(project(model, x, labels, angle, ptdtype), y, mu).clamp(0, 1)
        if k in keep_steps:
            kept[k] = x
    return x, kept


@torch.no_grad()
def restore_from_latent(model, z_raw, y, labels, op, mu, passes, ptdtype, angle=PASS_ANGLE):
    """the restoration loop whose first pass decodes a given latent (for
    example one corrected by the damage direction) instead of encoding x_0.
    with z_raw = encode_raw(op.init(y)) this is exactly restore()"""
    x = decode(model, z_raw, labels, ptdtype, angle=angle)
    for k in range(passes):
        if k > 0:
            x = project(model, x, labels, angle, ptdtype)
        if mu > 0:
            x = op.prox(x, y, mu).clamp(0, 1)
    return x


@torch.no_grad()
def one_step_fix(model, y, d, labels, ptdtype, alpha=1.0):
    """the one-step latent fix: encode the damaged image, subtract alpha times
    the damage direction d once, decode with no added noise"""
    return decode(model, corrected(encode_raw(model, y, ptdtype), d, alpha), labels, ptdtype)


@torch.no_grad()
def encode_damaged(model, ptdtype, clean, op, seed, encode="init", bs=8):
    """damage clean images batch by batch (draws from one generator seeded with
    seed) and encode them. returns a dict:
        y        the damaged images
        z_clean  unit-norm latents of the clean images
        z_in     raw latents of what is encoded: op.init(y) (encode="init",
                 what the loop's first pass sees) or y itself ("damaged")
        t        each batch's haze transmission (patchy haze is drawn per
                 batch, so the anchor needs the map of its own batch)"""
    gen = torch.Generator().manual_seed(seed)
    out = {"y": [], "z_clean": [], "z_in": [], "t": []}
    for b in range(0, clean.shape[0], bs):
        y = op.degrade(clean[b:b + bs], gen)
        out["t"].append(op.t)
        out["y"].append(y)
        out["z_clean"].append(latent(model, clean[b:b + bs], ptdtype))
        x_in = op.init(y, "adjoint") if encode == "init" else y
        out["z_in"].append(encode_raw(model, x_in, ptdtype))
    return {k: (v if k == "t" else torch.cat(v)) for k, v in out.items()}
