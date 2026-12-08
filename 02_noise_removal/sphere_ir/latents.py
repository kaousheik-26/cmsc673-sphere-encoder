"""
latent-space math, on plain tensors (no model needed).

a sphere encoder latent is [B, N, D] (N tokens of D channels). angles and
shifts treat each latent as one long vector. the damage direction of a damage
type is the average shift (damaged minus clean latent, both at unit norm)
over many images. the one-step fix subtracts it.

usage:
    d = mean_shift(z_damaged_raw, z_clean_unit)      # [1, N, D]
    z_fixed = corrected(z_raw, d, alpha=1.0)
    angle_deg(z_a.flatten(1), z_b.flatten(1), dim=1)  # per image, degrees
"""

import torch
import torch.nn.functional as F

# the direction scales (alpha) the experiments try. 1 subtracts exactly the
# mean shift
ALPHA_GRID = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0)


def unit(z):
    """each latent of a batch [B, ...] scaled to unit norm"""
    return z / z.flatten(1).norm(dim=1).view(-1, *([1] * (z.dim() - 1)))


def mean_shift(z_damaged_raw, z_clean_unit):
    """the damage direction: mean of unit(damaged) minus clean latents, [1, ...]"""
    return (unit(z_damaged_raw) - z_clean_unit).mean(0, keepdim=True)


def corrected(z_raw, d, alpha):
    """subtract alpha times the direction d, scaled to each latent's own norm
    (d is built from unit latents). alpha = 0 returns z_raw unchanged"""
    return z_raw - alpha * z_raw.flatten(1).norm(dim=1).view(-1, *([1] * (z_raw.dim() - 1))) * d


def angle_deg(a, b, dim):
    """angle in degrees between a and b along dim. uses the chord length, so it
    stays accurate for small angles where acos of a cosine does not"""
    a = a / a.norm(dim=dim, keepdim=True)
    b = b / b.norm(dim=dim, keepdim=True)
    return torch.rad2deg(2 * torch.asin(((a - b).norm(dim=dim) / 2).clamp(max=1)))


def pearson(a, b):
    """per-row pearson correlation of two [B, K] tensors"""
    a = a - a.mean(1, keepdim=True)
    b = b - b.mean(1, keepdim=True)
    return (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1) + 1e-12)


def consistency_with_others(shift):
    """per image: cosine between its shift and the mean shift of all other
    images. 0 means unrelated directions, 1 one shared direction. shift is
    [B, K]"""
    others = (shift.sum(0, keepdim=True) - shift) / (len(shift) - 1)
    return F.cosine_similarity(shift, others, dim=1)


def consistency_by_group(shift, groups):
    """per image: cosine between its shift and (cross) the mean shift of images
    of other groups, and (same) the mean shift of the other images of its own
    group (nan for a group of one). shift is [B, ...], groups one label per
    image. returns two [B] cpu tensors"""
    flat = shift.flatten(1)
    cross, same = torch.zeros(len(flat)), torch.full((len(flat),), float("nan"))
    for g in set(groups):
        inside = torch.tensor([x == g for x in groups])
        mask = inside.to(flat.device)
        others = flat[~mask].mean(0, keepdim=True)
        cross[inside] = F.cosine_similarity(flat[mask], others).cpu()
        if inside.sum() > 1:
            loo = (flat[mask].sum(0, keepdim=True) - flat[mask]) / (inside.sum().item() - 1)
            same[inside] = F.cosine_similarity(flat[mask], loo).cpu()
    return cross, same
