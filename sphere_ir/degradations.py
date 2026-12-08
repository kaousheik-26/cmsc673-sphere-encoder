"""
the damage models, on [0, 1] images of shape [B, 3, H, W].

each damage type is a known operator A plus optional gaussian sensor noise n:
    y = A(x) + n
and the Operator class gives everything the restoration needs from it:
    forward(x)        A(x)
    adjoint(r)        A^T r (A is linear except for overexposure's clipping)
    prox(z, y, mu)    argmin_x  mu ||A(x) - y||^2 + ||x - z||^2  (the anchor)
    undo(y)           A reversed by formula, no model (haze, exposure)
    init(y, mode)     the starting point of the restoration loop
    degrade(x, gen)   draws a damaged image (haze map and noise from gen)

blur is a circular convolution, so its anchor step is solved exactly in the
fourier domain.

usage:
    op = Operator("deblur", 4.0, image_size=512, device="cuda")
    y = op.degrade(x, torch.Generator().manual_seed(0))
    x = op.prox(decoded, y, mu=25.0)
"""

import math

import torch
import torch.nn.functional as F

from sphere_ir.tasks import DAMAGES

HAZE_AIRLIGHT = 0.9  # gray level of the haze
EXPOSURE_TASKS = ("underexpose", "overexpose")


def gaussian_otf(sigma, size, device):
    """fourier transform of a centered, normalized 2d gaussian kernel (radius
    3 sigma), for circular convolution on a size x size image"""
    radius = max(1, math.ceil(3 * sigma))
    t = torch.arange(-radius, radius + 1, device=device, dtype=torch.float32)
    k1 = torch.exp(-0.5 * (t / sigma) ** 2)
    k1 = k1 / k1.sum()
    psf = torch.zeros(size, size, device=device)
    psf[: 2 * radius + 1, : 2 * radius + 1] = k1[:, None] * k1[None, :]
    # move the kernel's center to pixel (0, 0) so the blur does not shift
    psf = torch.roll(psf, shifts=(-radius, -radius), dims=(0, 1))
    return torch.fft.fft2(psf)


class Operator:
    """one damage at one strength: y = A(x) + n, with the exact anchor step

    task        a key of sphere_ir.tasks.DAMAGES
    level       its strength (see tasks.py for what it means per task)
    meas_noise  extra gaussian noise std for every task but denoise, whose
                level already is the noise std
    haze_map    "uniform": one transmission everywhere. "patchy": a smooth
                random map per image between level and 1, drawn in degrade()
    """

    def __init__(self, task, level, image_size, device, meas_noise=0.0, haze_map="uniform"):
        """set up the operator (the blur's transfer function, the haze's
        transmission) for one task and strength"""
        self.task, self.level, self.haze_map = task, level, haze_map
        self.noise = level if task == "denoise" else meas_noise
        if task == "deblur":
            self.otf = gaussian_otf(level, image_size, device)
        # haze transmission: a scalar, or a [B, 1, H, W] map drawn per batch in
        # degrade(), so forward/adjoint/prox act on the last degraded batch
        self.t = level

    def forward(self, x):
        """A(x), without noise"""
        if self.task == "denoise":
            return x
        if self.task == "deblur":
            return torch.fft.ifft2(torch.fft.fft2(x) * self.otf).real
        if self.task == "dehaze":
            return x * self.t + HAZE_AIRLIGHT * (1 - self.t)
        if self.task == "underexpose":
            return x * self.level
        if self.task == "overexpose":
            return (x * self.level).clamp(max=1)
        raise ValueError(self.task)

    def adjoint(self, r):
        """A^T r. for haze the constant airlight term drops out, for
        overexposure this is the adjoint of the unclipped scaling"""
        if self.task == "denoise":
            return r
        if self.task == "deblur":
            return torch.fft.ifft2(torch.fft.fft2(r) * self.otf.conj()).real
        if self.task == "dehaze":
            return r * self.t
        if self.task in EXPOSURE_TASKS:
            return r * self.level
        raise ValueError(self.task)

    def undo(self, y):
        """the damage reversed by formula with no model (the baseline that
        needs no learning), or None when there is no closed form"""
        if self.task == "dehaze":
            return ((y - HAZE_AIRLIGHT * (1 - self.t)) / self.t).clamp(0, 1)
        if self.task in EXPOSURE_TASKS:
            return (y / self.level).clamp(0, 1)
        return None

    def init(self, y, mode):
        """starting point x_0 of the restoration loop: "y" is the measurement,
        "adjoint" is A^T y (SP^3's choice for denoising and deblurring). haze
        starts from y, since A^T y only scales it down. exposure starts from
        the undone exposure, since A^T y would make a dark image darker"""
        if mode == "adjoint" and self.task in EXPOSURE_TASKS:
            return self.undo(y)
        if mode == "adjoint" and self.task != "dehaze":
            return self.adjoint(y).clamp(0, 1)
        return y

    def prox(self, z, y, mu):
        """the anchor: the image closest to z that, damaged, matches y.
        argmin_x mu ||A(x) - y||^2 + ||x - z||^2, solved exactly. mu <= 0
        returns z (no anchor)"""
        if mu <= 0:
            return z
        if self.task == "denoise":
            return (mu * y + z) / (mu + 1)
        if self.task == "deblur":
            num = mu * self.otf.conj() * torch.fft.fft2(y) + torch.fft.fft2(z)
            den = mu * self.otf.abs() ** 2 + 1
            return torch.fft.ifft2(num / den).real
        if self.task == "dehaze":
            t, c = self.t, HAZE_AIRLIGHT * (1 - self.t)
            return (mu * t * (y - c) + z) / (mu * t * t + 1)
        k = self.level
        linear = (mu * k * y + z) / (mu * k * k + 1)
        if self.task == "underexpose":
            return linear
        if self.task == "overexpose":
            # clipped pixels only say k x >= 1: keep z if it already is that
            # bright, else pull it up to the clipping point. unclipped pixels
            # use the linear anchor
            up = torch.where(z * k >= 1, z, (mu * k + z) / (mu * k * k + 1))
            return torch.where(y >= 1, up, linear)
        raise ValueError(self.task)

    def degrade(self, x, generator):
        """draw y = A(x) + n, clipped to [0, 1]. random numbers (haze map,
        noise) come from generator on the cpu, so results do not depend on
        the device"""
        if self.task == "dehaze" and self.haze_map == "patchy":
            # smooth random field in [0, 1] per image -> t in [level, 1]
            B, _, H, W = x.shape
            u = torch.randn((B, 1, 4, 4), generator=generator, device="cpu")
            u = F.interpolate(u.to(x.device), size=(H, W), mode="bicubic", align_corners=True)
            lo = u.amin(dim=(2, 3), keepdim=True)
            hi = u.amax(dim=(2, 3), keepdim=True)
            u = (u - lo) / (hi - lo)
            self.t = self.level + (1 - self.level) * u
        # overexposure saturates after the sensor noise, so clip at the end
        y = x * self.level if self.task == "overexpose" else self.forward(x)
        if self.noise > 0:
            n = torch.randn(x.shape, generator=generator, device="cpu")
            y = y + self.noise * n.to(x.device)
        return y.clamp(0, 1)


def sample_levels(lo, hi, n, seed):
    """n strengths drawn uniformly in [lo, hi] (a fixed seed gives fixed draws)"""
    u = torch.rand(n, generator=torch.Generator().manual_seed(seed))
    return (lo + (hi - lo) * u).tolist()


def random_levels(task, n, seed):
    """n strengths drawn uniformly over a task's analysis range in tasks.py"""
    levels = DAMAGES[task].levels
    return sample_levels(min(levels), max(levels), n, seed)


def degrade_each(task, x, levels, image_size, device, meas_noise, seed, offset=0):
    """damage each image of x at its own strength (patchy haze). image i draws
    from seed * 1000 + offset + i, so a set damaged in chunks (offset = the
    chunk's start) gets the same draws as the whole set at once"""
    out = []
    for i, lv in enumerate(levels):
        op = Operator(task, lv, image_size, device, meas_noise, "patchy")
        out.append(op.degrade(x[i:i + 1], torch.Generator().manual_seed(seed * 1000 + offset + i)))
    return torch.cat(out)
