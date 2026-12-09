"""Reference predictors and metrics for latent frame prediction."""
import torch

from halfsphere.geometry import f


def geo_deg(a, b):
    """Geodesic angle in degrees, accurate for small angles (asin of half the chord)."""
    a, b = a.flatten(1).float(), b.flatten(1).float()
    c = (a / a.norm(dim=1, keepdim=True) - b / b.norm(dim=1, keepdim=True)).norm(dim=1)
    return torch.rad2deg(2 * torch.asin((c / 2).clamp(max=1)))


def slerp_to(z0, mu, a):
    """Per-sample slerp from z0 towards mu by fraction a (shape [B]); mu broadcastable to z0."""
    mu = mu.expand_as(z0)
    za, zb = z0.flatten(1), mu.flatten(1)
    cos = ((za * zb).sum(1) / (za.norm(dim=1) * zb.norm(dim=1))).clamp(-1 + 1e-7, 1 - 1e-7)
    th = torch.acos(cos)
    so = torch.sin(th).clamp_min(1e-7)
    v = lambda x: x.view(-1, *([1] * (z0.ndim - 1)))
    return f(v(torch.sin((1 - a) * th) / so) * z0 + v(torch.sin(a * th) / so) * mu)


@torch.no_grad()
def fit_alpha(store, mu, H, split="train", start_every_s=1.0, grid=81, amax=0.8, cls=0):
    """Per-horizon shrink fraction a_k minimising mean geodesic error on `split` windows of class `cls`."""
    W = [w for w in store.eval_windows(split, H, start_every_s) if store.meta[w[2]]["cls"] == store.classes[cls]]
    P = torch.tensor([(s, s + k, k) for s, km, _ in W for k in range(1, km + 1)], device=store.device)
    A = torch.linspace(0, amax, grid, device=store.device)
    e = torch.zeros(grid, H + 1, dtype=torch.float64, device=store.device)
    for i in range(0, P.shape[0], 256):
        s, t, k = P[i:i + 256].unbind(1)
        z0, zt = store.Z[s].float(), store.Z[t].float()
        for j in range(grid):
            e[j].index_add_(0, k, geo_deg(slerp_to(z0, mu[None], A[j].expand(k.shape[0])), zt).double())
    return torch.cat([torch.zeros(1, device=store.device), A[e[:, 1:].argmin(0)]])


class MeanShrink(torch.nn.Module):
    """z_k = slerp(z0, mu_class, a_k). mu: [C, ...] class means, alpha: [H+1]. Call with t = k / H."""

    def __init__(self, mu, alpha, H):
        super().__init__()
        self.register_buffer("mu", mu)
        self.register_buffer("alpha", alpha)
        self.H = H

    def forward(self, z0, t, c=None):
        k = (t * self.H).round().long()
        mu = self.mu[c] if c is not None else self.mu[:1]
        return slerp_to(z0.float(), mu, self.alpha[k])


class ShrinkResidual(torch.nn.Module):
    """FrameNet residual around the mean-shrink prediction: out = exp_base(net(z0, t)). Zero-init == MeanShrink."""

    def __init__(self, net, shrink):
        super().__init__()
        self.net, self.shrink = net, shrink

    def forward(self, z0, t, c=None):
        return self.net(z0, t, base=self.shrink(z0, t, c))
