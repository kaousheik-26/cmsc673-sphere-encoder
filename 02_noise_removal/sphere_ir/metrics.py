"""
image quality against the clean image: psnr, ssim and lpips.

    psnr    pixel accuracy in dB, higher is better (images in [0, 1])
    ssim    structural similarity, higher is better
    lpips   perceptual difference (AlexNet features), lower is better

usage:
    metrics = Metrics("cuda")
    psnr, ssim, lp = metrics(restored, clean)          # per image, on the cpu
    psnr, ssim, lp = batched_metrics(metrics, restored, clean, bs=16)
"""

import torch


def psnr(x, ref):
    """per-image psnr in dB of [B, ...] images in [0, 1]. identical images
    give 100 dB (the mse is floored at 1e-10)"""
    mse = ((x - ref) ** 2).flatten(1).mean(1)
    return 10 * torch.log10(1.0 / mse.clamp_min(1e-10))


class Metrics:
    """psnr, ssim and lpips of a batch against the clean batch. lpips uses the
    standard AlexNet network (its weights download on first use)"""

    def __init__(self, device):
        """load lpips' AlexNet onto device"""
        # imported here so psnr() works without the lpips package
        import lpips
        from torchmetrics.functional import structural_similarity_index_measure

        self.lpips = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
        self.ssim = structural_similarity_index_measure

    @torch.no_grad()
    def __call__(self, x, ref):
        """per-image psnr, ssim, lpips of x vs ref, both [B, 3, H, W] in [0, 1],
        as three [B] cpu tensors"""
        ssim = self.ssim(x, ref, data_range=1.0, reduction="none")
        lp = self.lpips(x * 2 - 1, ref * 2 - 1).flatten()
        return psnr(x, ref).cpu(), ssim.cpu(), lp.cpu()


def batched_metrics(metrics, x, ref, bs=16):
    """metrics(x, ref) computed bs images at a time, to bound gpu memory"""
    parts = [metrics(x[b:b + bs], ref[b:b + bs]) for b in range(0, len(x), bs)]
    return tuple(torch.cat([p[k] for p in parts]) for k in range(3))
