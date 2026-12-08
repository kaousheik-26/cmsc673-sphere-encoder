"""
Running colored point cloud for autoregressive warp-and-fill (R1): views are
unprojected into one world-frame cloud and the cloud is splatted into new cameras.

Usage (library):
    from se3d.geometry.pointcloud import PointCloud
    pc = PointCloud(device="cuda")
    pc.add_view(rgb, depth, K, w2c, mask, view_id=0, edge_thresh=0.04, erode=2)
    rgb_t, known_t, depth_t = pc.render(K, w2c_target, H, W)
"""
import torch
import torch.nn.functional as F

from se3d.geometry.cameras import unproject_depth
from se3d.geometry.warp import splat_points


def edge_filter(depth, mask, rel_thresh=0.04, erode=2):
    """drop 'flying pixels': erode the mask by `erode` px and remove pixels whose
    depth differs from any 3x3 neighbour by more than rel_thresh * depth."""
    # Erode the mask: min-pool = minus max-pool of the negated mask
    m = mask.float()[None, None]
    if erode > 0:
        m = -F.max_pool2d(-m, 2 * erode + 1, 1, erode)
    # 3x3 max / min depth over mask pixels only (off-mask pixels set to 0 / 1e9 so they never win)
    d = depth[None, None]
    big = torch.where(mask[None, None], d, torch.zeros_like(d))
    dmax = F.max_pool2d(big, 3, 1, 1)
    dmin = -F.max_pool2d(-torch.where(mask[None, None], d, torch.full_like(d, 1e9)), 3, 1, 1)
    jump = torch.maximum(dmax - d, d - dmin) / d.clamp_min(1e-6)
    keep = (m > 0.5) & (jump < rel_thresh)
    return keep[0, 0] & mask


class PointCloud:
    """World-frame points xyz [P,3], colours rgb [P,3] and the view each point came from."""

    def __init__(self, device="cuda"):
        """Start with an empty cloud on `device`."""
        self.xyz = torch.zeros(0, 3, device=device)
        self.rgb = torch.zeros(0, 3, device=device)
        self.view_id = torch.zeros(0, dtype=torch.long, device=device)

    @property
    def n(self):
        """Number of points."""
        return self.xyz.shape[0]

    def add_view(self, rgb, depth, K, w2c, mask, view_id=0, edge_thresh=0.0, erode=0):
        """Unproject the masked pixels of one view and append them; returns the number of points added.

        rgb [H,W,3], depth [H,W], mask [H,W] bool: which pixels to add.
        edge_thresh > 0 removes depth-discontinuity ('flying') pixels first; erode > 0 shrinks the mask first."""
        mask = mask & (depth > 0)
        if edge_thresh > 0 or erode > 0:
            mask = edge_filter(depth, mask, edge_thresh if edge_thresh > 0 else 1e9, erode)
        pw, valid = unproject_depth(depth, K, w2c, mask)
        self.xyz = torch.cat([self.xyz, pw])
        self.rgb = torch.cat([self.rgb, rgb[valid]])
        self.view_id = torch.cat([self.view_id, torch.full((pw.shape[0],), view_id, device=pw.device)])
        return pw.shape[0]

    def render(self, K, w2c, H, W, splat_radius=1):
        """Splat the cloud into camera (K, w2c) at H x W -> rgb [H,W,3], known [H,W], depth [H,W]."""
        return splat_points(self.xyz, self.rgb, K, w2c, H, W, splat_radius)
