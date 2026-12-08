"""
labeled comparison figures and plain image grids.

draw_figure lays out one row per image and one column per method, with a
title, a header per column and each tile's psnr / lpips under it. a "|" in a
column label starts a second header line. a column whose psnr is None (the
clean images) shows the image name instead.

usage:
    cols = [("Clean", clean, None, None),
            ("Degraded", y, psnr_y, lpips_y),
            ("Anchored, 3 passes|(data weight 25)", x, psnr_x, lpips_x)]
    draw_figure("Deblurring (Gaussian blur std 12px)", cols, names, tile=384).save("fig.png")
    save_grid([[a1, a2], [b1, b2]], "grid.png", tile=256, mode="crop")
"""

import os.path as osp

import matplotlib
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

FONT_DIR = osp.join(osp.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf")
PAD, HEAD, FOOT, TITLE_H = 6, 40, 22, 34  # spacing in pixels


def font(size, bold=False):
    """DejaVu Sans, shipped with matplotlib, so figures look the same anywhere"""
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(osp.join(FONT_DIR, name), size)


def to_pil(img, tile):
    """[3, H, W] in [0, 1] -> tile x tile PIL image (antialiased resize)"""
    t = F.interpolate(img[None], size=tile, mode="bilinear", antialias=True)[0]
    arr = (t.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round()
    return Image.fromarray(arr.astype(np.uint8))


def figure_size(n_cols, n_rows, tile):
    """(width, height) of a draw_figure canvas"""
    return n_cols * (tile + PAD) + PAD, TITLE_H + HEAD + n_rows * (tile + FOOT + PAD) + PAD


def draw_figure(title, cols, names, tile):
    """the labeled figure as a PIL image. cols: [(label, images [N, 3, H, W],
    psnr [N] or None, lpips [N] or None)], names: one per row"""
    nimg = len(names)
    cell = tile + PAD
    canvas = Image.new("RGB", figure_size(len(cols), nimg, tile), "white")
    draw = ImageDraw.Draw(canvas)
    f_title, f_text = font(20, bold=True), font(14)

    draw.text((PAD, PAD + 6), title, font=f_title, fill="black")
    y0 = PAD + TITLE_H
    for c, (label, *_) in enumerate(cols):
        for li, line in enumerate(label.split("|")):
            draw.text((PAD + c * cell + tile // 2, y0 + 2 + li * 17), line,
                      font=f_text, fill="black", anchor="mt")
    y0 += HEAD
    for i in range(nimg):
        for c, (_, imgs, psnr, lp) in enumerate(cols):
            x = PAD + c * cell
            canvas.paste(to_pil(imgs[i], tile), (x, y0))
            if psnr is None:
                text, color = names[i], "gray"
            else:
                text, color = f"{psnr[i]:.1f} dB   LPIPS {lp[i]:.3f}", "black"
            draw.text((x + tile // 2, y0 + tile + 3), text, font=f_text, fill=color, anchor="mt")
        y0 += tile + FOOT + PAD
    return canvas


def save_grid(rows, path, tile, mode):
    """save rows (lists of [3, H, W] images in [0, 1]) as one unlabeled grid.
    mode "crop" keeps a tile x tile center crop at full resolution, "resize"
    shrinks each image to tile x tile"""

    def fit(t):
        """one image cut or shrunk to tile x tile"""
        if mode == "crop":
            H, W = t.shape[-2:]
            top, left = (H - tile) // 2, (W - tile) // 2
            return t[:, top:top + tile, left:left + tile]
        return F.interpolate(t[None], size=tile, mode="bilinear", antialias=True)[0]

    grid = torch.cat([torch.cat([fit(t) for t in row], dim=2) for row in rows], dim=1)
    arr = (grid.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round()
    Image.fromarray(arr.astype(np.uint8)).save(path)
