"""
Unit tests for se3d/geometry/render_mesh.py (textured OBJ loading, view saving, nvdiffrast render).
Mesh loading and saving run on CPU; the render test needs a GPU.

Run: python -m pytest se3d/tests/test_geometry_render_mesh.py -q
"""
import numpy as np
import pytest
import torch
from PIL import Image

from se3d.geometry import render_mesh as R
from se3d.geometry.cameras import orbit_w2c, syncdreamer_K

OBJ = """mtllib model.mtl
usemtl tex
v -1 -2 0
v 1 -2 0
v 1 2 0
v -1 2 0
vt 0 0
vt 1 0
vt 1 1
vt 0 1
f 1/1 2/2 3/3
f 1/1 3/3 4/4
"""


def _quad(tmp_path, with_texture=True, with_uv=True):
    obj = OBJ if with_uv else "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n"
    (tmp_path / "model.obj").write_text(obj)
    if with_texture:
        (tmp_path / "model.mtl").write_text("newmtl tex\nmap_Kd texture.png\n")
        Image.fromarray(np.full((4, 4, 3), 200, np.uint8)).save(tmp_path / "texture.png")
    return str(tmp_path / "model.obj")


def test_textured_mesh_normalises_and_rotates_to_z_up(tmp_path):
    m = R.TexturedMesh(_quad(tmp_path), device="cpu")
    v = m.v.numpy()
    ext = v.max(0) - v.min(0)
    assert ext.max() == pytest.approx(1.0)
    assert np.allclose((v.max(0) + v.min(0)) / 2, 0.0)
    assert ext[2] == pytest.approx(1.0) and ext[1] == pytest.approx(0.0)  # OBJ y (long side) -> world z
    assert m.f.dtype == torch.int32 and m.f.shape == (2, 3)
    assert m.tex.shape[0] == 1 and m.tex.shape[-1] == 3
    assert torch.allclose(m.tex, torch.full_like(m.tex, 200 / 255))
    assert torch.allclose(m.vn.norm(dim=-1), torch.ones(4))


def test_uv_rows_are_flipped(tmp_path):
    m = R.TexturedMesh(_quad(tmp_path), device="cpu")
    assert set(m.uv[:, 1].tolist()) == {0.0, 1.0}
    assert m.uv.shape == (4, 2)


def test_missing_uv_raises(tmp_path):
    with pytest.raises(ValueError):
        R.TexturedMesh(_quad(tmp_path, with_texture=False, with_uv=False), device="cpu")


def test_save_view_writes_rgba_and_depth(tmp_path):
    view = {"rgb": torch.ones(4, 5, 3), "alpha": torch.zeros(4, 5), "depth": torch.full((4, 5), 2.5)}
    R.save_view(str(tmp_path / "v"), view)
    img = np.array(Image.open(tmp_path / "v.png"))
    assert img.shape == (4, 5, 4) and (img[..., :3] == 255).all() and (img[..., 3] == 0).all()
    d = np.load(tmp_path / "v_depth.npy")
    assert d.dtype == np.float32 and np.allclose(d, 2.5)


@pytest.mark.gpu
def test_render_quad_facing_camera(tmp_path):
    pytest.importorskip("nvdiffrast")
    mesh = R.TexturedMesh(_quad(tmp_path), device="cuda")
    view = R.Renderer().render(mesh, syncdreamer_K(32), orbit_w2c(0, 0, 2.0), 32, 32)
    assert view["rgb"].shape == (32, 32, 3) and view["alpha"].shape == (32, 32)
    assert view["alpha"][16, 16] > 0.99 and view["alpha"][0, 0] == 0
    assert view["depth"][16, 16].item() == pytest.approx(2.0, abs=0.05)
    assert (view["rgb"][0, 0] == 1.0).all()
