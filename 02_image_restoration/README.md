# 02 · Image restoration and inverse problems with SE2

Can the pretrained Sphere Encoder repair damaged images (blur, noise, haze, overexposure) by looping
encode → add a little latent noise → decode, with or without a data-consistency anchor? And can the same one-step
latent fix remove Gaussian-splatting artifacts? The full user guide, results and commands are in
[`inverse/README.md`](inverse/README.md).

| Folder | Contents |
|---|---|
| [`sphere_ir/`](sphere_ir/) | shared library: damage models, the restoration loop, the one-step latent fix, metrics, figures |
| [`inverse/`](inverse/) | the restoration experiments (one script each) and the results page |
| [`baselines/`](baselines/) | comparison with all-in-one restoration models |
| [`splat/`](splat/) | sparse-view Gaussian splatting + the latent fix on its renders |
| [`tests/`](tests/) | unit tests (CPU only, no checkpoint needed) |

## Running

```bash
python 02_image_restoration/inverse/serve.py              # results page at http://localhost:8000
python 02_image_restoration/inverse/run_inverse.py --help # every script prints its options
python -m pytest 02_image_restoration                     # unit tests (or: cd 02_image_restoration && python -m pytest)
```

Scripts find `sphere_ir` (this folder) and `sphere` / `workspace/` (repository root) from their own location, so they
can be run from any directory.
