# 01 · Intrinsic properties of the SE2 latent

What does the Sphere Encoder 2 latent already "know" about an image, and how is the latent space shaped?

| Folder | Question | Guide |
|---|---|---|
| [`experiments/intrinsics/`](experiments/intrinsics/) | Can one learned latent edit (a geodesic move on the latent sphere) make the frozen SE2 decoder output **depth, surface normals or segmentation** instead of RGB? | [README](experiments/intrinsics/README.md) |
| [`experiments/followup/`](experiments/followup/) | Follow-ups: adaptive edits, direct probes, binary sky-mask controls, measured-depth (DIODE) evaluation | [README](experiments/followup/README.md) |
| [`latent_bias/`](latent_bias/) | Is there a **systematic bias** (a shared direction) in the spherical latent space, where does it come from, and does removing it help the edit round trip? | [README](latent_bias/README.md) |
| [`roundtrip_prior/`](roundtrip_prior/) | **Double-diffusion round trip:** is the class-independent content code preserved when an image is edited A → B → A? | [README](roundtrip_prior/README.md) |

## Running

Run everything from the **repository root** (the shared `sphere` package and `workspace/` live there):

```bash
# intrinsics / follow-up (the `experiments` package lives in 01_intrinsic/)
PYTHONPATH=01_intrinsic python -m experiments.intrinsics.traverse --help
python 01_intrinsic/experiments/intrinsics/reproduce.py verify
PYTHONPATH=01_intrinsic python -m pytest 01_intrinsic/experiments      # unit tests

# latent bias and round-trip probes
PYTHONPATH=$PWD python 01_intrinsic/latent_bias/latent_bias.py --help
PYTHONPATH=$PWD python 01_intrinsic/roundtrip_prior/roundtrip_prior.py --help
```
