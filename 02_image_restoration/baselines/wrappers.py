"""
wrappers around three published all-in-one restoration models, each called on
a batch of [B, 3, H, W] images in [0, 1] and returning restored images in [0, 1]:

    PromptIR    (Potlapalli et al., NeurIPS 2023) blind, one network
    DACLIP      (Luo et al., ICLR 2024) blind, diffusion guided by a
                damage-aware CLIP, 100 steps
    InstructIR  (Conde et al., ECCV 2024) told the damage in a sentence

each wrapper loads its official code and weights from a clone of the
authors' repository (see 02_image_restoration/inverse/README.md, Setup):
    <baselines_dir>/PromptIR      ckpt/model.ckpt
    <baselines_dir>/daclip-uir    pretrained/daclip_ViT-B-32.pt, universal-ir.pth
    <baselines_dir>/InstructIR    models/im_instructir-7d.pt, lm_instructir-7d.pt

usage:
    promptir = PromptIR("workspace/baselines/PromptIR", "cuda")
    restored = promptir(damaged)
    restored, task_read = InstructIR(...)(damaged, "Please remove the blur from this photo")
"""

import os.path as osp
import sys

import numpy as np
import torch
import torch.nn.functional as F

# the tasks InstructIR's text head can recognize, in its output order
INSTRUCTIR_TASKS = ["noise", "blur", "rain", "haze", "low-light", "enhancement", "upsampling"]


def isolated(paths, names, build):
    """run build() with paths first on sys.path, then restore sys.path and
    forget the modules whose top-level package is in names.

    the three repositories ship top-level packages with the same common names
    (models, utils, net, ...), so each must be imported on its own and its
    packages dropped before the next one is imported"""
    saved = list(sys.path)
    sys.path[:0] = paths
    try:
        return build()
    finally:
        sys.path[:] = saved
        for m in [m for m in sys.modules if m.split(".")[0] in names]:
            del sys.modules[m]


class PromptIR:
    """PromptIR's official all-in-one checkpoint (trained on noise, rain, haze)"""

    def __init__(self, repo_dir, device):
        """load the network and checkpoint from a clone of the PromptIR repo"""

        def build():
            """import the repo's network, load the weights (inside isolated)"""
            from net.model import PromptIR as Net
            ck = torch.load(osp.join(repo_dir, "ckpt/model.ckpt"), map_location="cpu", weights_only=False)
            net = Net(decoder=True)
            # the lightning checkpoint stores the network under "net."
            net.load_state_dict({k[4:]: v for k, v in ck["state_dict"].items() if k.startswith("net.")})
            return net.to(device).eval()

        self.net = isolated([repo_dir], {"net", "utils"}, build)

    @torch.no_grad()
    def __call__(self, y):
        """restore a batch"""
        return self.net(y).clamp(0, 1)


class DACLIP:
    """DA-CLIP's universal restoration model: an IR-SDE diffusion model (100
    steps) conditioned on DA-CLIP's image and damage embeddings"""

    CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
    CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

    def __init__(self, repo_dir, device):
        """load the diffusion model, DA-CLIP and the SDE from a clone of the
        daclip-uir repo, with the authors' test options"""
        uir = osp.join(repo_dir, "universal-image-restoration")

        def build():
            """import the repo's code, load the weights (inside isolated)"""
            import open_clip
            import options as option
            import utils as util
            from models import create_model
            opt = option.dict_to_nonedict(option.parse(
                osp.join(uir, "config/daclip-sde/options/test.yml"), is_train=False))
            opt["path"]["pretrain_model_G"] = osp.join(repo_dir, "pretrained/universal-ir.pth")
            opt["path"]["daclip"] = osp.join(repo_dir, "pretrained/daclip_ViT-B-32.pt")
            # the checkpoints store numpy scalars under their numpy 1 names
            safe = [(np._core.multiarray.scalar, "numpy.core.multiarray.scalar"), np.dtype,
                    type(np.dtype("float64")), type(np.dtype("float32")), type(np.dtype("int64"))]
            with torch.serialization.safe_globals(safe):
                model = create_model(opt)
                clip, _ = open_clip.create_model_from_pretrained("daclip_ViT-B-32",
                                                                 pretrained=opt["path"]["daclip"])
            sde_opt = opt["sde"]
            sde = util.IRSDE(max_sigma=sde_opt["max_sigma"], T=sde_opt["T"], schedule=sde_opt["schedule"],
                             eps=sde_opt["eps"], device=model.device)
            sde.set_model(model.model)
            return model, clip.to(device).eval(), sde

        packages = {"open_clip", "options", "utils", "models", "data"}
        self.model, self.clip, self.sde = isolated([osp.join(uir, "config/daclip-sde"), uir], packages, build)
        self.mean = torch.tensor(self.CLIP_MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(self.CLIP_STD, device=device).view(1, 3, 1, 1)
        self.device = device

    def clip_input(self, y):
        """what DA-CLIP's CLIP sees: the image at 224px, CLIP-normalized"""
        c = F.interpolate(y, size=224, mode="bicubic", align_corners=False)
        return (c - self.mean) / self.std

    @torch.no_grad()
    def __call__(self, y):
        """restore a batch, as the authors' predict.py does: CLIP embeddings
        from a 224px view, then the reverse diffusion from a noised y"""
        with torch.autocast("cuda"):
            img_ctx, deg_ctx = self.clip.encode_image(self.clip_input(y), control=True)
        lq = y.cpu()
        self.model.feed_data(self.sde.noise_state(lq), lq, text_context=deg_ctx.float(),
                             image_context=img_ctx.float())
        self.model.test(self.sde)
        return self.model.output.to(self.device).clamp(0, 1)


class InstructIR:
    """InstructIR's official 7-task model, steered by a text instruction"""

    def __init__(self, repo_dir, device):
        """load the image model, the text encoder and the task head from a
        clone of the InstructIR repo (the text encoder downloads on first use)"""

        def weights(name):
            """a checkpoint of the repo's models/ folder"""
            return torch.load(osp.join(repo_dir, "models", name), map_location="cpu")

        def build():
            """import the repo's code, load the weights (inside isolated)"""
            from models import instructir
            from text.models import LanguageModel, LMHead
            model = instructir.create_model(input_channels=3, width=32, enc_blks=[2, 2, 4, 8],
                                            middle_blk_num=4, dec_blks=[2, 2, 2, 2], txtdim=256)
            model = model.to(device).eval()
            model.load_state_dict(weights("im_instructir-7d.pt"))
            head = LMHead(embedding_dim=384, hidden_dim=256, num_classes=7).to(device).eval()
            head.load_state_dict(weights("lm_instructir-7d.pt"))
            return model, LanguageModel(model="TaylorAI/bge-micro-v2"), head

        self.model, self.lm, self.head = isolated([repo_dir], {"models", "text", "utils"}, build)
        self.device = device

    @torch.no_grad()
    def __call__(self, y, prompt):
        """restore a batch following the prompt. also returns the task the
        model read from the prompt (one of INSTRUCTIR_TASKS)"""
        embd, pred = self.head(self.lm(prompt).to(self.device))
        x = self.model(y, embd.expand(len(y), -1))
        return x.clamp(0, 1), INSTRUCTIR_TASKS[int(pred.argmax())]
