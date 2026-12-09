"""
the damage types studied, in one table.

every experiment reads its damage settings from here, so adding a damage
type means one new entry (plus its forward model in degradations.py).

strength ("level") means, per damage type:
    deblur       std of the gaussian blur kernel, in pixels at 512px
    denoise      std of additive gaussian noise, pixels in [0, 1]
    dehaze       transmission in the densest haze patch (lower is heavier)
    underexpose  exposure factor below 1 (too dark)
    overexpose   exposure factor above 1, highlights clipped (too bright)

usage:
    from sphere_ir.tasks import DAMAGES, STUDIED
    blur = DAMAGES["deblur"]
    blur.levels, blur.anchor_weight, blur.label(12.0)   # (2.0, ...), 1000.0, '12px'
"""

from dataclasses import dataclass
from typing import Callable, Tuple


@dataclass(frozen=True)
class FigureSetting:
    """what the labeled comparison figure of a damage type shows"""

    level: float             # strength shown
    weight: float            # anchor (data) weight of the anchored columns
    passes: Tuple[int, ...]  # passes shown, for the loop and the anchored loop


@dataclass(frozen=True)
class Damage:
    """one damage type and the settings every experiment shares"""

    id: str                  # task id used on the command line, e.g. "deblur"
    name: str                # short display name, e.g. "Blur"
    what: str                # what the strength measures, for table headers
    unit: str                # unit appended to a strength in tables ("px", "x" or "")
    levels: Tuple[float, ...]  # strengths of the analysis at 512px, mild to heavy
    noise: float             # extra measurement noise std on top of the damage
    anchor_weight: float     # recommended anchor weight (0 = no anchor)
    passes: int              # recommended number of passes
    label: Callable[[float], str]       # fixed strength -> text, e.g. "12px"
    label_fine: Callable[[float], str]  # any strength -> text with decimals
    figure: FigureSetting    # settings of its comparison figure
    figure_title: str        # title format, filled with level and noise
    undo_name: str = ""      # what "undo, no model" reverses, "" if impossible

    def title(self, level, noise=None):
        """the comparison figure's title at a given strength"""
        return self.figure_title.format(level=level, noise=self.noise if noise is None else noise)


DAMAGES = {
    d.id: d for d in [
        Damage(
            id="deblur", name="Blur", what="Gaussian blur std", unit="px",
            levels=(2.0, 4.0, 6.0, 8.0, 12.0), noise=0.0, anchor_weight=1000.0, passes=3,
            label=lambda v: f"{v:g}px", label_fine=lambda v: f"{v:.1f}px",
            figure=FigureSetting(level=12.0, weight=1000.0, passes=(1, 3, 5)),
            figure_title="Deblurring (Gaussian blur std {level:g}px)",
        ),
        Damage(
            id="denoise", name="Noise", what="noise std", unit="",
            levels=(0.1, 0.2, 0.3, 0.4, 0.5), noise=0.0, anchor_weight=0.0, passes=1,
            label=lambda v: f"{v:g}", label_fine=lambda v: f"{v:.2f}",
            figure=FigureSetting(level=0.5, weight=0.05, passes=(1, 2, 3)),
            figure_title="Denoising (noise std {level:g})",
        ),
        Damage(
            id="dehaze", name="Haze", what="transmission in the densest patch", unit="",
            levels=(0.5, 0.3, 0.2, 0.1), noise=0.02, anchor_weight=25.0, passes=3,
            label=lambda v: f"{v:.0%}", label_fine=lambda v: f"{v:.0%}",
            figure=FigureSetting(level=0.1, weight=25.0, passes=(1, 3, 5)),
            figure_title="Dehazing (patchy haze, densest patch keeps {level:.0%} of the image, "
                         "+ noise {noise:g})",
            undo_name="haze",
        ),
        Damage(
            id="underexpose", name="Too dark", what="exposure factor", unit="x",
            levels=(0.15, 0.1, 0.05), noise=0.01, anchor_weight=0.0, passes=1,
            label=lambda v: f"x{v:g}", label_fine=lambda v: f"x{v:.2f}",
            # no weight beats the plain loop on lpips. 100 has the best psnr
            figure=FigureSetting(level=0.05, weight=100.0, passes=(1, 2, 3)),
            figure_title="Too dark (exposure x{level:g}, + noise {noise:g})",
            undo_name="exposure",
        ),
        Damage(
            id="overexpose", name="Too bright", what="exposure factor", unit="x",
            levels=(1.5, 2.0, 3.0, 4.0), noise=0.01, anchor_weight=10.0, passes=2,
            label=lambda v: f"x{v:g}", label_fine=lambda v: f"x{v:.1f}",
            figure=FigureSetting(level=4.0, weight=10.0, passes=(1, 3, 5)),
            figure_title="Too bright (exposure x{level:g}, highlights clipped, + noise {noise:g})",
            undo_name="exposure",
        ),
    ]
}

# the four damage types the readme and website report on. underexposure is
# supported but behaves like noise, so it is not part of the write-up
STUDIED = ("deblur", "denoise", "dehaze", "overexpose")


def severity(task, level):
    """a number that grows with the damage. haze strength is a transmission and
    underexposure a factor below 1, so for those two lower is heavier"""
    return -level if task in ("dehaze", "underexpose") else level


def heaviest(task):
    """the heaviest analysis strength of a damage type"""
    return max(DAMAGES[task].levels, key=lambda lv: severity(task, lv))


def strength_groups(task, levels):
    """indices of levels sorted from mild to heavy, and that order split into
    thirds: {"all", "mild", "medium", "heavy"}"""
    order = sorted(range(len(levels)), key=lambda i: severity(task, levels[i]))
    thirds = [order[k * len(order) // 3:(k + 1) * len(order) // 3] for k in range(3)]
    return {"all": order, "mild": thirds[0], "medium": thirds[1], "heavy": thirds[2]}
