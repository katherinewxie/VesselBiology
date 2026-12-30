"""Blood wall and lumen prediction for the Stage I follow-up.

The prospective model has two logits. The replay path takes only the two
blood channels from a stored ensemble. It isolates the effect of removing
output competition while retaining the original training and input channels.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from arborst.common import require

if TYPE_CHECKING:
    import pandas as pd

    from arborst.xenium import Grid

LABELS = ("blood_wall", "blood_lumen")


def new_model(n_channels, filters=(16, 32, 64, 128), device="cpu"):
    """Build the Stage I backbone with a trainable two-filter output layer."""
    import torch

    from arborst.network import UNet

    require(n_channels > 0, "Expected at least one predictor channel")
    model = UNet(n_channels, filters)
    model.head = torch.nn.Conv2d(model.head.in_channels, len(LABELS), kernel_size=1)
    return model.to(device=device, memory_format=torch.channels_last)


def from_checkpoint(state, device="cpu"):
    """Copy an authenticated Stage I checkpoint into an independent eval model.

    Use the checkpoint's input order and normalization. The first two enabled
    flags and the corresponding fitted thresholds apply at mask construction.
    The caller verifies the file digest before loading with weights_only=True.
    """
    import torch

    from arborst.channels import indices
    from arborst.network import stats_tensors

    require(state["format"] == "ArborST-I-unet-v1", "Expected a Stage I checkpoint")
    labels = state["label_order"]
    require(len(labels) == 4 and tuple(labels[:2]) == LABELS, "Unexpected blood head order")
    norm = state["normalization"]
    names = indices(norm["channels"])
    stats_tensors(norm, "cpu")
    params = dict(state["model"])
    for key in ("head.weight", "head.bias"):
        require(params[key].shape[0] == 4, "Wrong number of checkpoint outputs")
        params[key] = params[key][:2]
    with torch.random.fork_rng(devices=[]):
        model = new_model(len(names), state["filters"], device)
    model.load_state_dict(params, strict=True)
    return model.eval()


def masked_loss(logits, target, weight, enabled=None):
    """Mean of confidence-weighted BCE plus soft Dice on supported blood heads.

    The last two target and weight planes of a legacy batch are ignored.
    Disabled heads and unknown pixels contribute zero gradient.
    """
    import torch

    from arborst import network

    require(logits.ndim == 4 and logits.shape[1] == 2, "Expected two blood logits per pixel")
    require(
        target.shape == weight.shape
        and target.ndim == 4
        and target.shape[1] in (2, 4)
        and target[:, :2].shape == logits.shape,
        "Mismatched blood supervision",
    )
    weight = weight[:, :2]
    if enabled is not None:
        use = torch.as_tensor(enabled, device=logits.device)
        require(use.dtype == torch.bool and use.shape in ((2,), (4,)), "Invalid head flags")
        active = torch.stack((use[0], use[0] & use[1]))
        weight = torch.where(active[None, :, None, None], weight, 0.0)
    return network.masked_loss(logits, target[:, :2], weight)


def tile_candidates(blood_calls, signed, windows, tile):
    """Stage I sampler rows using blood-wall supervision and input calls alone.

    Pass a single 2-D blood endothelial input raster and signed supervision
    ordered wall then lumen. Old multi-target sampling pools are unsuitable.
    """
    require(
        tile > 0
        and blood_calls.ndim == 2
        and signed.ndim == 3
        and signed.shape[0] in (2, 4)
        and signed.shape[1:] == blood_calls.shape,
        "Expected matching blood supervision and call grids",
    )
    rows = []
    height, width = blood_calls.shape
    for y, x in windows:
        require(0 <= y <= height - tile and 0 <= x <= width - tile, "Window outside grid")
        wall = signed[0, y : y + tile, x : x + tile]
        if not wall.any():
            continue
        positive = (wall > 0).any()
        calls = blood_calls[y : y + tile, x : x + tile] > 0
        hard = not positive and (calls & (wall < 0)).any()
        rows.append([int(y), int(x), bool(positive), bool(hard)])
    return rows


@dataclass(frozen=True)
class BloodPrediction:
    """One wall ID plane and two mask planes in the original section grid."""

    masks: np.ndarray
    unknown: np.ndarray
    ids: np.ndarray
    support: np.ndarray
    table: pd.DataFrame
    grid: Grid
    section: str
    method: str

    def check(self):
        require(self.support.shape == tuple(self.grid.shape), "Wrong support grid")
        require(self.masks.shape == self.unknown.shape == (2, *self.grid.shape), "Wrong mask grid")
        require(self.masks.dtype == self.unknown.dtype == self.support.dtype == bool, "Mask types")
        require(self.ids.shape == (1, *self.grid.shape) and self.ids.dtype == np.uint32, "ID grid")
        require(np.array_equal(self.ids[0] > 0, self.masks[0]), "Inconsistent blood IDs")
        require(not (self.masks & self.unknown).any(), "Called unknown pixel")
        require(not (self.masks[0] & self.masks[1]).any(), "Overlapping wall and lumen")
        require((self.unknown | self.support[None]).all(), "Called outside support")
        require(
            self.table.lineage.eq("blood").all()
            and self.table.section.eq(self.section).all()
            and self.table.method.eq(self.method).all()
            and self.table.profile_id.is_unique,
            "Inconsistent blood profiles",
        )
        return self


def decide(probabilities, thresholds, support, *, enabled=None):
    """Resolve supported wall and lumen pixels before common profile filtering.

    Accept two native planes or the original four in the Stage I order.
    Only blood heads can win, tie or abstain. An unsupported wall also
    disables its lumen. Exact ties above both thresholds remain unknown.
    """
    require(
        support.ndim == 2
        and support.dtype == bool
        and probabilities.ndim == 3
        and probabilities.shape[0] in (2, 4)
        and probabilities.shape[1:] == support.shape
        and probabilities.dtype.kind == "f",
        "Invalid probability or support grid",
    )
    cuts = np.asarray(thresholds)
    flags = np.ones(2, bool) if enabled is None else np.asarray(enabled)
    require(cuts.shape in ((2,), (4,)), "Expected two or four thresholds")
    require(flags.dtype == bool and flags.shape in ((2,), (4,)), "Invalid head flags")
    active = flags[:2].copy()
    active[1] &= active[0]
    masks = np.zeros((2, *support.shape), bool)
    unknown = ~active[:, None, None] | ~support[None]
    for head in np.flatnonzero(active):
        p = probabilities[head]
        t = float(cuts[head])
        require(0 <= t <= 1, "Blood threshold out of range")
        require((~support | ((p >= 0) & (p <= 1))).all(), "Invalid probability on support")
        masks[head] = support & (p >= t)
    both = masks[0] & masks[1]
    if both.any():
        wall, lumen = probabilities[:2]
        unknown |= both & (wall == lumen)
        masks[0] &= ~both | (wall > lumen)
        masks[1] &= ~both | (lumen > wall)
    return masks, unknown


def from_probabilities(
    probabilities, thresholds, support, grid, section, method, protocol, *, cells=None, enabled=None
) -> BloodPrediction:
    """Apply fitted blood cutoffs and reuse the frozen native profile filters."""
    from arborst import profiles

    order = tuple(protocol["label_order"])
    require(order in (LABELS, tuple(profiles.LABELS)), "Unexpected label order")
    require(tuple(grid.shape) == support.shape, "Support grid mismatch")
    masks, unknown = decide(probabilities, thresholds, support, enabled=enabled)
    # The shared tracer accepts exactly four planes. The last two carry only
    # abstentions, with no predicted geometry or scores for another lineage.
    padded = np.zeros((4, *support.shape), bool)
    abstained = np.ones_like(padded)
    padded[:2], abstained[:2] = masks, unknown
    p = profiles.from_masks(
        padded,
        support,
        grid,
        section,
        method,
        dict(protocol, label_order=profiles.LABELS),
        cells=cells.loc[cells.call == "blood"] if cells is not None else None,
        probabilities=probabilities[:2],
        unknown=abstained,
    )
    require(
        not p.masks[2:].any() and p.unknown[2:].all() and not p.ids[1].any(),
        "Unexpected profile outside blood targets",
    )
    return BloodPrediction(
        p.masks[:2].copy(),
        p.unknown[:2].copy(),
        p.ids[:1].copy(),
        support,
        p.table,
        grid,
        section,
        method,
    ).check()


def predict(s, *, method) -> BloodPrediction:
    """Replay a validated refinement.shape.Section with frozen blood settings."""
    return from_probabilities(
        s.mean,
        s.thresholds,
        s.support,
        s.grid,
        s.section,
        method,
        s.protocol,
        cells=s.cells,
        enabled=s.enabled,
    )
