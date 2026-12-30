"""Learned RGB and visible-shape fusion for natural fruit occlusion support."""

import torch
from torch import nn

from stereo_goji.draft5_leaf_context import LeafContextNet


def _stream(channels):
    return nn.Sequential(
        nn.Conv2d(channels, 8, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(8, 8, 3, padding=1),
        nn.SiLU(),
    )


class NaturalGojiDualStreamLeaf(nn.Module):
    def __init__(self, state):
        super().__init__()
        self.baseline = LeafContextNet()
        self.baseline.load_state_dict(state)
        self.baseline.requires_grad_(False)
        self.rgb_stream = _stream(3)
        self.shape_stream = _stream(1)
        self.fusion = nn.Sequential(nn.Conv2d(16, 8, 3, padding=1), nn.SiLU(), nn.Conv2d(8, 1, 1))
        nn.init.normal_(self.fusion[-1].weight, std=0.01)
        nn.init.zeros_(self.fusion[-1].bias)

    def forward(self, image):
        with torch.no_grad():
            old = self.baseline(image)
        rgb = self.rgb_stream(image[:, :3])
        shape = self.shape_stream(image[:, 3:])
        correction = self.fusion(torch.cat((rgb, shape), dim=1))
        return torch.cat((old[:, :1] + correction, old[:, 1:]), dim=1)
