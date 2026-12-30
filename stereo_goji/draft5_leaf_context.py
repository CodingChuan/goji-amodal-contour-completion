"""Local RGB and visible-mask context for lightweight occlusion development."""

import torch
from torch import nn
from torch.nn import functional as F


def _block(in_channels, out_channels):
    return nn.Sequential(nn.Conv2d(in_channels,out_channels,3,padding=1),nn.GroupNorm(4,out_channels),nn.SiLU(),
                         nn.Conv2d(out_channels,out_channels,3,padding=1),nn.GroupNorm(4,out_channels),nn.SiLU())


class LeafContextNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1 = _block(4,12)
        self.enc2 = _block(12,24)
        self.enc3 = _block(24,32)
        self.context = _block(32,48)
        self.up3 = _block(48+32,32)
        self.up2 = _block(32+24,24)
        self.up1 = _block(24+12,12)
        self.leaf = nn.Conv2d(12,1,1)
        self.hidden = nn.Conv2d(12,1,1)

    def forward(self, image):
        a = self.enc1(image)
        b = self.enc2(F.max_pool2d(a,2))
        c = self.enc3(F.max_pool2d(b,2))
        d = self.context(F.max_pool2d(c,2))
        u = self.up3(torch.cat((F.interpolate(d,size=c.shape[-2:],mode='bilinear',align_corners=False),c),dim=1))
        u = self.up2(torch.cat((F.interpolate(u,size=b.shape[-2:],mode='bilinear',align_corners=False),b),dim=1))
        u = self.up1(torch.cat((F.interpolate(u,size=a.shape[-2:],mode='bilinear',align_corners=False),a),dim=1))
        return torch.cat((self.leaf(u),self.hidden(u)),dim=1)
