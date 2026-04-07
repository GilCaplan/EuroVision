import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import kornia as K
import typing
from typing import Tuple, List
from PIL import Image
import os
from tqdm import tqdm_notebook as tqdm
from time import time
import torchvision as tv


class Rescale(nn.Module):
    """Antialiased 0.5x downscaling via kornia."""
    def forward(self, x):
        return K.geometry.rescale(x, 0.5, antialias=True)


class Upscale_like(nn.Module):
    """Upscale x to match the spatial size of ref."""
    def forward(self, x, ref):
        return K.geometry.resize(x, ref.shape[-2:], antialias=True)


class UpscaleConv(nn.Module):
    """Decoder block: upsample to skip size, concat skip, then GroupNorm+Conv+LeakyReLU."""
    def __init__(self, in_channels, out_channels):
        super(UpscaleConv, self).__init__()
        self.up = Upscale_like()
        self.features = nn.Sequential(
            nn.GroupNorm(8, in_channels),
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.LeakyReLU(0.1),
        )

    def forward(self, x, skip):
        x = self.up(x, skip)
        x = torch.cat([x, skip], dim=1)
        x = self.features(x)
        return x


class Unet(nn.Module):
    ''''''
    def __init__(self):
        super(Unet, self).__init__()
        return
    def forward(self, input):
        out = input
        return out

class UnetFromPretrained(nn.Module):
    def __init__(self, encoder):
        super(UnetFromPretrained, self).__init__()
        # VGG13-BN features downscale at indices 6, 13, 20, 27, 34 (MaxPool layers).
        # Build 5 encoder blocks, replacing each MaxPool with Rescale (antialiased 0.5x).
        starts = [0, 7, 14, 21, 28]
        ends   = [6, 13, 20, 27, 34]
        down_blocks = []
        for s, e in zip(starts, ends):
            layers = list(encoder[s:e]) + [Rescale()]
            down_blocks.append(nn.Sequential(*layers))
        self.down_blocks = nn.ModuleList(down_blocks)

        # Freeze pretrained encoder weights
        for p in self.down_blocks.parameters():
            p.requires_grad = False

        # Channel sizes after each down_block: 64, 128, 256, 512, 512.
        # Decoder combines bottleneck (512) with skips in reverse order:
        #   512+512=1024->512, 512+256=768->256, 256+128=384->128, 128+64=192->64
        self.up_blocks = nn.ModuleList([
            UpscaleConv(512 + 512, 512),
            UpscaleConv(512 + 256, 256),
            UpscaleConv(256 + 128, 128),
            UpscaleConv(128 + 64,   64),
        ])

        self.downscale_module = Rescale()
        self.final_upscale = Upscale_like()
        self.final = nn.Conv2d(64, 3, kernel_size=1)

    def forward(self, input):
        x = input
        skips = []
        for block in self.down_blocks:
            x = block(x)
            skips.append(x)
        # skips[4] is the bottleneck; skips[3..0] are the skip connections
        feat = x
        for i, up_block in enumerate(self.up_blocks):
            skip = skips[3 - i]   # skips[3], skips[2], skips[1], skips[0]
            feat = up_block(feat, skip)
        feat = self.final_upscale(feat, input)
        feat = self.final(feat)
        return feat


class ContentLoss(nn.Module):
    """"""
    def __init__(self, arch = 'alexnet', layer_id = 11):
        super(ContentLoss, self).__init__()
        net = getattr(tv.models, arch)(True)
        self.features = nn.Sequential(*list(net.features.children())[:layer_id + 1])
        for p in self.features.parameters():
            p.requires_grad = False

    def forward(self, input, label):
        f_input = self.features(input)
        with torch.no_grad():
            f_label = self.features(label)
        loss = F.mse_loss(f_input, f_label)
        return loss



