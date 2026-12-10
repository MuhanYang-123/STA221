"""2021 DeepCAD paper 3D U-Net, configured according to Methods/ED Fig. 1.

Architecture reference: cabooster/DeepCAD, commit
fe05b7dc130393cae98710325001ea437e71b725, DeepCAD_pytorch/model_3DUnet.py
and buildingblocks.py. This is a standalone implementation, not an unmodified
copy of the authors' trainer. Unlike the repository default layer_order='cr',
the paper's Conv3d -> LeakyReLU -> GroupNorm is used (equivalent to 'clg').
The LeakyReLU slope 0.1 and eight norm groups follow that code's settings.
"""

import torch
from torch import nn
from torch.nn import functional as F


class SingleConv(nn.Sequential):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.add_module("conv", nn.Conv3d(in_channels, out_channels, 3,
                                          padding=1, bias=False))
        self.add_module("LeakyReLU", nn.LeakyReLU(.1, inplace=True))
        self.add_module("groupnorm", nn.GroupNorm(min(8, out_channels), out_channels))


class DoubleConv(nn.Sequential):
    def __init__(self, in_channels, out_channels, encoder):
        super().__init__()
        middle = max(in_channels, out_channels//2) if encoder else out_channels
        self.add_module("SingleConv1", SingleConv(in_channels, middle))
        self.add_module("SingleConv2", SingleConv(middle, out_channels))


class Encoder(nn.Module):
    def __init__(self, in_channels, out_channels, pooling):
        super().__init__()
        self.pooling = nn.MaxPool3d(2) if pooling else None
        self.basic_module = DoubleConv(in_channels, out_channels, encoder=True)

    def forward(self, x):
        if self.pooling is not None:
            x = self.pooling(x)
        return self.basic_module(x)


class Decoder(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.basic_module = DoubleConv(in_channels, out_channels, encoder=False)

    def forward(self, encoder_features, x):
        x = F.interpolate(x, size=encoder_features.shape[2:], mode="nearest")
        return self.basic_module(torch.cat((encoder_features, x), dim=1))


class DeepCADPaper3D(nn.Module):
    def __init__(self):
        super().__init__()
        widths = [64, 128, 256, 512]
        self.encoders = nn.ModuleList([
            Encoder(1 if i == 0 else widths[i-1], width, pooling=i > 0)
            for i, width in enumerate(widths)
        ])
        self.decoders = nn.ModuleList([
            Decoder(512+256, 256), Decoder(256+128, 128), Decoder(128+64, 64)
        ])
        self.final_conv = nn.Conv3d(64, 1, 1)

    def forward(self, x):
        features = []
        for encoder in self.encoders:
            x = encoder(x)
            features.append(x)
        for decoder, feature in zip(self.decoders, reversed(features[:-1])):
            x = decoder(feature, x)
        # Linear regression output, as in the reference UNet3D forward method.
        return self.final_conv(x)
