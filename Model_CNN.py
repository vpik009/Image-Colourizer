import torch
import torch.nn as nn
import torch.nn.functional as F


def conv_block(in_channels, out_channels):
    # two 3x3 convolutions, each followed by batch norm and ReLU
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1), nn.BatchNorm2d(out_channels), nn.ReLU(),
        nn.Conv2d(out_channels, out_channels, 3, padding=1), nn.BatchNorm2d(out_channels), nn.ReLU(),
    )


class Model_CNN(nn.Module):
    # Encoder-decoder. The encoder shrinks the image 4 times (256 -> 16) so every pixel at the bottom
    # "sees" most of the image. The decoder grows it back only to 1/4 size (64x64), because the colours
    # are predicted at 1/4 size anyway (the sharp details come from the L channel).
    # Width and height of the input have to be divisible by 16.
    def __init__(self, loss_fn, device, num_colours):
        super(Model_CNN, self).__init__()

        # encoder layers, sizes are for a 256x256 input
        self.enc1 = conv_block(1, 64)       # 256x256
        self.enc2 = conv_block(64, 128)     # 128x128
        self.enc3 = conv_block(128, 256)    # 64x64
        self.enc4 = conv_block(256, 512)    # 32x32
        self.pool = nn.MaxPool2d(2, 2)      # reduce spatial size by 2

        # bottlenecking layer
        self.bottleneck = nn.Sequential(nn.Conv2d(512, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU())  # 16x16

        # decoder layers. Upsample + normal conv instead of ConvTranspose2d, that one causes the grid pattern
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)  # increase spatial size by 2
        self.dec1 = conv_block(512, 256)    # 32x32
        self.dec2 = conv_block(256, 128)    # 64x64

        # one score per colour class for every pixel. No sigmoid at the end,
        # the cross entropy loss turns the scores into probabilities itself (softmax)
        self.output_layer = nn.Conv2d(128, num_colours, 1)

        # other params
        self.loss = loss_fn
        self.device = device
        self.optim = None

    def regularization_loss(self, input, target, lambda_l2):
        l2_reg = sum(param.pow(2).sum() for param in self.parameters())
        return self.loss(input, target) + lambda_l2 * l2_reg

    def forward(self, x):
        x = self.pool(self.enc1(x))     # 256 -> 128
        x = self.pool(self.enc2(x))     # 128 -> 64
        x = self.pool(self.enc3(x))     # 64 -> 32
        x = self.pool(self.enc4(x))     # 32 -> 16
        x = self.bottleneck(x)
        x = self.dec1(self.up(x))       # 16 -> 32
        x = self.dec2(self.up(x))       # 32 -> 64
        x_out = self.output_layer(x)
        return x_out
