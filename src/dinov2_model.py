"""Frozen DINOv2 encoder with a trainable TEM segmentation decoder."""

import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent.parent

PRETRAINED = (
    ROOT / "experiments/dinov2_segmentation/pretrained"
)

REPOSITORY = PRETRAINED / "dinov2"
WEIGHTS = PRETRAINED / "dinov2_vits14_pretrain.pth"


def conv_block(in_channels, out_channels):

    return nn.Sequential(
        nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            padding=1,
        ),
        nn.GroupNorm(8, out_channels),
        nn.GELU(),
    )


class DINOv2Segmentation(nn.Module):

    def __init__(self):

        super().__init__()

        assert REPOSITORY.is_dir()
        assert WEIGHTS.is_file()

        sys.path.insert(0, str(REPOSITORY))

        from dinov2.models.vision_transformer import vit_small

        self.encoder = vit_small(
            patch_size=14,
            img_size=518,
            init_values=1.0,
            block_chunks=0,
        )

        state = torch.load(
            WEIGHTS,
            map_location="cpu",
            weights_only=True,
        )

        self.encoder.load_state_dict(
            state, strict=True
        )

        self.encoder.requires_grad_(False)
        self.encoder.eval()

        self.projection = conv_block(384, 128)

        self.decoder = nn.ModuleList([
            conv_block(128, 64),
            conv_block(64, 32),
            conv_block(32, 16),
        ])

        self.output = nn.Conv2d(
            16, 1, kernel_size=1
        )

        self.register_buffer(
            "mean",
            torch.tensor(
                [0.485, 0.456, 0.406]
            ).view(1, 3, 1, 1),
        )

        self.register_buffer(
            "std",
            torch.tensor(
                [0.229, 0.224, 0.225]
            ).view(1, 3, 1, 1),
        )

    def train(self, mode=True):

        super().train(mode)

        # Keep the pretrained encoder in evaluation mode.
        self.encoder.eval()

        return self

    def forward(self, x):

        assert x.ndim == 4
        assert x.shape[1:] == (1, 256, 256)

        batch = x.shape[0]

        x = x.repeat(1, 3, 1, 1)

        # Symmetric padding: 256 -> 266.
        x = F.pad(
            x,
            (5, 5, 5, 5),
            mode="replicate",
        )

        x = (x - self.mean) / self.std

        with torch.no_grad():

            features = self.encoder.forward_features(x)

            tokens = features["x_norm_patchtokens"]

        assert tokens.shape == (
            batch, 361, 384
        )

        features = (
            tokens.transpose(1, 2)
            .reshape(batch, 384, 19, 19)
            .contiguous()
        )

        features = self.projection(features)

        for block in self.decoder:

            features = F.interpolate(
                features,
                scale_factor=2,
                mode="bilinear",
                align_corners=False,
            )

            features = block(features)

        logits = self.output(features)

        logits = F.interpolate(
            logits,
            size=(266, 266),
            mode="bilinear",
            align_corners=False,
        )

        logits = logits[:, :, 5:261, 5:261]

        assert logits.shape == (
            batch, 1, 256, 256
        )

        return logits

    def parameter_counts(self):

        total = sum(
            p.numel() for p in self.parameters()
        )

        trainable = sum(
            p.numel()
            for p in self.parameters()
            if p.requires_grad
        )

        return {
            "total": total,
            "trainable": trainable,
            "frozen": total - trainable,
        }
