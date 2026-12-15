"""Arquitectura 3D U-Net modular en PyTorch puro para M1 (Baseline) y M2 (Propuesto)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn as nn

ModelMode = Literal["m1", "m1_cls", "m2", "m2_late"]
DEFAULT_CHANNELS: tuple[int, int, int, int] = (24, 48, 96, 192)


@dataclass(frozen=True)
class UNet3DOutput:
    """Salida estructurada de `LungNoduleUNet3D`."""

    seg_logits: torch.Tensor
    cls_logits: torch.Tensor | None


class ConvBlock3D(nn.Module):
    """Bloque residual-estándar 3D: (Conv3d -> InstanceNorm3d -> LeakyReLU) x 2 + Dropout3d."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        dropout_p: float = 0.0,
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv3d(
            in_channels, out_channels, kernel_size=3, padding=1, bias=False
        )
        self.norm1 = nn.InstanceNorm3d(out_channels, affine=True)
        self.act1 = nn.LeakyReLU(negative_slope=0.01, inplace=True)
        self.drop: nn.Module = (
            nn.Dropout3d(p=dropout_p) if dropout_p > 0.0 else nn.Identity()
        )
        self.conv2 = nn.Conv3d(
            out_channels, out_channels, kernel_size=3, padding=1, bias=False
        )
        self.norm2 = nn.InstanceNorm3d(out_channels, affine=True)
        self.act2 = nn.LeakyReLU(negative_slope=0.01, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act1(self.norm1(self.conv1(x)))
        h = self.drop(h)
        h = self.act2(self.norm2(self.conv2(h)))
        return h


class LungNoduleUNet3D(nn.Module):
    """3D U-Net en PyTorch puro con InstanceNorm3d y soporte MC Dropout / cabeza auxiliar.

    - `mode="m1"`: `in_channels=1` (CT), `cls_logits=None`.
    - `mode="m1_cls"`: `in_channels=1` (CT), `cls_logits=(B,)`.
    - `mode="m2"`: `in_channels=5` (CT + 4 canales anatómicos), `cls_logits=(B,)` (fusión temprana).
    - `mode="m2_late"`: `in_channels=5`; U-Net de segmentación usa solo CT (1 canal) y rama
      anatómica ligera 3D (4 canales) se concatena al bottleneck únicamente para `cls_head`.
    """

    def __init__(
        self,
        mode: ModelMode = "m2",
        channels: tuple[int, int, int, int] = DEFAULT_CHANNELS,
        dropout_p: float = 0.2,
    ) -> None:
        super().__init__()
        if mode not in ("m1", "m1_cls", "m2", "m2_late"):
            raise ValueError(f"mode inválido: '{mode}'. Use 'm1', 'm1_cls', 'm2' o 'm2_late'.")
        if len(channels) != 4 or any(c <= 0 for c in channels):
            raise ValueError(f"channels debe tener 4 enteros positivos, recibido: {channels}")
        if not (0.0 <= dropout_p < 1.0):
            raise ValueError(f"dropout_p debe estar en [0.0, 1.0), recibido: {dropout_p}")

        self.mode: ModelMode = mode
        self.in_channels = 1 if mode in ("m1", "m1_cls") else 5
        unet_in_channels = 1 if mode in ("m1", "m1_cls", "m2_late") else 5
        self.channels = channels
        self.dropout_p = float(dropout_p)

        c1, c2, c3, c4 = channels
        # Dropout3d activo en niveles profundos del encoder, bottleneck y decoder
        enc_drop = self.dropout_p * 0.5
        deep_drop = self.dropout_p

        self.enc1 = ConvBlock3D(unet_in_channels, c1, dropout_p=0.0)
        self.pool1 = nn.MaxPool3d(kernel_size=2, stride=2)

        self.enc2 = ConvBlock3D(c1, c2, dropout_p=enc_drop)
        self.pool2 = nn.MaxPool3d(kernel_size=2, stride=2)

        self.enc3 = ConvBlock3D(c2, c3, dropout_p=deep_drop)
        self.pool3 = nn.MaxPool3d(kernel_size=2, stride=2)

        self.bottleneck = ConvBlock3D(c3, c4, dropout_p=deep_drop)

        self.up3 = nn.ConvTranspose3d(c4, c3, kernel_size=2, stride=2)
        self.dec3 = ConvBlock3D(c3 * 2, c3, dropout_p=deep_drop)

        self.up2 = nn.ConvTranspose3d(c3, c2, kernel_size=2, stride=2)
        self.dec2 = ConvBlock3D(c2 * 2, c2, dropout_p=enc_drop)

        self.up1 = nn.ConvTranspose3d(c2, c1, kernel_size=2, stride=2)
        self.dec1 = ConvBlock3D(c1 * 2, c1, dropout_p=0.0)

        self.seg_head = nn.Conv3d(c1, 1, kernel_size=1)

        self.anatomy_branch: nn.Sequential | None
        anat_out_channels = 0
        if mode == "m2_late":
            anat_out_channels = 64
            self.anatomy_branch = nn.Sequential(
                nn.Conv3d(4, 16, kernel_size=3, stride=2, padding=1, bias=False),
                nn.InstanceNorm3d(16, affine=True),
                nn.LeakyReLU(negative_slope=0.01, inplace=True),
                nn.Conv3d(16, 32, kernel_size=3, stride=2, padding=1, bias=False),
                nn.InstanceNorm3d(32, affine=True),
                nn.LeakyReLU(negative_slope=0.01, inplace=True),
                nn.Dropout3d(p=enc_drop) if enc_drop > 0.0 else nn.Identity(),
                nn.Conv3d(32, anat_out_channels, kernel_size=3, stride=2, padding=1, bias=False),
                nn.InstanceNorm3d(anat_out_channels, affine=True),
                nn.LeakyReLU(negative_slope=0.01, inplace=True),
                nn.Dropout3d(p=deep_drop) if deep_drop > 0.0 else nn.Identity(),
            )
        else:
            self.anatomy_branch = None

        self.cls_head: nn.Sequential | None
        if mode in ("m1_cls", "m2", "m2_late"):
            cls_in_channels = c4 + anat_out_channels
            self.cls_head = nn.Sequential(
                nn.AdaptiveAvgPool3d(1),
                nn.Flatten(start_dim=1),
                nn.Dropout(p=deep_drop) if deep_drop > 0.0 else nn.Identity(),
                nn.Linear(cls_in_channels, 1),
            )
        else:
            self.cls_head = None

    def forward(self, x: torch.Tensor) -> UNet3DOutput:
        if x.ndim != 5 or x.shape[1] != self.in_channels:
            raise ValueError(
                f"Se esperaba tensor (B, {self.in_channels}, Z, Y, X) para mode='{self.mode}', "
                f"recibido shape={tuple(x.shape)}."
            )

        unet_x = x[:, :1] if self.mode == "m2_late" else x
        e1 = self.enc1(unet_x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        b = self.bottleneck(self.pool3(e3))

        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))

        seg_logits = self.seg_head(d1)
        if self.cls_head is not None:
            if self.anatomy_branch is not None:
                anat_feat = self.anatomy_branch(x[:, 1:])
                cls_in = torch.cat([b, anat_feat], dim=1)
            else:
                cls_in = b
            cls_logits: torch.Tensor | None = self.cls_head(cls_in).squeeze(-1)
        else:
            cls_logits = None
        return UNet3DOutput(seg_logits=seg_logits, cls_logits=cls_logits)


def enable_mc_dropout(model: nn.Module) -> None:
    """Coloca el modelo en `eval()` manteniendo activas únicamente las capas `Dropout3d`."""
    model.eval()
    for module in model.modules():
        if isinstance(module, nn.Dropout3d):
            module.train()


def count_trainable_parameters(model: nn.Module) -> int:
    """Cuenta el número total de parámetros entrenables del modelo."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
