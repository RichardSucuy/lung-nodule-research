"""Funciones de pérdida estables con muestras negativas para M1 y M2 (Hito 6)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class LossBreakdown:
    """Desglose de pérdida para trazabilidad durante entrenamiento y validación."""

    total: torch.Tensor
    soft_dice: torch.Tensor
    bce_voxel: torch.Tensor
    bce_cls: torch.Tensor


def soft_dice_loss_positives_only(
    seg_logits: torch.Tensor,
    target_mask: torch.Tensor,
    labels: torch.Tensor,
    smooth: float = 1.0,
) -> torch.Tensor:
    """Calcula Soft Dice 3D únicamente sobre muestras positivas (`label == 1.0`).

    Si el batch contiene 0 positivos, devuelve `0.0` con gradiente seguro y sin `NaN`.
    """
    if seg_logits.shape != target_mask.shape:
        raise ValueError(
            f"Shapes incompatibles: seg_logits={tuple(seg_logits.shape)} vs "
            f"target_mask={tuple(target_mask.shape)}."
        )
    if labels.ndim != 1 or labels.shape[0] != seg_logits.shape[0]:
        raise ValueError(
            f"labels debe tener shape ({seg_logits.shape[0]},), recibido {tuple(labels.shape)}."
        )

    pos_mask = labels > 0.5
    if not torch.any(pos_mask):
        return (seg_logits.float().sum() * 0.0).reshape(())

    probs = torch.sigmoid(seg_logits[pos_mask].float())
    targets = target_mask[pos_mask].float()

    probs_flat = probs.reshape(probs.shape[0], -1)
    targets_flat = targets.reshape(targets.shape[0], -1)

    intersection = (probs_flat * targets_flat).sum(dim=1)
    denom = probs_flat.sum(dim=1) + targets_flat.sum(dim=1)
    dice = (2.0 * intersection + float(smooth)) / (denom + float(smooth))
    return (1.0 - dice).mean()


def compute_m1_loss(
    seg_logits: torch.Tensor,
    target_mask: torch.Tensor,
    labels: torch.Tensor,
    smooth: float = 1.0,
) -> LossBreakdown:
    """Pérdida de M1: SoftDice[positivos] + BCEWithLogitsLoss vóxel a vóxel sobre todo el batch."""
    soft_dice = soft_dice_loss_positives_only(
        seg_logits=seg_logits, target_mask=target_mask, labels=labels, smooth=smooth
    )
    bce_voxel = F.binary_cross_entropy_with_logits(seg_logits.float(), target_mask.float())
    bce_cls = seg_logits.new_zeros((), dtype=torch.float32)
    total = soft_dice + bce_voxel
    return LossBreakdown(
        total=total, soft_dice=soft_dice, bce_voxel=bce_voxel, bce_cls=bce_cls
    )


def compute_m2_loss(
    seg_logits: torch.Tensor,
    cls_logits: torch.Tensor,
    target_mask: torch.Tensor,
    labels: torch.Tensor,
    lambda_cls: float = 0.5,
    smooth: float = 1.0,
) -> LossBreakdown:
    """Pérdida de M2: SoftDice[positivos] + BCE vóxel global + lambda_cls * BCE clasificación."""
    if cls_logits.ndim != 1 or cls_logits.shape[0] != seg_logits.shape[0]:
        raise ValueError(
            f"cls_logits debe tener shape ({seg_logits.shape[0]},), "
            f"recibido {tuple(cls_logits.shape)}."
        )
    soft_dice = soft_dice_loss_positives_only(
        seg_logits=seg_logits, target_mask=target_mask, labels=labels, smooth=smooth
    )
    bce_voxel = F.binary_cross_entropy_with_logits(seg_logits.float(), target_mask.float())
    bce_cls = F.binary_cross_entropy_with_logits(cls_logits.float(), labels.float())
    total = soft_dice + bce_voxel + float(lambda_cls) * bce_cls
    return LossBreakdown(
        total=total, soft_dice=soft_dice, bce_voxel=bce_voxel, bce_cls=bce_cls
    )
