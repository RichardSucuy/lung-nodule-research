"""Métricas volumétricas y de solapamiento 3D para segmentación de nódulos pulmonares."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

Spacing3D = tuple[float, float, float]


def _validate_mask_pair(
    mask_a: NDArray[Any],
    mask_b: NDArray[Any],
) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """Valida que dos máscaras sean 3D y compatibles en shape, devolviéndolas como booleanas."""
    if mask_a.ndim != 3 or mask_b.ndim != 3:
        raise ValueError(
            "Las máscaras deben ser 3D (Z, Y, X); "
            f"recibidos shapes {mask_a.shape} y {mask_b.shape}."
        )
    if mask_a.shape != mask_b.shape:
        raise ValueError(
            f"Las máscaras deben tener el mismo shape; recibidos {mask_a.shape} y {mask_b.shape}."
        )
    return (mask_a > 0), (mask_b > 0)


def dice_3d(mask_a: NDArray[Any], mask_b: NDArray[Any]) -> float:
    """Calcula el coeficiente Dice 3D entre dos máscaras binarias o discretas (> 0).

    Si ambas máscaras están vacías, retorna ``1.0`` por convención estándar.
    """
    bool_a, bool_b = _validate_mask_pair(mask_a, mask_b)
    sum_a = int(np.count_nonzero(bool_a))
    sum_b = int(np.count_nonzero(bool_b))
    denom = sum_a + sum_b
    if denom == 0:
        return 1.0
    intersection = int(np.count_nonzero(np.logical_and(bool_a, bool_b)))
    return float(2.0 * intersection / denom)


def iou_3d(mask_a: NDArray[Any], mask_b: NDArray[Any]) -> float:
    """Calcula el índice Jaccard / IoU 3D entre dos máscaras binarias o discretas (> 0).

    Si ambas máscaras están vacías, retorna ``1.0`` por convención estándar.
    """
    bool_a, bool_b = _validate_mask_pair(mask_a, mask_b)
    union = int(np.count_nonzero(np.logical_or(bool_a, bool_b)))
    if union == 0:
        return 1.0
    intersection = int(np.count_nonzero(np.logical_and(bool_a, bool_b)))
    return float(intersection / union)


def physical_volume_mm3(mask_zyx: NDArray[Any], spacing_zyx: Spacing3D) -> float:
    """Calcula el volumen físico en mm³ de los vóxeles activos (`> 0`) en una máscara 3D."""
    if mask_zyx.ndim != 3:
        raise ValueError(f"mask_zyx debe ser 3D (Z, Y, X), recibido shape: {mask_zyx.shape}")
    if len(spacing_zyx) != 3:
        raise ValueError(f"spacing_zyx debe tener 3 valores (Z, Y, X), recibido: {spacing_zyx}")
    sz, sy, sx = (float(spacing_zyx[0]), float(spacing_zyx[1]), float(spacing_zyx[2]))
    if any(not np.isfinite(v) or v <= 0.0 for v in (sz, sy, sx)):
        raise ValueError(f"spacing_zyx debe tener valores finitos positivos: {spacing_zyx}")
    active_voxels = int(np.count_nonzero(mask_zyx > 0))
    return float(active_voxels * sz * sy * sx)


def equivalent_spherical_diameter_mm(volume_mm3: float) -> float:
    """Calcula el diámetro esférico equivalente en mm para un volumen físico en mm³.

    Usa ``d = (6 * V / pi)^(1/3)``.
    """
    vol = float(volume_mm3)
    if not np.isfinite(vol) or vol < 0.0:
        raise ValueError(f"volume_mm3 debe ser un valor finito >= 0, recibido: {volume_mm3}")
    if vol == 0.0:
        return 0.0
    return float((6.0 * vol / math.pi) ** (1.0 / 3.0))


def mask_equivalent_diameter_mm(mask_zyx: NDArray[Any], spacing_zyx: Spacing3D) -> float:
    """Calcula el diámetro esférico equivalente en mm directamente desde una máscara 3D."""
    return equivalent_spherical_diameter_mm(physical_volume_mm3(mask_zyx, spacing_zyx))
