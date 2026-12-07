"""Pruebas unitarias para métricas 3D en `lung_nodule.metrics`."""

from __future__ import annotations

import math

import numpy as np
import pytest

from lung_nodule.metrics import (
    dice_3d,
    equivalent_spherical_diameter_mm,
    iou_3d,
    mask_equivalent_diameter_mm,
    physical_volume_mm3,
)


def test_dice_and_iou_exact_values() -> None:
    """Verifica valores exactos de Dice 3D e IoU 3D en casos idénticos, parciales y disjuntos."""
    mask_a = np.zeros((10, 10, 10), dtype=np.uint8)
    mask_b = np.zeros((10, 10, 10), dtype=np.uint8)
    mask_a[2:6, 2:6, 2:6] = 1  # 64 vóxeles
    mask_b[4:8, 2:6, 2:6] = 1  # 64 vóxeles, intersección = 32, unión = 96

    assert dice_3d(mask_a, mask_a) == pytest.approx(1.0)
    assert iou_3d(mask_a, mask_a) == pytest.approx(1.0)
    assert dice_3d(mask_a, mask_b) == pytest.approx(2.0 * 32.0 / 128.0)
    assert iou_3d(mask_a, mask_b) == pytest.approx(32.0 / 96.0)

    disjoint = np.zeros((10, 10, 10), dtype=np.uint8)
    disjoint[8:10, 8:10, 8:10] = 1
    assert dice_3d(mask_a, disjoint) == 0.0
    assert iou_3d(mask_a, disjoint) == 0.0

    empty = np.zeros((10, 10, 10), dtype=np.uint8)
    assert dice_3d(empty, empty) == 1.0
    assert iou_3d(empty, empty) == 1.0


def test_physical_volume_and_equivalent_diameter() -> None:
    """Valida el volumen físico en mm³ y el diámetro esférico equivalente exacto."""
    radius_mm = 10.0
    sphere_vol = (4.0 / 3.0) * math.pi * (radius_mm**3)
    assert equivalent_spherical_diameter_mm(sphere_vol) == pytest.approx(20.0, rel=1e-6)
    assert equivalent_spherical_diameter_mm(0.0) == 0.0

    mask = np.zeros((8, 8, 8), dtype=np.uint8)
    mask[2:4, 2:4, 2:4] = 1  # 8 vóxeles
    spacing = (2.5, 0.5, 0.5)  # 0.625 mm³/vóxel -> 5.0 mm³
    assert physical_volume_mm3(mask, spacing) == pytest.approx(5.0)
    expected_d = (6.0 * 5.0 / math.pi) ** (1.0 / 3.0)
    assert mask_equivalent_diameter_mm(mask, spacing) == pytest.approx(expected_d, rel=1e-6)


def test_metrics_reject_invalid_inputs() -> None:
    """Confirma que shapes incompatibles o volúmenes negativos lanzan ValueError."""
    a = np.zeros((4, 4, 4), dtype=np.uint8)
    b = np.zeros((4, 4, 5), dtype=np.uint8)
    with pytest.raises(ValueError, match="mismo shape"):
        dice_3d(a, b)
    with pytest.raises(ValueError, match=">= 0"):
        equivalent_spherical_diameter_mm(-1.0)
