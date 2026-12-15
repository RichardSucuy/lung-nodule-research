"""Pruebas unitarias para métricas 3D en `lung_nodule.metrics`."""

from __future__ import annotations

import math

import numpy as np
import pytest

from lung_nodule.metrics import (
    calibrate_threshold_for_sensitivity,
    compute_classification_metrics,
    compute_dice_3d,
    compute_hd95_mm,
    compute_segmentation_cls_score,
    dice_3d,
    equivalent_spherical_diameter_mm,
    iou_3d,
    keep_central_connected_component,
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


def test_hd95_exact_shift_and_empty_mask() -> None:
    """HD95 en cubos desplazados exactamente 3 mm devuelve 3.0 mm, y None si hay máscara vacía."""
    pred = np.zeros((32, 32, 32), dtype=np.uint8)
    target = np.zeros((32, 32, 32), dtype=np.uint8)
    target[10:20, 10:20, 10:20] = 1
    pred[10:20, 10:20, 13:23] = 1  # Desplazado exactamente +3 vóxeles en X (3.0 mm)

    assert compute_dice_3d(target, target) == 1.0
    assert compute_hd95_mm(target, target, spacing_mm=(1.0, 1.0, 1.0)) == pytest.approx(0.0)
    assert compute_hd95_mm(pred, target, spacing_mm=(1.0, 1.0, 1.0)) == pytest.approx(3.0)

    empty = np.zeros((32, 32, 32), dtype=np.uint8)
    assert compute_hd95_mm(empty, target) is None
    assert compute_dice_3d(empty, target) == 0.0
    assert compute_dice_3d(empty, empty) == 1.0


def test_classification_metrics_and_seg_score() -> None:
    """Valida ROC-AUC, F1, especificidad y puntaje de segmentación p999."""
    y_true = [1, 1, 1, 0, 0, 0]
    y_score = [0.95, 0.85, 0.60, 0.40, 0.15, 0.05]
    res = compute_classification_metrics(y_true, y_score, threshold=0.5)
    assert res["roc_auc"] == pytest.approx(1.0)
    assert res["f1"] == pytest.approx(1.0)
    assert res["sensitivity"] == pytest.approx(1.0)
    assert res["specificity"] == pytest.approx(1.0)

    # Una sola clase -> roc_auc = None sin lanzar error
    single = compute_classification_metrics([1, 1], [0.8, 0.9], threshold=0.5)
    assert single["roc_auc"] is None

    prob_map = np.zeros((16, 16, 16), dtype=np.float32)
    prob_map[0, 0, :10] = 0.85
    assert compute_segmentation_cls_score(prob_map, mode="p999") == pytest.approx(0.85, abs=1e-4)


def test_keep_central_connected_component_and_sensitivity_calibration() -> None:
    """Elimina islas lejanas conservando el nódulo central y calibra umbral sens >= 0.90."""
    pred = np.zeros((64, 64, 64), dtype=np.uint8)
    # Nódulo central en torno a (32, 32, 32)
    pred[28:36, 28:36, 28:36] = 1
    # Isla flotante lejana en esquina (2..6)
    pred[2:6, 2:6, 2:6] = 1

    cleaned = keep_central_connected_component(pred, min_voxels=1)
    assert cleaned.dtype == np.uint8
    assert int(np.count_nonzero(cleaned)) == 8 * 8 * 8
    assert int(np.count_nonzero(cleaned[2:6, 2:6, 2:6])) == 0
    assert int(np.count_nonzero(cleaned[28:36, 28:36, 28:36])) == 8 * 8 * 8

    # Máscara vacía permanece vacía
    empty = np.zeros((64, 64, 64), dtype=np.uint8)
    assert int(np.count_nonzero(keep_central_connected_component(empty))) == 0

    # Calibración de umbral: 10 positivos, 9 >= 0.35 -> umbral más alto para sens >= 0.90 es 0.35
    y_true = [1] * 10 + [0] * 5
    y_score = [
        0.95, 0.90, 0.85, 0.80, 0.70, 0.60, 0.50, 0.40, 0.35, 0.10,
        0.30, 0.20, 0.15, 0.05, 0.02,
    ]
    thr = calibrate_threshold_for_sensitivity(y_true, y_score, min_sensitivity=0.90)
    assert thr == pytest.approx(0.35)
    metrics = compute_classification_metrics(y_true, y_score, threshold=thr)
    assert metrics["sensitivity"] == pytest.approx(0.90)
    assert metrics["specificity"] == pytest.approx(1.0)
