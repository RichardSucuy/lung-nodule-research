"""Métricas volumétricas y de solapamiento 3D para segmentación de nódulos pulmonares."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import (
    binary_erosion,
    center_of_mass,
    distance_transform_edt,
    generate_binary_structure,
)
from scipy.ndimage import label as ndimage_label
from sklearn.metrics import f1_score, roc_auc_score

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


def compute_dice_3d(pred_binary: NDArray[Any], target_binary: NDArray[Any]) -> float:
    """Calcula Dice 3D binario (1.0 si ambas vacías, 0.0 si solo una está vacía)."""
    return dice_3d(pred_binary, target_binary)


def compute_hd95_mm(
    pred_binary: NDArray[Any],
    target_binary: NDArray[Any],
    spacing_mm: Spacing3D = (1.0, 1.0, 1.0),
) -> float | None:
    """Calcula la distancia de superficie simétrica al percentil 95 (HD95) en mm.

    Retorna ``None`` explícitamente si alguna de las dos máscaras está vacía.
    """
    bool_pred, bool_target = _validate_mask_pair(pred_binary, target_binary)
    if not np.any(bool_pred) or not np.any(bool_target):
        return None

    struct = generate_binary_structure(3, 1)
    surf_pred = bool_pred ^ binary_erosion(bool_pred, structure=struct, border_value=0)
    surf_target = bool_target ^ binary_erosion(bool_target, structure=struct, border_value=0)

    if not np.any(surf_pred):
        surf_pred = bool_pred
    if not np.any(surf_target):
        surf_target = bool_target

    dt_target = np.asarray(
        distance_transform_edt(~surf_target, sampling=spacing_mm), dtype=np.float64
    )
    dt_pred = np.asarray(
        distance_transform_edt(~surf_pred, sampling=spacing_mm), dtype=np.float64
    )

    d_p2t = dt_target[surf_pred]
    d_t2p = dt_pred[surf_target]
    all_dists = np.concatenate([d_p2t, d_t2p])
    return float(np.percentile(all_dists, 95))


def compute_classification_metrics(
    y_true: Sequence[int | float] | NDArray[Any],
    y_score: Sequence[float] | NDArray[Any],
    threshold: float = 0.5,
) -> dict[str, float | int | None]:
    """Calcula ROC-AUC (seguro si hay una sola clase), F1, sensibilidad y especificidad."""
    yt = np.asarray(y_true, dtype=np.int32)
    ys = np.asarray(y_score, dtype=np.float64)
    if yt.shape != ys.shape or yt.ndim != 1:
        raise ValueError(f"y_true y y_score deben ser 1D con igual shape: {yt.shape} vs {ys.shape}")

    y_pred = (ys >= float(threshold)).astype(np.int32)
    tp = int(np.sum((yt == 1) & (y_pred == 1)))
    tn = int(np.sum((yt == 0) & (y_pred == 0)))
    fp = int(np.sum((yt == 0) & (y_pred == 1)))
    fn = int(np.sum((yt == 1) & (y_pred == 0)))

    auc: float | None = None
    if len(np.unique(yt)) >= 2:
        auc = float(roc_auc_score(yt, ys))

    f1 = float(f1_score(yt, y_pred, zero_division=0))
    sensitivity = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    return {
        "roc_auc": auc,
        "f1": f1,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def compute_segmentation_cls_score(prob_map: NDArray[Any], mode: str = "p999") -> float:
    """Extrae un puntaje escalar [0, 1] desde un mapa de probabilidad de segmentación."""
    probs = np.asarray(prob_map, dtype=np.float32)
    if probs.size == 0:
        return 0.0
    if mode == "max":
        score = float(np.max(probs))
    elif mode == "p999":
        score = float(np.percentile(probs, 99.9))
    elif mode == "p995":
        score = float(np.percentile(probs, 99.5))
    else:
        raise ValueError(f"cls_score mode no soportado: '{mode}'. Use 'p999', 'p995' o 'max'.")
    return float(np.clip(score, 0.0, 1.0))


def keep_central_connected_component(
    pred_binary: NDArray[Any],
    min_voxels: int = 1,
) -> NDArray[np.uint8]:
    """Conserva únicamente la componente conexa 3D (26-conectividad) más cercana al centro."""
    if pred_binary.ndim != 3:
        raise ValueError(f"pred_binary debe ser 3D (Z, Y, X), recibido shape: {pred_binary.shape}")
    if min_voxels < 1:
        raise ValueError(f"min_voxels debe ser >= 1, recibido: {min_voxels}")

    mask_bool = pred_binary > 0
    if not np.any(mask_bool):
        return np.zeros(pred_binary.shape, dtype=np.uint8)

    struct26 = np.ones((3, 3, 3), dtype=np.int32)
    labeled, n_comp = ndimage_label(mask_bool, structure=struct26)
    if n_comp == 0:
        return np.zeros(pred_binary.shape, dtype=np.uint8)

    counts = np.bincount(labeled.ravel())
    valid_labels = [lbl for lbl in range(1, n_comp + 1) if int(counts[lbl]) >= min_voxels]
    if not valid_labels:
        return np.zeros(pred_binary.shape, dtype=np.uint8)
    if len(valid_labels) == 1:
        return np.asarray((labeled == valid_labels[0]).astype(np.uint8), dtype=np.uint8)

    center = np.array([s / 2.0 for s in pred_binary.shape], dtype=np.float64)
    centroids = center_of_mass(mask_bool, labels=labeled, index=valid_labels)
    best_label = valid_labels[0]
    best_dist = float("inf")
    for lbl, centroid in zip(valid_labels, centroids, strict=True):
        dist = float(np.linalg.norm(np.asarray(centroid, dtype=np.float64) - center))
        if dist < best_dist:
            best_dist = dist
            best_label = lbl

    return np.asarray((labeled == best_label).astype(np.uint8), dtype=np.uint8)


def calibrate_threshold_for_sensitivity(
    y_true: Sequence[int | float] | NDArray[Any],
    y_score: Sequence[float] | NDArray[Any],
    min_sensitivity: float = 0.90,
) -> float:
    """Devuelve sobre `val` el umbral más alto que logra sensibilidad >= `min_sensitivity`."""
    yt = np.asarray(y_true, dtype=np.int32)
    ys = np.asarray(y_score, dtype=np.float64)
    if yt.shape != ys.shape or yt.ndim != 1:
        raise ValueError(f"y_true y y_score deben ser 1D con igual shape: {yt.shape} vs {ys.shape}")
    if not (0.0 < min_sensitivity <= 1.0):
        raise ValueError(f"min_sensitivity debe estar en (0, 1], recibido: {min_sensitivity}")

    pos_scores = ys[yt == 1]
    if pos_scores.size == 0:
        raise ValueError("y_true no contiene muestras positivas para calibrar sensibilidad.")

    candidates = np.unique(ys)[::-1]  # Descendente: elegir el umbral más alto válido
    for thr in candidates:
        sens = float(np.mean(pos_scores >= thr))
        if sens >= float(min_sensitivity) - 1e-12:
            return float(np.clip(thr, 0.0, 1.0))

    return 0.0
