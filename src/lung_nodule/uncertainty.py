"""Incertidumbre epistémica (MC Dropout), calibración, alertas Lung-RADS y estrés de cortes."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import SimpleITK as sitk
import torch
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter1d

from lung_nodule.metrics import equivalent_spherical_diameter_mm
from lung_nodule.models import LungNoduleUNet3D, enable_mc_dropout

DEFAULT_LUNGRADS_THRESHOLDS_MM: tuple[float, float, float] = (6.0, 8.0, 15.0)


@dataclass(frozen=True)
class MCDropoutPrediction:
    """Resultado agregado de `T` pasadas estocásticas de MC Dropout sobre un parche 64³."""

    mean_prob: NDArray[np.float32]
    std_prob: NDArray[np.float32]
    sample_volumes_mm3: list[float]
    sample_diameters_mm: list[float]
    volume_mean_mm3: float
    volume_ci95_mm3: tuple[float, float]
    diameter_mean_mm: float
    diameter_ci95_mm: tuple[float, float]
    mean_cls_prob: float | None
    std_cls_prob: float | None


def predict_mc_dropout(
    model: LungNoduleUNet3D,
    x_tensor: torch.Tensor,
    n_samples: int = 20,
    threshold: float = 0.5,
    use_amp: bool = True,
) -> MCDropoutPrediction:
    """Ejecuta `n_samples` pasadas estocásticas con `enable_mc_dropout(model)` sin gradientes.

    Espera `x_tensor` con shape `(1, C, Z, Y, X)` en espacio isotrópico `1.0 x 1.0 x 1.0 mm`.
    """
    if x_tensor.ndim != 5 or x_tensor.shape[0] != 1:
        raise ValueError(
            "x_tensor debe tener shape (1, C, Z, Y, X) para inferencia por muestra; "
            f"recibido {tuple(x_tensor.shape)}."
        )
    if n_samples < 1:
        raise ValueError(f"n_samples debe ser >= 1, recibido: {n_samples}")
    if not (0.0 <= threshold <= 1.0):
        raise ValueError(f"threshold debe estar en [0.0, 1.0], recibido: {threshold}")

    enable_mc_dropout(model)
    amp_enabled = bool(use_amp and x_tensor.device.type == "cuda")

    seg_samples: list[NDArray[np.float32]] = []
    cls_samples: list[float] = []
    sample_volumes: list[float] = []
    sample_diameters: list[float] = []

    try:
        with torch.no_grad():
            for _ in range(n_samples):
                with torch.amp.autocast("cuda", enabled=amp_enabled):
                    out = model(x_tensor)
                prob_3d = torch.sigmoid(out.seg_logits.float())[0, 0].cpu().numpy().astype(
                    np.float32, copy=False
                )
                seg_samples.append(prob_3d)

                vol_mm3 = float(np.count_nonzero(prob_3d > threshold))
                diam_mm = equivalent_spherical_diameter_mm(vol_mm3)
                sample_volumes.append(vol_mm3)
                sample_diameters.append(diam_mm)

                if out.cls_logits is not None:
                    cls_prob = float(torch.sigmoid(out.cls_logits.float())[0].item())
                    cls_samples.append(cls_prob)
    finally:
        model.eval()

    stacked = np.stack(seg_samples, axis=0)  # (T, Z, Y, X)
    mean_prob = np.mean(stacked, axis=0, dtype=np.float64).astype(np.float32)
    std_prob = np.std(stacked, axis=0, dtype=np.float64).astype(np.float32)

    vol_arr = np.asarray(sample_volumes, dtype=np.float64)
    diam_arr = np.asarray(sample_diameters, dtype=np.float64)
    vol_lo, vol_hi = np.percentile(vol_arr, [2.5, 97.5]).tolist()
    diam_lo, diam_hi = np.percentile(diam_arr, [2.5, 97.5]).tolist()

    mean_cls_prob = float(np.mean(cls_samples)) if cls_samples else None
    std_cls_prob = float(np.std(cls_samples)) if cls_samples else None

    return MCDropoutPrediction(
        mean_prob=mean_prob,
        std_prob=std_prob,
        sample_volumes_mm3=sample_volumes,
        sample_diameters_mm=sample_diameters,
        volume_mean_mm3=float(np.mean(vol_arr)),
        volume_ci95_mm3=(float(vol_lo), float(vol_hi)),
        diameter_mean_mm=float(np.mean(diam_arr)),
        diameter_ci95_mm=(float(diam_lo), float(diam_hi)),
        mean_cls_prob=mean_cls_prob,
        std_cls_prob=std_cls_prob,
    )


def check_lungrads_boundary_alert(
    diam_ci_low_mm: float,
    diam_ci_high_mm: float,
    thresholds_mm: Sequence[float] = DEFAULT_LUNGRADS_THRESHOLDS_MM,
) -> dict[str, Any]:
    """Detecta si el IC 95 % del diámetro cruza algún umbral clínico Lung-RADS (6, 8, 15 mm)."""
    lo = float(diam_ci_low_mm)
    hi = float(diam_ci_high_mm)
    if not np.isfinite(lo) or not np.isfinite(hi) or lo < 0.0 or hi < lo:
        raise ValueError(
            f"Intervalo de diámetro inválido: [{diam_ci_low_mm}, {diam_ci_high_mm}]"
        )

    crossed = [float(t) for t in thresholds_mm if lo <= float(t) <= hi]
    return {
        "alert": bool(len(crossed) > 0),
        "crossed_thresholds_mm": crossed,
        "diam_ci_low_mm": lo,
        "diam_ci_high_mm": hi,
    }


def compute_calibration_metrics(
    probs: NDArray[Any],
    soft_targets: NDArray[Any],
    n_bins: int = 10,
) -> dict[str, float]:
    """Calcula Brier Score y ECE (Expected Calibration Error) comparando `probs` vs `mask_soft`."""
    p = np.asarray(probs, dtype=np.float64).ravel()
    y = np.asarray(soft_targets, dtype=np.float64).ravel()

    if p.size == 0 or p.shape != y.shape:
        raise ValueError(
            f"probs y soft_targets deben ser no vacíos y de igual tamaño: {p.shape} vs {y.shape}"
        )
    if not np.all(np.isfinite(p)) or not np.all(np.isfinite(y)):
        raise ValueError("probs o soft_targets contienen valores NaN o Inf.")
    if n_bins < 1:
        raise ValueError(f"n_bins debe ser >= 1, recibido: {n_bins}")

    p = np.clip(p, 0.0, 1.0)
    y = np.clip(y, 0.0, 1.0)

    brier_score = float(np.mean((p - y) ** 2))

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = float(p.size)
    ece = 0.0
    for idx in range(n_bins):
        low = float(edges[idx])
        high = float(edges[idx + 1])
        if idx == n_bins - 1:
            in_bin = (p >= low) & (p <= high)
        else:
            in_bin = (p >= low) & (p < high)
        count = int(np.count_nonzero(in_bin))
        if count > 0:
            avg_conf = float(np.mean(p[in_bin]))
            avg_target = float(np.mean(y[in_bin]))
            ece += abs(avg_conf - avg_target) * (count / total)

    return {
        "brier_score": float(brier_score),
        "ece": float(ece),
    }


def degrade_volume_thick_slice_z(
    ct_1mm_zyx: NDArray[Any],
    target_thickness_mm: float,
    default_hu: float = -1000.0,
) -> NDArray[np.float32]:
    """Simula cortes clínicos gruesos en Z (`3.0 mm` o `5.0 mm`) y remuestrea de vuelta a `1.0 mm`.

    Pipeline físico anti-aliasing:
    1. Suavizado gaussiano 1D en eje `Z` (`sigma_z = 0.5 * target_thickness_mm`).
    2. Submuestreo lineal a espaciado `Z = target_thickness_mm` mediante SimpleITK.
    3. Remuestreo lineal de retorno a `1.0 mm` sobre la grilla original `(Z, Y, X)`.
    """
    arr = np.asarray(ct_1mm_zyx, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"ct_1mm_zyx debe ser 3D (Z, Y, X), recibido shape: {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("ct_1mm_zyx contiene valores NaN o Inf.")

    thickness = float(target_thickness_mm)
    if not np.isfinite(thickness) or thickness < 1.0:
        raise ValueError(
            f"target_thickness_mm debe ser >= 1.0 mm, recibido: {target_thickness_mm}"
        )
    if abs(thickness - 1.0) < 1e-6:
        return arr.copy()

    # 1. Filtro anti-aliasing en eje Z (axis=0)
    sigma_z = 0.5 * thickness
    blurred_zyx = np.asarray(
        gaussian_filter1d(arr, sigma=sigma_z, axis=0, mode="nearest"), dtype=np.float32
    )

    # 2. Submuestreo a grosor objetivo en eje Z usando SimpleITK (XYZ en interfaz SITK)
    z_dim, y_dim, x_dim = blurred_zyx.shape
    blurred_sitk = sitk.GetImageFromArray(blurred_zyx)
    blurred_sitk.SetSpacing((1.0, 1.0, 1.0))
    blurred_sitk.SetOrigin((0.0, 0.0, 0.0))

    coarse_z = max(2, int(round(z_dim / thickness)))
    coarse_size_xyz = (int(x_dim), int(y_dim), int(coarse_z))
    coarse_spacing_xyz = (1.0, 1.0, float(thickness))

    coarse_sitk = sitk.Resample(
        blurred_sitk,
        coarse_size_xyz,
        sitk.Transform(),
        sitk.sitkLinear,
        blurred_sitk.GetOrigin(),
        coarse_spacing_xyz,
        blurred_sitk.GetDirection(),
        float(default_hu),
        sitk.sitkFloat32,
    )

    # 3. Remuestreo lineal de vuelta a 1.0 mm sobre la geometría exacta original
    restored_sitk = sitk.Resample(
        coarse_sitk,
        blurred_sitk,
        sitk.Transform(),
        sitk.sitkLinear,
        float(default_hu),
        sitk.sitkFloat32,
    )
    restored_zyx = np.asarray(sitk.GetArrayFromImage(restored_sitk), dtype=np.float32)
    return restored_zyx
