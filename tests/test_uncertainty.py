"""Pruebas unitarias en CPU para MC Dropout, Lung-RADS, calibración y degradación Z."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from lung_nodule.models import LungNoduleUNet3D
from lung_nodule.uncertainty import (
    check_lungrads_boundary_alert,
    compute_calibration_metrics,
    degrade_volume_thick_slice_z,
    predict_mc_dropout,
)


def test_lungrads_boundary_alert_and_mc_dropout_ci() -> None:
    """Verifica detección exacta de cruces Lung-RADS y cálculo de IC 95 % en MC Dropout."""
    alert_6 = check_lungrads_boundary_alert(5.6, 6.4)
    assert alert_6["alert"] is True
    assert alert_6["crossed_thresholds_mm"] == [6.0]

    alert_multi = check_lungrads_boundary_alert(5.5, 8.5)
    assert alert_multi["alert"] is True
    assert alert_multi["crossed_thresholds_mm"] == [6.0, 8.0]

    no_alert = check_lungrads_boundary_alert(9.1, 9.8)
    assert no_alert["alert"] is False
    assert no_alert["crossed_thresholds_mm"] == []

    # Verificación rápida en CPU de predict_mc_dropout con modelo ligero
    torch.manual_seed(42)
    model = LungNoduleUNet3D(mode="m2", channels=(4, 8, 16, 32), dropout_p=0.2)
    x = torch.randn(1, 5, 16, 16, 16, dtype=torch.float32)
    pred = predict_mc_dropout(model, x, n_samples=5, threshold=0.5, use_amp=False)

    assert pred.mean_prob.shape == (16, 16, 16)
    assert pred.std_prob.shape == (16, 16, 16)
    assert pred.mean_prob.dtype == np.float32
    assert len(pred.sample_volumes_mm3) == 5
    assert len(pred.sample_diameters_mm) == 5
    assert pred.diameter_ci95_mm[0] <= pred.diameter_mean_mm <= pred.diameter_ci95_mm[1]
    assert pred.mean_cls_prob is not None
    assert pred.std_cls_prob is not None
    assert float(pred.std_prob.max()) > 0.0


def test_calibration_metrics_perfect_and_bounds() -> None:
    """Verifica Brier Score == 0.0 en predicción perfecta y ECE acotado en [0.0, 1.0]."""
    targets = np.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float32)
    perfect = compute_calibration_metrics(targets, targets, n_bins=10)
    assert perfect["brier_score"] == pytest.approx(0.0, abs=1e-9)
    assert perfect["ece"] == pytest.approx(0.0, abs=1e-9)

    noisy_probs = np.array([0.1, 0.3, 0.8, 0.6, 0.9], dtype=np.float32)
    res = compute_calibration_metrics(noisy_probs, targets, n_bins=10)
    assert 0.0 < res["brier_score"] <= 1.0
    assert 0.0 <= res["ece"] <= 1.0


def test_degrade_volume_thick_slice_z_preserves_shape_and_smooths_z() -> None:
    """Verifica shape exacto, dtype float32 y reducción real de varianza de alta frecuencia en Z."""
    z, y, x = 40, 24, 24
    # Señal de alta frecuencia alternante en Z (ondas rápidas de 1 mm)
    z_pattern = ((-1.0) ** np.arange(z, dtype=np.float32)) * 200.0 - 500.0
    vol = np.broadcast_to(z_pattern[:, None, None], (z, y, x)).copy()

    deg_3mm = degrade_volume_thick_slice_z(vol, target_thickness_mm=3.0)
    deg_5mm = degrade_volume_thick_slice_z(vol, target_thickness_mm=5.0)

    assert deg_3mm.shape == vol.shape
    assert deg_5mm.shape == vol.shape
    assert deg_3mm.dtype == np.float32
    assert deg_5mm.dtype == np.float32
    assert np.all(np.isfinite(deg_3mm))
    assert np.all(np.isfinite(deg_5mm))

    # Varianza de diferencias adyacentes en eje Z debe caer fuertemente tras la degradación
    hf_orig = float(np.var(np.diff(vol, axis=0)))
    hf_3mm = float(np.var(np.diff(deg_3mm, axis=0)))
    hf_5mm = float(np.var(np.diff(deg_5mm, axis=0)))

    assert hf_3mm < hf_orig * 0.25
    assert hf_5mm < hf_3mm
