"""Pruebas unitarias para extracción de parches 3D en `lung_nodule.patches`."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from lung_nodule.patches import (
    IntensityConfig,
    PatchConfig,
    extract_nodule_patch,
    load_patch_and_intensity_configs,
    load_resampling_config,
    normalize_hu,
    save_patch_preview,
)


def test_load_configs_from_preprocess_yaml() -> None:
    """Verifica la lectura de resampling, intensity y patch desde configs/preprocess.yaml."""
    config_path = Path(__file__).resolve().parent.parent / "configs" / "preprocess.yaml"
    resamp_cfg = load_resampling_config(config_path)
    intensity_cfg, patch_cfg = load_patch_and_intensity_configs(config_path)

    assert resamp_cfg.target_spacing_mm == (1.0, 1.0, 1.0)
    assert resamp_cfg.max_equiv_diameter_diff_mm == 0.5
    assert resamp_cfg.large_nodule_min_vol_mm3 == 1000.0
    assert resamp_cfg.large_nodule_max_volume_error_pct == 5.0
    assert intensity_cfg.hu_min == -1000.0
    assert intensity_cfg.hu_max == 400.0
    assert patch_cfg.size_zyx == (64, 64, 64)
    assert patch_cfg.pad_value_hu == -1000.0


def test_normalize_hu_clips_and_scales_to_unit_interval() -> None:
    """Valida el recorte lineal de HU a [0.0, 1.0] en float32 sin NaN/Inf."""
    arr = np.array([-2048.0, -1000.0, -300.0, 400.0, 3071.0], dtype=np.float32)
    norm = normalize_hu(arr, hu_min=-1000.0, hu_max=400.0)

    assert norm.dtype == np.float32
    assert np.all(np.isfinite(norm))
    assert norm[0] == pytest.approx(0.0)
    assert norm[1] == pytest.approx(0.0)
    assert norm[2] == pytest.approx(0.5)
    assert norm[3] == pytest.approx(1.0)
    assert norm[4] == pytest.approx(1.0)


def test_extract_patch_near_border_pads_safely_and_keeps_shape() -> None:
    """Un nódulo pegado al borde mantiene shape (64, 64, 64), padding -1000 HU y mask_complete."""
    vol = np.full((80, 80, 80), -700.0, dtype=np.float32)
    votes = np.zeros((80, 80, 80), dtype=np.uint8)
    # Nódulo cerca de la esquina (0, 0, 0) para forzar padding en los 3 ejes
    votes[2:10, 2:10, 2:10] = 3
    vol[2:10, 2:10, 2:10] = 50.0

    result = extract_nodule_patch(
        ct_volume_hu=vol,
        mask_votes=votes,
        patch_config=PatchConfig(size_zyx=(64, 64, 64), pad_value_hu=-1000.0),
        intensity_config=IntensityConfig(hu_min=-1000.0, hu_max=400.0),
    )

    assert result.image_patch_hu.shape == (64, 64, 64)
    assert result.image_patch.shape == (64, 64, 64)
    assert result.mask_votes.shape == (64, 64, 64)
    assert result.mask_soft.shape == (64, 64, 64)
    assert result.mask_consensus_2de4.shape == (64, 64, 64)

    assert result.image_patch_hu.dtype == np.float32
    assert result.image_patch.dtype == np.float32
    assert result.mask_votes.dtype == np.uint8
    assert result.mask_soft.dtype == np.float32
    assert result.mask_consensus_2de4.dtype == np.uint8

    assert np.all(np.isfinite(result.image_patch_hu))
    assert np.all(np.isfinite(result.image_patch))
    # La esquina (0, 0, 0) del parche queda fuera del volumen original -> rellenada con -1000 HU
    assert float(result.image_patch_hu[0, 0, 0]) == -1000.0
    assert float(result.image_patch[0, 0, 0]) == 0.0
    assert int(result.mask_votes[0, 0, 0]) == 0

    assert result.mask_complete is True
    assert result.union_integrity.retained_fraction == 1.0
    assert result.consensus_2de4_integrity.retained_fraction == 1.0


def test_extract_patch_detects_cut_mask_without_aborting() -> None:
    """Si la lesión supera 64 vóxeles, marca mask_complete=False sin lanzar excepción."""
    vol = np.full((100, 100, 100), -600.0, dtype=np.float32)
    votes = np.zeros((100, 100, 100), dtype=np.uint8)
    # Lesión de 80 vóxeles en Z (mayor al tamaño del parche 64)
    votes[10:90, 45:55, 45:55] = 4

    result = extract_nodule_patch(
        ct_volume_hu=vol,
        mask_votes=votes,
        patch_config=PatchConfig(size_zyx=(64, 64, 64), pad_value_hu=-1000.0),
        intensity_config=IntensityConfig(hu_min=-1000.0, hu_max=400.0),
    )

    assert result.image_patch.shape == (64, 64, 64)
    assert result.mask_complete is False
    assert result.union_integrity.complete is False
    assert result.consensus_2de4_integrity.complete is False
    assert 0.0 < result.union_integrity.retained_fraction < 1.0


def test_save_patch_preview_creates_png(tmp_path: Path) -> None:
    """Verifica que save_patch_preview genera un archivo PNG no vacío en modo headless."""
    img = np.full((64, 64, 64), 0.2, dtype=np.float32)
    votes = np.zeros((64, 64, 64), dtype=np.uint8)
    votes[28:36, 28:36, 28:36] = 2
    votes[30:34, 30:34, 30:34] = 4

    out_png = tmp_path / "preview.png"
    indices = save_patch_preview(img, votes, out_png, title="Test preview")

    assert out_png.exists()
    assert out_png.stat().st_size > 0
    assert set(indices.keys()) == {"axial_z", "coronal_y", "sagittal_x"}


def test_anatomy_patch_near_border_pads_strictly_with_zero_uint8() -> None:
    """Cerca del borde, anatomy_patch rellena estrictamente con 0 (uint8) y nunca fuera de 0..4."""
    vol = np.full((80, 80, 80), -700.0, dtype=np.float32)
    votes = np.zeros((80, 80, 80), dtype=np.uint8)
    anat = np.full((80, 80, 80), 1, dtype=np.uint8)  # Todo el volumen válido es arteria (1)
    anat[4:8, 4:8, 4:8] = 2  # Vena (2)
    anat[8:12, 8:12, 8:12] = 3  # Vía aérea (3)
    anat[12:16, 12:16, 12:16] = 4  # Pared (4)
    votes[2:10, 2:10, 2:10] = 3  # Pegado a esquina (0, 0, 0) para forzar padding en los 3 ejes

    result = extract_nodule_patch(
        ct_volume_hu=vol,
        mask_votes=votes,
        patch_config=PatchConfig(size_zyx=(64, 64, 64), pad_value_hu=-1024.0),
        intensity_config=IntensityConfig(hu_min=-1000.0, hu_max=400.0),
        anatomy_volume=anat,
    )

    assert result.anatomy_patch is not None
    assert result.anatomy_patch.shape == (64, 64, 64)
    assert result.anatomy_patch.dtype == np.uint8
    # La esquina (0, 0, 0) queda fuera del volumen original -> CT en -1024 HU, anatomía en 0
    assert float(result.image_patch_hu[0, 0, 0]) == -1024.0
    assert int(result.anatomy_patch[0, 0, 0]) == 0
    assert set(np.unique(result.anatomy_patch).tolist()).issubset({0, 1, 2, 3, 4})
