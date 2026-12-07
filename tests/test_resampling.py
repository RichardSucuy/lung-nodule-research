"""Pruebas unitarias para el remuestreo isotrópico 3D en `lung_nodule.resampling`."""

from __future__ import annotations

import numpy as np
import pytest
from numpy.typing import NDArray

from lung_nodule.resampling import (
    Spacing3D,
    compute_physical_volume_mm3,
    resample_ct_volume,
    resample_mask_volume,
    verify_volume_conservation,
)


def _make_synthetic_anisotropic_sphere(
    shape_zyx: tuple[int, int, int] = (40, 128, 128),
    spacing_zyx: Spacing3D = (2.5, 0.7, 0.7),
    radius_mm: float = 15.0,
) -> tuple[NDArray[np.float32], NDArray[np.uint8]]:
    """Crea un CT (HU) y una máscara esférica en una grilla anisotrópica (Z, Y, X)."""
    nz, ny, nx = shape_zyx
    sz, sy, sx = spacing_zyx

    z_mm = np.arange(nz, dtype=np.float32) * sz
    y_mm = np.arange(ny, dtype=np.float32) * sy
    x_mm = np.arange(nx, dtype=np.float32) * sx

    center_z = (nz - 1) * sz / 2.0
    center_y = (ny - 1) * sy / 2.0
    center_x = (nx - 1) * sx / 2.0

    zz, yy, xx = np.meshgrid(z_mm, y_mm, x_mm, indexing="ij")
    dist_sq = (zz - center_z) ** 2 + (yy - center_y) ** 2 + (xx - center_x) ** 2

    mask = (dist_sq <= radius_mm**2).astype(np.uint8)
    ct_hu = np.full(shape_zyx, -850.0, dtype=np.float32)
    ct_hu[mask == 1] = 45.0
    return ct_hu, mask


def test_resample_anisotropic_sphere_preserves_volume_and_axes() -> None:
    """Valida conservación de volumen (< 3 %), ejes (Z, Y, X), dtype y ausencia de NaN/Inf."""
    orig_spacing: Spacing3D = (2.5, 0.7, 0.7)
    target_spacing: Spacing3D = (1.0, 1.0, 1.0)
    orig_shape = (40, 128, 128)  # Extensión física: (100.0, 89.6, 89.6) mm

    ct_hu, mask = _make_synthetic_anisotropic_sphere(
        shape_zyx=orig_shape,
        spacing_zyx=orig_spacing,
        radius_mm=15.0,
    )

    resampled_ct, out_ct_spacing = resample_ct_volume(
        ct_hu,
        spacing_zyx=orig_spacing,
        target_spacing_zyx=target_spacing,
    )
    resampled_mask, out_mask_spacing = resample_mask_volume(
        mask,
        spacing_zyx=orig_spacing,
        target_spacing_zyx=target_spacing,
    )

    # Convención (Z, Y, X): Z crece (40*2.5=100), Y y X decrecen (128*0.7≈90)
    expected_shape_zyx = (100, 90, 90)
    assert resampled_ct.shape == expected_shape_zyx
    assert resampled_mask.shape == expected_shape_zyx
    assert out_ct_spacing == target_spacing
    assert out_mask_spacing == target_spacing

    # Tipos de datos y valores válidos
    assert resampled_ct.dtype == np.float32
    assert resampled_mask.dtype == np.uint8
    assert np.all(np.isfinite(resampled_ct))
    assert float(resampled_ct.min()) >= -1000.0
    assert float(resampled_ct.max()) <= 50.0

    # Valores estrictamente discretos {0, 1} en la máscara remuestreada
    unique_values = set(np.unique(resampled_mask).tolist())
    assert unique_values == {0, 1}

    # Conservación de volumen físico (< 3 % de error) y criterio QA estratificado
    check = verify_volume_conservation(
        mask_before_zyx=mask,
        spacing_before_zyx=orig_spacing,
        mask_after_zyx=resampled_mask,
        spacing_after_zyx=target_spacing,
        max_equiv_diameter_diff_mm=0.5,
        large_nodule_min_vol_mm3=1000.0,
        large_nodule_max_volume_error_pct=5.0,
    )
    assert check.passed
    assert check.rel_error_pct < 3.0
    assert check.equiv_diameter_diff_mm <= 0.5
    assert check.volume_before_mm3 > 0.0
    assert check.volume_after_mm3 > 0.0


def test_resample_zyx_axis_convention_asymmetric_shape() -> None:
    """Confirma que un volumen asimétrico mantiene estrictamente el orden de ejes (Z, Y, X)."""
    orig_spacing: Spacing3D = (2.5, 0.7, 0.5)
    target_spacing: Spacing3D = (1.0, 1.0, 1.0)
    # Z=20 -> 50 mm, Y=60 -> 42 mm, X=80 -> 40 mm
    volume = np.zeros((20, 60, 80), dtype=np.float32)
    mask = np.zeros((20, 60, 80), dtype=np.uint8)
    mask[8:12, 20:40, 30:50] = 1
    volume[mask == 1] = 100.0

    res_ct, _ = resample_ct_volume(volume, orig_spacing, target_spacing)
    res_mask, _ = resample_mask_volume(mask, orig_spacing, target_spacing)

    assert res_ct.shape == (50, 42, 40)
    assert res_mask.shape == (50, 42, 40)
    assert set(np.unique(res_mask).tolist()) == {0, 1}
    assert np.all(np.isfinite(res_ct))


def test_resample_rejects_nan_and_invalid_spacing() -> None:
    """Valida que entradas con NaN/Inf o espaciados inválidos lancen ValueError."""
    vol = np.zeros((10, 10, 10), dtype=np.float32)
    vol[5, 5, 5] = np.nan

    with pytest.raises(ValueError, match="NaN"):
        resample_ct_volume(vol, spacing_zyx=(2.5, 0.7, 0.7))

    clean = np.zeros((10, 10, 10), dtype=np.float32)
    with pytest.raises(ValueError, match="positivos"):
        resample_ct_volume(clean, spacing_zyx=(0.0, 0.7, 0.7))


def test_compute_physical_volume_and_zero_mask() -> None:
    """Verifica el cálculo exacto de volumen físico en mm³ y el caso de máscara vacía."""
    empty = np.zeros((8, 8, 8), dtype=np.uint8)
    assert compute_physical_volume_mm3(empty, (2.5, 0.7, 0.7)) == 0.0

    check_empty = verify_volume_conservation(
        empty,
        (2.5, 0.7, 0.7),
        empty,
        (1.0, 1.0, 1.0),
    )
    assert check_empty.passed
    assert check_empty.rel_error_pct == 0.0


def test_resample_mask_preserves_multiclass_labels() -> None:
    """Confirma que resample_mask_volume preserva etiquetas {0, 1, 2, 3, 4} sin binarizarlas."""
    orig_spacing: Spacing3D = (2.5, 0.7, 0.7)
    target_spacing: Spacing3D = (1.0, 1.0, 1.0)
    mask_votes = np.zeros((24, 64, 64), dtype=np.uint8)
    mask_votes[4:20, 10:54, 10:54] = 1
    mask_votes[6:18, 16:48, 16:48] = 2
    mask_votes[8:16, 22:42, 22:42] = 3
    mask_votes[10:14, 26:38, 26:38] = 4

    resampled, out_spacing = resample_mask_volume(
        mask_votes,
        spacing_zyx=orig_spacing,
        target_spacing_zyx=target_spacing,
    )

    assert out_spacing == target_spacing
    assert resampled.dtype == np.uint8
    assert set(np.unique(resampled).tolist()) == {0, 1, 2, 3, 4}


def test_stratified_qa_small_nodule_diameter_threshold() -> None:
    """Nódulo pequeño (<1000 mm³): aprueba si d_diff<=0.5 mm (aunque err%>5%) y falla si >0.5 mm."""
    # Caso aprobado: 100 mm³ -> 115 mm³ (err = 15%, pero d_pre=5.76 mm -> d_post=6.03 mm, diff=0.27)
    m_before = np.zeros((10, 10, 10), dtype=np.uint8)
    m_before[:10, :10, 0] = 1  # 100 vóxeles a 1 mm³ = 100 mm³
    m_after_ok = np.zeros((10, 10, 10), dtype=np.uint8)
    m_after_ok.ravel()[:115] = 1  # 115 mm³

    ok_check = verify_volume_conservation(
        m_before, (1.0, 1.0, 1.0), m_after_ok, (1.0, 1.0, 1.0)
    )
    assert ok_check.rel_error_pct > 5.0
    assert ok_check.equiv_diameter_diff_mm <= 0.5
    assert ok_check.passed is True

    # Caso fallido: 100 mm³ -> 160 mm³ (d_pre=5.76 mm -> d_post=6.74 mm, diff=0.98 > 0.5 mm)
    m_after_bad = np.zeros((10, 10, 10), dtype=np.uint8)
    m_after_bad.ravel()[:160] = 1

    bad_check = verify_volume_conservation(
        m_before, (1.0, 1.0, 1.0), m_after_bad, (1.0, 1.0, 1.0)
    )
    assert bad_check.equiv_diameter_diff_mm > 0.5
    assert bad_check.passed is False


def test_stratified_qa_large_nodule_volume_threshold() -> None:
    """Nódulo grande (>=1000 mm³): falla si vol_err > 5 % incluso cuando d_diff <= 0.5 mm."""
    # 1200 mm³ -> 1290 mm³: err = 7.5% (> 5%), pero d_pre=13.18 mm -> d_post=13.51 mm (diff=0.32)
    m_before = np.zeros((20, 20, 20), dtype=np.uint8)
    m_before.ravel()[:1200] = 1
    m_after_bad = np.zeros((20, 20, 20), dtype=np.uint8)
    m_after_bad.ravel()[:1290] = 1

    bad_check = verify_volume_conservation(
        m_before, (1.0, 1.0, 1.0), m_after_bad, (1.0, 1.0, 1.0)
    )
    assert bad_check.volume_before_mm3 >= 1000.0
    assert bad_check.equiv_diameter_diff_mm <= 0.5
    assert bad_check.rel_error_pct > 5.0
    assert bad_check.passed is False
