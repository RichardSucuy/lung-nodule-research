"""Remuestreo isotrópico 3D con SimpleITK preservando la convención (Z, Y, X)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import SimpleITK as sitk
from numpy.typing import NDArray

Spacing3D = tuple[float, float, float]
Origin3D = tuple[float, float, float]
Direction3D = tuple[float, float, float, float, float, float, float, float, float]

DEFAULT_TARGET_SPACING_ZYX: Spacing3D = (1.0, 1.0, 1.0)
DEFAULT_CT_PAD_VALUE_HU: float = -1000.0
DEFAULT_MAX_EQUIV_DIAMETER_DIFF_MM: float = 0.5
DEFAULT_LARGE_NODULE_MIN_VOL_MM3: float = 1000.0
DEFAULT_LARGE_NODULE_MAX_VOLUME_ERROR_PCT: float = 5.0
DEFAULT_ORIGIN_ZYX: Origin3D = (0.0, 0.0, 0.0)
DEFAULT_DIRECTION: Direction3D = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)


@dataclass(frozen=True)
class VolumeCheckResult:
    """Resultado de QA estratificado de conservación volumétrica y de diámetro equivalente."""

    volume_before_mm3: float
    volume_after_mm3: float
    abs_error_mm3: float
    rel_error_pct: float
    equiv_diameter_pre_mm: float
    equiv_diameter_post_mm: float
    equiv_diameter_diff_mm: float
    max_equiv_diameter_diff_mm: float
    large_nodule_min_vol_mm3: float
    large_nodule_max_volume_error_pct: float
    passed: bool


def _validate_spacing_zyx(spacing_zyx: Spacing3D, name: str) -> Spacing3D:
    """Valida que un espaciado 3D en orden (Z, Y, X) tenga tres valores positivos finitos."""
    if len(spacing_zyx) != 3:
        raise ValueError(
            f"{name} debe tener exactamente 3 elementos (Z, Y, X), recibido: {spacing_zyx}"
        )
    values = tuple(float(v) for v in spacing_zyx)
    if any(not np.isfinite(v) or v <= 0.0 for v in values):
        raise ValueError(
            f"{name} debe contener valores finitos estrictamente positivos: {spacing_zyx}"
        )
    return (values[0], values[1], values[2])


def _validate_volume_3d(array: NDArray[Any], name: str) -> None:
    """Valida que el arreglo de entrada sea 3D y no esté vacío."""
    if array.ndim != 3:
        raise ValueError(f"{name} debe ser un arreglo 3D (Z, Y, X), shape recibido: {array.shape}")
    if any(dim <= 0 for dim in array.shape):
        raise ValueError(f"{name} no puede tener dimensiones vacías, shape recibido: {array.shape}")


def _compute_output_size_xyz(
    input_size_xyz: tuple[int, int, int],
    input_spacing_xyz: tuple[float, float, float],
    target_spacing_xyz: tuple[float, float, float],
) -> tuple[int, int, int]:
    """Calcula el tamaño de salida en orden (X, Y, Z) preservando extensión física."""
    sizes = [
        max(1, int(round(size * in_sp / out_sp)))
        for size, in_sp, out_sp in zip(input_size_xyz, input_spacing_xyz, target_spacing_xyz)
    ]
    return (sizes[0], sizes[1], sizes[2])


def _resample_array_sitk(
    array_zyx: NDArray[Any],
    spacing_zyx: Spacing3D,
    target_spacing_zyx: Spacing3D,
    interpolator: int,
    default_value: float,
    origin_zyx: Origin3D = DEFAULT_ORIGIN_ZYX,
    direction: Direction3D = DEFAULT_DIRECTION,
) -> NDArray[Any]:
    """Remuestrea un arreglo 3D (Z, Y, X) mediante SimpleITK preservando metadatos físicos."""
    src_spacing_zyx = _validate_spacing_zyx(spacing_zyx, "spacing_zyx")
    dst_spacing_zyx = _validate_spacing_zyx(target_spacing_zyx, "target_spacing_zyx")

    if len(origin_zyx) != 3:
        raise ValueError(f"origin_zyx debe tener 3 elementos (Z, Y, X), recibido: {origin_zyx}")
    if len(direction) != 9:
        raise ValueError(f"direction debe tener 9 elementos, recibido: {len(direction)}")

    # SimpleITK espera coordenadas y espaciado en orden (X, Y, Z),
    # mientras GetImageFromArray / GetArrayFromImage usan orden (Z, Y, X).
    image = sitk.GetImageFromArray(array_zyx)
    src_spacing_xyz = (src_spacing_zyx[2], src_spacing_zyx[1], src_spacing_zyx[0])
    dst_spacing_xyz = (dst_spacing_zyx[2], dst_spacing_zyx[1], dst_spacing_zyx[0])
    origin_xyz = (float(origin_zyx[2]), float(origin_zyx[1]), float(origin_zyx[0]))

    image.SetSpacing(src_spacing_xyz)
    image.SetOrigin(origin_xyz)
    image.SetDirection(direction)

    in_size = image.GetSize()
    input_size_xyz = (int(in_size[0]), int(in_size[1]), int(in_size[2]))
    output_size_xyz = _compute_output_size_xyz(input_size_xyz, src_spacing_xyz, dst_spacing_xyz)

    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputSpacing(dst_spacing_xyz)
    resampler.SetSize(output_size_xyz)
    resampler.SetOutputDirection(image.GetDirection())
    resampler.SetOutputOrigin(image.GetOrigin())
    resampler.SetTransform(sitk.Transform())
    resampler.SetDefaultPixelValue(float(default_value))
    resampler.SetInterpolator(interpolator)

    resampled_image = resampler.Execute(image)
    resampled_zyx: NDArray[Any] = sitk.GetArrayFromImage(resampled_image)
    return resampled_zyx


def resample_ct_volume(
    volume_zyx: NDArray[Any],
    spacing_zyx: Spacing3D,
    target_spacing_zyx: Spacing3D = DEFAULT_TARGET_SPACING_ZYX,
    default_value_hu: float = DEFAULT_CT_PAD_VALUE_HU,
    origin_zyx: Origin3D = DEFAULT_ORIGIN_ZYX,
    direction: Direction3D = DEFAULT_DIRECTION,
) -> tuple[NDArray[np.float32], Spacing3D]:
    """Remuestrea un volumen CT 3D (Z, Y, X) a espaciado isotrópico con interpolación lineal.

    Args:
        volume_zyx: Volumen CT en unidades Hounsfield con ejes (Z, Y, X).
        spacing_zyx: Espaciado físico original en mm, orden (Z, Y, X).
        target_spacing_zyx: Espaciado objetivo en mm, orden (Z, Y, X).
        default_value_hu: Valor HU de relleno fuera del dominio original.
        origin_zyx: Origen físico en mm, orden (Z, Y, X).
        direction: Matriz de dirección 3×3 aplanada (9 valores) de SimpleITK.

    Returns:
        Tupla ``(volumen_remuestreado_float32, espaciado_objetivo_zyx)``.
    """
    _validate_volume_3d(volume_zyx, "volume_zyx")
    volume_f32 = np.asarray(volume_zyx, dtype=np.float32)
    if not np.all(np.isfinite(volume_f32)):
        raise ValueError("volume_zyx contiene valores NaN o Inf antes del remuestreo.")

    dst_spacing = _validate_spacing_zyx(target_spacing_zyx, "target_spacing_zyx")
    resampled = _resample_array_sitk(
        array_zyx=volume_f32,
        spacing_zyx=spacing_zyx,
        target_spacing_zyx=dst_spacing,
        interpolator=sitk.sitkLinear,
        default_value=default_value_hu,
        origin_zyx=origin_zyx,
        direction=direction,
    )
    resampled_f32 = np.asarray(resampled, dtype=np.float32)
    if not np.all(np.isfinite(resampled_f32)):
        raise RuntimeError("El volumen CT remuestreado contiene valores NaN o Inf.")
    return resampled_f32, dst_spacing


def resample_mask_volume(
    mask_zyx: NDArray[Any],
    spacing_zyx: Spacing3D,
    target_spacing_zyx: Spacing3D = DEFAULT_TARGET_SPACING_ZYX,
    default_value: int = 0,
    origin_zyx: Origin3D = DEFAULT_ORIGIN_ZYX,
    direction: Direction3D = DEFAULT_DIRECTION,
) -> tuple[NDArray[np.uint8], Spacing3D]:
    """Remuestrea una máscara 3D (Z, Y, X) usando vecino más cercano (`sitkNearestNeighbor`).

    Preserva etiquetas discretas en ``uint8`` (por ejemplo ``{0, 1}`` o votos ``{0..4}``).

    Args:
        mask_zyx: Máscara binaria o de etiquetas enteras con ejes (Z, Y, X).
        spacing_zyx: Espaciado físico original en mm, orden (Z, Y, X).
        target_spacing_zyx: Espaciado objetivo en mm, orden (Z, Y, X).
        default_value: Valor discreto de fondo fuera del dominio original.
        origin_zyx: Origen físico en mm, orden (Z, Y, X).
        direction: Matriz de dirección 3×3 aplanada (9 valores) de SimpleITK.

    Returns:
        Tupla ``(mascara_remuestreada_uint8, espaciado_objetivo_zyx)``.
    """
    _validate_volume_3d(mask_zyx, "mask_zyx")
    mask_u8 = np.asarray(mask_zyx, dtype=np.uint8)
    dst_spacing = _validate_spacing_zyx(target_spacing_zyx, "target_spacing_zyx")

    resampled = _resample_array_sitk(
        array_zyx=mask_u8,
        spacing_zyx=spacing_zyx,
        target_spacing_zyx=dst_spacing,
        interpolator=sitk.sitkNearestNeighbor,
        default_value=float(default_value),
        origin_zyx=origin_zyx,
        direction=direction,
    )
    return np.asarray(resampled, dtype=np.uint8), dst_spacing


def compute_physical_volume_mm3(mask_zyx: NDArray[Any], spacing_zyx: Spacing3D) -> float:
    """Calcula el volumen físico en mm³ de los vóxeles activos (`> 0`) de una máscara 3D."""
    _validate_volume_3d(mask_zyx, "mask_zyx")
    sz, sy, sx = _validate_spacing_zyx(spacing_zyx, "spacing_zyx")
    voxel_volume_mm3 = sz * sy * sx
    active_voxels = int(np.count_nonzero(mask_zyx > 0))
    return float(active_voxels * voxel_volume_mm3)


def _equiv_diameter_mm(volume_mm3: float) -> float:
    """Calcula el diámetro esférico equivalente en mm para un volumen físico en mm³."""
    if volume_mm3 <= 0.0:
        return 0.0
    return float((6.0 * volume_mm3 / math.pi) ** (1.0 / 3.0))


def verify_volume_conservation(
    mask_before_zyx: NDArray[Any],
    spacing_before_zyx: Spacing3D,
    mask_after_zyx: NDArray[Any],
    spacing_after_zyx: Spacing3D,
    max_equiv_diameter_diff_mm: float = DEFAULT_MAX_EQUIV_DIAMETER_DIFF_MM,
    large_nodule_min_vol_mm3: float = DEFAULT_LARGE_NODULE_MIN_VOL_MM3,
    large_nodule_max_volume_error_pct: float = DEFAULT_LARGE_NODULE_MAX_VOLUME_ERROR_PCT,
) -> VolumeCheckResult:
    """Verifica la conservación física tras el remuestreo con criterio QA estratificado.

    Criterio de aprobación:
    - Siempre exige ``equiv_diameter_diff_mm <= max_equiv_diameter_diff_mm``.
    - Si ``volume_before_mm3 >= large_nodule_min_vol_mm3``, exige además
      ``rel_error_pct <= large_nodule_max_volume_error_pct``.
    """
    for param_name, param_val in (
        ("max_equiv_diameter_diff_mm", max_equiv_diameter_diff_mm),
        ("large_nodule_min_vol_mm3", large_nodule_min_vol_mm3),
        ("large_nodule_max_volume_error_pct", large_nodule_max_volume_error_pct),
    ):
        if param_val < 0.0 or not np.isfinite(param_val):
            raise ValueError(
                f"{param_name} debe ser un número finito >= 0, recibido: {param_val}"
            )

    vol_before = compute_physical_volume_mm3(mask_before_zyx, spacing_before_zyx)
    vol_after = compute_physical_volume_mm3(mask_after_zyx, spacing_after_zyx)
    abs_error = abs(vol_after - vol_before)

    if vol_before == 0.0:
        rel_error_pct = 0.0 if vol_after == 0.0 else float("inf")
    else:
        rel_error_pct = (abs_error / vol_before) * 100.0

    d_pre = _equiv_diameter_mm(vol_before)
    d_post = _equiv_diameter_mm(vol_after)
    d_diff = abs(d_post - d_pre)

    diam_ok = d_diff <= max_equiv_diameter_diff_mm
    if vol_before >= large_nodule_min_vol_mm3:
        passed = bool(diam_ok and rel_error_pct <= large_nodule_max_volume_error_pct)
    else:
        passed = bool(diam_ok)

    return VolumeCheckResult(
        volume_before_mm3=vol_before,
        volume_after_mm3=vol_after,
        abs_error_mm3=abs_error,
        rel_error_pct=rel_error_pct,
        equiv_diameter_pre_mm=d_pre,
        equiv_diameter_post_mm=d_post,
        equiv_diameter_diff_mm=d_diff,
        max_equiv_diameter_diff_mm=float(max_equiv_diameter_diff_mm),
        large_nodule_min_vol_mm3=float(large_nodule_min_vol_mm3),
        large_nodule_max_volume_error_pct=float(large_nodule_max_volume_error_pct),
        passed=passed,
    )
