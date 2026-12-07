"""Extracción de parches 3D isotrópicos, normalización HU, integridad y vistas previas."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from numpy.typing import NDArray

from lung_nodule.consensus import _load_simple_yaml

Spacing3D = tuple[float, float, float]
Shape3D = tuple[int, int, int]


@dataclass(frozen=True)
class ResamplingConfig:
    """Parámetros de remuestreo y QA estratificado (sección `resampling` en preprocess.yaml)."""

    target_spacing_mm: Spacing3D = (1.0, 1.0, 1.0)
    max_equiv_diameter_diff_mm: float = 0.5
    large_nodule_min_vol_mm3: float = 1000.0
    large_nodule_max_volume_error_pct: float = 5.0


@dataclass(frozen=True)
class IntensityConfig:
    """Parámetros de ventana y normalización HU (sección `intensity` en preprocess.yaml)."""

    hu_min: float = -1000.0
    hu_max: float = 400.0
    clip_and_normalize: bool = True


@dataclass(frozen=True)
class PatchConfig:
    """Parámetros de extracción de parches 3D (sección `patch` en preprocess.yaml)."""

    size_zyx: Shape3D = (64, 64, 64)
    pad_value_hu: float = -1000.0
    require_complete_mask: bool = True


@dataclass(frozen=True)
class MaskIntegrity:
    """Resultado de integridad de una máscara al recortar el parche 3D."""

    full_voxels: int
    patch_voxels: int
    retained_fraction: float
    complete: bool


@dataclass(frozen=True)
class ExtractedPatch:
    """Parche 3D isotrópico listo para entrenamiento/evaluación junto con su trazabilidad."""

    image_patch_hu: NDArray[np.float32]
    image_patch: NDArray[np.float32]
    mask_votes: NDArray[np.uint8]
    mask_soft: NDArray[np.float32]
    mask_consensus_2de4: NDArray[np.uint8]
    center_zyx: tuple[float, float, float]
    requested_start_zyx: Shape3D
    requested_end_exclusive_zyx: Shape3D
    source_start_zyx: Shape3D
    source_end_exclusive_zyx: Shape3D
    destination_start_zyx: Shape3D
    destination_end_exclusive_zyx: Shape3D
    union_integrity: MaskIntegrity
    consensus_2de4_integrity: MaskIntegrity
    mask_complete: bool


def load_resampling_config(config_path: Path) -> ResamplingConfig:
    """Carga la sección `resampling` desde `configs/preprocess.yaml`."""
    data = _load_simple_yaml(config_path)
    raw = data.get("resampling", {})
    spacing_list = raw.get("target_spacing_mm", [1.0, 1.0, 1.0])
    if not isinstance(spacing_list, list) or len(spacing_list) != 3:
        raise ValueError(f"target_spacing_mm inválido en {config_path}: {spacing_list}")
    target_spacing: Spacing3D = (
        float(spacing_list[0]),
        float(spacing_list[1]),
        float(spacing_list[2]),
    )
    return ResamplingConfig(
        target_spacing_mm=target_spacing,
        max_equiv_diameter_diff_mm=float(raw.get("max_equiv_diameter_diff_mm", 0.5)),
        large_nodule_min_vol_mm3=float(raw.get("large_nodule_min_vol_mm3", 1000.0)),
        large_nodule_max_volume_error_pct=float(
            raw.get("large_nodule_max_volume_error_pct", 5.0)
        ),
    )


def load_patch_and_intensity_configs(
    config_path: Path,
) -> tuple[IntensityConfig, PatchConfig]:
    """Carga las secciones `intensity` y `patch` desde `configs/preprocess.yaml`."""
    data = _load_simple_yaml(config_path)
    intensity_raw = data.get("intensity", {})
    patch_raw = data.get("patch", {})

    intensity_cfg = IntensityConfig(
        hu_min=float(intensity_raw.get("hu_min", -1000.0)),
        hu_max=float(intensity_raw.get("hu_max", 400.0)),
        clip_and_normalize=bool(intensity_raw.get("clip_and_normalize", True)),
    )

    size_list = patch_raw.get("size_zyx", [64, 64, 64])
    if not isinstance(size_list, list) or len(size_list) != 3:
        raise ValueError(f"patch.size_zyx inválido en {config_path}: {size_list}")
    patch_cfg = PatchConfig(
        size_zyx=(int(size_list[0]), int(size_list[1]), int(size_list[2])),
        pad_value_hu=float(patch_raw.get("pad_value_hu", -1000.0)),
        require_complete_mask=bool(patch_raw.get("require_complete_mask", True)),
    )
    return intensity_cfg, patch_cfg


def normalize_hu(
    image_hu: NDArray[Any],
    hu_min: float = -1000.0,
    hu_max: float = 400.0,
) -> NDArray[np.float32]:
    """Aplica recorte lineal `[hu_min, hu_max]` y escala a `[0.0, 1.0]` en `float32`."""
    if not np.isfinite(hu_min) or not np.isfinite(hu_max) or hu_max <= hu_min:
        raise ValueError(f"Rango HU inválido: hu_min={hu_min}, hu_max={hu_max}")

    arr_f32 = np.asarray(image_hu, dtype=np.float32)
    if not np.all(np.isfinite(arr_f32)):
        raise ValueError("image_hu contiene valores NaN o Inf.")

    clipped = np.clip(arr_f32, float(hu_min), float(hu_max))
    normalized = (clipped - float(hu_min)) / float(hu_max - hu_min)
    return np.asarray(normalized, dtype=np.float32)


def compute_mask_centroid_zyx(mask_zyx: NDArray[Any]) -> tuple[float, float, float]:
    """Calcula el centroide `(z, y, x)` en índices de vóxel para los vóxeles `> 0`."""
    if mask_zyx.ndim != 3:
        raise ValueError(f"mask_zyx debe ser 3D (Z, Y, X), recibido shape: {mask_zyx.shape}")
    coords = np.argwhere(mask_zyx > 0)
    if len(coords) == 0:
        raise ValueError("No se puede calcular el centroide de una máscara vacía.")
    mean_zyx = coords.mean(axis=0)
    return (float(mean_zyx[0]), float(mean_zyx[1]), float(mean_zyx[2]))


def _compute_centered_bounds(
    center_zyx: tuple[float, float, float],
    patch_shape_zyx: Shape3D,
    volume_shape_zyx: Shape3D,
) -> tuple[Shape3D, Shape3D, Shape3D, Shape3D, Shape3D, Shape3D]:
    """Calcula límites origen/destino para un parche centrado con padding seguro en bordes."""
    center_arr = np.asarray(center_zyx, dtype=np.float64)
    patch_arr = np.asarray(patch_shape_zyx, dtype=np.int64)
    vol_arr = np.asarray(volume_shape_zyx, dtype=np.int64)

    req_start = np.floor(center_arr - patch_arr / 2.0).astype(np.int64)
    req_end = req_start + patch_arr

    src_start = np.maximum(req_start, 0)
    src_end = np.minimum(req_end, vol_arr)

    dst_start = src_start - req_start
    dst_end = dst_start + np.maximum(src_end - src_start, 0)

    def _to_shape3(arr: NDArray[np.int64]) -> Shape3D:
        return (int(arr[0]), int(arr[1]), int(arr[2]))

    return (
        _to_shape3(req_start),
        _to_shape3(req_end),
        _to_shape3(src_start),
        _to_shape3(src_end),
        _to_shape3(dst_start),
        _to_shape3(dst_end),
    )


def _copy_subvolume(
    array_zyx: NDArray[Any],
    patch_shape_zyx: Shape3D,
    src_start: Shape3D,
    src_end: Shape3D,
    dst_start: Shape3D,
    dst_end: Shape3D,
    fill_value: float | int,
) -> NDArray[Any]:
    """Copia la intersección válida en un arreglo destino relleno con `fill_value`."""
    patch = np.full(patch_shape_zyx, fill_value, dtype=array_zyx.dtype)
    if all(src_end[i] > src_start[i] for i in range(3)):
        src_slices = tuple(slice(src_start[i], src_end[i]) for i in range(3))
        dst_slices = tuple(slice(dst_start[i], dst_end[i]) for i in range(3))
        patch[dst_slices] = array_zyx[src_slices]
    return patch


def _check_mask_integrity(
    full_binary: NDArray[np.bool_],
    patch_binary: NDArray[np.bool_],
) -> MaskIntegrity:
    """Verifica cuántos vóxeles activos se conservan dentro del parche recortado."""
    full_voxels = int(np.count_nonzero(full_binary))
    patch_voxels = int(np.count_nonzero(patch_binary))
    if full_voxels == 0:
        retained = 1.0 if patch_voxels == 0 else 0.0
    else:
        retained = float(patch_voxels / full_voxels)
    return MaskIntegrity(
        full_voxels=full_voxels,
        patch_voxels=patch_voxels,
        retained_fraction=retained,
        complete=(full_voxels == patch_voxels),
    )


def extract_nodule_patch(
    ct_volume_hu: NDArray[np.float32],
    mask_votes: NDArray[np.uint8],
    patch_config: PatchConfig | None = None,
    intensity_config: IntensityConfig | None = None,
    total_readers: int = 4,
    consensus_threshold: int = 2,
) -> ExtractedPatch:
    """Extrae un parche 3D centrado en el centroide de `mask_votes > 0` con padding seguro.

    No aborta si se recortan vóxeles de la máscara: registra `mask_complete=False` y
    `retained_fraction < 1.0` para auditoría en lote.
    """
    p_cfg = patch_config if patch_config is not None else PatchConfig()
    i_cfg = intensity_config if intensity_config is not None else IntensityConfig()

    if ct_volume_hu.ndim != 3 or mask_votes.ndim != 3:
        raise ValueError(
            f"Se requieren volúmenes 3D (Z, Y, X); recibidos CT={ct_volume_hu.shape}, "
            f"mask_votes={mask_votes.shape}."
        )
    if ct_volume_hu.shape != mask_votes.shape:
        raise ValueError(
            "CT y mask_votes deben tener el mismo shape: "
            f"{ct_volume_hu.shape} vs {mask_votes.shape}"
        )
    if any(dim <= 0 for dim in p_cfg.size_zyx):
        raise ValueError(f"size_zyx debe tener dimensiones positivas: {p_cfg.size_zyx}")
    if total_readers <= 0:
        raise ValueError(f"total_readers debe ser > 0, recibido: {total_readers}")

    ct_f32 = np.asarray(ct_volume_hu, dtype=np.float32)
    if not np.all(np.isfinite(ct_f32)):
        raise ValueError("ct_volume_hu contiene valores NaN o Inf.")

    votes_u8 = np.asarray(mask_votes, dtype=np.uint8)
    full_union = votes_u8 > 0
    full_cons2 = votes_u8 >= consensus_threshold

    center_zyx = compute_mask_centroid_zyx(full_union)
    vol_shape: Shape3D = (
        int(ct_f32.shape[0]),
        int(ct_f32.shape[1]),
        int(ct_f32.shape[2]),
    )
    req_start, req_end, src_start, src_end, dst_start, dst_end = _compute_centered_bounds(
        center_zyx=center_zyx,
        patch_shape_zyx=p_cfg.size_zyx,
        volume_shape_zyx=vol_shape,
    )

    image_patch_hu = np.asarray(
        _copy_subvolume(
            ct_f32,
            p_cfg.size_zyx,
            src_start,
            src_end,
            dst_start,
            dst_end,
            fill_value=float(p_cfg.pad_value_hu),
        ),
        dtype=np.float32,
    )
    patch_votes = np.asarray(
        _copy_subvolume(
            votes_u8,
            p_cfg.size_zyx,
            src_start,
            src_end,
            dst_start,
            dst_end,
            fill_value=0,
        ),
        dtype=np.uint8,
    )

    if i_cfg.clip_and_normalize:
        image_patch = normalize_hu(image_patch_hu, hu_min=i_cfg.hu_min, hu_max=i_cfg.hu_max)
    else:
        image_patch = image_patch_hu.copy()

    patch_soft = (patch_votes.astype(np.float32) / float(total_readers)).astype(np.float32)
    patch_cons2 = (patch_votes >= consensus_threshold).astype(np.uint8)

    union_integrity = _check_mask_integrity(full_union, patch_votes > 0)
    cons2_integrity = _check_mask_integrity(full_cons2, patch_cons2 > 0)
    mask_complete = bool(union_integrity.complete and cons2_integrity.complete)

    return ExtractedPatch(
        image_patch_hu=image_patch_hu,
        image_patch=image_patch,
        mask_votes=patch_votes,
        mask_soft=patch_soft,
        mask_consensus_2de4=patch_cons2,
        center_zyx=center_zyx,
        requested_start_zyx=req_start,
        requested_end_exclusive_zyx=req_end,
        source_start_zyx=src_start,
        source_end_exclusive_zyx=src_end,
        destination_start_zyx=dst_start,
        destination_end_exclusive_zyx=dst_end,
        union_integrity=union_integrity,
        consensus_2de4_integrity=cons2_integrity,
        mask_complete=mask_complete,
    )


def save_patch_preview(
    image_patch: NDArray[np.float32],
    mask_votes: NDArray[np.uint8],
    output_path: Path,
    title: str = "",
    consensus_threshold: int = 2,
) -> dict[str, int]:
    """Genera y guarda `preview.png` con los 3 planos ortogonales y niveles de consenso."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    active = mask_votes > 0
    if np.any(active):
        areas = active.sum(axis=(1, 2))
        central_z = int(np.argmax(areas))
        coords = np.argwhere(active)
        center = np.rint(coords.mean(axis=0)).astype(int)
        central_y = int(np.clip(center[1], 0, image_patch.shape[1] - 1))
        central_x = int(np.clip(center[2], 0, image_patch.shape[2] - 1))
    else:
        central_z = image_patch.shape[0] // 2
        central_y = image_patch.shape[1] // 2
        central_x = image_patch.shape[2] // 2

    views = [
        (image_patch[central_z, :, :], mask_votes[central_z, :, :], "Axial", central_z),
        (image_patch[:, central_y, :], mask_votes[:, central_y, :], "Coronal", central_y),
        (image_patch[:, :, central_x], mask_votes[:, :, central_x], "Sagital", central_x),
    ]

    fig = Figure(figsize=(15, 5), constrained_layout=True)
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 3)

    heatmap_ref = None
    for axis, (img_2d, votes_2d, plane_name, idx) in zip(axes, views):
        axis.imshow(img_2d, cmap="gray", vmin=0.0, vmax=1.0, origin="upper")
        heatmap_ref = axis.imshow(
            votes_2d,
            cmap="turbo",
            vmin=0,
            vmax=4,
            alpha=np.where(votes_2d > 0, 0.45, 0.0),
            origin="upper",
        )
        cons_2d = votes_2d >= consensus_threshold
        if np.any(cons_2d):
            axis.contour(cons_2d.astype(float), levels=[0.5], colors="red", linewidths=1.5)
        axis.set_title(f"{plane_name} | índice {idx}")
        axis.axis("off")

    if heatmap_ref is not None:
        fig.colorbar(heatmap_ref, ax=axes.tolist(), fraction=0.025, pad=0.02, label="Votos (0-4)")

    if title:
        fig.suptitle(title, fontsize=12)

    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    return {
        "axial_z": central_z,
        "coronal_y": central_y,
        "sagittal_x": central_x,
    }
