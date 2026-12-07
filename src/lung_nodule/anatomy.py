"""Contexto anatómico pulmonar de 4 clases con TotalSegmentator y métricas de contacto."""

from __future__ import annotations

import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import SimpleITK as sitk
import yaml
from numpy.typing import NDArray
from scipy.ndimage import distance_transform_edt

CANONICAL_CLASS_MAP: dict[int, str] = {
    0: "background",
    1: "lung_arteries",
    2: "lung_veins",
    3: "lung_airways",
    4: "lung_airways_wall",
}

CANONICAL_VALID_LABELS: frozenset[int] = frozenset(CANONICAL_CLASS_MAP.keys())
VESSEL_LABELS: tuple[int, int] = (1, 2)
AIRWAY_LABELS: tuple[int, int] = (3, 4)


@dataclass(frozen=True)
class AnatomyConfig:
    """Parámetros de segmentación anatómica y contacto perinodular (sección `anatomy`)."""

    task: str = "lung_vessels"
    multilabel: bool = True
    device: str = "gpu"
    cache_dir: Path = Path("data/interim/anatomy")
    canonical_class_map: dict[int, str] = field(
        default_factory=lambda: dict(CANONICAL_CLASS_MAP)
    )
    shell_dilation_mm: int = 2
    juxtavascular_contact_threshold: float = 0.05
    juxtavascular_min_shell_voxels: int = 25


@dataclass(frozen=True)
class AnatomicalContactResult:
    """Métricas de relación anatómica entre un nódulo y su entorno vascular/bronquial."""

    vessel_shell_contact_frac: float
    airway_shell_contact_frac: float
    vessel_nodule_overlap_frac: float
    vessel_shell_voxels: int
    vessel_overlap_voxels: int
    is_juxtavascular: bool
    nodule_voxels: int
    shell_voxels: int
    vessel_patch_voxels: int
    airway_patch_voxels: int


def load_anatomy_config(config_path: Path) -> AnatomyConfig:
    """Carga la sección `anatomy` desde `configs/preprocess.yaml`."""
    if not config_path.exists():
        raise FileNotFoundError(f"No existe el archivo de configuración: {config_path}")

    with config_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    if not isinstance(data, dict) or "anatomy" not in data:
        raise ValueError(f"El archivo {config_path} no contiene la sección 'anatomy'.")

    raw = data["anatomy"]
    if not isinstance(raw, dict):
        raise ValueError(f"La sección 'anatomy' en {config_path} debe ser un mapeo YAML.")

    raw_cmap = raw.get("canonical_class_map", CANONICAL_CLASS_MAP)
    if not isinstance(raw_cmap, dict):
        raise ValueError("anatomy.canonical_class_map debe ser un diccionario {int: str}.")

    canonical_map = {int(k): str(v) for k, v in raw_cmap.items()}
    return AnatomyConfig(
        task=str(raw.get("task", "lung_vessels")),
        multilabel=bool(raw.get("multilabel", True)),
        device=str(raw.get("device", "gpu")),
        cache_dir=Path(str(raw.get("cache_dir", "data/interim/anatomy"))),
        canonical_class_map=canonical_map,
        shell_dilation_mm=int(raw.get("shell_dilation_mm", 2)),
        juxtavascular_contact_threshold=float(
            raw.get("juxtavascular_contact_threshold", 0.05)
        ),
        juxtavascular_min_shell_voxels=int(raw.get("juxtavascular_min_shell_voxels", 25)),
    )


def build_canonical_remap(
    raw_class_map: Mapping[int, str],
    canonical_class_map: Mapping[int, str] | None = None,
) -> dict[int, int]:
    """Verifica `raw_class_map` y construye la tabla de remapeo `{raw_id: canonical_id}`."""
    target_map = canonical_class_map if canonical_class_map is not None else CANONICAL_CLASS_MAP
    name_to_raw_id = {str(name): int(raw_id) for raw_id, name in raw_class_map.items()}

    expected_foreground = {
        int(cid): str(name) for cid, name in target_map.items() if int(cid) != 0
    }
    missing = [name for name in expected_foreground.values() if name not in name_to_raw_id]
    if missing:
        raise ValueError(
            f"Faltan clases esperadas en raw_class_map: {sorted(missing)}. "
            f"Disponibles: {sorted(name_to_raw_id)}"
        )

    remap_lut: dict[int, int] = {0: 0}
    for canonical_id, class_name in sorted(expected_foreground.items()):
        raw_id = name_to_raw_id[class_name]
        remap_lut[raw_id] = canonical_id

    return remap_lut


def remap_anatomy_array(
    raw_array: NDArray[Any],
    remap_lut: Mapping[int, int],
) -> NDArray[np.uint8]:
    """Remapea un volumen 3D de etiquetas crudas al esquema canónico `uint8` (`{0..4}`)."""
    if raw_array.ndim != 3:
        raise ValueError(
            f"raw_array debe ser 3D (Z, Y, X), recibido shape: {raw_array.shape}"
        )

    unique_raw = [int(v) for v in np.unique(raw_array).tolist()]
    unexpected = [v for v in unique_raw if v not in remap_lut]
    if unexpected:
        raise ValueError(
            f"Etiquetas crudas no contempladas en remap_lut: {unexpected}. "
            f"Claves permitidas: {sorted(remap_lut)}"
        )

    max_key = max(remap_lut.keys())
    if any(k < 0 for k in remap_lut):
        raise ValueError("remap_lut no admite etiquetas negativas.")

    lut = np.zeros(max_key + 1, dtype=np.uint8)
    for raw_id, canonical_id in remap_lut.items():
        if canonical_id not in CANONICAL_VALID_LABELS:
            raise ValueError(
                f"Etiqueta canónica inválida {canonical_id}; permitidas: "
                f"{sorted(CANONICAL_VALID_LABELS)}"
            )
        lut[raw_id] = np.uint8(canonical_id)

    remapped = lut[raw_array.astype(np.int64, copy=False)]
    out_labels = set(np.unique(remapped).tolist())
    if not out_labels.issubset(CANONICAL_VALID_LABELS):
        raise ValueError(
            f"El arreglo remapeado contiene etiquetas fuera de {sorted(CANONICAL_VALID_LABELS)}: "
            f"{sorted(out_labels)}"
        )
    return np.asarray(remapped, dtype=np.uint8)


def _validate_sitk_alignment(
    reference_sitk: sitk.Image,
    candidate_sitk: sitk.Image,
    context: str,
) -> None:
    """Valida coincidencia exacta de tamaño (size) y espaciado físico entre dos sitk.Image."""
    ref_size = tuple(int(v) for v in reference_sitk.GetSize())
    cand_size = tuple(int(v) for v in candidate_sitk.GetSize())
    if cand_size != ref_size:
        raise ValueError(
            f"Shape incompatible en {context}: esperado size={ref_size}, obtenido size={cand_size}"
        )

    ref_spacing = tuple(float(v) for v in reference_sitk.GetSpacing())
    cand_spacing = tuple(float(v) for v in candidate_sitk.GetSpacing())
    if not np.allclose(cand_spacing, ref_spacing, atol=1e-4):
        raise ValueError(
            f"Spacing incompatible en {context}: esperado {ref_spacing}, obtenido {cand_spacing}"
        )


def segment_lung_anatomy(
    ct_sitk: sitk.Image,
    patient_id: str,
    config: AnatomyConfig,
    project_root: Path | None = None,
) -> sitk.Image:
    """Obtiene el mapa anatómico canónico (`uint8`, `0..4`) desde caché o TotalSegmentator.

    Si existe `cache_dir/<patient_id>_anatomy_1mm.nii.gz`, lo carga y valida su alineación
    (`size` y `spacing`) contra `ct_sitk`. Si no existe, ejecuta TotalSegmentator
    (`task="lung_vessels"`, `ml=True`), remapea al esquema canónico `{0..4}`, verifica que
    existan vóxeles vasculares (`arterias | venas > 0`) y guarda la caché comprimida.
    """
    cache_dir = (
        config.cache_dir
        if config.cache_dir.is_absolute()
        else (project_root if project_root is not None else Path.cwd()) / config.cache_dir
    )
    cache_path = cache_dir / f"{patient_id}_anatomy_1mm.nii.gz"

    if cache_path.exists():
        cached_sitk = sitk.ReadImage(str(cache_path))
        _validate_sitk_alignment(ct_sitk, cached_sitk, context=f"caché {cache_path}")
        cached_arr = sitk.GetArrayFromImage(cached_sitk)
        cached_labels = set(np.unique(cached_arr).tolist())
        if not cached_labels.issubset(CANONICAL_VALID_LABELS):
            raise ValueError(
                f"La caché {cache_path} contiene etiquetas inválidas: {sorted(cached_labels)}"
            )
        if cached_sitk.GetPixelID() != sitk.sitkUInt8:
            cached_sitk = sitk.Cast(cached_sitk, sitk.sitkUInt8)
        return cached_sitk

    from totalsegmentator.map_to_binary import class_map
    from totalsegmentator.python_api import totalsegmentator

    if config.task not in class_map:
        raise ValueError(
            f"Tarea TotalSegmentator desconocida '{config.task}'. "
            f"No existe en totalsegmentator.map_to_binary.class_map."
        )

    remap_lut = build_canonical_remap(
        raw_class_map=class_map[config.task],
        canonical_class_map=config.canonical_class_map,
    )

    with tempfile.TemporaryDirectory(prefix=f"ts_anatomy_{patient_id}_") as tmp_str:
        tmp_dir = Path(tmp_str)
        ct_nii_path = tmp_dir / f"{patient_id}_ct_1mm.nii.gz"
        raw_out_path = tmp_dir / f"{patient_id}_raw_anatomy.nii.gz"
        sitk.WriteImage(ct_sitk, str(ct_nii_path))

        totalsegmentator(
            input=ct_nii_path,
            output=raw_out_path,
            task=config.task,
            ml=config.multilabel,
            device=config.device,
            quiet=True,
        )

        if not raw_out_path.exists():
            raise RuntimeError(
                f"TotalSegmentator no generó el archivo esperado: {raw_out_path}"
            )

        raw_sitk = sitk.ReadImage(str(raw_out_path))
        _validate_sitk_alignment(ct_sitk, raw_sitk, context="salida de TotalSegmentator")
        raw_arr = sitk.GetArrayFromImage(raw_sitk)

    canonical_arr = remap_anatomy_array(raw_arr, remap_lut)
    vessel_voxels = int(
        np.count_nonzero(
            (canonical_arr == VESSEL_LABELS[0]) | (canonical_arr == VESSEL_LABELS[1])
        )
    )
    if vessel_voxels <= 0:
        raise RuntimeError(
            f"La segmentación anatómica para {patient_id} produjo 0 vóxeles vasculares "
            "(lung_arteries | lung_veins)."
        )

    canonical_sitk = sitk.GetImageFromArray(canonical_arr)
    canonical_sitk.CopyInformation(ct_sitk)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(canonical_sitk, str(cache_path))
    return canonical_sitk


def compute_anatomical_contact(
    nodule_mask_binary: NDArray[Any],
    anatomy_patch: NDArray[Any],
    shell_dilation_mm: int = 2,
    juxtavascular_threshold: float = 0.05,
    juxtavascular_min_shell_voxels: int = 25,
) -> AnatomicalContactResult:
    """Calcula contacto perinodular con vasos y vías aéreas sobre un parche isotrópico 1 mm."""
    if nodule_mask_binary.ndim != 3 or anatomy_patch.ndim != 3:
        raise ValueError(
            "nodule_mask_binary y anatomy_patch deben ser 3D (Z, Y, X); "
            f"recibidos {nodule_mask_binary.shape} y {anatomy_patch.shape}."
        )
    if nodule_mask_binary.shape != anatomy_patch.shape:
        raise ValueError(
            f"Shapes incompatibles: {nodule_mask_binary.shape} vs {anatomy_patch.shape}."
        )
    if shell_dilation_mm < 1:
        raise ValueError(f"shell_dilation_mm debe ser >= 1, recibido: {shell_dilation_mm}")
    if not (0.0 <= juxtavascular_threshold <= 1.0):
        raise ValueError(
            "juxtavascular_threshold debe estar en [0.0, 1.0], "
            f"recibido: {juxtavascular_threshold}"
        )
    if juxtavascular_min_shell_voxels < 1:
        raise ValueError(
            "juxtavascular_min_shell_voxels debe ser >= 1, "
            f"recibido: {juxtavascular_min_shell_voxels}"
        )

    anatomy_u8 = np.asarray(anatomy_patch, dtype=np.uint8)
    unique_labels = set(np.unique(anatomy_u8).tolist())
    if not unique_labels.issubset(CANONICAL_VALID_LABELS):
        raise ValueError(
            f"anatomy_patch contiene etiquetas inválidas: {sorted(unique_labels)}"
        )

    nodule = nodule_mask_binary > 0
    vessels = (anatomy_u8 == VESSEL_LABELS[0]) | (anatomy_u8 == VESSEL_LABELS[1])
    airways = (anatomy_u8 == AIRWAY_LABELS[0]) | (anatomy_u8 == AIRWAY_LABELS[1])

    nodule_voxels = int(np.count_nonzero(nodule))
    vessel_patch_voxels = int(np.count_nonzero(vessels))
    airway_patch_voxels = int(np.count_nonzero(airways))

    if nodule_voxels == 0:
        return AnatomicalContactResult(
            vessel_shell_contact_frac=0.0,
            airway_shell_contact_frac=0.0,
            vessel_nodule_overlap_frac=0.0,
            vessel_shell_voxels=0,
            vessel_overlap_voxels=0,
            is_juxtavascular=False,
            nodule_voxels=0,
            shell_voxels=0,
            vessel_patch_voxels=vessel_patch_voxels,
            airway_patch_voxels=airway_patch_voxels,
        )

    dist_from_nodule = np.asarray(distance_transform_edt(~nodule), dtype=np.float32)
    shell = (~nodule) & (dist_from_nodule <= float(shell_dilation_mm))
    shell_voxels = int(np.count_nonzero(shell))

    vessel_shell_voxels = int(np.count_nonzero(shell & vessels))
    vessel_overlap_voxels = int(np.count_nonzero(nodule & vessels))

    if shell_voxels > 0:
        vessel_shell_frac = float(vessel_shell_voxels / shell_voxels)
        airway_shell_frac = float(np.count_nonzero(shell & airways) / shell_voxels)
    else:
        vessel_shell_frac = 0.0
        airway_shell_frac = 0.0

    vessel_overlap_frac = float(vessel_overlap_voxels / nodule_voxels)
    is_juxtavascular = bool(
        (vessel_shell_frac >= juxtavascular_threshold)
        or (vessel_overlap_voxels > 0)
        or (vessel_shell_voxels >= juxtavascular_min_shell_voxels)
    )

    return AnatomicalContactResult(
        vessel_shell_contact_frac=vessel_shell_frac,
        airway_shell_contact_frac=airway_shell_frac,
        vessel_nodule_overlap_frac=vessel_overlap_frac,
        vessel_shell_voxels=vessel_shell_voxels,
        vessel_overlap_voxels=vessel_overlap_voxels,
        is_juxtavascular=is_juxtavascular,
        nodule_voxels=nodule_voxels,
        shell_voxels=shell_voxels,
        vessel_patch_voxels=vessel_patch_voxels,
        airway_patch_voxels=airway_patch_voxels,
    )
