"""Agrupación espacial inter-lector, rasterización y máscaras de consenso LIDC-IDRI."""

from __future__ import annotations

import math
from collections import defaultdict, deque
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from skimage.draw import polygon

from lung_nodule.io_dicom import DEFAULT_XML_ATTRIBUTES, ReaderNoduleAnnotation


@dataclass(frozen=True)
class XMLAttributesConfig:
    """Lista declarativa de atributos radiológicos XML a extraer (sección `xml_attributes`)."""

    fields: tuple[str, ...] = DEFAULT_XML_ATTRIBUTES


@dataclass(frozen=True)
class AggregatedXMLAttributes:
    """Atributos radiológicos agregados por mediana entre lectores y conteo de reportes."""

    medians: dict[str, float | None]
    counts: dict[str, int]


@dataclass(frozen=True)
class GroupingConfig:
    """Parámetros de agrupación espacial inter-lector (sección `grouping` en preprocess.yaml)."""

    min_dice_3d: float = 0.10
    max_centroid_xy_px: float = 15.0
    max_centroid_z_mm: float = 2.5


@dataclass(frozen=True)
class ConsensusConfig:
    """Parámetros de consenso (sección `consensus` en preprocess.yaml)."""

    min_readers_for_nodule: int = 1
    save_soft_probability: bool = True
    total_readers: int = 4


@dataclass(frozen=True)
class NoduleGroup:
    """Conjunto de anotaciones de distintos lectores correspondientes a una misma lesión física."""

    group_id: int
    annotations: tuple[ReaderNoduleAnnotation, ...]
    reader_sessions: tuple[int, ...]
    reader_count: int


@dataclass(frozen=True)
class ConsensusMasks:
    """Máscaras 3D de votos, probabilidad suave y consensos binarios en convención (Z, Y, X)."""

    mask_votes: NDArray[np.uint8]
    mask_soft: NDArray[np.float32]
    binary_masks: dict[int, NDArray[np.uint8]]
    reader_count: int


def _strip_yaml_comment(line: str) -> str:
    """Elimina comentarios YAML fuera de comillas."""
    in_single = False
    in_double = False
    for idx, ch in enumerate(line):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            return line[:idx]
    return line


def _parse_yaml_scalar(raw: str) -> Any:
    """Convierte un escalar YAML simple (bool, int, float, str o lista inline) a tipo Python."""
    value = raw.strip()
    if value.startswith("[") and value.endswith("]"):
        inner = value[1:-1].strip()
        if not inner:
            return []
        return [_parse_yaml_scalar(item) for item in inner.split(",")]
    if (value.startswith('"') and value.endswith('"')) or (
        value.startswith("'") and value.endswith("'")
    ):
        return value[1:-1]
    lowered = value.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value


def _load_simple_yaml(config_path: Path) -> dict[str, dict[str, Any]]:
    """Carga un archivo YAML de configuración de dos niveles usando PyYAML o parser stdlib."""
    if not config_path.exists():
        raise FileNotFoundError(f"No existe el archivo de configuración: {config_path}")

    raw_text = config_path.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore[import-untyped]

        parsed = yaml.safe_load(raw_text)
        if isinstance(parsed, dict):
            return {
                str(k): dict(v) for k, v in parsed.items() if isinstance(v, dict)
            }
    except ModuleNotFoundError:
        pass

    result: dict[str, dict[str, Any]] = {}
    current_section: str | None = None
    for raw_line in raw_text.splitlines():
        cleaned = _strip_yaml_comment(raw_line).rstrip()
        if not cleaned.strip():
            continue
        indent = len(cleaned) - len(cleaned.lstrip(" "))
        content = cleaned.strip()
        if ":" not in content:
            continue
        key, _, rest = content.partition(":")
        key = key.strip()
        rest = rest.strip()
        if indent == 0 and not rest:
            current_section = key
            result[current_section] = {}
        elif indent > 0 and current_section is not None:
            result[current_section][key] = _parse_yaml_scalar(rest)
    return result


def load_preprocess_configs(config_path: Path) -> tuple[GroupingConfig, ConsensusConfig]:
    """Carga `GroupingConfig` y `ConsensusConfig` desde un YAML (ej. `configs/preprocess.yaml`)."""
    data = _load_simple_yaml(config_path)
    grouping_raw = data.get("grouping", {})
    consensus_raw = data.get("consensus", {})

    grouping = GroupingConfig(
        min_dice_3d=float(grouping_raw.get("min_dice_3d", 0.10)),
        max_centroid_xy_px=float(grouping_raw.get("max_centroid_xy_px", 15.0)),
        max_centroid_z_mm=float(grouping_raw.get("max_centroid_z_mm", 2.5)),
    )
    consensus = ConsensusConfig(
        min_readers_for_nodule=int(consensus_raw.get("min_readers_for_nodule", 1)),
        save_soft_probability=bool(consensus_raw.get("save_soft_probability", True)),
        total_readers=int(consensus_raw.get("total_readers", 4)),
    )
    return grouping, consensus


def rasterize_contour_2d(
    points_xy: Sequence[tuple[int, int]],
    image_shape_yx: tuple[int, int],
) -> NDArray[np.bool_]:
    """Rasteriza un polígono cerrado 2D `(x, y)` sobre una matriz booleana `(Y, X)`."""
    mask = np.zeros(image_shape_yx, dtype=bool)
    if len(points_xy) < 3:
        return mask

    xs = np.asarray([pt[0] for pt in points_xy], dtype=float)
    ys = np.asarray([pt[1] for pt in points_xy], dtype=float)
    rr, cc = polygon(ys, xs, shape=image_shape_yx)
    mask[rr, cc] = True
    return mask


def rasterize_annotation_slices(
    annotation: ReaderNoduleAnnotation,
    image_shape_yx: tuple[int, int],
) -> tuple[dict[int, NDArray[np.bool_]], dict[int, float]]:
    """Rasteriza los ROIs de una anotación por corte Z respetando `inclusion == True / False`.

    Todas las regiones con ``inclusion == True`` se aplican primero y luego se sustraen
    las regiones con ``inclusion == False`` (agujeros internos o exclusiones).
    """
    included: dict[int, list[NDArray[np.bool_]]] = defaultdict(list)
    excluded: dict[int, list[NDArray[np.bool_]]] = defaultdict(list)
    z_mm_by_index: dict[int, float] = {}

    for roi in annotation.rois:
        slice_mask = rasterize_contour_2d(roi.points_xy, image_shape_yx)
        z_mm_by_index[roi.z_index] = roi.z_mm
        if roi.inclusion:
            included[roi.z_index].append(slice_mask)
        else:
            excluded[roi.z_index].append(slice_mask)

    all_z_indices = sorted(set(included) | set(excluded))
    by_slice: dict[int, NDArray[np.bool_]] = {}
    for z_idx in all_z_indices:
        combined = np.zeros(image_shape_yx, dtype=bool)
        for inc_mask in included.get(z_idx, ()):
            combined |= inc_mask
        for exc_mask in excluded.get(z_idx, ()):
            combined &= ~exc_mask
        by_slice[z_idx] = combined

    return by_slice, z_mm_by_index


def rasterize_annotation_volume(
    annotation: ReaderNoduleAnnotation,
    volume_shape_zyx: tuple[int, int, int],
) -> NDArray[np.bool_]:
    """Construye una máscara booleana 3D `(Z, Y, X)` a partir de una anotación de lector."""
    nz, ny, nx = volume_shape_zyx
    volume = np.zeros(volume_shape_zyx, dtype=bool)
    slice_masks, _ = rasterize_annotation_slices(annotation, (ny, nx))
    for z_idx, slice_mask in slice_masks.items():
        if 0 <= z_idx < nz:
            volume[z_idx] |= slice_mask
    return volume


def _compute_sparse_centroid_xyz(
    slice_masks: dict[int, NDArray[np.bool_]],
    z_mm_by_index: dict[int, float],
) -> tuple[float, float, float] | None:
    """Calcula el centroide `(x_px, y_px, z_mm)` de una anotación rasterizada por cortes."""
    total_voxels = 0
    sum_x = 0.0
    sum_y = 0.0
    sum_z = 0.0

    for z_idx, mask in slice_masks.items():
        ys, xs = np.nonzero(mask)
        count = int(len(xs))
        if count == 0:
            continue
        total_voxels += count
        sum_x += float(xs.sum())
        sum_y += float(ys.sum())
        sum_z += float(z_mm_by_index[z_idx]) * count

    if total_voxels == 0:
        return None
    return (sum_x / total_voxels, sum_y / total_voxels, sum_z / total_voxels)


def _sparse_dice_3d(
    masks_a: dict[int, NDArray[np.bool_]],
    masks_b: dict[int, NDArray[np.bool_]],
) -> float:
    """Calcula el coeficiente Dice 3D disperso entre dos conjuntos de máscaras por corte."""
    size_a = sum(int(m.sum()) for m in masks_a.values())
    size_b = sum(int(m.sum()) for m in masks_b.values())
    denom = size_a + size_b
    if denom == 0:
        return 0.0

    common_slices = set(masks_a) & set(masks_b)
    intersection = sum(
        int(np.logical_and(masks_a[z_idx], masks_b[z_idx]).sum())
        for z_idx in common_slices
    )
    return 2.0 * intersection / denom


def group_reader_annotations(
    annotations: Sequence[ReaderNoduleAnnotation],
    image_shape_yx: tuple[int, int],
    config: GroupingConfig | None = None,
) -> list[NoduleGroup]:
    """Agrupa anotaciones de distintos lectores correspondientes a una misma lesión física.

    Dos anotaciones de sesiones distintas se enlazan si su Dice 3D disperso cumple
    ``dice >= config.min_dice_3d`` o si sus centroides cumplen
    ``dist_xy <= config.max_centroid_xy_px`` y ``dist_z <= config.max_centroid_z_mm``.
    """
    cfg = config if config is not None else GroupingConfig()
    if not annotations:
        return []

    cached_masks: dict[int, dict[int, NDArray[np.bool_]]] = {}
    cached_centroids: dict[int, tuple[float, float, float] | None] = {}
    by_index: dict[int, ReaderNoduleAnnotation] = {}

    for ann in annotations:
        by_index[ann.global_index] = ann
        slice_masks, z_mm_map = rasterize_annotation_slices(ann, image_shape_yx)
        cached_masks[ann.global_index] = slice_masks
        cached_centroids[ann.global_index] = _compute_sparse_centroid_xyz(slice_masks, z_mm_map)

    graph: dict[int, set[int]] = defaultdict(set)
    ann_list = list(annotations)

    for i in range(len(ann_list)):
        for j in range(i + 1, len(ann_list)):
            ann_a = ann_list[i]
            ann_b = ann_list[j]
            if ann_a.session_index == ann_b.session_index:
                continue

            idx_a = ann_a.global_index
            idx_b = ann_b.global_index
            dice_val = _sparse_dice_3d(cached_masks[idx_a], cached_masks[idx_b])

            cent_a = cached_centroids[idx_a]
            cent_b = cached_centroids[idx_b]
            if cent_a is None or cent_b is None:
                dist_xy = math.inf
                dist_z = math.inf
            else:
                dist_xy = math.hypot(cent_a[0] - cent_b[0], cent_a[1] - cent_b[1])
                dist_z = abs(cent_a[2] - cent_b[2])

            linked = dice_val >= cfg.min_dice_3d or (
                dist_xy <= cfg.max_centroid_xy_px and dist_z <= cfg.max_centroid_z_mm
            )
            if linked:
                graph[idx_a].add(idx_b)
                graph[idx_b].add(idx_a)

    visited: set[int] = set()
    groups: list[NoduleGroup] = []
    group_counter = 0

    for ann in ann_list:
        start = ann.global_index
        if start in visited:
            continue

        queue: deque[int] = deque([start])
        visited.add(start)
        component: list[int] = []

        while queue:
            current = queue.popleft()
            component.append(current)
            for neighbor in graph[current]:
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append(neighbor)

        component.sort()
        group_counter += 1
        members = tuple(by_index[idx] for idx in component)
        sessions = tuple(sorted({m.session_index for m in members}))
        groups.append(
            NoduleGroup(
                group_id=group_counter,
                annotations=members,
                reader_sessions=sessions,
                reader_count=len(sessions),
            )
        )

    return groups


def build_consensus_masks(
    group: NoduleGroup,
    volume_shape_zyx: tuple[int, int, int],
    thresholds: tuple[int, ...] = (2, 3, 4),
    total_readers: int = 4,
) -> ConsensusMasks:
    """Construye `mask_votes` (uint8, 0..4), `mask_soft` (float32, 0..1) y consensos binarios.

    Cada sesión de lectura aporta como máximo 1 voto por vóxel.
    """
    if total_readers <= 0:
        raise ValueError(f"total_readers debe ser > 0, recibido: {total_readers}")

    per_session_masks: dict[int, NDArray[np.bool_]] = {}
    for ann in group.annotations:
        ann_vol = rasterize_annotation_volume(ann, volume_shape_zyx)
        if ann.session_index in per_session_masks:
            per_session_masks[ann.session_index] |= ann_vol
        else:
            per_session_masks[ann.session_index] = ann_vol

    if len(per_session_masks) > total_readers:
        raise ValueError(
            f"El grupo contiene {len(per_session_masks)} sesiones, "
            f"pero total_readers={total_readers}."
        )

    votes = np.zeros(volume_shape_zyx, dtype=np.uint8)
    for session_mask in per_session_masks.values():
        votes += session_mask.astype(np.uint8)

    mask_soft = (votes.astype(np.float32) / float(total_readers)).astype(np.float32)
    binary_masks = {
        threshold: (votes >= threshold).astype(np.uint8) for threshold in thresholds
    }

    return ConsensusMasks(
        mask_votes=votes,
        mask_soft=mask_soft,
        binary_masks=binary_masks,
        reader_count=len(per_session_masks),
    )


def load_xml_attributes_config(config_path: Path) -> XMLAttributesConfig:
    """Carga la lista de atributos XML desde `configs/preprocess.yaml`."""
    import yaml

    if not config_path.exists():
        raise FileNotFoundError(f"No existe el archivo de configuración: {config_path}")
    with config_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    raw = data.get("xml_attributes", {}) if isinstance(data, dict) else {}
    fields_raw = raw.get("fields", list(DEFAULT_XML_ATTRIBUTES)) if isinstance(raw, dict) else []
    if not isinstance(fields_raw, list) or not fields_raw:
        raise ValueError(f"xml_attributes.fields inválido en {config_path}: {fields_raw}")
    return XMLAttributesConfig(fields=tuple(str(item) for item in fields_raw))


def aggregate_group_xml_attributes(
    group: NoduleGroup,
    attribute_names: Sequence[str] = DEFAULT_XML_ATTRIBUTES,
) -> AggregatedXMLAttributes:
    """Agrega determinísticamente los atributos radiológicos XML mediante la mediana.

    Si ningún lector reportó un atributo, su mediana es ``None`` y su conteo es ``0``.
    """
    ordered_annotations = sorted(
        group.annotations, key=lambda ann: (ann.session_index, ann.global_index)
    )
    medians: dict[str, float | None] = {}
    counts: dict[str, int] = {}

    for attr in attribute_names:
        values: list[float] = []
        for ann in ordered_annotations:
            if attr in ann.characteristics:
                val = float(ann.characteristics[attr])
                if np.isfinite(val):
                    values.append(val)
        counts[attr] = len(values)
        medians[attr] = float(np.median(values)) if values else None

    return AggregatedXMLAttributes(medians=medians, counts=counts)
