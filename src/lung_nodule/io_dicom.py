"""Carga parametrizable de series CT DICOM y anotaciones XML de LIDC-IDRI."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pydicom
from numpy.typing import NDArray
from pydicom.dataset import FileDataset
from pydicom.errors import InvalidDicomError

Spacing3D = tuple[float, float, float]
Origin3D = tuple[float, float, float]
Direction3D = tuple[float, float, float, float, float, float, float, float, float]

DEFAULT_DIRECTION: Direction3D = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
DEFAULT_XML_ATTRIBUTES: tuple[str, ...] = (
    "subtlety",
    "calcification",
    "sphericity",
    "margin",
    "lobulation",
    "spiculation",
    "texture",
    "malignancy",
)


@dataclass(frozen=True)
class CTVolumeData:
    """Volumen CT 3D ordenado en (Z, Y, X) con metadatos DICOM e índice por SOPInstanceUID."""

    volume_hu: NDArray[np.float32]
    spacing_zyx: Spacing3D
    origin_zyx: Origin3D
    direction: Direction3D
    patient_id: str
    study_instance_uid: str
    series_instance_uid: str
    sop_to_z_index: dict[str, int]
    z_positions_mm: tuple[float, ...]
    slice_paths: tuple[Path, ...]


@dataclass(frozen=True)
class ROIContour:
    """Contorno 2D anotado en un corte axial específico vinculado por SOPInstanceUID."""

    sop_instance_uid: str
    z_index: int
    z_mm: float
    inclusion: bool
    points_xy: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class ReaderNoduleAnnotation:
    """Anotación de un nódulo (>= 3 mm) perteneciente a una sesión de lectura LIDC-IDRI."""

    global_index: int
    session_index: int
    nodule_id: str
    rois: tuple[ROIContour, ...]
    characteristics: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class NonNoduleMark:
    """Marca puntual `<nonNodule>` anotada por un radiólogo y vinculada por SOPInstanceUID."""

    global_index: int
    session_index: int
    non_nodule_id: str
    sop_instance_uid: str
    z_index: int
    z_mm: float
    x_px: int
    y_px: int


@dataclass(frozen=True)
class SmallNoduleMark:
    """Micronódulo (< 3 mm) anotado sin polígono cerrado (1-2 puntos) vinculado por SOP UID."""

    global_index: int
    session_index: int
    nodule_id: str
    sop_instance_uid: str
    z_index: int
    z_mm: float
    x_px: int
    y_px: int


def _local_name(tag: str) -> str:
    """Elimina el namespace XML y devuelve el nombre local de la etiqueta."""
    return tag.rsplit("}", 1)[-1]


def _normalize_text(text: str | None) -> str:
    """Normaliza texto XML eliminando espacios extremos."""
    return (text or "").strip()


def _find_first_text(element: ET.Element, target_name: str) -> str | None:
    """Busca el texto del primer descendiente cuyo nombre local coincida con target_name."""
    for child in element.iter():
        if _local_name(child.tag) == target_name:
            value = _normalize_text(child.text)
            return value if value else None
    return None


def _texts_by_local_names(root: ET.Element, target_names: set[str]) -> list[str]:
    """Recupera todos los textos no vacíos cuyas etiquetas coincidan (case-insensitive)."""
    lowered = {name.lower() for name in target_names}
    values: list[str] = []
    for elem in root.iter():
        if _local_name(elem.tag).lower() in lowered:
            text = _normalize_text(elem.text)
            if text:
                values.append(text)
    return values


def _extract_z_position(ds: FileDataset) -> float:
    """Obtiene la posición anatómica Z de un corte DICOM."""
    position = getattr(ds, "ImagePositionPatient", None)
    if position is not None and len(position) >= 3:
        return float(position[2])
    slice_location = getattr(ds, "SliceLocation", None)
    if slice_location is not None:
        return float(slice_location)
    instance_number = getattr(ds, "InstanceNumber", None)
    if instance_number is not None:
        return float(instance_number)
    raise ValueError("El corte DICOM no contiene ImagePositionPatient, SliceLocation ni Instance.")


def _extract_origin_zyx(ds: FileDataset) -> Origin3D:
    """Extrae el origen físico (Z, Y, X) del primer corte DICOM."""
    position = getattr(ds, "ImagePositionPatient", None)
    if position is not None and len(position) >= 3:
        return (float(position[2]), float(position[1]), float(position[0]))
    return (0.0, 0.0, 0.0)


def _extract_direction(ds: FileDataset) -> Direction3D:
    """Calcula la matriz de dirección 3×3 (9 valores) compatible con SimpleITK."""
    orientation = getattr(ds, "ImageOrientationPatient", None)
    if orientation is None or len(orientation) != 6:
        return DEFAULT_DIRECTION
    row_cos = np.asarray([float(orientation[0]), float(orientation[1]), float(orientation[2])])
    col_cos = np.asarray([float(orientation[3]), float(orientation[4]), float(orientation[5])])
    slice_cos = np.cross(row_cos, col_cos)
    norm = float(np.linalg.norm(slice_cos))
    if norm <= 1e-8 or not np.isfinite(norm):
        return DEFAULT_DIRECTION
    slice_cos = slice_cos / norm
    return (
        float(row_cos[0]),
        float(col_cos[0]),
        float(slice_cos[0]),
        float(row_cos[1]),
        float(col_cos[1]),
        float(slice_cos[1]),
        float(row_cos[2]),
        float(col_cos[2]),
        float(slice_cos[2]),
    )


def _compute_spacing_zyx(first_ds: FileDataset, z_positions: list[float]) -> Spacing3D:
    """Calcula el espaciado físico (Z, Y, X) en mm a partir de cabeceras y posiciones Z."""
    pixel_spacing = getattr(first_ds, "PixelSpacing", [1.0, 1.0])
    spacing_y = abs(float(pixel_spacing[0]))
    spacing_x = abs(float(pixel_spacing[1]))

    unique_z = np.asarray(sorted(set(z_positions)), dtype=np.float64)
    spacing_z: float | None = None
    if len(unique_z) >= 2:
        diffs = np.abs(np.diff(unique_z))
        diffs = diffs[diffs > 1e-6]
        if len(diffs) > 0:
            spacing_z = float(np.median(diffs))

    if spacing_z is None:
        fallback = getattr(
            first_ds,
            "SpacingBetweenSlices",
            getattr(first_ds, "SliceThickness", 1.0),
        )
        spacing_z = abs(float(fallback))

    return (abs(spacing_z), spacing_y, spacing_x)


def discover_ct_series(dicom_root: Path) -> dict[str, list[Path]]:
    """Descubre recursivamente archivos DICOM de modalidad CT agrupados por SeriesInstanceUID."""
    if not dicom_root.exists():
        raise FileNotFoundError(f"No existe la carpeta DICOM: {dicom_root}")

    files = sorted(dicom_root.rglob("*.dcm"))
    if not files:
        raise FileNotFoundError(f"No se encontraron archivos .dcm en: {dicom_root}")

    series: dict[str, list[Path]] = defaultdict(list)
    for path in files:
        try:
            ds = pydicom.dcmread(str(path), stop_before_pixels=True, force=False)
        except (InvalidDicomError, OSError, ValueError):
            continue

        modality = str(getattr(ds, "Modality", "")).upper()
        series_uid = str(getattr(ds, "SeriesInstanceUID", "")).strip()
        if modality == "CT" and series_uid:
            series[series_uid].append(path)

    if not series:
        raise RuntimeError(f"No se encontró ninguna serie CT válida en: {dicom_root}")

    return dict(series)


def load_ct_series(
    dicom_root: Path,
    series_uid: str | None = None,
) -> CTVolumeData:
    """Carga una serie CT DICOM ordenada por Z en unidades Hounsfield (float32, ejes Z, Y, X).

    Args:
        dicom_root: Directorio raíz con los archivos DICOM del paciente o estudio.
        series_uid: `SeriesInstanceUID` específico a cargar. Si es ``None``, se selecciona
            la serie CT con mayor número de cortes.

    Returns:
        ``CTVolumeData`` con el volumen en HU (`float32`), espaciado `(Z, Y, X)` e índice SOP.
    """
    series_map = discover_ct_series(dicom_root)

    if series_uid is not None:
        if series_uid not in series_map:
            raise KeyError(
                f"No se encontró la serie CT '{series_uid}' en {dicom_root}. "
                f"Series disponibles: {sorted(series_map)}"
            )
        selected_uid = series_uid
    else:
        selected_uid = max(series_map, key=lambda uid: len(series_map[uid]))

    records: list[tuple[float, str, Path]] = []
    for path in series_map[selected_uid]:
        ds = pydicom.dcmread(str(path), stop_before_pixels=True)
        z_pos = _extract_z_position(ds)
        sop_uid = str(getattr(ds, "SOPInstanceUID", "")).strip()
        records.append((z_pos, sop_uid, path))

    if not records:
        raise RuntimeError(f"No fue posible ordenar los cortes DICOM de la serie {selected_uid}.")

    records.sort(key=lambda item: item[0])

    slices_hu: list[NDArray[np.float32]] = []
    datasets: list[FileDataset] = []
    z_positions: list[float] = []
    sop_to_z_index: dict[str, int] = {}
    slice_paths: list[Path] = []
    expected_shape: tuple[int, int] | None = None

    for z_idx, (z_pos, sop_uid, path) in enumerate(records):
        ds = pydicom.dcmread(str(path))
        pixels = ds.pixel_array.astype(np.float32)
        if pixels.ndim != 2:
            raise RuntimeError(f"Se esperaba un corte 2D y se obtuvo shape={pixels.shape}: {path}")
        slice_shape = (int(pixels.shape[0]), int(pixels.shape[1]))
        if expected_shape is None:
            expected_shape = slice_shape
        elif slice_shape != expected_shape:
            raise RuntimeError(
                f"Dimensiones inconsistentes en {path}: esperado {expected_shape}, "
                f"obtenido {slice_shape}."
            )

        slope = float(getattr(ds, "RescaleSlope", 1.0))
        intercept = float(getattr(ds, "RescaleIntercept", 0.0))
        hu_slice = (pixels * slope + intercept).astype(np.float32)
        if not np.all(np.isfinite(hu_slice)):
            raise RuntimeError(f"El corte DICOM contiene NaN o Inf tras conversión HU: {path}")

        slices_hu.append(hu_slice)
        datasets.append(ds)
        z_positions.append(z_pos)
        slice_paths.append(path)
        if sop_uid:
            sop_to_z_index[sop_uid] = z_idx

    volume_hu = np.stack(slices_hu, axis=0).astype(np.float32)
    first_ds = datasets[0]
    spacing_zyx = _compute_spacing_zyx(first_ds, z_positions)
    origin_zyx = _extract_origin_zyx(first_ds)
    direction = _extract_direction(first_ds)

    return CTVolumeData(
        volume_hu=volume_hu,
        spacing_zyx=spacing_zyx,
        origin_zyx=origin_zyx,
        direction=direction,
        patient_id=str(getattr(first_ds, "PatientID", "")).strip(),
        study_instance_uid=str(getattr(first_ds, "StudyInstanceUID", "")).strip(),
        series_instance_uid=selected_uid,
        sop_to_z_index=sop_to_z_index,
        z_positions_mm=tuple(z_positions),
        slice_paths=tuple(slice_paths),
    )


def find_lidc_xml(
    annotations_root: Path,
    study_instance_uid: str,
    series_instance_uid: str,
) -> Path:
    """Localiza el XML de LIDC-IDRI que coincide con StudyInstanceUID y SeriesInstanceUID."""
    if not annotations_root.exists():
        raise FileNotFoundError(f"No existe la carpeta de anotaciones XML: {annotations_root}")

    xml_files = sorted(annotations_root.rglob("*.xml"))
    if not xml_files:
        raise FileNotFoundError(f"No se encontraron archivos XML en: {annotations_root}")

    target_study = study_instance_uid.strip()
    target_series = series_instance_uid.strip()

    for xml_path in xml_files:
        try:
            root = ET.parse(xml_path).getroot()
        except (ET.ParseError, OSError):
            continue

        study_uids = _texts_by_local_names(root, {"StudyInstanceUID", "StudyInstanceUid"})
        series_uids = _texts_by_local_names(root, {"SeriesInstanceUID", "SeriesInstanceUid"})

        if target_series in series_uids and target_study in study_uids:
            return xml_path

    raise FileNotFoundError(
        "No se encontró ningún XML coincidente para "
        f"StudyInstanceUID={target_study} y SeriesInstanceUID={target_series}."
    )


def _extract_roi_points(roi_elem: ET.Element) -> list[tuple[int, int]]:
    """Extrae pares (x, y) desde los elementos edgeMap de un ROI XML."""
    points: list[tuple[int, int]] = []
    for edge in roi_elem.iter():
        if _local_name(edge.tag) != "edgeMap":
            continue
        x_text = _find_first_text(edge, "xCoord")
        y_text = _find_first_text(edge, "yCoord")
        if x_text is not None and y_text is not None:
            points.append((int(x_text), int(y_text)))
    return points


def _extract_characteristics(
    nodule_elem: ET.Element,
    attribute_names: Sequence[str],
) -> dict[str, float]:
    """Extrae calificaciones numéricas de `<characteristics>` dentro de un nódulo XML."""
    target_names = {name.lower(): name for name in attribute_names}
    extracted: dict[str, float] = {}

    for child in nodule_elem:
        if _local_name(child.tag) != "characteristics":
            continue
        for attr_elem in child:
            local = _local_name(attr_elem.tag).lower()
            if local not in target_names:
                continue
            raw_text = _normalize_text(attr_elem.text)
            if not raw_text:
                continue
            try:
                val = float(raw_text)
            except ValueError:
                continue
            if np.isfinite(val):
                extracted[target_names[local]] = val
        break

    return extracted


def parse_lidc_xml_contours(
    xml_path: Path,
    sop_to_z_index: Mapping[str, int],
    min_points: int = 3,
    attribute_names: Sequence[str] = DEFAULT_XML_ATTRIBUTES,
) -> list[ReaderNoduleAnnotation]:
    """Parsea los contornos de nódulos (>= 3 mm) y atributos XML enlazándolos por SOP UID.

    Args:
        xml_path: Ruta al archivo XML de anotaciones.
        sop_to_z_index: Mapa ``SOPInstanceUID -> índice Z`` obtenido de la serie CT.
        min_points: Mínimo de puntos requeridos para considerar un contorno poligonal válido.
        attribute_names: Lista de atributos radiológicos a extraer desde `<characteristics>`.

    Returns:
        Lista de ``ReaderNoduleAnnotation`` con al menos un ROI válido vinculado a un corte DICOM.
    """
    if not xml_path.exists():
        raise FileNotFoundError(f"No existe el archivo XML: {xml_path}")

    root = ET.parse(xml_path).getroot()
    annotations: list[ReaderNoduleAnnotation] = []
    global_index = 0
    session_index = 0

    for session in root.iter():
        if _local_name(session.tag) != "readingSession":
            continue
        session_index += 1

        for nodule in session:
            if _local_name(nodule.tag) != "unblindedReadNodule":
                continue
            global_index += 1
            nodule_id = _find_first_text(nodule, "noduleID") or f"nodule_{global_index}"
            characteristics = _extract_characteristics(nodule, attribute_names)
            rois: list[ROIContour] = []

            for roi in nodule:
                if _local_name(roi.tag) != "roi":
                    continue

                sop_uid = _find_first_text(roi, "imageSOP_UID")
                z_text = _find_first_text(roi, "imageZposition")
                if sop_uid is None or z_text is None or sop_uid not in sop_to_z_index:
                    continue

                points = _extract_roi_points(roi)
                if len(points) < min_points:
                    continue

                inclusion_text = (_find_first_text(roi, "inclusion") or "TRUE").upper()
                rois.append(
                    ROIContour(
                        sop_instance_uid=sop_uid,
                        z_index=int(sop_to_z_index[sop_uid]),
                        z_mm=float(z_text),
                        inclusion=(inclusion_text == "TRUE"),
                        points_xy=tuple(points),
                    )
                )

            if rois:
                annotations.append(
                    ReaderNoduleAnnotation(
                        global_index=global_index,
                        session_index=session_index,
                        nodule_id=nodule_id,
                        rois=tuple(rois),
                        characteristics=characteristics,
                    )
                )

    return annotations


def parse_lidc_xml_non_nodules(
    xml_path: Path,
    sop_to_z_index: Mapping[str, int],
) -> list[NonNoduleMark]:
    """Parsea todas las marcas `<nonNodule>` de un XML LIDC-IDRI enlazándolas por SOP UID."""
    if not xml_path.exists():
        raise FileNotFoundError(f"No existe el archivo XML: {xml_path}")

    root = ET.parse(xml_path).getroot()
    marks: list[NonNoduleMark] = []
    global_index = 0
    session_index = 0

    for session in root.iter():
        if _local_name(session.tag) != "readingSession":
            continue
        session_index += 1

        for elem in session:
            if _local_name(elem.tag) != "nonNodule":
                continue
            global_index += 1

            sop_uid = _find_first_text(elem, "imageSOP_UID")
            z_text = _find_first_text(elem, "imageZposition")
            x_text = _find_first_text(elem, "xCoord")
            y_text = _find_first_text(elem, "yCoord")
            if (
                sop_uid is None
                or z_text is None
                or x_text is None
                or y_text is None
                or sop_uid not in sop_to_z_index
            ):
                continue

            non_nodule_id = (
                _find_first_text(elem, "nonNoduleID") or f"non_nodule_{global_index}"
            )
            marks.append(
                NonNoduleMark(
                    global_index=global_index,
                    session_index=session_index,
                    non_nodule_id=non_nodule_id,
                    sop_instance_uid=sop_uid,
                    z_index=int(sop_to_z_index[sop_uid]),
                    z_mm=float(z_text),
                    x_px=int(x_text),
                    y_px=int(y_text),
                )
            )

    return marks


def parse_lidc_xml_small_nodules(
    xml_path: Path,
    sop_to_z_index: Mapping[str, int],
    max_points: int = 2,
) -> list[SmallNoduleMark]:
    """Extrae micronódulos (< 3 mm, anotados con 1-2 puntos sin polígono) por SOPInstanceUID."""
    if not xml_path.exists():
        raise FileNotFoundError(f"No existe el archivo XML: {xml_path}")

    root = ET.parse(xml_path).getroot()
    marks: list[SmallNoduleMark] = []
    global_index = 0
    session_index = 0

    for session in root.iter():
        if _local_name(session.tag) != "readingSession":
            continue
        session_index += 1

        for nodule in session:
            tag = _local_name(nodule.tag)
            if tag not in {"unblindedReadNodule", "smallNodule"}:
                continue
            global_index += 1
            nodule_id = _find_first_text(nodule, "noduleID") or f"small_nodule_{global_index}"

            for roi in nodule:
                if _local_name(roi.tag) != "roi":
                    continue
                sop_uid = _find_first_text(roi, "imageSOP_UID")
                z_text = _find_first_text(roi, "imageZposition")
                if sop_uid is None or z_text is None or sop_uid not in sop_to_z_index:
                    continue

                points = _extract_roi_points(roi)
                if not (1 <= len(points) <= max_points):
                    continue

                mean_x = int(round(sum(pt[0] for pt in points) / len(points)))
                mean_y = int(round(sum(pt[1] for pt in points) / len(points)))
                marks.append(
                    SmallNoduleMark(
                        global_index=global_index,
                        session_index=session_index,
                        nodule_id=nodule_id,
                        sop_instance_uid=sop_uid,
                        z_index=int(sop_to_z_index[sop_uid]),
                        z_mm=float(z_text),
                        x_px=mean_x,
                        y_px=mean_y,
                    )
                )

    return marks
