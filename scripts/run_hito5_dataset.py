"""Orquestador CLI del Hito 5: dataset enriquecido (4 clases anatómicas, negativos, XML, splits)."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import SimpleITK as sitk
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from numpy.typing import NDArray

from lung_nodule.anatomy import (
    compute_anatomical_contact,
    load_anatomy_config,
    segment_lung_anatomy,
)
from lung_nodule.consensus import (
    aggregate_group_xml_attributes,
    build_consensus_masks,
    group_reader_annotations,
    load_preprocess_configs,
    load_xml_attributes_config,
)
from lung_nodule.io_dicom import (
    find_lidc_xml,
    load_ct_series,
    parse_lidc_xml_contours,
    parse_lidc_xml_non_nodules,
    parse_lidc_xml_small_nodules,
)
from lung_nodule.patches import (
    PatchConfig,
    extract_clean_negative_patches,
    extract_nodule_patch,
    load_negatives_config,
    load_patch_and_intensity_configs,
    load_resampling_config,
    save_patch_preview,
)
from lung_nodule.resampling import (
    resample_ct_volume,
    resample_mask_volume,
    verify_volume_conservation,
)
from lung_nodule.splits import (
    generate_patient_splits,
    load_splits_config,
    save_splits_json,
)

MANIFEST_COLUMNS = [
    "patient_id",
    "nodule_id",
    "sample_type",
    "series_instance_uid",
    "reader_count",
    "n_readers",
    "volume_pre_mm3",
    "volume_post_mm3",
    "volume_error_pct",
    "equiv_diameter_pre_mm",
    "equiv_diameter_post_mm",
    "equiv_diameter_diff_mm",
    "volume_check_passed",
    "union_retained_fraction",
    "consensus_2de4_retained_fraction",
    "mask_complete",
    "vessel_shell_contact_frac",
    "airway_shell_contact_frac",
    "vessel_nodule_overlap_frac",
    "vessel_shell_voxels",
    "vessel_overlap_voxels",
    "is_juxtavascular",
    "contact_mask_source",
    "subtlety",
    "calcification",
    "sphericity",
    "margin",
    "lobulation",
    "spiculation",
    "texture",
    "malignancy",
    "output_dir",
]

# Colores RGBA (R, G, B) para auditoría visual de las 4 clases anatómicas canónicas
ANATOMY_COLORS_RGB: dict[int, tuple[float, float, float]] = {
    1: (0.0, 0.90, 0.95),   # lung_arteries -> cian
    2: (0.20, 0.45, 1.0),   # lung_veins -> azul
    3: (0.15, 0.90, 0.30),  # lung_airways -> verde
    4: (1.0, 0.80, 0.10),   # lung_airways_wall -> amarillo
}


def _release_memory() -> None:
    """Libera memoria RAM y caché VRAM entre pacientes."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _discover_patient_dirs(
    raw_dir: Path,
    patients: list[str] | None,
    max_patients: int | None,
) -> list[Path]:
    """Localiza carpetas de pacientes bajo `raw_dir` aplicando filtros opcionales."""
    if not raw_dir.exists():
        raise FileNotFoundError(f"No existe el directorio raw: {raw_dir}")

    if patients:
        dirs: list[Path] = []
        for pid in patients:
            candidate = raw_dir / pid
            if not candidate.is_dir():
                raise FileNotFoundError(f"No existe la carpeta del paciente '{pid}': {candidate}")
            dirs.append(candidate)
    else:
        dirs = sorted(
            p for p in raw_dir.iterdir() if p.is_dir() and p.name.lower() != "annotations"
        )

    if max_patients is not None and max_patients > 0:
        dirs = dirs[:max_patients]
    return dirs


def _update_manifest(manifest_path: Path, new_rows: list[dict[str, Any]]) -> None:
    """Actualiza `manifest.csv` reemplazando filas previas de los pacientes procesados."""
    processed_patients = {str(row["patient_id"]) for row in new_rows}
    existing_rows: list[dict[str, Any]] = []

    if manifest_path.exists():
        with manifest_path.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if row.get("patient_id") not in processed_patients:
                    existing_rows.append(row)

    merged = existing_rows + new_rows
    merged.sort(
        key=lambda r: (
            str(r["patient_id"]),
            0 if str(r.get("sample_type", "positive")) == "positive" else 1,
            str(r["nodule_id"]),
        )
    )

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        for row in merged:
            writer.writerow({col: row.get(col, "") for col in MANIFEST_COLUMNS})


def _save_hito5_qa_figure(
    ct_patch: NDArray[np.float32],
    anatomy_patch: NDArray[np.uint8],
    output_path: Path,
    title: str,
    nodule_mask: NDArray[np.uint8] | None = None,
) -> None:
    """Genera PNG QA con 3 planos del CT + 4 clases anatómicas + contorno positivo o centro."""
    cz, cy, cx = ct_patch.shape[0] // 2, ct_patch.shape[1] // 2, ct_patch.shape[2] // 2
    if nodule_mask is not None and np.any(nodule_mask > 0):
        cz = int(np.argmax((nodule_mask > 0).sum(axis=(1, 2))))
        coords = np.argwhere(nodule_mask > 0)
        mean_zyx = np.rint(coords.mean(axis=0)).astype(int)
        cy = int(np.clip(mean_zyx[1], 0, ct_patch.shape[1] - 1))
        cx = int(np.clip(mean_zyx[2], 0, ct_patch.shape[2] - 1))

    planes = [
        (
            ct_patch[cz, :, :],
            anatomy_patch[cz, :, :],
            nodule_mask[cz, :, :] if nodule_mask is not None else None,
            "Axial",
            cz,
            (cx, cy),
        ),
        (
            ct_patch[:, cy, :],
            anatomy_patch[:, cy, :],
            nodule_mask[:, cy, :] if nodule_mask is not None else None,
            "Coronal",
            cy,
            (cx, cz),
        ),
        (
            ct_patch[:, :, cx],
            anatomy_patch[:, :, cx],
            nodule_mask[:, :, cx] if nodule_mask is not None else None,
            "Sagital",
            cx,
            (cy, cz),
        ),
    ]

    fig = Figure(figsize=(15, 5.2), constrained_layout=True)
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 3)

    for axis, (img_2d, anat_2d, nod_2d, plane_name, idx, center_2d) in zip(axes, planes):
        axis.imshow(img_2d, cmap="gray", vmin=0.0, vmax=1.0, origin="upper")

        overlay = np.zeros((img_2d.shape[0], img_2d.shape[1], 4), dtype=np.float32)
        for label_id, (r_c, g_c, b_c) in ANATOMY_COLORS_RGB.items():
            mask_lbl = anat_2d == label_id
            if np.any(mask_lbl):
                overlay[mask_lbl, 0] = r_c
                overlay[mask_lbl, 1] = g_c
                overlay[mask_lbl, 2] = b_c
                overlay[mask_lbl, 3] = 0.50
        axis.imshow(overlay, origin="upper")

        if nod_2d is not None and np.any(nod_2d > 0):
            axis.contour((nod_2d > 0).astype(float), levels=[0.5], colors="red", linewidths=1.6)
        elif nod_2d is None:
            axis.plot(
                center_2d[0],
                center_2d[1],
                marker="+",
                color="red",
                markersize=12,
                markeredgewidth=1.8,
            )

        axis.set_title(f"{plane_name} | índice {idx}")
        axis.axis("off")

    legend_handles = [
        Patch(facecolor=ANATOMY_COLORS_RGB[1], label="1: arterias"),
        Patch(facecolor=ANATOMY_COLORS_RGB[2], label="2: venas"),
        Patch(facecolor=ANATOMY_COLORS_RGB[3], label="3: vías aéreas"),
        Patch(facecolor=ANATOMY_COLORS_RGB[4], label="4: pared bronquial"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.suptitle(title, fontsize=11)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")


def process_patient_hito5(
    patient_dir: Path,
    annotations_dir: Path,
    output_dir: Path,
    config_path: Path,
    project_root: Path,
) -> tuple[list[dict[str, Any]], float]:
    """Ejecuta el pipeline completo del Hito 5 para un paciente y retorna filas + tiempo (s)."""
    t0 = time.perf_counter()
    patient_id = patient_dir.name

    grouping_cfg, consensus_cfg = load_preprocess_configs(config_path)
    attr_cfg = load_xml_attributes_config(config_path)
    resamp_cfg = load_resampling_config(config_path)
    intensity_cfg, base_patch_cfg = load_patch_and_intensity_configs(config_path)
    neg_cfg = load_negatives_config(config_path)
    anat_cfg = load_anatomy_config(config_path)

    # Usar padding constante -1024.0 HU en CT (consistente con negativos y contrato Hito 5)
    pos_patch_cfg = PatchConfig(
        size_zyx=base_patch_cfg.size_zyx,
        pad_value_hu=neg_cfg.pad_value_hu,
        require_complete_mask=base_patch_cfg.require_complete_mask,
    )

    ct_data = load_ct_series(patient_dir)
    xml_path = find_lidc_xml(
        annotations_root=annotations_dir,
        study_instance_uid=ct_data.study_instance_uid,
        series_instance_uid=ct_data.series_instance_uid,
    )
    annotations = parse_lidc_xml_contours(
        xml_path, ct_data.sop_to_z_index, attribute_names=attr_cfg.fields
    )
    small_nodule_marks = parse_lidc_xml_small_nodules(xml_path, ct_data.sop_to_z_index)
    non_nodule_marks = parse_lidc_xml_non_nodules(xml_path, ct_data.sop_to_z_index)

    image_shape_yx = (int(ct_data.volume_hu.shape[1]), int(ct_data.volume_hu.shape[2]))
    groups = group_reader_annotations(annotations, image_shape_yx, config=grouping_cfg)
    eligible_groups = [
        g for g in groups if g.reader_count >= consensus_cfg.min_readers_for_nodule
    ]

    # Remuestreo isotrópico 1x1x1 mm del CT (una sola vez por paciente)
    resampled_ct, iso_spacing = resample_ct_volume(
        ct_data.volume_hu,
        spacing_zyx=ct_data.spacing_zyx,
        target_spacing_zyx=resamp_cfg.target_spacing_mm,
        default_value_hu=pos_patch_cfg.pad_value_hu,
        origin_zyx=ct_data.origin_zyx,
        direction=ct_data.direction,
    )

    ct_sitk = sitk.GetImageFromArray(resampled_ct)
    ct_sitk.SetSpacing((iso_spacing[2], iso_spacing[1], iso_spacing[0]))
    ct_sitk.SetOrigin((ct_data.origin_zyx[2], ct_data.origin_zyx[1], ct_data.origin_zyx[0]))
    ct_sitk.SetDirection(ct_data.direction)

    anatomy_sitk = segment_lung_anatomy(
        ct_sitk=ct_sitk,
        patient_id=patient_id,
        config=anat_cfg,
        project_root=project_root,
    )
    anatomy_vol = np.asarray(sitk.GetArrayFromImage(anatomy_sitk), dtype=np.uint8)

    vol_shape_zyx = (
        int(ct_data.volume_hu.shape[0]),
        int(ct_data.volume_hu.shape[1]),
        int(ct_data.volume_hu.shape[2]),
    )
    positive_union_native = np.zeros(vol_shape_zyx, dtype=np.uint8)
    pre_consensus_by_group: dict[int, Any] = {}
    for g in groups:
        pre_cm = build_consensus_masks(
            group=g,
            volume_shape_zyx=vol_shape_zyx,
            thresholds=(2, 3, 4),
            total_readers=consensus_cfg.total_readers,
        )
        pre_consensus_by_group[g.group_id] = pre_cm
        positive_union_native = np.maximum(
            positive_union_native, (pre_cm.mask_votes > 0).astype(np.uint8)
        )

    positive_union_iso, _ = resample_mask_volume(
        positive_union_native,
        spacing_zyx=ct_data.spacing_zyx,
        target_spacing_zyx=resamp_cfg.target_spacing_mm,
        default_value=0,
        origin_zyx=ct_data.origin_zyx,
        direction=ct_data.direction,
    )

    manifest_rows: list[dict[str, Any]] = []

    # 1. Parches positivos
    for group in eligible_groups:
        nodule_name = f"nodule_{group.group_id:02d}"
        nodule_dir = output_dir / patient_id / nodule_name
        nodule_dir.mkdir(parents=True, exist_ok=True)

        pre_consensus = pre_consensus_by_group[group.group_id]
        resampled_votes, _ = resample_mask_volume(
            pre_consensus.mask_votes,
            spacing_zyx=ct_data.spacing_zyx,
            target_spacing_zyx=resamp_cfg.target_spacing_mm,
            default_value=0,
            origin_zyx=ct_data.origin_zyx,
            direction=ct_data.direction,
        )
        post_cons2_full = (resampled_votes >= 2).astype(np.uint8)
        vol_check = verify_volume_conservation(
            mask_before_zyx=pre_consensus.binary_masks[2],
            spacing_before_zyx=ct_data.spacing_zyx,
            mask_after_zyx=post_cons2_full,
            spacing_after_zyx=iso_spacing,
            max_equiv_diameter_diff_mm=resamp_cfg.max_equiv_diameter_diff_mm,
            large_nodule_min_vol_mm3=resamp_cfg.large_nodule_min_vol_mm3,
            large_nodule_max_volume_error_pct=resamp_cfg.large_nodule_max_volume_error_pct,
        )

        extracted = extract_nodule_patch(
            ct_volume_hu=resampled_ct,
            mask_votes=resampled_votes,
            patch_config=pos_patch_cfg,
            intensity_config=intensity_cfg,
            total_readers=consensus_cfg.total_readers,
            consensus_threshold=2,
            anatomy_volume=anatomy_vol,
        )
        assert extracted.anatomy_patch is not None

        if np.any(extracted.mask_consensus_2de4 > 0):
            contact_mask = extracted.mask_consensus_2de4
            contact_mask_source = "consensus"
        elif np.any(extracted.mask_soft > 0):
            contact_mask = (extracted.mask_soft > 0).astype(np.uint8)
            contact_mask_source = "single_reader"
        else:
            contact_mask = extracted.mask_consensus_2de4
            contact_mask_source = "empty"

        contact = compute_anatomical_contact(
            nodule_mask_binary=contact_mask,
            anatomy_patch=extracted.anatomy_patch,
            shell_dilation_mm=anat_cfg.shell_dilation_mm,
            juxtavascular_threshold=anat_cfg.juxtavascular_contact_threshold,
            juxtavascular_min_shell_voxels=anat_cfg.juxtavascular_min_shell_voxels,
        )
        xml_attrs = aggregate_group_xml_attributes(group, attr_cfg.fields)

        # Guardar contratos de parches positivos (Hito 4 + Hito 5)
        np.save(nodule_dir / "image_patch_hu.npy", extracted.image_patch_hu)
        np.save(nodule_dir / "image_patch.npy", extracted.image_patch)
        np.save(nodule_dir / "ct_patch.npy", extracted.image_patch)
        np.save(nodule_dir / "mask_votes.npy", extracted.mask_votes)
        np.save(nodule_dir / "mask_soft.npy", extracted.mask_soft)
        np.save(nodule_dir / "mask_consensus_2de4.npy", extracted.mask_consensus_2de4)
        np.save(nodule_dir / "mask_consensus.npy", extracted.mask_consensus_2de4)
        np.save(nodule_dir / "anatomy_patch.npy", extracted.anatomy_patch)

        preview_indices = save_patch_preview(
            image_patch=extracted.image_patch,
            mask_votes=extracted.mask_votes,
            output_path=nodule_dir / "preview.png",
            title=f"{patient_id} | {nodule_name} | lectores={group.reader_count}/4",
            consensus_threshold=2,
        )

        metadata: dict[str, Any] = {
            "patient_id": patient_id,
            "nodule_id": nodule_name,
            "sample_type": "positive",
            "label": 1,
            "study_instance_uid": ct_data.study_instance_uid,
            "series_instance_uid": ct_data.series_instance_uid,
            "xml_path": str(xml_path),
            "reader_count": group.reader_count,
            "n_readers": group.reader_count,
            "reader_sessions": list(group.reader_sessions),
            "original_shape_zyx": list(vol_shape_zyx),
            "original_spacing_mm_zyx": list(ct_data.spacing_zyx),
            "resampled_shape_zyx": list(resampled_ct.shape),
            "target_spacing_mm_zyx": list(iso_spacing),
            "patch_shape_zyx": list(extracted.image_patch.shape),
            "volume_conservation_2de4": {
                "volume_before_mm3": round(vol_check.volume_before_mm3, 4),
                "volume_after_mm3": round(vol_check.volume_after_mm3, 4),
                "abs_error_mm3": round(vol_check.abs_error_mm3, 4),
                "rel_error_pct": round(vol_check.rel_error_pct, 4),
                "equiv_diameter_pre_mm": round(vol_check.equiv_diameter_pre_mm, 4),
                "equiv_diameter_post_mm": round(vol_check.equiv_diameter_post_mm, 4),
                "equiv_diameter_diff_mm": round(vol_check.equiv_diameter_diff_mm, 4),
                "passed": vol_check.passed,
            },
            "anatomical_contact": {
                "vessel_shell_contact_frac": round(contact.vessel_shell_contact_frac, 6),
                "airway_shell_contact_frac": round(contact.airway_shell_contact_frac, 6),
                "vessel_nodule_overlap_frac": round(contact.vessel_nodule_overlap_frac, 6),
                "vessel_shell_voxels": contact.vessel_shell_voxels,
                "vessel_overlap_voxels": contact.vessel_overlap_voxels,
                "is_juxtavascular": contact.is_juxtavascular,
                "contact_mask_source": contact_mask_source,
                "shell_dilation_mm": anat_cfg.shell_dilation_mm,
                "juxtavascular_contact_threshold": anat_cfg.juxtavascular_contact_threshold,
                "juxtavascular_min_shell_voxels": anat_cfg.juxtavascular_min_shell_voxels,
            },
            "xml_attributes": {
                "medians": xml_attrs.medians,
                "counts": xml_attrs.counts,
            },
            "patch_bounds": {
                "center_zyx": list(extracted.center_zyx),
                "requested_start_zyx": list(extracted.requested_start_zyx),
                "requested_end_exclusive_zyx": list(extracted.requested_end_exclusive_zyx),
                "source_start_zyx": list(extracted.source_start_zyx),
                "source_end_exclusive_zyx": list(extracted.source_end_exclusive_zyx),
                "destination_start_zyx": list(extracted.destination_start_zyx),
                "destination_end_exclusive_zyx": list(extracted.destination_end_exclusive_zyx),
            },
            "mask_integrity": {
                "union_gt0_retained_fraction": round(
                    extracted.union_integrity.retained_fraction, 6
                ),
                "consensus_2de4_retained_fraction": round(
                    extracted.consensus_2de4_integrity.retained_fraction, 6
                ),
                "mask_complete": extracted.mask_complete,
            },
            "preview_indices_zyx": preview_indices,
        }
        with (nodule_dir / "metadata.json").open("w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)

        row: dict[str, Any] = {
            "patient_id": patient_id,
            "nodule_id": nodule_name,
            "sample_type": "positive",
            "series_instance_uid": ct_data.series_instance_uid,
            "reader_count": group.reader_count,
            "n_readers": group.reader_count,
            "volume_pre_mm3": round(vol_check.volume_before_mm3, 4),
            "volume_post_mm3": round(vol_check.volume_after_mm3, 4),
            "volume_error_pct": round(vol_check.rel_error_pct, 4),
            "equiv_diameter_pre_mm": round(vol_check.equiv_diameter_pre_mm, 4),
            "equiv_diameter_post_mm": round(vol_check.equiv_diameter_post_mm, 4),
            "equiv_diameter_diff_mm": round(vol_check.equiv_diameter_diff_mm, 4),
            "volume_check_passed": vol_check.passed,
            "union_retained_fraction": round(extracted.union_integrity.retained_fraction, 6),
            "consensus_2de4_retained_fraction": round(
                extracted.consensus_2de4_integrity.retained_fraction, 6
            ),
            "mask_complete": extracted.mask_complete,
            "vessel_shell_contact_frac": round(contact.vessel_shell_contact_frac, 6),
            "airway_shell_contact_frac": round(contact.airway_shell_contact_frac, 6),
            "vessel_nodule_overlap_frac": round(contact.vessel_nodule_overlap_frac, 6),
            "vessel_shell_voxels": contact.vessel_shell_voxels,
            "vessel_overlap_voxels": contact.vessel_overlap_voxels,
            "is_juxtavascular": contact.is_juxtavascular,
            "contact_mask_source": contact_mask_source,
            "output_dir": str(nodule_dir),
        }
        for attr_name in attr_cfg.fields:
            val = xml_attrs.medians.get(attr_name)
            row[attr_name] = "" if val is None else round(val, 4)
        manifest_rows.append(row)

    # 2. Parches negativos limpios (nonNodule) — limpiar carpeta previa para evitar huérfanos
    negatives_root = output_dir / patient_id / "negatives"
    if negatives_root.exists():
        shutil.rmtree(negatives_root)

    neg_summary = extract_clean_negative_patches(
        ct_volume_hu=resampled_ct,
        positive_union_mask=positive_union_iso,
        non_nodule_marks=non_nodule_marks,
        spacing_before_zyx=ct_data.spacing_zyx,
        spacing_after_zyx=iso_spacing,
        anatomy_volume=anatomy_vol,
        patch_config=pos_patch_cfg,
        intensity_config=intensity_cfg,
        negatives_config=neg_cfg,
        small_nodule_marks=small_nodule_marks,
    )
    rejection_counts = dict(Counter(r.reason for r in neg_summary.rejected_candidates))

    for neg_patch in neg_summary.selected_patches:
        assert neg_patch.anatomy_patch is not None
        neg_dir = negatives_root / neg_patch.candidate_id
        neg_dir.mkdir(parents=True, exist_ok=True)

        np.save(neg_dir / "ct_patch.npy", neg_patch.ct_patch)
        np.save(neg_dir / "anatomy_patch.npy", neg_patch.anatomy_patch)

        anat_counts = {
            int(k): int(np.count_nonzero(neg_patch.anatomy_patch == k)) for k in range(5)
        }
        neg_meta: dict[str, Any] = {
            "patient_id": patient_id,
            "nodule_id": neg_patch.candidate_id,
            "sample_type": "negative",
            "label": 0,
            "source": "xml_nonNodule",
            "series_instance_uid": ct_data.series_instance_uid,
            "n_readers": neg_patch.n_readers,
            "positive_voxels_in_patch": neg_patch.positive_voxels_in_patch,
            "small_nodules_in_patch": 0,
            "center_zyx": list(neg_patch.center_zyx),
            "patch_shape_zyx": list(neg_patch.ct_patch.shape),
            "anatomy_label_counts": anat_counts,
            "patient_negative_audit": {
                "raw_non_nodules": neg_summary.raw_count,
                "deduplicated_non_nodules": neg_summary.deduplicated_count,
                "clean_candidates": neg_summary.clean_candidates_count,
                "small_nodules_lt3mm_in_xml": len(small_nodule_marks),
                "rejection_counts": rejection_counts,
            },
        }
        with (neg_dir / "metadata.json").open("w", encoding="utf-8") as f:
            json.dump(neg_meta, f, indent=2, ensure_ascii=False)

        neg_row: dict[str, Any] = {
            "patient_id": patient_id,
            "nodule_id": neg_patch.candidate_id,
            "sample_type": "negative",
            "series_instance_uid": ct_data.series_instance_uid,
            "reader_count": 0,
            "n_readers": neg_patch.n_readers,
            "volume_pre_mm3": 0.0,
            "volume_post_mm3": 0.0,
            "volume_error_pct": 0.0,
            "equiv_diameter_pre_mm": 0.0,
            "equiv_diameter_post_mm": 0.0,
            "equiv_diameter_diff_mm": 0.0,
            "volume_check_passed": True,
            "union_retained_fraction": 1.0,
            "consensus_2de4_retained_fraction": 1.0,
            "mask_complete": True,
            "vessel_shell_contact_frac": 0.0,
            "airway_shell_contact_frac": 0.0,
            "vessel_nodule_overlap_frac": 0.0,
            "vessel_shell_voxels": 0,
            "vessel_overlap_voxels": 0,
            "is_juxtavascular": False,
            "contact_mask_source": "",
            "output_dir": str(neg_dir),
        }
        for attr_name in attr_cfg.fields:
            neg_row[attr_name] = ""
        manifest_rows.append(neg_row)

    elapsed_s = time.perf_counter() - t0
    print(
        f"[{patient_id}] pos={len(eligible_groups)} | neg={len(neg_summary.selected_patches)} "
        f"(raw={neg_summary.raw_count}, dedup={neg_summary.deduplicated_count}, "
        f"rej={rejection_counts}) | tiempo={elapsed_s:.2f}s"
    )
    return manifest_rows, elapsed_s


def _generate_qa_previews(
    rows: list[dict[str, Any]],
    qa_dir: Path,
    max_per_class: int = 5,
) -> list[Path]:
    """Genera hasta `max_per_class` PNGs QA de positivos y `max_per_class` de negativos."""
    if qa_dir.exists():
        shutil.rmtree(qa_dir)
    qa_dir.mkdir(parents=True, exist_ok=True)

    pos_rows = [r for r in rows if r.get("sample_type") == "positive"][:max_per_class]
    neg_rows = [r for r in rows if r.get("sample_type") == "negative"][:max_per_class]
    generated: list[Path] = []

    for r in pos_rows:
        sample_dir = Path(str(r["output_dir"]))
        ct_p = np.load(sample_dir / "ct_patch.npy").astype(np.float32)
        anat_p = np.load(sample_dir / "anatomy_patch.npy").astype(np.uint8)
        cons_p = np.load(sample_dir / "mask_consensus.npy").astype(np.uint8)
        out_png = qa_dir / f"pos_{r['patient_id']}_{r['nodule_id']}.png"
        _save_hito5_qa_figure(
            ct_patch=ct_p,
            anatomy_patch=anat_p,
            output_path=out_png,
            title=(
                f"POS | {r['patient_id']} {r['nodule_id']} | "
                f"lectores={r['reader_count']} | juxta={r['is_juxtavascular']}"
            ),
            nodule_mask=cons_p,
        )
        generated.append(out_png)

    for r in neg_rows:
        sample_dir = Path(str(r["output_dir"]))
        ct_p = np.load(sample_dir / "ct_patch.npy").astype(np.float32)
        anat_p = np.load(sample_dir / "anatomy_patch.npy").astype(np.uint8)
        out_png = qa_dir / f"neg_{r['patient_id']}_{r['nodule_id']}.png"
        _save_hito5_qa_figure(
            ct_patch=ct_p,
            anatomy_patch=anat_p,
            output_path=out_png,
            title=(
                f"NEG | {r['patient_id']} {r['nodule_id']} | "
                f"n_readers={r['n_readers']} | pos_vox=0"
            ),
            nodule_mask=None,
        )
        generated.append(out_png)

    return generated


def build_arg_parser() -> argparse.ArgumentParser:
    """Construye el parser CLI del Hito 5."""
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Construye el dataset enriquecido del Hito 5 (anatomía 4 clases + negativos)."
    )
    parser.add_argument("--raw-dir", type=Path, default=root / "data" / "raw")
    parser.add_argument(
        "--annotations-dir", type=Path, default=root / "data" / "raw" / "annotations"
    )
    parser.add_argument("--output-dir", type=Path, default=root / "data" / "processed")
    parser.add_argument("--config", type=Path, default=root / "configs" / "preprocess.yaml")
    parser.add_argument("--patients", nargs="+", default=None)
    parser.add_argument("--max-patients", type=int, default=None)
    parser.add_argument("--skip-splits", action="store_true")
    parser.add_argument("--max-qa-per-class", type=int, default=5)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Punto de entrada CLI."""
    args = build_arg_parser().parse_args(argv)
    project_root = Path(__file__).resolve().parent.parent
    patient_dirs = _discover_patient_dirs(args.raw_dir, args.patients, args.max_patients)
    if not patient_dirs:
        print(f"No se encontraron carpetas de pacientes en {args.raw_dir}.")
        return 1

    all_rows: list[dict[str, Any]] = []
    failures: list[tuple[str, str]] = []

    for patient_dir in patient_dirs:
        try:
            rows, _ = process_patient_hito5(
                patient_dir=patient_dir,
                annotations_dir=args.annotations_dir,
                output_dir=args.output_dir,
                config_path=args.config,
                project_root=project_root,
            )
            all_rows.extend(rows)
        except Exception as exc:
            failures.append((patient_dir.name, f"{type(exc).__name__}: {exc}"))
            print(f"[ERROR] {patient_dir.name}: {type(exc).__name__}: {exc}", file=sys.stderr)
        finally:
            _release_memory()

    manifest_path = args.output_dir / "manifest.csv"
    if all_rows:
        _update_manifest(manifest_path, all_rows)
        print(
            f"\nManifiesto actualizado: {manifest_path} "
            f"({len(all_rows)} muestras en esta corrida)"
        )

        qa_dir = args.output_dir / "qa_hito5_preview"
        qa_pngs = _generate_qa_previews(all_rows, qa_dir, max_per_class=args.max_qa_per_class)
        print(f"Auditoría visual QA generada: {len(qa_pngs)} PNGs en {qa_dir}")

        if not args.skip_splits:
            full_df = pd.read_csv(manifest_path)
            n_unique_patients = int(full_df["patient_id"].nunique())
            if n_unique_patients >= 3:
                splits_cfg = load_splits_config(args.config)
                splits_dict = generate_patient_splits(full_df, splits_cfg)
                splits_out = args.output_dir / splits_cfg.output_path.name
                save_splits_json(splits_dict, splits_out, manifest_df=full_df)
                print(f"Splits validados y guardados en: {splits_out}")
            else:
                print(
                    f"Splits omitidos: solo hay {n_unique_patients} paciente(s) (< 3 mínimos)."
                )

    if failures:
        print(f"\nPacientes con error: {len(failures)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
