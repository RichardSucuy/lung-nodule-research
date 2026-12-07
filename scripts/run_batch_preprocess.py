"""Orquestador CLI de preprocesamiento isotrópico en lote para casos LIDC-IDRI (Hito 4)."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from lung_nodule.consensus import (
    build_consensus_masks,
    group_reader_annotations,
    load_preprocess_configs,
)
from lung_nodule.io_dicom import find_lidc_xml, load_ct_series, parse_lidc_xml_contours
from lung_nodule.patches import (
    extract_nodule_patch,
    load_patch_and_intensity_configs,
    load_resampling_config,
    save_patch_preview,
)
from lung_nodule.resampling import (
    resample_ct_volume,
    resample_mask_volume,
    verify_volume_conservation,
)

MANIFEST_COLUMNS = [
    "patient_id",
    "nodule_id",
    "series_instance_uid",
    "reader_count",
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
    "output_dir",
]


def _discover_patient_dirs(raw_dir: Path, patients: list[str] | None) -> list[Path]:
    """Localiza directorios de pacientes bajo `raw_dir` (excluyendo `annotations`)."""
    if not raw_dir.exists():
        raise FileNotFoundError(f"No existe el directorio raw: {raw_dir}")

    if patients:
        dirs: list[Path] = []
        for pid in patients:
            candidate = raw_dir / pid
            if not candidate.is_dir():
                raise FileNotFoundError(f"No existe la carpeta del paciente '{pid}': {candidate}")
            dirs.append(candidate)
        return dirs

    return sorted(
        p
        for p in raw_dir.iterdir()
        if p.is_dir() and p.name.lower() != "annotations"
    )


def _update_manifest(manifest_path: Path, new_rows: list[dict[str, Any]]) -> None:
    """Actualiza `manifest.csv` reemplazando filas previas de los pacientes reprocesados."""
    processed_patients = {str(row["patient_id"]) for row in new_rows}
    existing_rows: list[dict[str, Any]] = []

    if manifest_path.exists():
        with manifest_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row.get("patient_id") not in processed_patients:
                    existing_rows.append(row)

    merged = existing_rows + new_rows
    merged.sort(key=lambda r: (str(r["patient_id"]), str(r["nodule_id"])))

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        for row in merged:
            writer.writerow({col: row.get(col, "") for col in MANIFEST_COLUMNS})


def process_patient(
    patient_dir: Path,
    annotations_dir: Path,
    output_dir: Path,
    config_path: Path,
) -> list[dict[str, Any]]:
    """Ejecuta el pipeline completo de preprocesamiento isotrópico para un paciente."""
    patient_id = patient_dir.name
    grouping_cfg, consensus_cfg = load_preprocess_configs(config_path)
    resamp_cfg = load_resampling_config(config_path)
    intensity_cfg, patch_cfg = load_patch_and_intensity_configs(config_path)

    ct_data = load_ct_series(patient_dir)
    xml_path = find_lidc_xml(
        annotations_root=annotations_dir,
        study_instance_uid=ct_data.study_instance_uid,
        series_instance_uid=ct_data.series_instance_uid,
    )
    annotations = parse_lidc_xml_contours(xml_path, ct_data.sop_to_z_index)

    image_shape_yx = (int(ct_data.volume_hu.shape[1]), int(ct_data.volume_hu.shape[2]))
    groups = group_reader_annotations(annotations, image_shape_yx, config=grouping_cfg)
    eligible_groups = [
        g for g in groups if g.reader_count >= consensus_cfg.min_readers_for_nodule
    ]

    if not eligible_groups:
        print(f"[{patient_id}] Sin grupos elegibles (anotaciones válidas: {len(annotations)}).")
        return []

    # Remuestrear el volumen CT una sola vez por paciente
    resampled_ct, iso_spacing = resample_ct_volume(
        ct_data.volume_hu,
        spacing_zyx=ct_data.spacing_zyx,
        target_spacing_zyx=resamp_cfg.target_spacing_mm,
        default_value_hu=patch_cfg.pad_value_hu,
        origin_zyx=ct_data.origin_zyx,
        direction=ct_data.direction,
    )

    manifest_rows: list[dict[str, Any]] = []
    vol_shape_zyx = (
        int(ct_data.volume_hu.shape[0]),
        int(ct_data.volume_hu.shape[1]),
        int(ct_data.volume_hu.shape[2]),
    )

    for group in eligible_groups:
        nodule_name = f"nodule_{group.group_id:02d}"
        nodule_dir = output_dir / patient_id / nodule_name
        nodule_dir.mkdir(parents=True, exist_ok=True)

        pre_consensus = build_consensus_masks(
            group=group,
            volume_shape_zyx=vol_shape_zyx,
            thresholds=(2, 3, 4),
            total_readers=consensus_cfg.total_readers,
        )

        resampled_votes, _ = resample_mask_volume(
            pre_consensus.mask_votes,
            spacing_zyx=ct_data.spacing_zyx,
            target_spacing_zyx=resamp_cfg.target_spacing_mm,
            default_value=0,
            origin_zyx=ct_data.origin_zyx,
            direction=ct_data.direction,
        )

        post_consensus_2de4_full = (resampled_votes >= 2).astype(np.uint8)
        vol_check = verify_volume_conservation(
            mask_before_zyx=pre_consensus.binary_masks[2],
            spacing_before_zyx=ct_data.spacing_zyx,
            mask_after_zyx=post_consensus_2de4_full,
            spacing_after_zyx=iso_spacing,
            max_equiv_diameter_diff_mm=resamp_cfg.max_equiv_diameter_diff_mm,
            large_nodule_min_vol_mm3=resamp_cfg.large_nodule_min_vol_mm3,
            large_nodule_max_volume_error_pct=resamp_cfg.large_nodule_max_volume_error_pct,
        )

        extracted = extract_nodule_patch(
            ct_volume_hu=resampled_ct,
            mask_votes=resampled_votes,
            patch_config=patch_cfg,
            intensity_config=intensity_cfg,
            total_readers=consensus_cfg.total_readers,
            consensus_threshold=2,
        )

        np.save(nodule_dir / "image_patch_hu.npy", extracted.image_patch_hu)
        np.save(nodule_dir / "image_patch.npy", extracted.image_patch)
        np.save(nodule_dir / "mask_votes.npy", extracted.mask_votes)
        if consensus_cfg.save_soft_probability:
            np.save(nodule_dir / "mask_soft.npy", extracted.mask_soft)
        np.save(nodule_dir / "mask_consensus_2de4.npy", extracted.mask_consensus_2de4)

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
            "study_instance_uid": ct_data.study_instance_uid,
            "series_instance_uid": ct_data.series_instance_uid,
            "xml_path": str(xml_path),
            "reader_count": group.reader_count,
            "reader_sessions": list(group.reader_sessions),
            "annotation_global_indices": [a.global_index for a in group.annotations],
            "original_shape_zyx": list(vol_shape_zyx),
            "original_spacing_mm_zyx": list(ct_data.spacing_zyx),
            "resampled_shape_zyx": list(resampled_ct.shape),
            "target_spacing_mm_zyx": list(iso_spacing),
            "patch_shape_zyx": list(extracted.image_patch.shape),
            "intensity_normalization": {
                "hu_min": intensity_cfg.hu_min,
                "hu_max": intensity_cfg.hu_max,
                "clip_and_normalize": intensity_cfg.clip_and_normalize,
            },
            "volume_conservation_2de4": {
                "volume_before_mm3": round(vol_check.volume_before_mm3, 4),
                "volume_after_mm3": round(vol_check.volume_after_mm3, 4),
                "abs_error_mm3": round(vol_check.abs_error_mm3, 4),
                "rel_error_pct": round(vol_check.rel_error_pct, 4),
                "equiv_diameter_pre_mm": round(vol_check.equiv_diameter_pre_mm, 4),
                "equiv_diameter_post_mm": round(vol_check.equiv_diameter_post_mm, 4),
                "equiv_diameter_diff_mm": round(vol_check.equiv_diameter_diff_mm, 4),
                "max_equiv_diameter_diff_mm": vol_check.max_equiv_diameter_diff_mm,
                "large_nodule_min_vol_mm3": vol_check.large_nodule_min_vol_mm3,
                "large_nodule_max_volume_error_pct": vol_check.large_nodule_max_volume_error_pct,
                "passed": vol_check.passed,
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
                "union_gt0": {
                    "full_voxels": extracted.union_integrity.full_voxels,
                    "patch_voxels": extracted.union_integrity.patch_voxels,
                    "retained_fraction": round(extracted.union_integrity.retained_fraction, 6),
                    "complete": extracted.union_integrity.complete,
                },
                "consensus_2de4": {
                    "full_voxels": extracted.consensus_2de4_integrity.full_voxels,
                    "patch_voxels": extracted.consensus_2de4_integrity.patch_voxels,
                    "retained_fraction": round(
                        extracted.consensus_2de4_integrity.retained_fraction, 6
                    ),
                    "complete": extracted.consensus_2de4_integrity.complete,
                },
                "mask_complete": extracted.mask_complete,
            },
            "preview_indices_zyx": preview_indices,
        }

        with (nodule_dir / "metadata.json").open("w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)

        row: dict[str, Any] = {
            "patient_id": patient_id,
            "nodule_id": nodule_name,
            "series_instance_uid": ct_data.series_instance_uid,
            "reader_count": group.reader_count,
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
            "output_dir": str(nodule_dir),
        }
        manifest_rows.append(row)

        print(
            f"[{patient_id} | {nodule_name}] lectores={group.reader_count} | "
            f"vol_2de4 pre={vol_check.volume_before_mm3:.2f} -> "
            f"post={vol_check.volume_after_mm3:.2f} mm3 "
            f"(err={vol_check.rel_error_pct:.2f}%, "
            f"d_diff={vol_check.equiv_diameter_diff_mm:.3f} mm, pass={vol_check.passed}) | "
            f"mask_complete={extracted.mask_complete}"
        )

    return manifest_rows


def build_arg_parser() -> argparse.ArgumentParser:
    """Construye el parser CLI de argumentos."""
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Preprocesamiento isotrópico 3D en lote para nódulos LIDC-IDRI."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=project_root / "data" / "raw",
        help="Directorio raíz con carpetas de pacientes DICOM.",
    )
    parser.add_argument(
        "--annotations-dir",
        type=Path,
        default=project_root / "data" / "raw" / "annotations",
        help="Directorio raíz con los XML de anotaciones LIDC-IDRI.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_root / "data" / "processed",
        help="Directorio de salida para parches y manifest.csv.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=project_root / "configs" / "preprocess.yaml",
        help="Ruta al archivo YAML de configuración.",
    )
    parser.add_argument(
        "--patients",
        nargs="+",
        default=None,
        help="Lista opcional de PatientIDs a procesar (por defecto procesa todos).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Punto de entrada CLI."""
    args = build_arg_parser().parse_args(argv)
    patient_dirs = _discover_patient_dirs(args.raw_dir, args.patients)
    if not patient_dirs:
        print(f"No se encontraron carpetas de pacientes en {args.raw_dir}.")
        return 1

    all_rows: list[dict[str, Any]] = []
    failures: list[tuple[str, str]] = []

    for patient_dir in patient_dirs:
        try:
            rows = process_patient(
                patient_dir=patient_dir,
                annotations_dir=args.annotations_dir,
                output_dir=args.output_dir,
                config_path=args.config,
            )
            all_rows.extend(rows)
        except Exception as exc:
            failures.append((patient_dir.name, f"{type(exc).__name__}: {exc}"))
            print(f"[ERROR] {patient_dir.name}: {type(exc).__name__}: {exc}", file=sys.stderr)

    if all_rows:
        manifest_path = args.output_dir / "manifest.csv"
        _update_manifest(manifest_path, all_rows)
        print(
            f"\nManifiesto actualizado: {manifest_path} "
            f"({len(all_rows)} nódulos en esta corrida)"
        )

    if failures:
        print(f"\nPacientes con error: {len(failures)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
