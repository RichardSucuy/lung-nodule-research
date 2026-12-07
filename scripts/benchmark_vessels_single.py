"""Benchmark controlado de TotalSegmentator (task='lung_vessels') sobre un caso LIDC-IDRI."""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import SimpleITK as sitk
import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from numpy.typing import NDArray
from totalsegmentator.python_api import totalsegmentator

from lung_nodule.io_dicom import load_ct_series
from lung_nodule.patches import load_patch_and_intensity_configs, load_resampling_config
from lung_nodule.resampling import resample_ct_volume


def _save_nifti_sitk(
    volume_zyx: NDArray[np.float32],
    spacing_zyx: tuple[float, float, float],
    origin_zyx: tuple[float, float, float],
    direction: tuple[float, float, float, float, float, float, float, float, float],
    output_path: Path,
) -> None:
    """Guarda un volumen 3D (Z, Y, X) como NIfTI preservando spacing, origin y direction."""
    sitk_img = sitk.GetImageFromArray(volume_zyx)
    sitk_img.SetSpacing((spacing_zyx[2], spacing_zyx[1], spacing_zyx[0]))
    sitk_img.SetOrigin((origin_zyx[2], origin_zyx[1], origin_zyx[0]))
    sitk_img.SetDirection(direction)
    sitk.WriteImage(sitk_img, str(output_path))


def _run_totalsegmentator_once(
    input_nii: Path,
    output_dir: Path,
    device: str,
    quiet: bool,
) -> dict[str, float]:
    """Ejecuta TotalSegmentator(task='lung_vessels') midiendo tiempo y pico de VRAM."""
    output_dir.mkdir(parents=True, exist_ok=True)
    use_cuda = device == "gpu" and torch.cuda.is_available()

    if use_cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    totalsegmentator(
        input=input_nii,
        output=output_dir,
        task="lung_vessels",
        device=device,
        ml=False,
        quiet=quiet,
    )
    if use_cuda:
        torch.cuda.synchronize()
    elapsed_s = time.perf_counter() - t0

    peak_alloc_gb = (
        float(torch.cuda.max_memory_allocated()) / (1024.0**3) if use_cuda else 0.0
    )
    peak_reserved_gb = (
        float(torch.cuda.max_memory_reserved()) / (1024.0**3) if use_cuda else 0.0
    )
    return {
        "elapsed_s": elapsed_s,
        "peak_vram_allocated_gb": peak_alloc_gb,
        "peak_vram_reserved_gb": peak_reserved_gb,
    }


def _load_vessel_masks(
    ts_output_dir: Path,
    expected_shape_zyx: tuple[int, int, int],
    expected_spacing_zyx: tuple[float, float, float],
) -> tuple[NDArray[np.uint8], dict[str, int], tuple[float, float, float]]:
    """Carga las máscaras generadas por TotalSegmentator y verifica shape y spacing."""
    nii_files = sorted(ts_output_dir.glob("*.nii.gz"))
    if not nii_files:
        raise FileNotFoundError(f"No se generaron archivos .nii.gz en {ts_output_dir}")

    expected_spacing_xyz = (
        expected_spacing_zyx[2],
        expected_spacing_zyx[1],
        expected_spacing_zyx[0],
    )
    per_label_voxels: dict[str, int] = {}
    arrays_by_name: dict[str, NDArray[np.uint8]] = {}
    verified_spacing_zyx = expected_spacing_zyx

    for nii_path in nii_files:
        name = nii_path.name.replace(".nii.gz", "")
        sitk_mask = sitk.ReadImage(str(nii_path))
        arr = sitk.GetArrayFromImage(sitk_mask)
        spacing_xyz = tuple(float(v) for v in sitk_mask.GetSpacing())

        if tuple(arr.shape) != expected_shape_zyx:
            raise RuntimeError(
                f"Shape incompatible en {nii_path.name}: esperado {expected_shape_zyx}, "
                f"obtenido {arr.shape}"
            )
        if not np.allclose(spacing_xyz, expected_spacing_xyz, atol=1e-4):
            raise RuntimeError(
                f"Spacing incompatible en {nii_path.name}: esperado {expected_spacing_xyz}, "
                f"obtenido {spacing_xyz}"
            )
        verified_spacing_zyx = (spacing_xyz[2], spacing_xyz[1], spacing_xyz[0])
        bin_arr = (arr > 0).astype(np.uint8)
        arrays_by_name[name] = bin_arr
        per_label_voxels[name] = int(bin_arr.sum())

    if "lung_vessels" in arrays_by_name:
        vessels_full = arrays_by_name["lung_vessels"]
    elif "lung_arteries" in arrays_by_name or "lung_veins" in arrays_by_name:
        arteries = arrays_by_name.get(
            "lung_arteries", np.zeros(expected_shape_zyx, dtype=np.uint8)
        )
        veins = arrays_by_name.get(
            "lung_veins", np.zeros(expected_shape_zyx, dtype=np.uint8)
        )
        vessels_full = np.logical_or(arteries > 0, veins > 0).astype(np.uint8)
    else:
        raise RuntimeError(
            f"No se encontró 'lung_vessels' ni 'lung_arteries'/'lung_veins' en {ts_output_dir}. "
            f"Archivos encontrados: {sorted(arrays_by_name)}"
        )

    return vessels_full, per_label_voxels, verified_spacing_zyx


def _extract_aligned_patch(
    full_array_zyx: NDArray[np.uint8],
    patch_bounds: dict[str, Any],
    patch_shape_zyx: tuple[int, int, int],
) -> NDArray[np.uint8]:
    """Recorta `full_array_zyx` usando exactamente los límites guardados en metadata.json."""
    src_start = [int(v) for v in patch_bounds["source_start_zyx"]]
    src_end = [int(v) for v in patch_bounds["source_end_exclusive_zyx"]]
    dst_start = [int(v) for v in patch_bounds["destination_start_zyx"]]
    dst_end = [int(v) for v in patch_bounds["destination_end_exclusive_zyx"]]

    patch = np.zeros(patch_shape_zyx, dtype=np.uint8)
    src_slices = tuple(slice(src_start[i], src_end[i]) for i in range(3))
    dst_slices = tuple(slice(dst_start[i], dst_end[i]) for i in range(3))
    patch[dst_slices] = full_array_zyx[src_slices]
    return patch


def _save_vessels_alignment_figure(
    image_patch: NDArray[np.float32],
    vessels_patch: NDArray[np.uint8],
    consensus_patch: NDArray[np.uint8],
    indices_zyx: dict[str, int],
    output_path: Path,
    title: str,
) -> None:
    """Guarda los 3 planos ortogonales con CT (gris), vasos (cian) y nódulo 2/4 (rojo)."""
    cz = int(indices_zyx["axial_z"])
    cy = int(indices_zyx["coronal_y"])
    cx = int(indices_zyx["sagittal_x"])

    views = [
        (image_patch[cz, :, :], vessels_patch[cz, :, :], consensus_patch[cz, :, :], "Axial", cz),
        (image_patch[:, cy, :], vessels_patch[:, cy, :], consensus_patch[:, cy, :], "Coronal", cy),
        (image_patch[:, :, cx], vessels_patch[:, :, cx], consensus_patch[:, :, cx], "Sagital", cx),
    ]

    fig = Figure(figsize=(15, 5), constrained_layout=True)
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 3)

    for axis, (img_2d, ves_2d, nod_2d, plane_name, idx) in zip(axes, views):
        axis.imshow(img_2d, cmap="gray", vmin=0.0, vmax=1.0, origin="upper")

        cyan_overlay = np.zeros((img_2d.shape[0], img_2d.shape[1], 4), dtype=np.float32)
        cyan_overlay[..., 1] = 1.0  # G
        cyan_overlay[..., 2] = 1.0  # B
        cyan_overlay[..., 3] = np.where(ves_2d > 0, 0.45, 0.0)
        axis.imshow(cyan_overlay, origin="upper")

        if np.any(nod_2d > 0):
            axis.contour((nod_2d > 0).astype(float), levels=[0.5], colors="red", linewidths=1.6)

        axis.set_title(f"{plane_name} | índice {idx}")
        axis.axis("off")

    fig.suptitle(title, fontsize=12)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")


def build_arg_parser() -> argparse.ArgumentParser:
    """Construye argumentos CLI para el benchmark de vasos."""
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Benchmark controlado de TotalSegmentator (lung_vessels) en un caso LIDC-IDRI."
    )
    parser.add_argument("--patient-id", type=str, default="LIDC-IDRI-0001")
    parser.add_argument("--nodule-id", type=str, default="nodule_01")
    parser.add_argument("--raw-dir", type=Path, default=root / "data" / "raw")
    parser.add_argument("--processed-dir", type=Path, default=root / "data" / "processed")
    parser.add_argument("--config", type=Path, default=root / "configs" / "preprocess.yaml")
    parser.add_argument("--device", type=str, default="gpu")
    parser.add_argument("--runs", type=int, default=2)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Punto de entrada del benchmark."""
    args = build_arg_parser().parse_args(argv)
    patient_dir = args.raw_dir / args.patient_id
    nodule_dir = args.processed_dir / args.patient_id / args.nodule_id
    metadata_path = nodule_dir / "metadata.json"

    if not metadata_path.exists():
        raise FileNotFoundError(f"No existe metadata del nódulo: {metadata_path}")

    with metadata_path.open("r", encoding="utf-8") as f:
        nodule_meta = json.load(f)

    resamp_cfg = load_resampling_config(args.config)
    _, patch_cfg = load_patch_and_intensity_configs(args.config)

    print(f"Cargando serie CT DICOM de {args.patient_id}...")
    ct_data = load_ct_series(patient_dir)
    resampled_ct, iso_spacing = resample_ct_volume(
        ct_data.volume_hu,
        spacing_zyx=ct_data.spacing_zyx,
        target_spacing_zyx=resamp_cfg.target_spacing_mm,
        default_value_hu=patch_cfg.pad_value_hu,
        origin_zyx=ct_data.origin_zyx,
        direction=ct_data.direction,
    )
    expected_shape = (
        int(resampled_ct.shape[0]),
        int(resampled_ct.shape[1]),
        int(resampled_ct.shape[2]),
    )
    if list(expected_shape) != nodule_meta["resampled_shape_zyx"]:
        raise RuntimeError(
            f"Desalineación de shape respecto a metadata.json: "
            f"{list(expected_shape)} vs {nodule_meta['resampled_shape_zyx']}"
        )

    print(f"CT remuestreado: shape={expected_shape} (Z,Y,X), spacing={iso_spacing} mm")
    if torch.cuda.is_available():
        print(f"GPU detectada: {torch.cuda.get_device_name(0)}")

    run_stats: list[dict[str, float]] = []
    with tempfile.TemporaryDirectory(prefix="ts_vessels_") as tmp_str:
        tmp_dir = Path(tmp_str)
        ct_nii_path = tmp_dir / f"{args.patient_id}_iso_ct.nii.gz"
        _save_nifti_sitk(
            volume_zyx=resampled_ct,
            spacing_zyx=iso_spacing,
            origin_zyx=ct_data.origin_zyx,
            direction=ct_data.direction,
            output_path=ct_nii_path,
        )

        last_out_dir = tmp_dir / "run_1"
        for run_idx in range(1, max(1, args.runs) + 1):
            run_out_dir = tmp_dir / f"run_{run_idx}"
            print(f"\n--- Ejecución {run_idx}/{args.runs} de TotalSegmentator (lung_vessels) ---")
            stats = _run_totalsegmentator_once(
                input_nii=ct_nii_path,
                output_dir=run_out_dir,
                device=args.device,
                quiet=(run_idx > 1),
            )
            run_stats.append(stats)
            last_out_dir = run_out_dir
            print(
                f"Run {run_idx}: tiempo={stats['elapsed_s']:.2f} s | "
                f"VRAM alloc pico={stats['peak_vram_allocated_gb']:.3f} GB | "
                f"VRAM reserved pico={stats['peak_vram_reserved_gb']:.3f} GB"
            )

        vessels_full, per_label_voxels, verified_spacing = _load_vessel_masks(
            ts_output_dir=last_out_dir,
            expected_shape_zyx=expected_shape,
            expected_spacing_zyx=iso_spacing,
        )

    image_patch = np.load(nodule_dir / "image_patch.npy").astype(np.float32)
    cons2_patch = np.load(nodule_dir / "mask_consensus_2de4.npy").astype(np.uint8)
    patch_shape = (
        int(image_patch.shape[0]),
        int(image_patch.shape[1]),
        int(image_patch.shape[2]),
    )
    vessels_patch = _extract_aligned_patch(
        full_array_zyx=vessels_full,
        patch_bounds=nodule_meta["patch_bounds"],
        patch_shape_zyx=patch_shape,
    )

    total_vessel_voxels = int(vessels_full.sum())
    patch_vessel_voxels = int(vessels_patch.sum())
    patch_total_voxels = int(np.prod(patch_shape))
    patch_vessel_pct = 100.0 * patch_vessel_voxels / patch_total_voxels

    nodule_voxels = int((cons2_patch > 0).sum())
    overlap_voxels = int(np.logical_and(vessels_patch > 0, cons2_patch > 0).sum())
    overlap_pct_of_nodule = (
        100.0 * overlap_voxels / nodule_voxels if nodule_voxels > 0 else 0.0
    )
    overlap_pct_of_patch_vessels = (
        100.0 * overlap_voxels / patch_vessel_voxels if patch_vessel_voxels > 0 else 0.0
    )

    alignment_png = nodule_dir / "vessels_alignment_check.png"
    _save_vessels_alignment_figure(
        image_patch=image_patch,
        vessels_patch=vessels_patch,
        consensus_patch=cons2_patch,
        indices_zyx=nodule_meta["preview_indices_zyx"],
        output_path=alignment_png,
        title=(
            f"{args.patient_id} | {args.nodule_id} | "
            "CT (gris) + Vasos TotalSegmentator (cian) + Consenso 2/4 (rojo)"
        ),
    )

    print("\n================ RESUMEN BENCHMARK LUNG_VESSELS ================")
    print(f"Shape verificado (Z, Y, X): {expected_shape}")
    print(f"Spacing verificado (Z, Y, X): {verified_spacing} mm")
    print(f"Etiquetas generadas (vóxeles totales): {per_label_voxels}")
    print(f"Vóxeles vasculares totales (volumen): {total_vessel_voxels}")
    print(
        f"Vóxeles vasculares en parche 64^3: {patch_vessel_voxels} "
        f"({patch_vessel_pct:.2f}% del parche)"
    )
    print(
        f"Solapamiento vasos ∩ consenso 2/4 en parche: {overlap_voxels} vóxeles "
        f"({overlap_pct_of_nodule:.2f}% del nódulo | "
        f"{overlap_pct_of_patch_vessels:.2f}% de los vasos del parche)"
    )
    for i, st in enumerate(run_stats, start=1):
        print(
            f"Run {i}: {st['elapsed_s']:.2f} s | "
            f"VRAM alloc={st['peak_vram_allocated_gb']:.3f} GB | "
            f"VRAM reserved={st['peak_vram_reserved_gb']:.3f} GB"
        )
    print(f"Figura de alineación guardada en: {alignment_png}")
    print("================================================================")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
