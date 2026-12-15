"""Evaluación comparativa simétrica de 4 vías (M1 vs M1_cls vs M2 vs M2_late) en 1/3/5 mm."""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import SimpleITK as sitk
import torch
from numpy.typing import NDArray

from lung_nodule.anatomy import load_anatomy_config, segment_lung_anatomy
from lung_nodule.dataset import (
    LungNodulePatchDataset,
    TrainConfig,
    encode_anatomy_onehot,
    load_train_config,
    normalize_ct_hu,
)
from lung_nodule.io_dicom import load_ct_series
from lung_nodule.metrics import (
    calibrate_threshold_for_sensitivity,
    compute_classification_metrics,
    compute_dice_3d,
    compute_hd95_mm,
    compute_segmentation_cls_score,
    keep_central_connected_component,
)
from lung_nodule.models import DEFAULT_CHANNELS, LungNoduleUNet3D
from lung_nodule.resampling import resample_ct_volume
from lung_nodule.splits import validate_splits
from lung_nodule.uncertainty import (
    compute_calibration_metrics,
    degrade_volume_thick_slice_z,
    predict_mc_dropout,
)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _load_ckpt(ckpt_path: Path, device: torch.device) -> LungNoduleUNet3D:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    ch = tuple(int(v) for v in ckpt.get("channels", list(DEFAULT_CHANNELS)))
    channels = (ch[0], ch[1], ch[2], ch[3])
    model = LungNoduleUNet3D(
        mode=ckpt["mode"],
        channels=channels,
        dropout_p=float(ckpt.get("dropout_p", 0.0)),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


def _crop_cube_centered(
    volume_zyx: NDArray[Any],
    center_zyx: tuple[float, float, float],
    patch_size: int = 64,
    pad_value: float | int = -1024.0,
) -> NDArray[Any]:
    half = patch_size // 2
    out = np.full((patch_size, patch_size, patch_size), pad_value, dtype=volume_zyx.dtype)
    starts = [int(round(center_zyx[i])) - half for i in range(3)]
    ends = [s + patch_size for s in starts]
    src_slices: list[slice] = []
    dst_slices: list[slice] = []
    for axis in range(3):
        dim_len = volume_zyx.shape[axis]
        src_start = max(0, starts[axis])
        src_end = min(dim_len, ends[axis])
        dst_start = src_start - starts[axis]
        dst_end = dst_start + (src_end - src_start)
        if src_end <= src_start:
            return out
        src_slices.append(slice(src_start, src_end))
        dst_slices.append(slice(dst_start, dst_end))
    out[dst_slices[0], dst_slices[1], dst_slices[2]] = volume_zyx[
        src_slices[0], src_slices[1], src_slices[2]
    ]
    return out


def _calibrate_on_val(
    models: dict[str, LungNoduleUNet3D],
    val_ds: LungNodulePatchDataset,
    cfg: TrainConfig,
    device: torch.device,
    min_sensitivity: float = 0.90,
) -> dict[str, dict[str, float]]:
    """Calibra el umbral más alto en `val` que logra sensibilidad >= `min_sensitivity`."""
    results: dict[str, dict[str, float]] = {}
    for name, model in models.items():
        model.eval()
        y_true: list[int] = []
        y_score: list[float] = []
        with torch.no_grad():
            for i in range(len(val_ds)):
                item = val_ds[i]
                img_5c = item["image"].unsqueeze(0).to(device)
                x_in = img_5c[:, :1] if model.in_channels == 1 else img_5c
                out = model(x_in)
                is_pos = int(float(item["label"].item()) > 0.5)
                y_true.append(is_pos)
                if out.cls_logits is not None:
                    y_score.append(float(torch.sigmoid(out.cls_logits.float())[0].item()))
                else:
                    prob_3d = torch.sigmoid(out.seg_logits.float())[0, 0].cpu().numpy()
                    y_score.append(
                        compute_segmentation_cls_score(prob_3d, mode=cfg.training.cls_score_mode_m1)
                    )
        thr = calibrate_threshold_for_sensitivity(
            y_true, y_score, min_sensitivity=min_sensitivity
        )
        val_m = compute_classification_metrics(y_true, y_score, threshold=thr)
        results[name] = {
            "val_threshold_sens90": round(thr, 5),
            "val_sensitivity": round(float(val_m["sensitivity"] or 0.0), 4),
            "val_specificity": round(float(val_m["specificity"] or 0.0), 4),
            "val_auc": round(float(val_m["roc_auc"] or 0.0), 4),
        }
    return results


def _build_test_samples_for_thickness(
    thickness_mm: float,
    manifest_df: pd.DataFrame,
    splits_dict: dict[str, Any],
    cfg: TrainConfig,
    preprocess_config_path: Path,
    raw_dir: Path,
) -> list[dict[str, Any]]:
    """Prepara las 55 muestras de `test` (1 mm desde disco; 3/5 mm desde caché anatómica)."""
    if abs(thickness_mm - 1.0) < 1e-6:
        ds = LungNodulePatchDataset(manifest_df, splits_dict, "test", "m2", cfg, augment=False)
        samples: list[dict[str, Any]] = []
        for i in range(len(ds)):
            item = ds[i]
            samples.append(
                {
                    "image_5c": item["image"],
                    "mask_soft": item["mask"][0].numpy().astype(np.float32),
                    "is_pos": int(float(item["label"].item()) > 0.5),
                    "reader_count": int(item["reader_count"]),
                }
            )
        return samples

    project_root = Path(__file__).resolve().parent.parent
    base_anat_cfg = load_anatomy_config(preprocess_config_path)
    label_key = f"{int(thickness_mm)}mm"
    cache_dir = project_root / "data" / "interim" / "stress_test" / label_key
    stress_anat_cfg = replace(base_anat_cfg, cache_dir=cache_dir)
    test_patients = sorted(str(p) for p in splits_dict["patients"]["test"])
    hu_min, hu_max = cfg.ct_window_hu

    samples = []
    for pid in test_patients:
        ct_vol = load_ct_series(raw_dir / pid)
        ct_1mm_zyx, _ = resample_ct_volume(
            ct_vol.volume_hu, ct_vol.spacing_zyx, target_spacing_zyx=(1.0, 1.0, 1.0)
        )
        deg_ct_zyx = degrade_volume_thick_slice_z(ct_1mm_zyx, target_thickness_mm=thickness_mm)

        deg_ct_sitk = sitk.GetImageFromArray(deg_ct_zyx)
        deg_ct_sitk.SetSpacing((1.0, 1.0, 1.0))
        deg_ct_sitk.SetOrigin((0.0, 0.0, 0.0))

        deg_anat_sitk = segment_lung_anatomy(
            deg_ct_sitk, patient_id=pid, config=stress_anat_cfg, project_root=project_root
        )
        deg_anat_zyx = np.asarray(sitk.GetArrayFromImage(deg_anat_sitk), dtype=np.uint8)

        patient_rows = manifest_df[manifest_df["patient_id"].astype(str) == pid]
        for _, row in patient_rows.iterrows():
            sample_dir = Path(str(row["output_dir"]))
            meta = json.loads((sample_dir / "metadata.json").read_text(encoding="utf-8"))
            is_pos = str(row["sample_type"]).strip().lower() == "positive"
            center_list = meta["patch_bounds"]["center_zyx"] if is_pos else meta["center_zyx"]
            center_zyx = (float(center_list[0]), float(center_list[1]), float(center_list[2]))

            ct_patch_hu = _crop_cube_centered(deg_ct_zyx, center_zyx, 64, pad_value=-1024.0)
            anat_patch = _crop_cube_centered(deg_anat_zyx, center_zyx, 64, pad_value=0)
            ct_norm = normalize_ct_hu(ct_patch_hu, hu_min=hu_min, hu_max=hu_max)
            anat_oh = encode_anatomy_onehot(anat_patch)
            img_5c = torch.from_numpy(
                np.concatenate([ct_norm[np.newaxis, ...], anat_oh], axis=0).astype(np.float32)
            )
            mask_soft = (
                np.load(sample_dir / "mask_soft.npy").astype(np.float32)
                if is_pos
                else np.zeros((64, 64, 64), dtype=np.float32)
            )
            samples.append(
                {
                    "image_5c": img_5c,
                    "mask_soft": mask_soft,
                    "is_pos": 1 if is_pos else 0,
                    "reader_count": int(row["reader_count"]),
                }
            )
    return samples


def _eval_model_on_samples(
    model: LungNoduleUNet3D,
    samples: list[dict[str, Any]],
    val_thr: float,
    cfg: TrainConfig,
    device: torch.device,
    mc_samples: int,
) -> dict[str, Any]:
    """Evalúa un modelo (M1 determinista; resto MC Dropout) con y sin filtro de componente."""
    _set_seed(cfg.seed)
    use_mc = model.mode != "m1"

    dices_raw: list[float] = []
    dices_cc: list[float] = []
    hd95_raw: list[float] = []
    hd95_cc: list[float] = []
    empty_all = 0
    ci_widths_c2: list[float] = []
    probs_c2: list[NDArray[np.float32]] = []
    soft_c2: list[NDArray[np.float32]] = []

    y_true: list[int] = []
    y_score: list[float] = []

    for smp in samples:
        img_5c = smp["image_5c"].unsqueeze(0).to(device)
        x_in = img_5c[:, :1] if model.in_channels == 1 else img_5c
        is_pos = int(smp["is_pos"])
        rc = int(smp["reader_count"])
        mask_soft = smp["mask_soft"]

        if use_mc:
            mc = predict_mc_dropout(
                model,
                x_in,
                n_samples=mc_samples,
                threshold=cfg.training.seg_threshold,
                use_amp=cfg.training.amp,
            )
            prob_3d = mc.mean_prob
            cls_score = float(mc.mean_cls_prob or 0.0)
            ci_w: float | None = float(mc.diameter_ci95_mm[1] - mc.diameter_ci95_mm[0])
        else:
            model.eval()
            with torch.no_grad():
                out = model(x_in)
            prob_3d = torch.sigmoid(out.seg_logits.float())[0, 0].cpu().numpy().astype(np.float32)
            cls_score = compute_segmentation_cls_score(prob_3d, mode=cfg.training.cls_score_mode_m1)
            ci_w = None

        y_true.append(is_pos)
        y_score.append(cls_score)

        if is_pos == 1:
            pred_raw = (prob_3d >= 0.5).astype(np.uint8)
            pred_cc = keep_central_connected_component(pred_raw, min_voxels=1)
            if int(np.count_nonzero(pred_raw)) == 0:
                empty_all += 1

            if rc >= 2:
                target_c2 = (mask_soft >= 0.5).astype(np.uint8)
                dices_raw.append(compute_dice_3d(pred_raw, target_c2))
                dices_cc.append(compute_dice_3d(pred_cc, target_c2))
                hr = compute_hd95_mm(pred_raw, target_c2)
                hc = compute_hd95_mm(pred_cc, target_c2)
                if hr is not None:
                    hd95_raw.append(hr)
                if hc is not None:
                    hd95_cc.append(hc)
                probs_c2.append(prob_3d)
                soft_c2.append(mask_soft)
                if ci_w is not None:
                    ci_widths_c2.append(ci_w)

    p_flat = np.concatenate([p.ravel() for p in probs_c2])
    t_flat = np.concatenate([t.ravel() for t in soft_c2])
    roi_mask = (t_flat > 0.0) | (p_flat >= 0.01)
    roi_cal = compute_calibration_metrics(p_flat[roi_mask], t_flat[roi_mask], n_bins=10)

    cls_at_05 = compute_classification_metrics(y_true, y_score, threshold=0.5)
    cls_at_val90 = compute_classification_metrics(y_true, y_score, threshold=val_thr)

    return {
        "dice_c2_raw": round(float(np.mean(dices_raw)), 4),
        "dice_c2_cc": round(float(np.mean(dices_cc)), 4),
        "hd95_c2_raw_mm": round(float(np.median(hd95_raw)), 4) if hd95_raw else None,
        "hd95_c2_cc_mm": round(float(np.median(hd95_cc)), 4) if hd95_cc else None,
        "n_empty_all_pos": int(empty_all),
        "roi_brier_c2": round(roi_cal["brier_score"], 4),
        "roi_ece_c2": round(roi_cal["ece"], 4),
        "ci95_width_c2_mm": round(float(np.mean(ci_widths_c2)), 4) if ci_widths_c2 else None,
        "cls_at_05": cls_at_05,
        "cls_at_val_sens90": cls_at_val90,
        "val_threshold_sens90": round(val_thr, 5),
    }


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Ablación 4 vías (M1, M1_cls, M2, M2_late).")
    parser.add_argument("--config", type=Path, default=root / "configs" / "train.yaml")
    parser.add_argument(
        "--preprocess-config", type=Path, default=root / "configs" / "preprocess.yaml"
    )
    parser.add_argument("--raw-dir", type=Path, default=root / "data" / "raw")
    parser.add_argument("--m1-ckpt", type=Path, default=root / "models" / "m1_pilot" / "best.pt")
    parser.add_argument(
        "--m1-cls-ckpt", type=Path, default=root / "models" / "m1_cls_pilot" / "best.pt"
    )
    parser.add_argument("--m2-ckpt", type=Path, default=root / "models" / "m2_pilot" / "best.pt")
    parser.add_argument(
        "--m2-late-ckpt", type=Path, default=root / "models" / "m2_late_pilot" / "best.pt"
    )
    parser.add_argument(
        "--output", type=Path, default=root / "models" / "eval_hito6_4way_ablation.json"
    )
    args = parser.parse_args()

    cfg = load_train_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest_df = pd.read_csv(cfg.manifest_path)
    splits_dict = json.loads(cfg.splits_path.read_text(encoding="utf-8"))
    validate_splits(splits_dict, manifest_df)

    models: dict[str, LungNoduleUNet3D] = {
        "m1": _load_ckpt(args.m1_ckpt, device),
        "m1_cls": _load_ckpt(args.m1_cls_ckpt, device),
        "m2_early": _load_ckpt(args.m2_ckpt, device),
        "m2_late": _load_ckpt(args.m2_late_ckpt, device),
    }

    val_ds = LungNodulePatchDataset(manifest_df, splits_dict, "val", "m2", cfg, augment=False)
    val_cal = _calibrate_on_val(models, val_ds, cfg, device, min_sensitivity=0.90)

    report: dict[str, Any] = {
        "seed": cfg.seed,
        "mc_samples": cfg.training.mc_samples,
        "val_calibration_sens90": val_cal,
        "thicknesses": {},
    }

    for thickness in (1.0, 3.0, 5.0):
        key = f"{int(thickness)}mm"
        samples = _build_test_samples_for_thickness(
            thickness, manifest_df, splits_dict, cfg, args.preprocess_config, args.raw_dir
        )
        res_t: dict[str, Any] = {}
        for name, model in models.items():
            thr = float(val_cal[name]["val_threshold_sens90"])
            res_t[name] = _eval_model_on_samples(
                model, samples, thr, cfg, device, cfg.training.mc_samples
            )
            c90 = res_t[name]["cls_at_val_sens90"]
            print(
                f"[{key}][{name:8s}] Dice raw={res_t[name]['dice_c2_raw']} "
                f"cc={res_t[name]['dice_c2_cc']} | HD95 raw={res_t[name]['hd95_c2_raw_mm']} "
                f"cc={res_t[name]['hd95_c2_cc_mm']} | AUC={c90['roc_auc']:.4f} "
                f"Sens@val90={c90['sensitivity']:.3f} Spec={c90['specificity']:.3f} "
                f"FP={c90['fp']}/25 | ROI Brier={res_t[name]['roi_brier_c2']} "
                f"ECE={res_t[name]['roi_ece_c2']} | IC95w={res_t[name]['ci95_width_c2_mm']}",
                flush=True,
            )
        report["thicknesses"][key] = res_t

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\nReporte 4-way guardado en: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
