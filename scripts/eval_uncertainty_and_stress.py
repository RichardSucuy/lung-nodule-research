"""Evaluación de incertidumbre (MC Dropout), calibración, Lung-RADS y estrés 3 mm / 5 mm (6.4)."""

from __future__ import annotations

import argparse
import gc
import json
import random
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import SimpleITK as sitk
import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from numpy.typing import NDArray
from scipy.stats import spearmanr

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
    compute_classification_metrics,
    compute_dice_3d,
    compute_hd95_mm,
    compute_segmentation_cls_score,
    equivalent_spherical_diameter_mm,
)
from lung_nodule.models import DEFAULT_CHANNELS, LungNoduleUNet3D
from lung_nodule.resampling import resample_ct_volume
from lung_nodule.splits import validate_splits
from lung_nodule.uncertainty import (
    check_lungrads_boundary_alert,
    compute_calibration_metrics,
    degrade_volume_thick_slice_z,
    predict_mc_dropout,
)

THRESHOLD_SWEEP: tuple[float, ...] = (0.30, 0.35, 0.40, 0.45, 0.50)
STRESS_THICKNESSES_MM: tuple[float, ...] = (3.0, 5.0)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _load_model_from_ckpt(ckpt_path: Path, device: torch.device) -> LungNoduleUNet3D:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    mode = ckpt["mode"]
    channels_raw = ckpt.get("channels", list(DEFAULT_CHANNELS))
    channels = (
        int(channels_raw[0]),
        int(channels_raw[1]),
        int(channels_raw[2]),
        int(channels_raw[3]),
    )
    dropout_p = float(ckpt.get("dropout_p", 0.2))
    model = LungNoduleUNet3D(mode=mode, channels=channels, dropout_p=dropout_p).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


def _crop_cube_centered(
    volume_zyx: NDArray[Any],
    center_zyx: tuple[float, float, float],
    patch_size: int = 64,
    pad_value: float | int = -1024.0,
) -> NDArray[Any]:
    """Recorta un cubo `(64, 64, 64)` centrado en `center_zyx` con padding constante seguro."""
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


def _sweep_thresholds_m2(
    m2: LungNoduleUNet3D,
    ds: LungNodulePatchDataset,
    device: torch.device,
    thresholds: tuple[float, ...] = THRESHOLD_SWEEP,
) -> dict[str, Any]:
    """Barre umbrales en `ds` para diagnosticar el desajuste entre `mask_soft` y umbral `0.5`."""
    m2.eval()
    probs_cons2: list[tuple[NDArray[np.float32], NDArray[np.uint8]]] = []
    probs_all: list[tuple[NDArray[np.float32], NDArray[np.uint8]]] = []

    with torch.no_grad():
        for i in range(len(ds)):
            item = ds[i]
            if float(item["label"].item()) <= 0.5:
                continue
            x_full = item["image"].unsqueeze(0).to(device)
            x = x_full[:, :1] if m2.in_channels == 1 else x_full
            prob_3d = torch.sigmoid(m2(x).seg_logits.float())[0, 0].cpu().numpy()
            mask_soft = item["mask"][0].numpy()
            probs_all.append((prob_3d, (mask_soft >= 0.25).astype(np.uint8)))
            if int(item["reader_count"]) >= 2:
                probs_cons2.append((prob_3d, (mask_soft >= 0.5).astype(np.uint8)))

    sweep_rows: list[dict[str, Any]] = []
    best_thr = 0.5
    best_dice = -1.0
    for thr in thresholds:
        dices_c2 = [compute_dice_3d((p >= thr).astype(np.uint8), t) for p, t in probs_cons2]
        dices_all = [compute_dice_3d((p >= thr).astype(np.uint8), t) for p, t in probs_all]
        mean_c2 = float(np.mean(dices_c2)) if dices_c2 else 0.0
        med_c2 = float(np.median(dices_c2)) if dices_c2 else 0.0
        mean_all = float(np.mean(dices_all)) if dices_all else 0.0
        if mean_c2 > best_dice:
            best_dice = mean_c2
            best_thr = float(thr)
        sweep_rows.append(
            {
                "threshold": float(thr),
                "consensus_2de4_dice_mean": round(mean_c2, 4),
                "consensus_2de4_dice_median": round(med_c2, 4),
                "all_positives_dice_mean": round(mean_all, 4),
            }
        )

    return {
        "best_threshold": best_thr,
        "best_consensus_2de4_dice_mean": round(best_dice, 4),
        "n_consensus_2de4": len(probs_cons2),
        "n_all_positives": len(probs_all),
        "sweep": sweep_rows,
    }


def _save_uncertainty_qa_figure(
    out_path: Path,
    sample_id: str,
    ct_norm: NDArray[np.float32],
    mask_soft: NDArray[np.float32],
    m1_prob: NDArray[np.float32],
    m2_mean_prob: NDArray[np.float32],
    m2_std_prob: NDArray[np.float32],
    title_suffix: str,
) -> None:
    """Genera figura QA de 4 paneles axiales: CT, mask_soft, M1 vs M2, y std_prob de M2."""
    # Elegir corte axial central de la lesión (máxima área en mask_soft o z=32)
    z_sums = np.sum(mask_soft > 0, axis=(1, 2))
    z_idx = int(np.argmax(z_sums)) if int(np.max(z_sums)) > 0 else 32

    fig = Figure(figsize=(16, 4.2), dpi=130)
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 4)

    axes[0].imshow(ct_norm[z_idx], cmap="gray", vmin=0.0, vmax=1.0)
    axes[0].set_title(f"CT axial (z={z_idx})")
    axes[0].axis("off")

    axes[1].imshow(ct_norm[z_idx], cmap="gray", vmin=0.0, vmax=1.0)
    axes[1].imshow(mask_soft[z_idx], cmap="YlOrRd", alpha=0.55, vmin=0.0, vmax=1.0)
    axes[1].set_title("mask_soft real (4 lectores)")
    axes[1].axis("off")

    axes[2].imshow(ct_norm[z_idx], cmap="gray", vmin=0.0, vmax=1.0)
    if np.any(m1_prob[z_idx] >= 0.5):
        axes[2].contour(m1_prob[z_idx] >= 0.5, levels=[0.5], colors=["cyan"], linewidths=1.4)
    if np.any(m2_mean_prob[z_idx] >= 0.5):
        axes[2].contour(
            m2_mean_prob[z_idx] >= 0.5, levels=[0.5], colors=["lime"], linewidths=1.4
        )
    if np.any(mask_soft[z_idx] >= 0.5):
        axes[2].contour(
            mask_soft[z_idx] >= 0.5,
            levels=[0.5],
            colors=["red"],
            linewidths=1.0,
            linestyles="--",
        )
    axes[2].set_title("Contornos: GT(rojo) M1(cian) M2(verde)")
    axes[2].axis("off")

    axes[3].imshow(ct_norm[z_idx], cmap="gray", vmin=0.0, vmax=1.0)
    vmax_std = max(0.15, float(np.max(m2_std_prob[z_idx])))
    im = axes[3].imshow(m2_std_prob[z_idx], cmap="magma", alpha=0.65, vmin=0.0, vmax=vmax_std)
    axes[3].set_title(f"Incertidumbre M2 std (max={float(np.max(m2_std_prob)):.3f})")
    axes[3].axis("off")
    fig.colorbar(im, ax=axes[3], fraction=0.046, pad=0.04)

    fig.suptitle(f"{sample_id} | {title_suffix}", fontsize=10)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")


def run_phase_a(
    m1: LungNoduleUNet3D,
    m2: LungNoduleUNet3D,
    manifest_df: pd.DataFrame,
    splits_dict: dict[str, Any],
    cfg: TrainConfig,
    device: torch.device,
    mc_samples: int,
    output_json: Path,
    qa_dir: Path,
) -> dict[str, Any]:
    """Fase A: diagnóstico de umbral en val, calibración y MC Dropout clínico en test."""
    _set_seed(cfg.seed)
    val_ds = LungNodulePatchDataset(manifest_df, splits_dict, "val", "m2", cfg, augment=False)
    test_ds = LungNodulePatchDataset(manifest_df, splits_dict, "test", "m2", cfg, augment=False)

    # 1. Diagnóstico de umbral en val (sin mirar test) y verificación en test
    val_sweep = _sweep_thresholds_m2(m2, val_ds, device)
    test_sweep = _sweep_thresholds_m2(m2, test_ds, device)
    best_val_thr = float(val_sweep["best_threshold"])

    # 2. Evaluación detallada en test: M1 determinista vs M2 MC Dropout (T pasadas)
    m1.eval()
    m1_probs_c2: list[NDArray[np.float32]] = []
    m2_probs_c2: list[NDArray[np.float32]] = []
    soft_c2: list[NDArray[np.float32]] = []

    m1_probs_all: list[NDArray[np.float32]] = []
    m2_probs_all: list[NDArray[np.float32]] = []
    soft_all: list[NDArray[np.float32]] = []

    nodule_reports: list[dict[str, Any]] = []
    qa_candidates: list[dict[str, Any]] = []

    y_true_all: list[int] = []
    m2_mc_cls_all: list[float] = []
    m1_seg_all: list[float] = []
    pos_patch_stds: list[float] = []
    neg_patch_stds: list[float] = []

    for i in range(len(test_ds)):
        item = test_ds[i]
        img_5c = item["image"].unsqueeze(0).to(device)
        img_1c = img_5c[:, :1]
        img_m2 = img_1c if m2.in_channels == 1 else img_5c
        is_pos = int(float(item["label"].item()) > 0.5)
        rc = int(item["reader_count"])
        mask_soft = item["mask"][0].numpy().astype(np.float32, copy=False)

        with torch.no_grad():
            m1_prob = torch.sigmoid(m1(img_1c).seg_logits.float())[0, 0].cpu().numpy().astype(
                np.float32, copy=False
            )

        m2_mc = predict_mc_dropout(
            m2,
            img_m2,
            n_samples=mc_samples,
            threshold=cfg.training.seg_threshold,
            use_amp=cfg.training.amp,
        )

        y_true_all.append(is_pos)
        m1_seg_all.append(
            compute_segmentation_cls_score(m1_prob, mode=cfg.training.cls_score_mode_m1)
        )
        m2_mc_cls_all.append(float(m2_mc.mean_cls_prob or 0.0))

        patch_mean_std = float(np.mean(m2_mc.std_prob))
        if is_pos == 0:
            neg_patch_stds.append(patch_mean_std)
            continue

        pos_patch_stds.append(patch_mean_std)
        m1_probs_all.append(m1_prob)
        m2_probs_all.append(m2_mc.mean_prob)
        soft_all.append(mask_soft)

        target_any = (mask_soft >= 0.25).astype(np.uint8)
        target_c2 = (mask_soft >= 0.5).astype(np.uint8)

        m1_dice_05 = compute_dice_3d(
            (m1_prob >= 0.5).astype(np.uint8), target_c2 if rc >= 2 else target_any
        )
        m2_dice_05 = compute_dice_3d(
            (m2_mc.mean_prob >= 0.5).astype(np.uint8), target_c2 if rc >= 2 else target_any
        )
        m2_dice_best_thr = compute_dice_3d(
            (m2_mc.mean_prob >= best_val_thr).astype(np.uint8),
            target_c2 if rc >= 2 else target_any,
        )

        # Incertidumbre media dentro de la región activa (pred | target) y en el cubo completo
        active_region = (m2_mc.mean_prob >= 0.1) | (mask_soft > 0)
        roi_mean_std = (
            float(np.mean(m2_mc.std_prob[active_region]))
            if np.any(active_region)
            else patch_mean_std
        )

        gt_vol_mm3 = float(np.count_nonzero(target_c2 if rc >= 2 else target_any))
        gt_diam_mm = equivalent_spherical_diameter_mm(gt_vol_mm3)
        lungrads = check_lungrads_boundary_alert(
            m2_mc.diameter_ci95_mm[0], m2_mc.diameter_ci95_mm[1]
        )

        rec = {
            "sample_id": item["sample_id"],
            "patient_id": item["patient_id"],
            "reader_count": rc,
            "is_juxtavascular": bool(item["is_juxtavascular"]),
            "gt_diameter_mm": round(gt_diam_mm, 3),
            "m2_diameter_mean_mm": round(m2_mc.diameter_mean_mm, 3),
            "m2_diameter_ci95_mm": [
                round(m2_mc.diameter_ci95_mm[0], 3),
                round(m2_mc.diameter_ci95_mm[1], 3),
            ],
            "m2_volume_mean_mm3": round(m2_mc.volume_mean_mm3, 2),
            "m2_volume_ci95_mm3": [
                round(m2_mc.volume_ci95_mm3[0], 2),
                round(m2_mc.volume_ci95_mm3[1], 2),
            ],
            "lungrads_alert": bool(lungrads["alert"]),
            "lungrads_crossed_mm": lungrads["crossed_thresholds_mm"],
            "m1_dice_05": round(m1_dice_05, 4),
            "m2_mc_dice_05": round(m2_dice_05, 4),
            "m2_mc_dice_best_val_thr": round(m2_dice_best_thr, 4),
            "m2_seg_error_05": round(1.0 - m2_dice_05, 4),
            "m2_patch_mean_std": round(patch_mean_std, 6),
            "m2_roi_mean_std": round(roi_mean_std, 6),
            "m2_cls_prob_mean": round(float(m2_mc.mean_cls_prob or 0.0), 4),
            "m2_cls_prob_std": round(float(m2_mc.std_cls_prob or 0.0), 4),
        }
        nodule_reports.append(rec)

        if rc >= 2:
            m1_probs_c2.append(m1_prob)
            m2_probs_c2.append(m2_mc.mean_prob)
            soft_c2.append(mask_soft)
            qa_candidates.append(
                {
                    "rec": rec,
                    "ct_norm": item["image"][0].numpy().astype(np.float32),
                    "mask_soft": mask_soft,
                    "m1_prob": m1_prob,
                    "m2_mean_prob": m2_mc.mean_prob,
                    "m2_std_prob": m2_mc.std_prob,
                }
            )

    # Calibración vóxel a vóxel (global en parches positivos y enfocada en ROI activa)
    def _cal_pair(
        probs_list: list[NDArray[np.float32]], targets_list: list[NDArray[np.float32]]
    ) -> dict[str, Any]:
        p_all = np.concatenate([p.ravel() for p in probs_list])
        t_all = np.concatenate([t.ravel() for t in targets_list])
        global_cal = compute_calibration_metrics(p_all, t_all, n_bins=10)
        roi_mask = (t_all > 0.0) | (p_all >= 0.01)
        roi_cal = (
            compute_calibration_metrics(p_all[roi_mask], t_all[roi_mask], n_bins=10)
            if np.any(roi_mask)
            else {"brier_score": 0.0, "ece": 0.0}
        )
        return {
            "full_patch": {k: round(v, 6) for k, v in global_cal.items()},
            "active_roi": {k: round(v, 6) for k, v in roi_cal.items()},
        }

    calibration = {
        "consensus_2de4": {
            "n": len(soft_c2),
            "m1": _cal_pair(m1_probs_c2, soft_c2),
            "m2_mc": _cal_pair(m2_probs_c2, soft_c2),
        },
        "all_positives": {
            "n": len(soft_all),
            "m1": _cal_pair(m1_probs_all, soft_all),
            "m2_mc": _cal_pair(m2_probs_all, soft_all),
        },
    }

    # Correlación de Spearman: incertidumbre media vs error de segmentación (1 - Dice)
    def _spearman_summary(recs: list[dict[str, Any]], std_key: str) -> dict[str, float | None]:
        if len(recs) < 3:
            return {"rho": None, "p_value": None}
        xs = [float(r[std_key]) for r in recs]
        ys = [float(r["m2_seg_error_05"]) for r in recs]
        res = spearmanr(xs, ys)
        rho = float(res.statistic) if np.isfinite(res.statistic) else None
        pval = float(res.pvalue) if np.isfinite(res.pvalue) else None
        return {
            "rho": round(rho, 4) if rho is not None else None,
            "p_value": round(pval, 4) if pval is not None else None,
        }

    cons2_recs = [r for r in nodule_reports if int(r["reader_count"]) >= 2]
    n_alerts_cons2 = sum(1 for r in cons2_recs if r["lungrads_alert"])
    n_alerts_all = sum(1 for r in nodule_reports if r["lungrads_alert"])

    m2_mc_dice_c2_05 = float(np.mean([r["m2_mc_dice_05"] for r in cons2_recs]))
    m2_mc_dice_c2_best = float(np.mean([r["m2_mc_dice_best_val_thr"] for r in cons2_recs]))
    m1_dice_c2_05 = float(np.mean([r["m1_dice_05"] for r in cons2_recs]))

    # Generar 3 PNGs de auditoría visual en models/qa_hito6_uncertainty/
    selected_qa: list[tuple[str, dict[str, Any]]] = []
    if qa_candidates:
        alert_cands = [c for c in qa_candidates if c["rec"]["lungrads_alert"]]
        by_unc = sorted(qa_candidates, key=lambda c: c["rec"]["m2_roi_mean_std"], reverse=True)
        by_dice = sorted(qa_candidates, key=lambda c: c["rec"]["m2_mc_dice_05"], reverse=True)
        chosen_ids: set[str] = set()

        def _pick(tag: str, pool: list[dict[str, Any]]) -> None:
            for cand in pool:
                sid = str(cand["rec"]["sample_id"])
                if sid not in chosen_ids:
                    chosen_ids.add(sid)
                    selected_qa.append((tag, cand))
                    return

        _pick("lungrads_alert" if alert_cands else "high_uncertainty", alert_cands or by_unc)
        juxta_cands = [c for c in by_unc if c["rec"]["is_juxtavascular"]]
        _pick("juxtavascular", juxta_cands or by_unc)
        _pick("high_dice", by_dice)

    qa_png_paths: list[str] = []
    for idx, (tag, cand) in enumerate(selected_qa, start=1):
        rec = cand["rec"]
        safe_id = str(rec["sample_id"]).replace("/", "_")
        out_png = qa_dir / f"{idx:02d}_{tag}_{safe_id}.png"
        ci = rec["m2_diameter_ci95_mm"]
        alert_txt = (
            f"ALERTA Lung-RADS {rec['lungrads_crossed_mm']}"
            if rec["lungrads_alert"]
            else "Sin alerta"
        )
        suffix = (
            f"M1 Dice={rec['m1_dice_05']:.3f} | M2 Dice={rec['m2_mc_dice_05']:.3f} | "
            f"Diam={rec['m2_diameter_mean_mm']:.1f} mm "
            f"(IC95 [{ci[0]:.1f}, {ci[1]:.1f}]) | {alert_txt}"
        )
        _save_uncertainty_qa_figure(
            out_path=out_png,
            sample_id=str(rec["sample_id"]),
            ct_norm=cand["ct_norm"],
            mask_soft=cand["mask_soft"],
            m1_prob=cand["m1_prob"],
            m2_mean_prob=cand["m2_mean_prob"],
            m2_std_prob=cand["m2_std_prob"],
            title_suffix=suffix,
        )
        qa_png_paths.append(str(out_png))

    report: dict[str, Any] = {
        "seed": cfg.seed,
        "mc_samples": mc_samples,
        "threshold_diagnosis": {
            "val_sweep": val_sweep,
            "test_sweep_deterministic": test_sweep,
            "best_val_threshold": best_val_thr,
            "test_consensus_2de4_summary": {
                "m1_dice_at_05": round(m1_dice_c2_05, 4),
                "m2_mc_dice_at_05": round(m2_mc_dice_c2_05, 4),
                "m2_mc_dice_at_best_val_thr": round(m2_mc_dice_c2_best, 4),
                "delta_m2_best_vs_05": round(m2_mc_dice_c2_best - m2_mc_dice_c2_05, 4),
                "delta_m2_best_vs_m1": round(m2_mc_dice_c2_best - m1_dice_c2_05, 4),
            },
        },
        "calibration_vs_mask_soft": calibration,
        "clinical_uncertainty_test": {
            "n_consensus_2de4": len(cons2_recs),
            "n_all_positives": len(nodule_reports),
            "lungrads_alerts_consensus_2de4": n_alerts_cons2,
            "lungrads_alerts_all_positives": n_alerts_all,
            "spearman_patch_std_vs_error_consensus_2de4": _spearman_summary(
                cons2_recs, "m2_patch_mean_std"
            ),
            "spearman_roi_std_vs_error_consensus_2de4": _spearman_summary(
                cons2_recs, "m2_roi_mean_std"
            ),
            "spearman_patch_std_vs_error_all_positives": _spearman_summary(
                nodule_reports, "m2_patch_mean_std"
            ),
            "spearman_roi_std_vs_error_all_positives": _spearman_summary(
                nodule_reports, "m2_roi_mean_std"
            ),
            "mean_patch_std_positives": round(float(np.mean(pos_patch_stds)), 6),
            "mean_patch_std_negatives": round(float(np.mean(neg_patch_stds)), 6),
            "m2_mc_cls_head_vs_all_pos": compute_classification_metrics(
                y_true_all, m2_mc_cls_all, threshold=0.5
            ),
            "m1_seg_p999_vs_all_pos": compute_classification_metrics(
                y_true_all, m1_seg_all, threshold=0.5
            ),
            "per_nodule": nodule_reports,
        },
        "qa_figures": qa_png_paths,
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    with output_json.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    return report


def run_phase_b_stress_test(
    m1: LungNoduleUNet3D,
    m2: LungNoduleUNet3D,
    manifest_df: pd.DataFrame,
    splits_dict: dict[str, Any],
    cfg: TrainConfig,
    preprocess_config_path: Path,
    raw_dir: Path,
    device: torch.device,
    mc_samples: int,
    output_json: Path,
    baseline_uncertainty_report: dict[str, Any],
) -> dict[str, Any]:
    """Fase B: degradación controlada a 3 mm y 5 mm con re-ejecución honesta de TotalSegmentator."""
    _set_seed(cfg.seed)
    base_anat_cfg = load_anatomy_config(preprocess_config_path)
    test_patients = sorted(str(p) for p in splits_dict["patients"]["test"])
    hu_min, hu_max = cfg.ct_window_hu

    project_root = Path(__file__).resolve().parent.parent
    stress_results: dict[str, Any] = {
        "seed": cfg.seed,
        "mc_samples": mc_samples,
        "test_patients": test_patients,
        "baseline_1mm_reference": {
            "m1_dice_c2": baseline_uncertainty_report["threshold_diagnosis"][
                "test_consensus_2de4_summary"
            ]["m1_dice_at_05"],
            "m2_mc_dice_c2": baseline_uncertainty_report["threshold_diagnosis"][
                "test_consensus_2de4_summary"
            ]["m2_mc_dice_at_05"],
            "m2_mean_patch_std_pos": baseline_uncertainty_report["clinical_uncertainty_test"][
                "mean_patch_std_positives"
            ],
            "m2_brier_c2_full": baseline_uncertainty_report["calibration_vs_mask_soft"][
                "consensus_2de4"
            ]["m2_mc"]["full_patch"]["brier_score"],
            "m2_ece_c2_full": baseline_uncertainty_report["calibration_vs_mask_soft"][
                "consensus_2de4"
            ]["m2_mc"]["full_patch"]["ece"],
        },
        "thicknesses": {},
    }

    for thickness in STRESS_THICKNESSES_MM:
        t_start = time.perf_counter()
        label_key = f"{int(thickness)}mm"
        cache_dir = project_root / "data" / "interim" / "stress_test" / label_key
        stress_anat_cfg = replace(base_anat_cfg, cache_dir=cache_dir)

        m1_dices_c2: list[float] = []
        m2_dices_c2: list[float] = []
        m1_hd95_c2: list[float] = []
        m2_hd95_c2: list[float] = []
        m1_empty_c2 = 0
        m2_empty_c2 = 0

        m1_dices_all: list[float] = []
        m2_dices_all: list[float] = []
        m1_hd95_all: list[float] = []
        m2_hd95_all: list[float] = []
        m1_empty_all = 0
        m2_empty_all = 0

        m1_probs_c2: list[NDArray[np.float32]] = []
        m2_probs_c2: list[NDArray[np.float32]] = []
        soft_c2: list[NDArray[np.float32]] = []
        m1_probs_all: list[NDArray[np.float32]] = []
        m2_probs_all: list[NDArray[np.float32]] = []
        soft_all: list[NDArray[np.float32]] = []

        m2_pos_patch_stds: list[float] = []
        m2_pos_roi_stds: list[float] = []
        m2_c2_roi_stds: list[float] = []
        m2_pos_ci_widths: list[float] = []
        m2_c2_ci_widths: list[float] = []
        m2_pos_active_vox: list[int] = []
        m2_alerts_all = 0
        m2_alerts_c2 = 0

        y_true_all: list[int] = []
        m1_scores_all: list[float] = []
        m2_cls_scores_all: list[float] = []

        for pid in test_patients:
            ct_vol = load_ct_series(raw_dir / pid)
            ct_1mm_zyx, _ = resample_ct_volume(
                ct_vol.volume_hu, ct_vol.spacing_zyx, target_spacing_zyx=(1.0, 1.0, 1.0)
            )
            deg_ct_zyx = degrade_volume_thick_slice_z(ct_1mm_zyx, target_thickness_mm=thickness)

            deg_ct_sitk = sitk.GetImageFromArray(deg_ct_zyx)
            deg_ct_sitk.SetSpacing((1.0, 1.0, 1.0))
            deg_ct_sitk.SetOrigin((0.0, 0.0, 0.0))

            deg_anat_sitk = segment_lung_anatomy(
                deg_ct_sitk, patient_id=pid, config=stress_anat_cfg, project_root=project_root
            )
            deg_anat_zyx = np.asarray(sitk.GetArrayFromImage(deg_anat_sitk), dtype=np.uint8)

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            patient_rows = manifest_df[manifest_df["patient_id"].astype(str) == pid]
            for _, row in patient_rows.iterrows():
                sample_dir = Path(str(row["output_dir"]))
                meta = json.loads((sample_dir / "metadata.json").read_text(encoding="utf-8"))
                is_pos = str(row["sample_type"]).strip().lower() == "positive"
                rc = int(row["reader_count"])

                if is_pos:
                    center_list = meta["patch_bounds"]["center_zyx"]
                else:
                    center_list = meta["center_zyx"]
                center_zyx = (float(center_list[0]), float(center_list[1]), float(center_list[2]))

                ct_patch_hu = _crop_cube_centered(deg_ct_zyx, center_zyx, 64, pad_value=-1024.0)
                anat_patch = _crop_cube_centered(deg_anat_zyx, center_zyx, 64, pad_value=0)
                ct_norm = normalize_ct_hu(ct_patch_hu, hu_min=hu_min, hu_max=hu_max)
                anat_oh = encode_anatomy_onehot(anat_patch)

                x_5c = torch.from_numpy(
                    np.concatenate([ct_norm[np.newaxis, ...], anat_oh], axis=0)[np.newaxis, ...]
                ).to(device)
                x_1c = x_5c[:, :1]
                x_m2 = x_1c if m2.in_channels == 1 else x_5c

                with torch.no_grad():
                    m1_prob = (
                        torch.sigmoid(m1(x_1c).seg_logits.float())[0, 0]
                        .cpu()
                        .numpy()
                        .astype(np.float32, copy=False)
                    )
                m2_mc = predict_mc_dropout(
                    m2,
                    x_m2,
                    n_samples=mc_samples,
                    threshold=cfg.training.seg_threshold,
                    use_amp=cfg.training.amp,
                )

                y_true_all.append(1 if is_pos else 0)
                m1_scores_all.append(
                    compute_segmentation_cls_score(m1_prob, mode=cfg.training.cls_score_mode_m1)
                )
                m2_cls_scores_all.append(float(m2_mc.mean_cls_prob or 0.0))

                if is_pos:
                    mask_soft = np.load(sample_dir / "mask_soft.npy").astype(np.float32)
                    target_any = (mask_soft >= 0.25).astype(np.uint8)
                    m1_bin = (m1_prob >= 0.5).astype(np.uint8)
                    m2_bin = (m2_mc.mean_prob >= 0.5).astype(np.uint8)
                    m1_is_empty = int(np.count_nonzero(m1_bin) == 0)
                    m2_is_empty = int(np.count_nonzero(m2_bin) == 0)

                    m1_dices_all.append(compute_dice_3d(m1_bin, target_any))
                    m2_dices_all.append(compute_dice_3d(m2_bin, target_any))
                    m1_empty_all += m1_is_empty
                    m2_empty_all += m2_is_empty
                    hd1_all = compute_hd95_mm(m1_bin, target_any)
                    hd2_all = compute_hd95_mm(m2_bin, target_any)
                    if hd1_all is not None:
                        m1_hd95_all.append(hd1_all)
                    if hd2_all is not None:
                        m2_hd95_all.append(hd2_all)

                    m1_probs_all.append(m1_prob)
                    m2_probs_all.append(m2_mc.mean_prob)
                    soft_all.append(mask_soft)

                    patch_std = float(np.mean(m2_mc.std_prob))
                    active_region = (m2_mc.mean_prob >= 0.1) | (mask_soft > 0)
                    roi_std = (
                        float(np.mean(m2_mc.std_prob[active_region]))
                        if np.any(active_region)
                        else patch_std
                    )
                    ci_width = float(m2_mc.diameter_ci95_mm[1] - m2_mc.diameter_ci95_mm[0])
                    lr_alert = bool(
                        check_lungrads_boundary_alert(
                            m2_mc.diameter_ci95_mm[0], m2_mc.diameter_ci95_mm[1]
                        )["alert"]
                    )

                    m2_pos_patch_stds.append(patch_std)
                    m2_pos_roi_stds.append(roi_std)
                    m2_pos_ci_widths.append(ci_width)
                    m2_pos_active_vox.append(int(np.count_nonzero(active_region)))
                    if lr_alert:
                        m2_alerts_all += 1

                    if rc >= 2:
                        target_c2 = (mask_soft >= 0.5).astype(np.uint8)
                        m1_dices_c2.append(compute_dice_3d(m1_bin, target_c2))
                        m2_dices_c2.append(compute_dice_3d(m2_bin, target_c2))
                        m1_empty_c2 += m1_is_empty
                        m2_empty_c2 += m2_is_empty
                        hd1 = compute_hd95_mm(m1_bin, target_c2)
                        hd2 = compute_hd95_mm(m2_bin, target_c2)
                        if hd1 is not None:
                            m1_hd95_c2.append(hd1)
                        if hd2 is not None:
                            m2_hd95_c2.append(hd2)

                        m1_probs_c2.append(m1_prob)
                        m2_probs_c2.append(m2_mc.mean_prob)
                        soft_c2.append(mask_soft)
                        m2_c2_roi_stds.append(roi_std)
                        m2_c2_ci_widths.append(ci_width)
                        if lr_alert:
                            m2_alerts_c2 += 1

        def _cal_both(
            probs_list: list[NDArray[np.float32]], targets_list: list[NDArray[np.float32]]
        ) -> dict[str, Any]:
            p_flat = np.concatenate([p.ravel() for p in probs_list])
            t_flat = np.concatenate([t.ravel() for t in targets_list])
            full_cal = compute_calibration_metrics(p_flat, t_flat, n_bins=10)
            roi_mask = (t_flat > 0.0) | (p_flat >= 0.01)
            roi_cal = (
                compute_calibration_metrics(p_flat[roi_mask], t_flat[roi_mask], n_bins=10)
                if np.any(roi_mask)
                else {"brier_score": 0.0, "ece": 0.0}
            )
            return {
                "full_patch": {k: round(v, 6) for k, v in full_cal.items()},
                "active_roi": {k: round(v, 6) for k, v in roi_cal.items()},
            }

        stress_results["thicknesses"][label_key] = {
            "elapsed_sec": round(time.perf_counter() - t_start, 1),
            "anatomy_cache_dir": str(cache_dir),
            "n_consensus_2de4": len(m1_dices_c2),
            "n_all_positives": len(m1_dices_all),
            "m1": {
                "dice_mean": round(float(np.mean(m1_dices_c2)), 4),
                "dice_median": round(float(np.median(m1_dices_c2)), 4),
                "hd95_median_mm": round(float(np.median(m1_hd95_c2)), 4) if m1_hd95_c2 else None,
                "n_empty_preds_c2": int(m1_empty_c2),
                "all_positives": {
                    "dice_mean": round(float(np.mean(m1_dices_all)), 4),
                    "dice_median": round(float(np.median(m1_dices_all)), 4),
                    "hd95_median_mm": (
                        round(float(np.median(m1_hd95_all)), 4) if m1_hd95_all else None
                    ),
                    "n_empty_preds": int(m1_empty_all),
                },
                "fp_vs_all_pos": compute_classification_metrics(y_true_all, m1_scores_all),
                "calibration_c2": _cal_both(m1_probs_c2, soft_c2),
                "calibration_all_positives": _cal_both(m1_probs_all, soft_all),
            },
            "m2_mc": {
                "dice_mean": round(float(np.mean(m2_dices_c2)), 4),
                "dice_median": round(float(np.median(m2_dices_c2)), 4),
                "hd95_median_mm": round(float(np.median(m2_hd95_c2)), 4) if m2_hd95_c2 else None,
                "n_empty_preds_c2": int(m2_empty_c2),
                "all_positives": {
                    "dice_mean": round(float(np.mean(m2_dices_all)), 4),
                    "dice_median": round(float(np.median(m2_dices_all)), 4),
                    "hd95_median_mm": (
                        round(float(np.median(m2_hd95_all)), 4) if m2_hd95_all else None
                    ),
                    "n_empty_preds": int(m2_empty_all),
                },
                "fp_cls_head_vs_all_pos": compute_classification_metrics(
                    y_true_all, m2_cls_scores_all
                ),
                "calibration_c2": _cal_both(m2_probs_c2, soft_c2),
                "calibration_all_positives": _cal_both(m2_probs_all, soft_all),
                "mean_patch_std_positives": round(float(np.mean(m2_pos_patch_stds)), 6),
                "mean_roi_std_positives": round(float(np.mean(m2_pos_roi_stds)), 6),
                "mean_roi_std_consensus_2de4": round(float(np.mean(m2_c2_roi_stds)), 6),
                "mean_diam_ci95_width_mm_all_pos": round(float(np.mean(m2_pos_ci_widths)), 4),
                "mean_diam_ci95_width_mm_c2": round(float(np.mean(m2_c2_ci_widths)), 4),
                "mean_active_roi_voxels_all_pos": round(float(np.mean(m2_pos_active_vox)), 1),
                "lungrads_alerts_consensus_2de4": int(m2_alerts_c2),
                "lungrads_alerts_all_positives": int(m2_alerts_all),
            },
        }
        res_t = stress_results["thicknesses"][label_key]
        m2_auc = res_t["m2_mc"]["fp_cls_head_vs_all_pos"]["roc_auc"]
        print(
            f"[STRESS {label_key}] M1 Dice={res_t['m1']['dice_mean']} | "
            f"M2 Dice={res_t['m2_mc']['dice_mean']} | "
            f"M2 AUC={m2_auc:.4f} | "
            f"M2 std={res_t['m2_mc']['mean_patch_std_positives']:.6f} | "
            f"t={res_t['elapsed_sec']}s",
            flush=True,
        )

    output_json.parent.mkdir(parents=True, exist_ok=True)
    with output_json.open("w", encoding="utf-8") as f:
        json.dump(stress_results, f, indent=2, ensure_ascii=False)
    return stress_results


def build_arg_parser() -> argparse.ArgumentParser:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Evaluación de incertidumbre MC Dropout, calibración y estrés 3mm/5mm (6.4)."
    )
    parser.add_argument("--m1-ckpt", type=Path, required=True)
    parser.add_argument("--m2-ckpt", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=root / "configs" / "train.yaml")
    parser.add_argument(
        "--preprocess-config", type=Path, default=root / "configs" / "preprocess.yaml"
    )
    parser.add_argument("--raw-dir", type=Path, default=root / "data" / "raw")
    parser.add_argument("--mc-samples", type=int, default=None)
    parser.add_argument("--run-stress-test", action="store_true")
    parser.add_argument(
        "--output-uncertainty", type=Path, default=root / "models" / "eval_hito6_uncertainty.json"
    )
    parser.add_argument(
        "--output-stress", type=Path, default=root / "models" / "eval_hito6_stress.json"
    )
    parser.add_argument(
        "--qa-dir", type=Path, default=root / "models" / "qa_hito6_uncertainty"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    cfg = load_train_config(args.config)
    mc_samples = int(args.mc_samples) if args.mc_samples is not None else cfg.training.mc_samples
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    manifest_df = pd.read_csv(cfg.manifest_path)
    splits_dict = json.loads(cfg.splits_path.read_text(encoding="utf-8"))
    validate_splits(splits_dict, manifest_df)

    m1 = _load_model_from_ckpt(args.m1_ckpt, device)
    m2 = _load_model_from_ckpt(args.m2_ckpt, device)

    t0 = time.perf_counter()
    phase_a = run_phase_a(
        m1=m1,
        m2=m2,
        manifest_df=manifest_df,
        splits_dict=splits_dict,
        cfg=cfg,
        device=device,
        mc_samples=mc_samples,
        output_json=args.output_uncertainty,
        qa_dir=args.qa_dir,
    )
    t_a = time.perf_counter() - t0

    td = phase_a["threshold_diagnosis"]
    cal = phase_a["calibration_vs_mask_soft"]
    clin = phase_a["clinical_uncertainty_test"]
    print(f"=== FASE A COMPLETADA ({t_a:.1f}s, T={mc_samples}, device={device}) ===")
    print(
        f"Diagnostico umbral M2 (val): mejor_umbral={td['best_val_threshold']} "
        f"(val_dice={td['val_sweep']['best_consensus_2de4_dice_mean']})"
    )
    tsum = td["test_consensus_2de4_summary"]
    print(
        f"Test consenso>=2/4 (n=23): M1@0.5={tsum['m1_dice_at_05']} | "
        f"M2_MC@0.5={tsum['m2_mc_dice_at_05']} | "
        f"M2_MC@{td['best_val_threshold']}={tsum['m2_mc_dice_at_best_val_thr']} "
        f"(delta={tsum['delta_m2_best_vs_05']:+.4f})"
    )
    print(
        f"Calibracion full_patch (consenso>=2/4): "
        f"M1 Brier={cal['consensus_2de4']['m1']['full_patch']['brier_score']}, "
        f"ECE={cal['consensus_2de4']['m1']['full_patch']['ece']} | "
        f"M2_MC Brier={cal['consensus_2de4']['m2_mc']['full_patch']['brier_score']}, "
        f"ECE={cal['consensus_2de4']['m2_mc']['full_patch']['ece']}"
    )
    print(
        f"Calibracion active_roi (consenso>=2/4): "
        f"M1 Brier={cal['consensus_2de4']['m1']['active_roi']['brier_score']}, "
        f"ECE={cal['consensus_2de4']['m1']['active_roi']['ece']} | "
        f"M2_MC Brier={cal['consensus_2de4']['m2_mc']['active_roi']['brier_score']}, "
        f"ECE={cal['consensus_2de4']['m2_mc']['active_roi']['ece']}"
    )
    print(
        "Alertas Lung-RADS (6/8/15 mm): "
        f"consenso>=2/4={clin['lungrads_alerts_consensus_2de4']}/23 | "
        f"todos_pos={clin['lungrads_alerts_all_positives']}/30"
    )
    print(
        f"Spearman (consenso>=2/4) std vs (1-Dice): "
        f"patch={clin['spearman_patch_std_vs_error_consensus_2de4']} | "
        f"roi={clin['spearman_roi_std_vs_error_consensus_2de4']}"
    )
    print(f"Reporte Fase A guardado en: {args.output_uncertainty}")
    print(f"PNGs QA generados: {phase_a['qa_figures']}")

    if args.run_stress_test:
        print("\n=== INICIANDO FASE B (ESTRES 3 mm / 5 mm) ===", flush=True)
        run_phase_b_stress_test(
            m1=m1,
            m2=m2,
            manifest_df=manifest_df,
            splits_dict=splits_dict,
            cfg=cfg,
            preprocess_config_path=args.preprocess_config,
            raw_dir=args.raw_dir,
            device=device,
            mc_samples=mc_samples,
            output_json=args.output_stress,
            baseline_uncertainty_report=phase_a,
        )
        print(f"Reporte Fase B guardado en: {args.output_stress}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
