"""Evaluación estratificada determinista M1 vs. M2 sobre el mismo split test (Hito 6.3)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from lung_nodule.dataset import LungNodulePatchDataset, SplitName, TrainConfig, load_train_config
from lung_nodule.metrics import (
    compute_classification_metrics,
    compute_dice_3d,
    compute_hd95_mm,
    compute_segmentation_cls_score,
)
from lung_nodule.models import DEFAULT_CHANNELS, LungNoduleUNet3D
from lung_nodule.splits import validate_splits


def _load_model_from_ckpt(ckpt_path: Path, device: torch.device) -> LungNoduleUNet3D:
    """Carga un checkpoint `best.pt` en modo evaluación determinista."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    mode = ckpt["mode"]
    channels_raw = ckpt.get("channels", list(DEFAULT_CHANNELS))
    channels = (
        int(channels_raw[0]),
        int(channels_raw[1]),
        int(channels_raw[2]),
        int(channels_raw[3]),
    )
    dropout_p = float(ckpt.get("dropout_p", 0.0))
    model = LungNoduleUNet3D(mode=mode, channels=channels, dropout_p=dropout_p).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


def _summarize_seg_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Agrega Dice 3D medio/mediano, HD95 mm mediano y n_empty_preds sobre un estrato."""
    if not records:
        return {
            "n": 0,
            "dice_mean": None,
            "dice_median": None,
            "hd95_median_mm": None,
            "n_empty_preds": 0,
        }
    dices = [float(r["dice"]) for r in records]
    hd95s = [float(r["hd95_mm"]) for r in records if r["hd95_mm"] is not None]
    n_empty = sum(1 for r in records if r["pred_empty"])
    return {
        "n": len(records),
        "dice_mean": round(float(np.mean(dices)), 4),
        "dice_median": round(float(np.median(dices)), 4),
        "hd95_median_mm": round(float(np.median(hd95s)), 4) if hd95s else None,
        "n_empty_preds": int(n_empty),
    }


def _evaluate_model_on_split(
    model: LungNoduleUNet3D,
    shared_ds: LungNodulePatchDataset,
    cfg: TrainConfig,
    device: torch.device,
) -> dict[str, Any]:
    """Evalúa M1 o M2 sobre exactamente las mismas muestras (consenso, todos pos, negativos)."""
    seg_cons2: list[dict[str, Any]] = []
    seg_all_pos: list[dict[str, Any]] = []

    y_true_all: list[int] = []
    y_score_seg_all: list[float] = []
    y_score_cls_all: list[float] = []

    y_true_cons2: list[int] = []
    y_score_seg_cons2: list[float] = []
    y_score_cls_cons2: list[float] = []

    with torch.no_grad():
        for i in range(len(shared_ds)):
            item = shared_ds[i]
            img_5c = item["image"].unsqueeze(0).to(device)  # (1, 5, 64, 64, 64)
            model_input = img_5c[:, :1] if model.mode == "m1" else img_5c

            out = model(model_input)
            prob_3d = torch.sigmoid(out.seg_logits.float())[0, 0].cpu().numpy()
            pred_bin = (prob_3d >= cfg.training.seg_threshold).astype(np.uint8)
            pred_empty = bool(np.count_nonzero(pred_bin) == 0)

            seg_score = compute_segmentation_cls_score(
                prob_3d, mode=cfg.training.cls_score_mode_m1
            )
            cls_score = (
                float(torch.sigmoid(out.cls_logits.float())[0].item())
                if out.cls_logits is not None
                else None
            )

            is_pos = int(float(item["label"].item()) > 0.5)
            rc = int(item["reader_count"])
            is_juxta = bool(item["is_juxtavascular"])
            texture = float(item["texture"])
            mask_soft = item["mask"][0].numpy()

            y_true_all.append(is_pos)
            y_score_seg_all.append(seg_score)
            if cls_score is not None:
                y_score_cls_all.append(cls_score)

            if is_pos == 0 or rc >= 2:
                y_true_cons2.append(is_pos)
                y_score_seg_cons2.append(seg_score)
                if cls_score is not None:
                    y_score_cls_cons2.append(cls_score)

            if is_pos == 1:
                # Secundaria: todos los positivos contra mask_soft >= 0.25 (unión >= 1/4)
                target_any = (mask_soft >= 0.25).astype(np.uint8)
                seg_all_pos.append(
                    {
                        "sample_id": item["sample_id"],
                        "dice": compute_dice_3d(pred_bin, target_any),
                        "hd95_mm": compute_hd95_mm(pred_bin, target_any),
                        "pred_empty": pred_empty,
                    }
                )
                # Principal: consenso >= 2/4 (mask_soft >= 0.5)
                if rc >= 2:
                    target_c2 = (mask_soft >= 0.5).astype(np.uint8)
                    seg_cons2.append(
                        {
                            "sample_id": item["sample_id"],
                            "dice": compute_dice_3d(pred_bin, target_c2),
                            "hd95_mm": compute_hd95_mm(pred_bin, target_c2),
                            "pred_empty": pred_empty,
                            "is_juxtavascular": is_juxta,
                            "texture": texture,
                        }
                    )

    isolated = [r for r in seg_cons2 if not r["is_juxtavascular"]]
    juxta = [r for r in seg_cons2 if r["is_juxtavascular"]]
    solid = [r for r in seg_cons2 if np.isfinite(r["texture"]) and r["texture"] > 3.0]
    subsolid = [r for r in seg_cons2 if np.isfinite(r["texture"]) and r["texture"] <= 3.0]

    fp_metrics: dict[str, Any] = {
        "seg_p999_vs_all_pos": compute_classification_metrics(
            y_true_all, y_score_seg_all, threshold=0.5
        ),
        "seg_p999_vs_consensus_2de4": compute_classification_metrics(
            y_true_cons2, y_score_seg_cons2, threshold=0.5
        ),
    }
    if y_score_cls_all:
        fp_metrics["cls_head_vs_all_pos"] = compute_classification_metrics(
            y_true_all, y_score_cls_all, threshold=0.5
        )
        fp_metrics["cls_head_vs_consensus_2de4"] = compute_classification_metrics(
            y_true_cons2, y_score_cls_cons2, threshold=0.5
        )

    return {
        "segmentation_consensus_2de4": {
            "global": _summarize_seg_records(seg_cons2),
            "isolated": _summarize_seg_records(isolated),
            "juxtavascular": _summarize_seg_records(juxta),
            "solid": _summarize_seg_records(solid),
            "subsolid": _summarize_seg_records(subsolid),
        },
        "segmentation_all_positives": _summarize_seg_records(seg_all_pos),
        "false_positive_reduction": fp_metrics,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Evaluación estratificada M1 vs. M2 (Hito 6.3).")
    parser.add_argument("--m1-ckpt", type=Path, required=True)
    parser.add_argument("--m2-ckpt", type=Path, required=True)
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--config", type=Path, default=root / "configs" / "train.yaml")
    parser.add_argument(
        "--output", type=Path, default=root / "models" / "eval_hito6_pilot_test.json"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    split_name: SplitName = args.split
    cfg = load_train_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    manifest_df = pd.read_csv(cfg.manifest_path)
    splits_dict = json.loads(cfg.splits_path.read_text(encoding="utf-8"))
    validate_splits(splits_dict, manifest_df)

    # Dataset compartido con todas las muestras del split (30 pos + 25 neg en test)
    shared_ds = LungNodulePatchDataset(
        manifest_df, splits_dict, split_name, "m2", cfg, augment=False
    )

    m1 = _load_model_from_ckpt(args.m1_ckpt, device)
    m2 = _load_model_from_ckpt(args.m2_ckpt, device)

    res_m1 = _evaluate_model_on_split(m1, shared_ds, cfg, device)
    res_m2 = _evaluate_model_on_split(m2, shared_ds, cfg, device)

    report = {
        "split": split_name,
        "seed": cfg.seed,
        "n_samples_evaluated": len(shared_ds),
        "m1_ckpt": str(args.m1_ckpt),
        "m2_ckpt": str(args.m2_ckpt),
        "m1": res_m1,
        "m2": res_m2,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"=== EVALUACION ESTRATIFICADA ({split_name.upper()}) ===")
    for name, res in (("M1", res_m1), ("M2", res_m2)):
        c2 = res["segmentation_consensus_2de4"]
        print(
            f"{name} | Global(n={c2['global']['n']}): "
            f"Dice={c2['global']['dice_mean']} (med={c2['global']['dice_median']}), "
            f"HD95={c2['global']['hd95_median_mm']} mm, empty={c2['global']['n_empty_preds']}"
        )
        print(
            f"   Aislados(n={c2['isolated']['n']}): Dice={c2['isolated']['dice_mean']} | "
            f"Yuxta(n={c2['juxtavascular']['n']}): Dice={c2['juxtavascular']['dice_mean']} | "
            f"Solidos(n={c2['solid']['n']}): Dice={c2['solid']['dice_mean']} | "
            f"Subsolidos(n={c2['subsolid']['n']}): Dice={c2['subsolid']['dice_mean']}"
        )
        allp = res["segmentation_all_positives"]
        print(
            f"   AllPos(n={allp['n']}): Dice={allp['dice_mean']} (med={allp['dice_median']}), "
            f"HD95={allp['hd95_median_mm']} mm, empty={allp['n_empty_preds']}"
        )
        fp = res["false_positive_reduction"]
        for k, v in fp.items():
            auc_str = f"{v['roc_auc']:.4f}" if v["roc_auc"] is not None else "None"
            print(
                f"   FP[{k}]: AUC={auc_str}, F1={v['f1']:.4f}, "
                f"Sens={v['sensitivity']:.4f}, Spec={v['specificity']:.4f}"
            )
    print(f"\nReporte guardado en: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
