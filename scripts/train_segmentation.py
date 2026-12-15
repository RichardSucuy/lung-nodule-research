"""Entrenamiento reproducible en PyTorch + AMP para M1 (Baseline) y M2 (Propuesto)."""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from lung_nodule.dataset import LungNodulePatchDataset, ModelMode, TrainConfig, load_train_config
from lung_nodule.losses import compute_m1_loss, compute_m2_loss
from lung_nodule.metrics import (
    compute_classification_metrics,
    compute_dice_3d,
    compute_segmentation_cls_score,
)
from lung_nodule.models import DEFAULT_CHANNELS, LungNoduleUNet3D, count_trainable_parameters
from lung_nodule.splits import validate_splits


def _seed_everything(seed: int) -> None:
    """Fija semillas deterministas en random, numpy y torch/CUDA."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _evaluate_val(
    model: LungNoduleUNet3D,
    val_loader: DataLoader[dict[str, Any]],
    mode: ModelMode,
    cfg: TrainConfig,
    device: torch.device,
    use_amp: bool,
) -> dict[str, float]:
    """Evalúa val_loss, val_dice_consensus (reader_count >= 2) y val_auc."""
    model.eval()
    total_loss = 0.0
    n_batches = 0
    dice_scores: list[float] = []
    y_true: list[int] = []
    y_score: list[float] = []

    with torch.no_grad():
        for batch in val_loader:
            images = batch["image"].to(device, non_blocking=True)
            masks = batch["mask"].to(device, non_blocking=True)
            labels = batch["label"].to(device, non_blocking=True)
            reader_counts = batch["reader_count"]

            with torch.amp.autocast("cuda", enabled=use_amp):
                out = model(images)
                if mode == "m1":
                    loss_obj = compute_m1_loss(out.seg_logits, masks, labels)
                else:
                    assert out.cls_logits is not None
                    loss_obj = compute_m2_loss(
                        out.seg_logits,
                        out.cls_logits,
                        masks,
                        labels,
                        lambda_cls=cfg.training.lambda_cls,
                    )

            total_loss += float(loss_obj.total.item())
            n_batches += 1

            seg_probs = torch.sigmoid(out.seg_logits.float()).cpu().numpy()
            masks_np = masks.float().cpu().numpy()
            labels_np = labels.float().cpu().numpy()
            cls_probs = (
                torch.sigmoid(out.cls_logits.float()).cpu().numpy()
                if out.cls_logits is not None
                else None
            )

            for i in range(seg_probs.shape[0]):
                is_pos = int(labels_np[i] > 0.5)
                rc = int(reader_counts[i])
                prob_3d = seg_probs[i, 0]

                if is_pos == 1 and rc >= 2:
                    pred_bin = (prob_3d >= cfg.training.seg_threshold).astype(np.uint8)
                    # En M1 mask es binario {0,1}; en M2 mask_soft >= 0.5 <=> votos >= 2/4
                    target_bin = (masks_np[i, 0] >= 0.5).astype(np.uint8)
                    dice_scores.append(compute_dice_3d(pred_bin, target_bin))

                y_true.append(is_pos)
                if mode in ("m1_cls", "m2", "m2_late") and cls_probs is not None:
                    y_score.append(float(cls_probs[i]))
                else:
                    y_score.append(
                        compute_segmentation_cls_score(
                            prob_3d, mode=cfg.training.cls_score_mode_m1
                        )
                    )

    cls_res = compute_classification_metrics(y_true, y_score, threshold=0.5)
    auc_val = float(cls_res["roc_auc"]) if cls_res["roc_auc"] is not None else 0.0
    mean_dice = float(np.mean(dice_scores)) if dice_scores else 0.0
    return {
        "val_loss": total_loss / max(1, n_batches),
        "val_dice_consensus": mean_dice,
        "val_auc": auc_val,
    }


def _save_resolved_config(
    cfg: TrainConfig,
    mode: ModelMode,
    exp_name: str,
    epochs_run: int,
    out_path: Path,
) -> None:
    """Guarda la configuración exacta resuelta para reproducibilidad."""
    raw = asdict(cfg)
    raw["manifest_path"] = str(cfg.manifest_path)
    raw["splits_path"] = str(cfg.splits_path)
    raw["output_dir"] = str(cfg.output_dir)
    raw["ct_window_hu"] = list(cfg.ct_window_hu)
    raw["resolved_run"] = {
        "mode": mode,
        "exp_name": exp_name,
        "epochs": epochs_run,
        "channels": list(DEFAULT_CHANNELS),
    }
    with out_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(raw, f, sort_keys=False, allow_unicode=True)


def build_arg_parser() -> argparse.ArgumentParser:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Entrenamiento reproducible de M1 y M2 (Hito 6).")
    parser.add_argument("--mode", choices=["m1", "m1_cls", "m2", "m2_late"], required=True)
    parser.add_argument("--config", type=Path, default=root / "configs" / "train.yaml")
    parser.add_argument("--exp-name", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    mode: ModelMode = args.mode
    cfg = load_train_config(args.config)
    epochs = int(args.epochs) if args.epochs is not None else cfg.training.epochs

    _seed_everything(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(cfg.training.amp and device.type == "cuda")

    manifest_df = pd.read_csv(cfg.manifest_path)
    splits_dict = json.loads(cfg.splits_path.read_text(encoding="utf-8"))
    validate_splits(splits_dict, manifest_df)

    train_ds = LungNodulePatchDataset(
        manifest_df, splits_dict, "train", mode, cfg, augment=True, seed=cfg.seed
    )
    val_ds = LungNodulePatchDataset(
        manifest_df, splits_dict, "val", mode, cfg, augment=False, seed=cfg.seed
    )

    gen = torch.Generator().manual_seed(cfg.seed)
    train_loader: DataLoader[dict[str, Any]] = DataLoader(
        train_ds,
        batch_size=cfg.training.batch_size,
        shuffle=True,
        num_workers=cfg.training.num_workers,
        pin_memory=(device.type == "cuda"),
        generator=gen,
    )
    val_loader: DataLoader[dict[str, Any]] = DataLoader(
        val_ds,
        batch_size=cfg.training.batch_size,
        shuffle=False,
        num_workers=cfg.training.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    dropout_p = 0.0 if mode == "m1" else cfg.training.dropout_p
    model = LungNoduleUNet3D(mode=mode, channels=DEFAULT_CHANNELS, dropout_p=dropout_p).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.training.lr, weight_decay=cfg.training.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    exp_dir = cfg.output_dir / args.exp_name
    exp_dir.mkdir(parents=True, exist_ok=True)
    _save_resolved_config(cfg, mode, args.exp_name, epochs, exp_dir / "config_resolved.yaml")

    print(
        f"[{args.exp_name}] mode={mode} | device={device} | amp={use_amp} | "
        f"params={count_trainable_parameters(model):,} | train={len(train_ds)} | val={len(val_ds)}"
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    best_val_dice = -1.0
    best_epoch = 0
    best_val_auc = 0.0
    epochs_no_improve = 0
    history_rows: list[dict[str, Any]] = []
    t_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        tr_dice_loss = 0.0
        tr_bce_loss = 0.0
        tr_cls_loss = 0.0
        n_tr_batches = 0

        for batch in train_loader:
            images = batch["image"].to(device, non_blocking=True)
            masks = batch["mask"].to(device, non_blocking=True)
            labels = batch["label"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                out = model(images)
                if mode == "m1":
                    loss_obj = compute_m1_loss(out.seg_logits, masks, labels)
                else:
                    assert out.cls_logits is not None
                    loss_obj = compute_m2_loss(
                        out.seg_logits,
                        out.cls_logits,
                        masks,
                        labels,
                        lambda_cls=cfg.training.lambda_cls,
                    )

            scaler.scale(loss_obj.total).backward()
            scaler.step(optimizer)
            scaler.update()

            tr_loss += float(loss_obj.total.item())
            tr_dice_loss += float(loss_obj.soft_dice.item())
            tr_bce_loss += float(loss_obj.bce_voxel.item())
            tr_cls_loss += float(loss_obj.bce_cls.item())
            n_tr_batches += 1

        scheduler.step()
        val_metrics = _evaluate_val(model, val_loader, mode, cfg, device, use_amp)
        lr_now = float(optimizer.param_groups[0]["lr"])

        row = {
            "epoch": epoch,
            "lr": round(lr_now, 7),
            "train_loss": round(tr_loss / max(1, n_tr_batches), 5),
            "train_soft_dice_loss": round(tr_dice_loss / max(1, n_tr_batches), 5),
            "train_bce_loss": round(tr_bce_loss / max(1, n_tr_batches), 5),
            "train_cls_loss": round(tr_cls_loss / max(1, n_tr_batches), 5),
            "val_loss": round(val_metrics["val_loss"], 5),
            "val_dice_consensus": round(val_metrics["val_dice_consensus"], 5),
            "val_auc": round(val_metrics["val_auc"], 5),
        }
        history_rows.append(row)

        improved = val_metrics["val_dice_consensus"] > best_val_dice
        if improved:
            best_val_dice = val_metrics["val_dice_consensus"]
            best_val_auc = val_metrics["val_auc"]
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save(
                {
                    "mode": mode,
                    "epoch": epoch,
                    "channels": list(DEFAULT_CHANNELS),
                    "dropout_p": dropout_p,
                    "val_dice_consensus": best_val_dice,
                    "val_auc": best_val_auc,
                    "model_state_dict": model.state_dict(),
                },
                exp_dir / "best.pt",
            )
        else:
            epochs_no_improve += 1

        if epoch == 1 or epoch % 5 == 0 or improved or epoch == epochs:
            tag = " *BEST*" if improved else ""
            print(
                f"Epoch {epoch:02d}/{epochs} | tr_loss={row['train_loss']:.4f} | "
                f"val_loss={row['val_loss']:.4f} | val_dice={row['val_dice_consensus']:.4f} | "
                f"val_auc={row['val_auc']:.4f}{tag}"
            )

        if epochs_no_improve >= cfg.training.early_stopping_patience:
            print(
                f"Early stopping en época {epoch} "
                f"(sin mejora en {cfg.training.early_stopping_patience} épocas)."
            )
            break

    with (exp_dir / "history.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history_rows[0].keys()))
        writer.writeheader()
        writer.writerows(history_rows)

    elapsed_s = time.perf_counter() - t_start
    peak_vram = (
        torch.cuda.max_memory_allocated() / (1024.0**3) if device.type == "cuda" else 0.0
    )
    print(
        f"\n[{args.exp_name}] FIN | mejor época={best_epoch} | "
        f"best_val_dice={best_val_dice:.4f} | best_val_auc={best_val_auc:.4f} | "
        f"tiempo={elapsed_s:.1f}s | peak_vram={peak_vram:.3f} GB"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
