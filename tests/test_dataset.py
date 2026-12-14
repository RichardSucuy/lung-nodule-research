"""Pruebas unitarias en CPU para `lung_nodule.dataset` (Sub-hito 6.1)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch

from lung_nodule.dataset import (
    AugmentationConfig,
    LungNodulePatchDataset,
    TrainConfig,
    apply_synchronized_3d_augmentation,
    encode_anatomy_onehot,
    load_train_config,
    normalize_ct_hu,
)


def test_load_train_config_from_yaml() -> None:
    """Verifica la carga completa de configs/train.yaml."""
    cfg_path = Path(__file__).resolve().parent.parent / "configs" / "train.yaml"
    cfg = load_train_config(cfg_path)

    assert cfg.seed == 42
    assert cfg.ct_window_hu == (-1000.0, 400.0)
    assert cfg.anatomy_num_classes == 4
    assert cfg.augmentation.enable_flips is True
    assert cfg.augmentation.enable_rot90 is True
    assert cfg.training.batch_size == 4
    assert cfg.training.num_workers == 0
    assert cfg.training.epochs == 60
    assert cfg.training.amp is True
    assert cfg.training.mc_samples == 20


def test_normalize_ct_hu_range_and_dtype() -> None:
    """Verifica recorte en [-1000, 400] HU y escalado exacto a [0.0, 1.0] en float32."""
    raw = np.array([-1500.0, -1000.0, -300.0, 400.0, 1200.0], dtype=np.float32)
    norm = normalize_ct_hu(raw, hu_min=-1000.0, hu_max=400.0)

    assert norm.dtype == np.float32
    assert np.all(np.isfinite(norm))
    assert float(norm.min()) == 0.0
    assert float(norm.max()) == 1.0
    assert norm[2] == pytest.approx(0.5)


def test_encode_anatomy_onehot_exact_channels_and_validation() -> None:
    """Valida shape (4,64,64,64), correspondencia exacta 1..4, fondo 0 y error ante etiqueta 5."""
    anat = np.zeros((64, 64, 64), dtype=np.uint8)
    anat[1, 2, 3] = 1  # arteries -> canal 0
    anat[4, 5, 6] = 2  # veins -> canal 1
    anat[7, 8, 9] = 3  # airways -> canal 2
    anat[10, 11, 12] = 4  # airways_wall -> canal 3

    oh = encode_anatomy_onehot(anat)
    assert oh.shape == (4, 64, 64, 64)
    assert oh.dtype == np.float32
    assert oh[:, 0, 0, 0].sum() == 0.0  # fondo = 0 en los 4 canales
    assert oh[0, 1, 2, 3] == 1.0 and oh[:, 1, 2, 3].sum() == 1.0
    assert oh[1, 4, 5, 6] == 1.0 and oh[:, 4, 5, 6].sum() == 1.0
    assert oh[2, 7, 8, 9] == 1.0 and oh[:, 7, 8, 9].sum() == 1.0
    assert oh[3, 10, 11, 12] == 1.0 and oh[:, 10, 11, 12].sum() == 1.0

    bad = anat.copy()
    bad[0, 0, 0] = 5
    with pytest.raises(ValueError, match="fuera de"):
        encode_anatomy_onehot(bad)


def test_apply_synchronized_3d_augmentation_keeps_voxel_alignment() -> None:
    """Tras flip y rot90 forzados, el vóxel marcado se mueve exactamente a la misma coordenada."""
    img = torch.zeros((5, 64, 64, 64), dtype=torch.float32)
    msk = torch.zeros((1, 64, 64, 64), dtype=torch.float32)

    # Marcar un único punto asimétrico (z=10, y=15, x=22) en CT (canal 0), arteria (canal 1) y mask
    img[0, 10, 15, 22] = 1.0
    img[1, 10, 15, 22] = 1.0
    msk[0, 10, 15, 22] = 1.0

    rng = np.random.default_rng(123)
    aug_cfg = AugmentationConfig(enable_flips=True, enable_rot90=True, p_flip=1.0, p_rot90=1.0)
    aug_img, aug_msk = apply_synchronized_3d_augmentation(img, msk, rng=rng, aug_config=aug_cfg)

    pos_ct = tuple(int(v) for v in torch.nonzero(aug_img[0] > 0.5)[0].tolist())
    pos_art = tuple(int(v) for v in torch.nonzero(aug_img[1] > 0.5)[0].tolist())
    pos_msk = tuple(int(v) for v in torch.nonzero(aug_msk[0] > 0.5)[0].tolist())

    assert pos_ct == pos_art == pos_msk
    assert pos_ct != (10, 15, 22)


def _create_synthetic_dataset_files(tmp_path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Crea muestras sintéticas en disco (consenso >=2/4, 1 lector y negativo) para M1 y M2."""
    rows: list[dict[str, Any]] = []
    specs = [
        ("PAT_TR_1", "nodule_01", "positive", 4, True, 5.0),
        ("PAT_TR_1", "nodule_02", "positive", 1, False, 2.5),
        ("PAT_TR_1", "non_nodule_01", "negative", 0, False, None),
        ("PAT_VA_1", "nodule_01", "positive", 3, False, 4.0),
        ("PAT_TE_1", "nodule_01", "positive", 4, True, 3.0),
    ]
    for pid, nid, stype, rcnt, juxta, tex in specs:
        sdir = tmp_path / pid / (f"negatives/{nid}" if stype == "negative" else nid)
        sdir.mkdir(parents=True, exist_ok=True)
        np.save(sdir / "ct_patch.npy", np.full((64, 64, 64), 0.3, dtype=np.float32))
        anat = np.zeros((64, 64, 64), dtype=np.uint8)
        anat[10:14, 10:14, 10:14] = 1
        np.save(sdir / "anatomy_patch.npy", anat)
        if stype == "positive":
            cons = np.zeros((64, 64, 64), dtype=np.uint8)
            soft = np.zeros((64, 64, 64), dtype=np.float32)
            soft[28:36, 28:36, 28:36] = 0.25 * rcnt
            if rcnt >= 2:
                cons[28:36, 28:36, 28:36] = 1
            np.save(sdir / "mask_consensus.npy", cons)
            np.save(sdir / "mask_soft.npy", soft)
        rows.append(
            {
                "patient_id": pid,
                "nodule_id": nid,
                "sample_type": stype,
                "reader_count": rcnt,
                "is_juxtavascular": juxta,
                "texture": tex,
                "output_dir": str(sdir),
            }
        )

    splits = {
        "patients": {"train": ["PAT_TR_1"], "val": ["PAT_VA_1"], "test": ["PAT_TE_1"]},
    }
    return pd.DataFrame(rows), splits


def test_dataset_modes_m1_m2_and_forbid_val_test_augment(tmp_path: Path) -> None:
    """Valida shapes M1/M2, exclusión reader_count==1 en M1 y ValueError en val/test augment."""
    df, splits = _create_synthetic_dataset_files(tmp_path)
    cfg = TrainConfig()

    ds_m1 = LungNodulePatchDataset(df, splits, "train", "m1", cfg, augment=True)
    ds_m2 = LungNodulePatchDataset(df, splits, "train", "m2", cfg, augment=True)

    # En train: PAT_TR_1 tiene 1 consenso >=2/4 + 1 de 1 lector + 1 negativo
    assert len(ds_m1) == 2  # excluye reader_count == 1, incluye negativo
    assert len(ds_m2) == 3  # incluye todos los positivos + negativo

    sample_m1 = ds_m1[0]
    sample_m2 = ds_m2[0]
    assert sample_m1["image"].shape == (1, 64, 64, 64)
    assert sample_m1["mask"].shape == (1, 64, 64, 64)
    assert sample_m1["image"].dtype == torch.float32
    assert sample_m2["image"].shape == (5, 64, 64, 64)
    assert sample_m2["mask"].shape == (1, 64, 64, 64)
    assert sample_m2["label"].dtype == torch.float32

    # Prohibido activar augment=True en val o test
    with pytest.raises(ValueError, match="Prohibido activar augment=True"):
        LungNodulePatchDataset(df, splits, "val", "m2", cfg, augment=True)
    with pytest.raises(ValueError, match="Prohibido activar augment=True"):
        LungNodulePatchDataset(df, splits, "test", "m1", cfg, augment=True)
