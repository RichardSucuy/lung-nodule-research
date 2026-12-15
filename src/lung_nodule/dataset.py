"""Dataset PyTorch 3D, normalización CT, codificación anatómica one-hot y aumentación."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import torch
import yaml
from numpy.typing import NDArray
from torch.utils.data import Dataset

ModelMode = Literal["m1", "m1_cls", "m2", "m2_late"]
SplitName = Literal["train", "val", "test"]

VALID_ANATOMY_LABELS: frozenset[int] = frozenset({0, 1, 2, 3, 4})


@dataclass(frozen=True)
class AugmentationConfig:
    """Parámetros de aumentación 3D sincronizada (solo en `train`)."""

    enable_flips: bool = True
    enable_rot90: bool = True
    p_flip: float = 0.5
    p_rot90: float = 0.5


@dataclass(frozen=True)
class TrainingHyperparams:
    """Hiperparámetros base de entrenamiento, evaluación e inferencia MC Dropout."""

    batch_size: int = 4
    num_workers: int = 0
    epochs: int = 60
    lr: float = 0.001
    weight_decay: float = 0.0001
    early_stopping_patience: int = 15
    seg_threshold: float = 0.5
    cls_score_mode_m1: str = "p999"
    amp: bool = True
    lambda_cls: float = 0.5
    dropout_p: float = 0.2
    mc_samples: int = 20


@dataclass(frozen=True)
class TrainConfig:
    """Configuración completa cargada desde `configs/train.yaml`."""

    seed: int = 42
    manifest_path: Path = Path("data/processed/manifest.csv")
    splits_path: Path = Path("data/processed/splits.json")
    output_dir: Path = Path("models")
    ct_window_hu: tuple[float, float] = (-1000.0, 400.0)
    anatomy_num_classes: int = 4
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)
    training: TrainingHyperparams = field(default_factory=TrainingHyperparams)


def load_train_config(config_path: Path) -> TrainConfig:
    """Carga y valida `configs/train.yaml`."""
    if not config_path.exists():
        raise FileNotFoundError(f"No existe el archivo de configuración: {config_path}")

    with config_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    if not isinstance(data, dict):
        raise ValueError(f"El archivo {config_path} debe ser un mapeo YAML válido.")

    window_raw = data.get("ct_window_hu", [-1000.0, 400.0])
    if not isinstance(window_raw, list) or len(window_raw) != 2:
        raise ValueError(f"ct_window_hu debe tener 2 elementos [hu_min, hu_max]: {window_raw}")
    hu_min, hu_max = float(window_raw[0]), float(window_raw[1])
    if not np.isfinite(hu_min) or not np.isfinite(hu_max) or hu_max <= hu_min:
        raise ValueError(f"ct_window_hu inválido: [{hu_min}, {hu_max}]")

    anatomy_num_classes = int(data.get("anatomy_num_classes", 4))
    if anatomy_num_classes != 4:
        raise ValueError(
            f"anatomy_num_classes debe ser 4 (arteries, veins, airways, wall), "
            f"recibido: {anatomy_num_classes}"
        )

    aug_raw = data.get("augmentation", {})
    if not isinstance(aug_raw, dict):
        raise ValueError("La sección 'augmentation' debe ser un mapeo YAML.")
    p_flip = float(aug_raw.get("p_flip", 0.5))
    p_rot90 = float(aug_raw.get("p_rot90", 0.5))
    if not (0.0 <= p_flip <= 1.0) or not (0.0 <= p_rot90 <= 1.0):
        raise ValueError(f"Probabilidades de aumentación fuera de [0, 1]: {p_flip}, {p_rot90}")

    aug_cfg = AugmentationConfig(
        enable_flips=bool(aug_raw.get("enable_flips", True)),
        enable_rot90=bool(aug_raw.get("enable_rot90", True)),
        p_flip=p_flip,
        p_rot90=p_rot90,
    )

    tr_raw = data.get("training", {})
    if not isinstance(tr_raw, dict):
        raise ValueError("La sección 'training' debe ser un mapeo YAML.")
    tr_cfg = TrainingHyperparams(
        batch_size=int(tr_raw.get("batch_size", 4)),
        num_workers=int(tr_raw.get("num_workers", 0)),
        epochs=int(tr_raw.get("epochs", 60)),
        lr=float(tr_raw.get("lr", 0.001)),
        weight_decay=float(tr_raw.get("weight_decay", 0.0001)),
        early_stopping_patience=int(tr_raw.get("early_stopping_patience", 15)),
        seg_threshold=float(tr_raw.get("seg_threshold", 0.5)),
        cls_score_mode_m1=str(tr_raw.get("cls_score_mode_m1", "p999")),
        amp=bool(tr_raw.get("amp", True)),
        lambda_cls=float(tr_raw.get("lambda_cls", 0.5)),
        dropout_p=float(tr_raw.get("dropout_p", 0.2)),
        mc_samples=int(tr_raw.get("mc_samples", 20)),
    )
    if tr_cfg.batch_size <= 0 or tr_cfg.epochs <= 0 or tr_cfg.lr <= 0.0:
        raise ValueError(f"Hiperparámetros de entrenamiento inválidos: {tr_cfg}")
    if not (0.0 <= tr_cfg.dropout_p < 1.0) or tr_cfg.mc_samples <= 0:
        raise ValueError(f"Parámetros de MC Dropout inválidos: {tr_cfg}")

    return TrainConfig(
        seed=int(data.get("seed", 42)),
        manifest_path=Path(str(data.get("manifest_path", "data/processed/manifest.csv"))),
        splits_path=Path(str(data.get("splits_path", "data/processed/splits.json"))),
        output_dir=Path(str(data.get("output_dir", "models"))),
        ct_window_hu=(hu_min, hu_max),
        anatomy_num_classes=anatomy_num_classes,
        augmentation=aug_cfg,
        training=tr_cfg,
    )


def normalize_ct_hu(
    ct_array: NDArray[Any],
    hu_min: float = -1000.0,
    hu_max: float = 400.0,
) -> NDArray[np.float32]:
    """Recorta intensidades HU a `[hu_min, hu_max]` y escala linealmente a `[0.0, 1.0]`."""
    if not np.isfinite(hu_min) or not np.isfinite(hu_max) or hu_max <= hu_min:
        raise ValueError(f"Rango HU inválido: hu_min={hu_min}, hu_max={hu_max}")
    arr = np.asarray(ct_array, dtype=np.float32)
    if not np.all(np.isfinite(arr)):
        raise ValueError("ct_array contiene valores NaN o Inf.")
    clipped = np.clip(arr, float(hu_min), float(hu_max))
    scaled = (clipped - float(hu_min)) / float(hu_max - hu_min)
    return np.asarray(scaled, dtype=np.float32)


def encode_anatomy_onehot(anatomy_array: NDArray[Any]) -> NDArray[np.float32]:
    """Codifica un cubo anatómico `uint8` (`0..4`) en 4 canales binarios `(4, Z, Y, X)`.

    Canal 0 = `lung_arteries` (1), canal 1 = `lung_veins` (2),
    canal 2 = `lung_airways` (3), canal 3 = `lung_airways_wall` (4).
    El fondo (`0`) queda codificado como ceros en los 4 canales.
    """
    if anatomy_array.ndim != 3:
        raise ValueError(
            f"anatomy_array debe ser 3D (Z, Y, X), recibido shape: {anatomy_array.shape}"
        )
    arr_u8 = np.asarray(anatomy_array)
    unique_labels = {int(v) for v in np.unique(arr_u8).tolist()}
    if not unique_labels.issubset(VALID_ANATOMY_LABELS):
        raise ValueError(
            f"anatomy_array contiene etiquetas fuera de {{0..4}}: {sorted(unique_labels)}"
        )

    onehot = np.stack(
        [
            (arr_u8 == 1).astype(np.float32),
            (arr_u8 == 2).astype(np.float32),
            (arr_u8 == 3).astype(np.float32),
            (arr_u8 == 4).astype(np.float32),
        ],
        axis=0,
    )
    return np.asarray(onehot, dtype=np.float32)


def apply_synchronized_3d_augmentation(
    image_tensor: torch.Tensor,
    mask_tensor: torch.Tensor,
    rng: np.random.Generator,
    aug_config: AugmentationConfig | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Aplica flips 3D `(Z, Y, X)` y rotaciones de 90° en el plano axial `(Y, X)` sincronizadas.

    Espera tensores con convención `(C, Z, Y, X)`.
    """
    if image_tensor.ndim != 4 or mask_tensor.ndim != 4:
        raise ValueError(
            "image_tensor y mask_tensor deben tener shape (C, Z, Y, X); "
            f"recibidos {tuple(image_tensor.shape)} y {tuple(mask_tensor.shape)}."
        )
    if image_tensor.shape[1:] != mask_tensor.shape[1:]:
        raise ValueError(
            "Shapes espaciales incompatibles entre imagen y máscara: "
            f"{tuple(image_tensor.shape[1:])} vs {tuple(mask_tensor.shape[1:])}."
        )

    cfg = aug_config if aug_config is not None else AugmentationConfig()
    img = image_tensor
    msk = mask_tensor

    if cfg.enable_flips:
        flip_dims: list[int] = []
        for dim in (1, 2, 3):  # Z=1, Y=2, X=3
            if float(rng.random()) < cfg.p_flip:
                flip_dims.append(dim)
        if flip_dims:
            img = torch.flip(img, dims=flip_dims)
            msk = torch.flip(msk, dims=flip_dims)

    if cfg.enable_rot90 and float(rng.random()) < cfg.p_rot90:
        k = int(rng.integers(1, 4))  # 90°, 180° o 270° en plano axial (Y=2, X=3)
        img = torch.rot90(img, k=k, dims=(2, 3))
        msk = torch.rot90(msk, k=k, dims=(2, 3))

    return img.contiguous(), msk.contiguous()


def _parse_bool(val: Any) -> bool:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return False
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    return str(val).strip().lower() in {"true", "1", "yes"}


def _parse_optional_float(val: Any) -> float:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return float("nan")
    if isinstance(val, str) and not val.strip():
        return float("nan")
    try:
        out = float(val)
    except (TypeError, ValueError):
        return float("nan")
    return out


class LungNodulePatchDataset(Dataset[dict[str, Any]]):
    """Dataset PyTorch 3D para ablación justa M1 (1 canal) vs. M2 (5 canales)."""

    def __init__(
        self,
        manifest_df: pd.DataFrame,
        splits_dict: Mapping[str, Any],
        split_name: SplitName,
        mode: ModelMode,
        config: TrainConfig,
        augment: bool = False,
        seed: int | None = None,
    ) -> None:
        if split_name not in ("train", "val", "test"):
            raise ValueError(f"split_name inválido: '{split_name}'. Use 'train', 'val' o 'test'.")
        if mode not in ("m1", "m1_cls", "m2", "m2_late"):
            raise ValueError(f"mode inválido: '{mode}'. Use 'm1', 'm1_cls', 'm2' o 'm2_late'.")
        if split_name in ("val", "test") and augment:
            raise ValueError(
                f"Prohibido activar augment=True en split '{split_name}' (solo permitido en train)."
            )

        patients_block = splits_dict.get("patients")
        if not isinstance(patients_block, Mapping) or split_name not in patients_block:
            raise ValueError(f"splits_dict no contiene la lista de pacientes para '{split_name}'.")

        split_patients = {str(pid).strip() for pid in patients_block[split_name]}
        subset = manifest_df[manifest_df["patient_id"].astype(str).isin(split_patients)].copy()

        if mode == "m1":
            # M1 entrena/evalúa con positivos consenso >= 2/4 (excluye reader_count==1) + negativos
            is_neg = subset["sample_type"].astype(str).str.lower() == "negative"
            is_cons2 = (subset["sample_type"].astype(str).str.lower() == "positive") & (
                subset["reader_count"].astype(int) >= 2
            )
            subset = subset[is_cons2 | is_neg].copy()

        subset = subset.sort_values(
            by=["patient_id", "sample_type", "nodule_id"], ascending=[True, False, True]
        ).reset_index(drop=True)

        self.split_name: SplitName = split_name
        self.mode: ModelMode = mode
        self.config: TrainConfig = config
        self.augment: bool = augment
        self.records: list[dict[str, Any]] = subset.to_dict(orient="records")
        self._rng = np.random.default_rng(config.seed if seed is None else seed)

    def __len__(self) -> int:
        return len(self.records)

    def _load_normalized_ct(self, sample_dir: Path) -> NDArray[np.float32]:
        hu_min, hu_max = self.config.ct_window_hu
        hu_path = sample_dir / "image_patch_hu.npy"
        if hu_path.exists():
            return normalize_ct_hu(np.load(hu_path), hu_min=hu_min, hu_max=hu_max)

        ct_path = sample_dir / "ct_patch.npy"
        if not ct_path.exists():
            ct_path = sample_dir / "image_patch.npy"
        ct_arr = np.load(ct_path).astype(np.float32)
        if not np.all(np.isfinite(ct_arr)):
            raise ValueError(f"CT patch contiene NaN/Inf: {ct_path}")

        # Si ya está pre-normalizado en [0, 1], conservar; si está en HU, normalizar
        if float(ct_arr.min()) < 0.0 or float(ct_arr.max()) > 1.0:
            return normalize_ct_hu(ct_arr, hu_min=hu_min, hu_max=hu_max)
        return np.asarray(np.clip(ct_arr, 0.0, 1.0), dtype=np.float32)

    def _load_target_mask(self, sample_dir: Path, is_positive: bool) -> NDArray[np.float32]:
        if not is_positive:
            return np.zeros((64, 64, 64), dtype=np.float32)

        if self.mode == "m1":
            mask_path = sample_dir / "mask_consensus.npy"
            if not mask_path.exists():
                mask_path = sample_dir / "mask_consensus_2de4.npy"
            raw = np.load(mask_path)
            return np.asarray((raw > 0).astype(np.float32), dtype=np.float32)

        soft_path = sample_dir / "mask_soft.npy"
        soft = np.load(soft_path).astype(np.float32)
        if not np.all(np.isfinite(soft)):
            raise ValueError(f"mask_soft contiene NaN/Inf: {soft_path}")
        return np.asarray(np.clip(soft, 0.0, 1.0), dtype=np.float32)

    def __getitem__(self, index: int) -> dict[str, Any]:
        rec = self.records[index]
        sample_dir = Path(str(rec["output_dir"]))
        patient_id = str(rec["patient_id"])
        nodule_id = str(rec["nodule_id"])
        is_positive = str(rec.get("sample_type", "positive")).strip().lower() == "positive"

        ct_norm = self._load_normalized_ct(sample_dir)
        if ct_norm.shape != (64, 64, 64):
            raise ValueError(f"Shape CT inesperado en {sample_dir}: {ct_norm.shape}")

        if self.mode in ("m1", "m1_cls"):
            image_np = ct_norm[np.newaxis, ...]  # (1, 64, 64, 64)
        else:
            anat_arr = np.load(sample_dir / "anatomy_patch.npy")
            anat_onehot = encode_anatomy_onehot(anat_arr)  # (4, 64, 64, 64)
            image_np = np.concatenate([ct_norm[np.newaxis, ...], anat_onehot], axis=0)

        mask_np = self._load_target_mask(sample_dir, is_positive=is_positive)[np.newaxis, ...]

        image_t = torch.from_numpy(image_np.astype(np.float32, copy=False))
        mask_t = torch.from_numpy(mask_np.astype(np.float32, copy=False))

        if self.augment:
            image_t, mask_t = apply_synchronized_3d_augmentation(
                image_t, mask_t, rng=self._rng, aug_config=self.config.augmentation
            )

        return {
            "image": image_t,
            "mask": mask_t,
            "label": torch.tensor(1.0 if is_positive else 0.0, dtype=torch.float32),
            "sample_id": f"{patient_id}/{nodule_id}",
            "patient_id": patient_id,
            "is_juxtavascular": _parse_bool(rec.get("is_juxtavascular")),
            "texture": _parse_optional_float(rec.get("texture")),
            "reader_count": int(rec.get("reader_count", 0)),
        }
