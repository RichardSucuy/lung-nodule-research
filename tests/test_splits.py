"""Pruebas unitarias en CPU para splits estratificados por paciente (`lung_nodule.splits`)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from lung_nodule.splits import (
    SplitsConfig,
    generate_patient_splits,
    load_splits_config,
    save_splits_json,
    validate_splits,
)


def _make_synthetic_manifest(n_patients: int = 50) -> pd.DataFrame:
    """Crea un manifiesto sintético de 50 pacientes con positivos, negativos y atributos XML."""
    rows: list[dict[str, Any]] = []
    for i in range(1, n_patients + 1):
        pid = f"LIDC-IDRI-{i:04d}"
        # Mitad con carga baja (1-2 nódulos), mitad con carga alta (3-4 nódulos)
        n_pos = 1 + (i % 4)
        has_juxta = (i % 3) == 0
        for j in range(1, n_pos + 1):
            rows.append(
                {
                    "patient_id": pid,
                    "nodule_id": f"nodule_{j:02d}",
                    "sample_type": "positive",
                    "reader_count": 4 if j == 1 else (2 if j == 2 else 1),
                    "is_juxtavascular": bool(has_juxta and j == 1),
                    "vessel_shell_contact_frac": 0.08 if (has_juxta and j == 1) else 0.01,
                    "texture": 2.5 if (i % 5 == 0 and j == 1) else 5.0,
                }
            )
        # 2 parches negativos por paciente
        for k in range(1, 3):
            rows.append(
                {
                    "patient_id": pid,
                    "nodule_id": f"non_nodule_{k:02d}",
                    "sample_type": "negative",
                    "reader_count": 0,
                    "is_juxtavascular": False,
                    "vessel_shell_contact_frac": 0.0,
                    "texture": None,
                }
            )
    return pd.DataFrame(rows)


def test_load_splits_config_and_ratio_validation(tmp_path: Path) -> None:
    """Valida carga desde configs/preprocess.yaml y rechazo de ratios inválidos."""
    cfg_path = Path(__file__).resolve().parent.parent / "configs" / "preprocess.yaml"
    cfg = load_splits_config(cfg_path)
    assert cfg.seed == 42
    assert cfg.train_ratio == pytest.approx(0.70)
    assert cfg.val_ratio == pytest.approx(0.15)
    assert cfg.test_ratio == pytest.approx(0.15)
    assert cfg.output_path == Path("data/processed/splits.json")

    bad_yaml = tmp_path / "bad_splits.yaml"
    bad_yaml.write_text(
        "splits:\n  seed: 42\n  ratios:\n    train: 0.70\n    val: 0.20\n    test: 0.20\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="sumar 1.0"):
        load_splits_config(bad_yaml)


def test_splits_determinism_zero_leakage_and_summary(tmp_path: Path) -> None:
    """Dos corridas con seed=42 son idénticas, sin fuga y con cobertura y proporciones 70/15/15."""
    df = _make_synthetic_manifest(n_patients=50)
    cfg = SplitsConfig(seed=42, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15)

    splits_a = generate_patient_splits(df, cfg)
    splits_b = generate_patient_splits(df, cfg)
    assert splits_a == splits_b

    # Proporciones aproximadas 70/15/15 para N=50 -> 34/8/8
    assert splits_a["summary"]["train"]["n_patients"] == 34
    assert splits_a["summary"]["val"]["n_patients"] == 8
    assert splits_a["summary"]["test"]["n_patients"] == 8

    # Suma exacta de métricas entre los 3 splits
    total_pos = sum(splits_a["summary"][s]["n_positive_nodules"] for s in ("train", "val", "test"))
    total_neg = sum(splits_a["summary"][s]["n_negative_patches"] for s in ("train", "val", "test"))
    total_sub = sum(splits_a["summary"][s]["n_subsolid"] for s in ("train", "val", "test"))
    assert total_pos == int((df["sample_type"] == "positive").sum())
    assert total_neg == int((df["sample_type"] == "negative").sum())
    assert total_sub == 10  # i % 5 == 0 para 1..50

    out_json = save_splits_json(splits_a, tmp_path / "splits.json", manifest_df=df)
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded == splits_a


def test_validate_splits_detects_leakage_and_missing_patients() -> None:
    """Inyectar un paciente compartido u omitir un paciente debe lanzar ValueError."""
    df = _make_synthetic_manifest(n_patients=20)
    cfg = SplitsConfig(seed=42)
    splits = generate_patient_splits(df, cfg)

    # 1. Prueba negativa anti-fuga: duplicar paciente de train dentro de test
    leaked = copy.deepcopy(splits)
    leaked["patients"]["test"].append(leaked["patients"]["train"][0])
    with pytest.raises(ValueError, match="Fuga de datos"):
        validate_splits(leaked, df)

    # 2. Prueba negativa de cobertura: omitir un paciente del manifest
    incomplete = copy.deepcopy(splits)
    incomplete["patients"]["train"].pop()
    with pytest.raises(ValueError, match="Cobertura inexacta"):
        validate_splits(incomplete, df)


def test_rare_stratum_fallback_does_not_fail() -> None:
    """Un estrato raro con solo 1 paciente aplica fallback determinista sin fallar."""
    rows: list[dict[str, Any]] = []
    for i in range(1, 16):
        pid = f"PAT-{i:03d}"
        # Solo el paciente 1 es yuxtavascular con carga alta (>=3 nódulos) -> estrato de tamaño 1
        n_pos = 3 if i == 1 else 1
        for j in range(1, n_pos + 1):
            rows.append(
                {
                    "patient_id": pid,
                    "nodule_id": f"nodule_{j:02d}",
                    "sample_type": "positive",
                    "reader_count": 4,
                    "is_juxtavascular": (i == 1),
                    "texture": 5.0,
                }
            )
    df_rare = pd.DataFrame(rows)
    splits = generate_patient_splits(df_rare, SplitsConfig(seed=42))
    validate_splits(splits, df_rare)
    assert "fallback" in splits["stratification"]
    assert sum(splits["summary"][s]["n_patients"] for s in ("train", "val", "test")) == 15


def test_subsolid_presence_guaranteed_in_all_splits() -> None:
    """Con pocos pacientes subsólidos (8 de 50), train, val y test reciben cada uno >= 1."""
    rows: list[dict[str, Any]] = []
    subsolid_ids = {2, 7, 13, 19, 24, 31, 38, 45}  # Exactamente 8 pacientes subsólidos de 50
    for i in range(1, 51):
        pid = f"LIDC-IDRI-{i:04d}"
        n_pos = 3 if (i % 4 == 0) else 1
        for j in range(1, n_pos + 1):
            rows.append(
                {
                    "patient_id": pid,
                    "nodule_id": f"nodule_{j:02d}",
                    "sample_type": "positive",
                    "reader_count": 4,
                    "is_juxtavascular": bool(i % 3 == 0 and j == 1),
                    "texture": 2.0 if (i in subsolid_ids and j == 1) else 5.0,
                }
            )
    df = pd.DataFrame(rows)
    splits = generate_patient_splits(df, SplitsConfig(seed=42))
    validate_splits(splits, df)

    assert splits["summary"]["train"]["n_patients"] == 34
    assert splits["summary"]["val"]["n_patients"] == 8
    assert splits["summary"]["test"]["n_patients"] == 8
    for sp in ("train", "val", "test"):
        assert splits["summary"][sp]["n_subsolid"] >= 1
        assert splits["summary"][sp]["n_juxtavascular"] >= 1
