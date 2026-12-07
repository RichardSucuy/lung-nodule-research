"""Generación y validación estricta de splits estratificados por paciente (cero fuga)."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml


@dataclass(frozen=True)
class SplitsConfig:
    """Parámetros de partición por paciente (sección `splits` en preprocess.yaml)."""

    seed: int = 42
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    output_path: Path = Path("data/processed/splits.json")


def load_splits_config(config_path: Path) -> SplitsConfig:
    """Carga y valida la sección `splits` desde `configs/preprocess.yaml`."""
    if not config_path.exists():
        raise FileNotFoundError(f"No existe el archivo de configuración: {config_path}")

    with config_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    if not isinstance(data, dict) or "splits" not in data or not isinstance(data["splits"], dict):
        raise ValueError(f"El archivo {config_path} no contiene una sección 'splits' válida.")

    raw = data["splits"]
    ratios = raw.get("ratios")
    if not isinstance(ratios, dict):
        raise ValueError(f"splits.ratios debe ser un mapeo YAML en {config_path}.")

    for key in ("train", "val", "test"):
        if key not in ratios:
            raise ValueError(f"Falta la clave '{key}' en splits.ratios.")

    train_r = float(ratios["train"])
    val_r = float(ratios["val"])
    test_r = float(ratios["test"])

    if any(not np.isfinite(r) or r <= 0.0 for r in (train_r, val_r, test_r)):
        raise ValueError(
            f"Todos los ratios deben ser finitos y > 0: train={train_r}, val={val_r}, test={test_r}"
        )

    total = train_r + val_r + test_r
    if abs(total - 1.0) > 1e-6:
        raise ValueError(
            f"Los ratios train + val + test deben sumar 1.0 (tol 1e-6), obtenido: {total:.8f}"
        )

    return SplitsConfig(
        seed=int(raw.get("seed", 42)),
        train_ratio=train_r,
        val_ratio=val_r,
        test_ratio=test_r,
        output_path=Path(str(raw.get("output_path", "data/processed/splits.json"))),
    )


def _to_bool(val: Any) -> bool:
    """Convierte valores heterogéneos (bool, int, str, NaN) a booleano seguro."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return False
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, str):
        return val.strip().lower() in {"true", "1", "yes"}
    return bool(val)


def _to_float_or_none(val: Any) -> float | None:
    """Convierte un valor a float finito o retorna None si es nulo/NaN."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    if isinstance(val, str) and not val.strip():
        return None
    try:
        out = float(val)
    except (TypeError, ValueError):
        return None
    return out if np.isfinite(out) else None


def _is_positive_row(row: Mapping[str, Any]) -> bool:
    """Determina si una fila del manifiesto corresponde a un nódulo positivo."""
    if "sample_type" not in row or row["sample_type"] is None:
        return True
    raw = str(row["sample_type"]).strip().lower()
    if not raw or raw == "nan":
        return True
    return raw == "positive"


def _row_is_juxtavascular(row: Mapping[str, Any]) -> bool:
    """Determina si una fila positiva presenta contacto yuxtavascular."""
    if "is_juxtavascular" in row and row["is_juxtavascular"] is not None:
        raw = row["is_juxtavascular"]
        if not (isinstance(raw, float) and np.isnan(raw)) and str(raw).strip() != "":
            return _to_bool(raw)
    contact = _to_float_or_none(row.get("vessel_shell_contact_frac"))
    return bool(contact is not None and contact > 0.0)


def _row_reader_count(row: Mapping[str, Any]) -> int:
    """Lee el número de lectores desde `reader_count` o `n_readers`."""
    raw = row.get("reader_count", row.get("n_readers", 0))
    val = _to_float_or_none(raw)
    return int(val) if val is not None else 0


def _build_patient_strata(
    manifest_df: pd.DataFrame,
) -> tuple[dict[str, list[str]], str]:
    """Construye estratos de baja cardinalidad por paciente con fallback determinista."""
    records = manifest_df.to_dict(orient="records")
    by_patient: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        pid = str(rec["patient_id"]).strip()
        by_patient[pid].append(rec)

    patient_ids = sorted(by_patient.keys())
    features: dict[str, tuple[int, int]] = {}
    for pid in patient_ids:
        pos_rows = [r for r in by_patient[pid] if _is_positive_row(r)]
        high_load = 1 if len(pos_rows) >= 3 else 0
        has_juxta = 1 if any(_row_is_juxtavascular(r) for r in pos_rows) else 0
        features[pid] = (has_juxta, high_load)

    # Intento 1: 4 estratos (yuxtavascular × carga de nódulos)
    strata_4: dict[str, list[str]] = defaultdict(list)
    for pid in patient_ids:
        juxta, load = features[pid]
        strata_4[f"juxta{juxta}_load{load}"].append(pid)

    if all(len(members) >= 3 for members in strata_4.values()):
        return dict(sorted(strata_4.items())), "patient_level_juxtavascular_and_nodule_load"

    # Fallback 1: estratificación por carga de nódulos únicamente (2 estratos)
    strata_load: dict[str, list[str]] = defaultdict(list)
    for pid in patient_ids:
        _, load = features[pid]
        strata_load[f"load{load}"].append(pid)

    if all(len(members) >= 3 for members in strata_load.values()):
        return dict(sorted(strata_load.items())), "patient_level_nodule_load_fallback"

    # Fallback 2: absorber estratos con < 3 pacientes en el estrato más grande
    merged: dict[str, list[str]] = {k: list(v) for k, v in sorted(strata_4.items())}
    largest_key = max(sorted(merged.keys()), key=lambda k: len(merged[k]))
    for key in list(merged.keys()):
        if key != largest_key and len(merged[key]) < 3:
            merged[largest_key].extend(merged.pop(key))
    for key in merged:
        merged[key].sort()

    return dict(sorted(merged.items())), "patient_level_merged_rare_strata_fallback"


def _allocate_strata_to_splits(
    strata: Mapping[str, list[str]],
    config: SplitsConfig,
) -> tuple[list[str], list[str], list[str]]:
    """Asigna pacientes de cada estrato a train/val/test con semilla fija y cuotas exactas."""
    n_total = sum(len(v) for v in strata.values())
    if n_total < 3:
        raise ValueError(f"Se requieren al menos 3 pacientes únicos para 3 splits, hay {n_total}.")

    target_val = max(1, int(round(n_total * config.val_ratio)))
    target_test = max(1, int(round(n_total * config.test_ratio)))
    if target_val + target_test >= n_total:
        target_val = 1
        target_test = 1
    target_train = n_total - target_val - target_test

    rng = np.random.default_rng(config.seed)
    shuffled: dict[str, list[str]] = {}
    for key in sorted(strata.keys()):
        pids = list(strata[key])
        perm = rng.permutation(len(pids))
        shuffled[key] = [pids[int(i)] for i in perm]

    # Cuotas base (floor) + resto fraccional determinista para val y test por estrato
    keys = sorted(shuffled.keys())
    val_counts = {k: int(len(shuffled[k]) * config.val_ratio) for k in keys}
    test_counts = {k: int(len(shuffled[k]) * config.test_ratio) for k in keys}

    def _distribute_remainder(
        counts: dict[str, int],
        target_sum: int,
        ratio: float,
        other_counts: dict[str, int],
    ) -> None:
        deficit = target_sum - sum(counts.values())
        if deficit <= 0:
            return
        ranked = sorted(
            keys,
            key=lambda k: (-(len(shuffled[k]) * ratio - counts[k]), k),
        )
        for k in ranked:
            if deficit == 0:
                break
            # Garantizar que quede al menos 1 paciente para train en cada estrato si es posible
            if counts[k] + other_counts[k] + 1 <= len(shuffled[k]):
                counts[k] += 1
                deficit -= 1
        # Si aún falta (casos muy pequeños), asignar donde haya espacio libre
        for k in ranked:
            if deficit == 0:
                break
            if counts[k] + other_counts[k] < len(shuffled[k]):
                counts[k] += 1
                deficit -= 1

    _distribute_remainder(val_counts, target_val, config.val_ratio, test_counts)
    _distribute_remainder(test_counts, target_test, config.test_ratio, val_counts)

    train_pids: list[str] = []
    val_pids: list[str] = []
    test_pids: list[str] = []

    for k in keys:
        pids = shuffled[k]
        nv = val_counts[k]
        nt = test_counts[k]
        val_pids.extend(pids[:nv])
        test_pids.extend(pids[nv : nv + nt])
        train_pids.extend(pids[nv + nt :])

    assert len(train_pids) == target_train
    return sorted(train_pids), sorted(val_pids), sorted(test_pids)


def _summarize_split(manifest_df: pd.DataFrame, split_patients: list[str]) -> dict[str, int]:
    """Calcula el resumen cuantitativo auditable de un split."""
    patient_set = set(split_patients)
    subset = manifest_df[manifest_df["patient_id"].astype(str).isin(patient_set)]
    records = subset.to_dict(orient="records")

    pos_rows = [r for r in records if _is_positive_row(r)]
    neg_rows = [r for r in records if not _is_positive_row(r)]
    consensus_rows = [r for r in pos_rows if _row_reader_count(r) >= 2]
    juxta_rows = [r for r in pos_rows if _row_is_juxtavascular(r)]

    subsolid_count = 0
    for r in pos_rows:
        tex = _to_float_or_none(r.get("texture"))
        if tex is not None and tex <= 3.0:
            subsolid_count += 1

    return {
        "n_patients": len(split_patients),
        "n_positive_nodules": len(pos_rows),
        "n_consensus_nodules": len(consensus_rows),
        "n_negative_patches": len(neg_rows),
        "n_juxtavascular": len(juxta_rows),
        "n_subsolid": subsolid_count,
    }


def validate_splits(
    splits_dict: Mapping[str, Any],
    manifest_df: pd.DataFrame | None = None,
) -> None:
    """Valida invariantes anti-fuga, splits no vacíos y cobertura del 100 % de pacientes."""
    patients_block = splits_dict.get("patients")
    if not isinstance(patients_block, Mapping):
        raise ValueError("splits_dict debe contener el diccionario 'patients'.")

    sets_by_split: dict[str, set[str]] = {}
    for split_name in ("train", "val", "test"):
        raw_list = patients_block.get(split_name)
        if not isinstance(raw_list, list) or len(raw_list) == 0:
            raise ValueError(f"El split '{split_name}' está vacío o ausente.")
        cleaned = [str(pid).strip() for pid in raw_list]
        unique_set = set(cleaned)
        if len(unique_set) != len(cleaned):
            raise ValueError(f"El split '{split_name}' contiene patient_id duplicados.")
        sets_by_split[split_name] = unique_set

    # Regla inviolable anti-fuga: intersecciones por pares estrictamente vacías
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = sorted(sets_by_split[a] & sets_by_split[b])
        if overlap:
            raise ValueError(
                f"Fuga de datos detectada entre '{a}' y '{b}': {len(overlap)} paciente(s) "
                f"compartidos ({overlap[:5]})."
            )

    if manifest_df is not None:
        if "patient_id" not in manifest_df.columns:
            raise ValueError("manifest_df no contiene la columna requerida 'patient_id'.")
        expected_patients = {str(pid).strip() for pid in manifest_df["patient_id"].unique()}
        union_patients = sets_by_split["train"] | sets_by_split["val"] | sets_by_split["test"]

        missing = sorted(expected_patients - union_patients)
        phantom = sorted(union_patients - expected_patients)
        if missing or phantom:
            raise ValueError(
                f"Cobertura inexacta de pacientes respecto a manifest_df: "
                f"faltantes={missing[:5]} ({len(missing)}), "
                f"fantasma={phantom[:5]} ({len(phantom)})."
            )


def generate_patient_splits(
    manifest_df: pd.DataFrame,
    config: SplitsConfig,
) -> dict[str, Any]:
    """Genera splits estratificados deterministas a nivel de `patient_id` (0 fuga)."""
    if "patient_id" not in manifest_df.columns:
        raise ValueError("manifest_df debe contener la columna 'patient_id'.")
    if manifest_df.empty:
        raise ValueError("manifest_df está vacío; no se pueden generar splits.")

    strata, strategy = _build_patient_strata(manifest_df)
    train_pids, val_pids, test_pids = _allocate_strata_to_splits(strata, config)

    splits_dict: dict[str, Any] = {
        "seed": int(config.seed),
        "ratios": {
            "train": float(config.train_ratio),
            "val": float(config.val_ratio),
            "test": float(config.test_ratio),
        },
        "stratification": strategy,
        "patients": {
            "train": train_pids,
            "val": val_pids,
            "test": test_pids,
        },
        "summary": {
            "train": _summarize_split(manifest_df, train_pids),
            "val": _summarize_split(manifest_df, val_pids),
            "test": _summarize_split(manifest_df, test_pids),
        },
    }

    validate_splits(splits_dict, manifest_df)
    return splits_dict


def save_splits_json(
    splits_dict: Mapping[str, Any],
    output_path: Path,
    manifest_df: pd.DataFrame | None = None,
) -> Path:
    """Valida invariantes anti-fuga y escribe `splits.json` formateado."""
    validate_splits(splits_dict, manifest_df)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(splits_dict, f, indent=2, ensure_ascii=False)
    return output_path
