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


def _extract_patient_features(
    manifest_df: pd.DataFrame,
) -> dict[str, tuple[int, int, int]]:
    """Extrae tupla `(has_subsolid, has_juxta, high_load)` determinista por paciente."""
    records = manifest_df.to_dict(orient="records")
    by_patient: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        pid = str(rec["patient_id"]).strip()
        by_patient[pid].append(rec)

    features: dict[str, tuple[int, int, int]] = {}
    for pid in sorted(by_patient.keys()):
        pos_rows = [r for r in by_patient[pid] if _is_positive_row(r)]
        high_load = 1 if len(pos_rows) >= 3 else 0
        has_juxta = 1 if any(_row_is_juxtavascular(r) for r in pos_rows) else 0
        has_subsolid = 0
        for r in pos_rows:
            tex = _to_float_or_none(r.get("texture"))
            if tex is not None and tex <= 3.0:
                has_subsolid = 1
                break
        features[pid] = (has_subsolid, has_juxta, high_load)
    return features


def _allocate_multilabel_splits(
    features: Mapping[str, tuple[int, int, int]],
    config: SplitsConfig,
) -> tuple[list[str], list[str], list[str], str]:
    """Asigna pacientes a train/val/test balanceando subsólidos, yuxtavasculares y carga."""
    patient_ids = sorted(features.keys())
    n_total = len(patient_ids)
    if n_total < 3:
        raise ValueError(f"Se requieren al menos 3 pacientes únicos para 3 splits, hay {n_total}.")

    target_val = max(1, int(round(n_total * config.val_ratio)))
    target_test = max(1, int(round(n_total * config.test_ratio)))
    if target_val + target_test >= n_total:
        target_val = 1
        target_test = 1
    target_train = n_total - target_val - target_test
    targets = {"train": target_train, "val": target_val, "test": target_test}

    # Detectar si hay estratos raros (< 3 pacientes) en (juxta, load) para trazabilidad
    jl_counts: dict[tuple[int, int], int] = defaultdict(int)
    for _, juxta, load in features.values():
        jl_counts[(juxta, load)] += 1
    has_rare = any(cnt < 3 for cnt in jl_counts.values())
    strategy = (
        "patient_level_multilabel_subsolid_juxta_load_fallback"
        if has_rare
        else "patient_level_multilabel_subsolid_juxta_load"
    )

    rng = np.random.default_rng(config.seed)
    perm_idx = rng.permutation(n_total)
    shuffled_pids = [patient_ids[int(i)] for i in perm_idx]

    subsolid_pids = [pid for pid in shuffled_pids if features[pid][0] == 1]
    other_pids = [pid for pid in shuffled_pids if features[pid][0] == 0]

    assigned: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    juxta_assigned = {"train": 0, "val": 0, "test": 0}
    load_assigned = {"train": 0, "val": 0, "test": 0}

    total_juxta = sum(f[1] for f in features.values())
    total_load = sum(f[2] for f in features.values())
    ratios = {
        "train": target_train / n_total,
        "val": target_val / n_total,
        "test": target_test / n_total,
    }
    desired_juxta = {s: total_juxta * ratios[s] for s in ("train", "val", "test")}
    desired_load = {s: total_load * ratios[s] for s in ("train", "val", "test")}

    def _pick_best_split(
        pid: str,
        eligible_splits: list[str],
    ) -> str:
        _, juxta, load = features[pid]

        def _score(sp: str) -> tuple[float, float, str]:
            # Costo cuadrático normalizado tras añadir este paciente al split `sp`
            j_after = juxta_assigned[sp] + juxta
            l_after = load_assigned[sp] + load
            j_err = (j_after - desired_juxta[sp]) / max(1.0, desired_juxta[sp])
            l_err = (l_after - desired_load[sp]) / max(1.0, desired_load[sp])
            # Priorizar llenar splits con mayor déficit de capacidad relativa
            cap_ratio = len(assigned[sp]) / float(targets[sp])
            return (j_err * j_err + l_err * l_err, cap_ratio, sp)

        return min(eligible_splits, key=_score)

    # Fase A: asignar pacientes con subsólidos garantizando >= 1 por split si n_sub >= 3
    n_sub = len(subsolid_pids)
    if n_sub >= 3:
        sub_val = min(targets["val"], max(1, int(round(n_sub * config.val_ratio))))
        sub_test = min(targets["test"], max(1, int(round(n_sub * config.test_ratio))))
        while sub_val + sub_test >= n_sub:
            if sub_val >= sub_test and sub_val > 1:
                sub_val -= 1
            elif sub_test > 1:
                sub_test -= 1
            else:
                break
        sub_train = n_sub - sub_val - sub_test
        sub_quota = {"train": sub_train, "val": sub_val, "test": sub_test}
        sub_used = {"train": 0, "val": 0, "test": 0}

        for pid in subsolid_pids:
            elig = [
                s
                for s in ("val", "test", "train")
                if sub_used[s] < sub_quota[s] and len(assigned[s]) < targets[s]
            ]
            chosen = _pick_best_split(pid, elig)
            assigned[chosen].append(pid)
            sub_used[chosen] += 1
            juxta_assigned[chosen] += features[pid][1]
            load_assigned[chosen] += features[pid][2]
    else:
        other_pids = subsolid_pids + other_pids

    # Fase B: asignar pacientes restantes balanceando yuxtavasculares y carga de nódulos
    # Ordenar primero los que tienen yuxtavascular=1 para distribuirlos equilibradamente
    other_pids_ordered = sorted(
        other_pids,
        key=lambda pid: (-features[pid][1], -features[pid][2], shuffled_pids.index(pid)),
    )
    for pid in other_pids_ordered:
        elig = [s for s in ("train", "val", "test") if len(assigned[s]) < targets[s]]
        chosen = _pick_best_split(pid, elig)
        assigned[chosen].append(pid)
        juxta_assigned[chosen] += features[pid][1]
        load_assigned[chosen] += features[pid][2]

    return (
        sorted(assigned["train"]),
        sorted(assigned["val"]),
        sorted(assigned["test"]),
        strategy,
    )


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

    features = _extract_patient_features(manifest_df)
    train_pids, val_pids, test_pids, strategy = _allocate_multilabel_splits(features, config)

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
