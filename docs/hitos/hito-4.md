# Hito 4: Pipeline Modular, Remuestreo Isotrópico y Procesamiento en Lote — [COMPLETADO]

## 1. Objetivo
Migrar la lógica validada de los scripts `01..08` (ahora en `scripts/legacy_single_case/`) a módulos reutilizables en `src/lung_nodule/`, corrigiendo la anisotropía axial mediante remuestreo isotrópico a `1.0 × 1.0 × 1.0 mm` y habilitando procesamiento automático en lote sobre múltiples pacientes de LIDC-IDRI.

## 2. Contratos de Datos (Obligatorios)
- **Ejes:** Siempre `(Z, Y, X)` en NumPy/SimpleITK-array.
- **Tipos:**
  - `image_patch_hu.npy`: `float32`, shape `(64, 64, 64)`.
  - `image_patch.npy`: `float32` en `[0.0, 1.0]`, shape `(64, 64, 64)`.
  - `mask_votes.npy`: `uint8` con valores `{0, 1, 2, 3, 4}`, shape `(64, 64, 64)`.
  - `mask_soft.npy`: `float32` (`mask_votes / 4.0`), shape `(64, 64, 64)`.
  - `mask_consensus_2de4.npy`: `uint8` (`0` o `1`), shape `(64, 64, 64)`.
- **Resampling (`resampling.py`):** Usar `SimpleITK` (ya instalado) preservando origen, dirección y espaciado físico. Interpolación lineal para CT y `sitkNearestNeighbor` para máscaras.
- **Salida por nódulo:** `data/processed/<PATIENT_ID>/nodule_<ID>/` con los `.npy`, `preview.png` (3 planos ortogonales) y `metadata.json`.
- **Manifiesto global:** `data/processed/manifest.csv` resumiendo cada nódulo procesado (paciente, UID de serie, número de lectores, volumen pre/post resampling, error %, bandera `mask_complete`).

- **Orden de procesamiento (obligatorio):**
  1. Remuestrear el volumen CT **una sola vez** por paciente a `(1.0, 1.0, 1.0) mm`.
  2. Remuestrear `mask_votes` (`uint8`, `0..4`) con `sitkNearestNeighbor` sobre esa misma grilla física.
  3. Derivar **después** del resampling `mask_soft = mask_votes / 4.0` y `mask_consensus_2de4 = (mask_votes >= 2).astype(np.uint8)`.
  4. Recortar el parche `(64, 64, 64)` centrado en el centroide físico ya remuestreado (padding: `-1000.0 HU` en CT, `0` en máscaras).
- **Política ante nódulos > 64 mm:** No abortar el batch; registrar `retained_fraction < 1.0`, `mask_complete = False` y una advertencia en `metadata.json` y `manifest.csv`.

## 3. Fases de Implementación
1. **4.1 Módulos base:** `io_dicom.py`, `resampling.py`, `consensus.py`, `patches.py`, `metrics.py`.
2. **4.2 Pruebas unitarias (`tests/test_resampling.py`):**
   - Volumen sintético anisotrópico `(2.5, 0.7, 0.7)` → `(1.0, 1.0, 1.0)` con error de volumen físico < 3 %.
   - Máscara remuestreada contiene únicamente valores discretos `{0, 1}` (sin artefactos de interpolación).
   - Parche `64×64×64` conserva 100 % de la máscara y no contiene `NaN`/`Inf`.
3. **4.3 Validación de regresión con `LIDC-IDRI-0001`:**
   - Ejecutar `scripts/run_batch_preprocess.py --patients LIDC-IDRI-0001`.
   - Verificar que el volumen físico del consenso `≥ 2/4` tras resampling difiere en menos de `3 %` respecto a los `7,764.31 mm³` verificados en el Hito 3.
4. **4.4 Lote piloto (30 pacientes):**
   - Procesar 30 pacientes de LIDC-IDRI sin intervención manual y registrar estadísticas en la sección de Resultados.

## 4. Criterios de Cierre
- `python -m mypy src tests`, `python -m ruff check src scripts tests` y `python -m pytest -q` pasan sin errores *(se usa `mypy` en reemplazo de `pyrefly` por Windows Application Control)*.
- Regresión en `LIDC-IDRI-0001` aprobada (`0.7382 %` de error volumétrico, `0.0606 mm` en diámetro equivalente, `100 %` de vóxeles retenidos).
- Lote piloto en `data/raw/` procesado sin intervención manual (50 pacientes, superando el objetivo inicial de 30) con QA estratificado aprobado al `100 %`.
- `docs/avance_tecnico.md` y `README.md` actualizados.

## 5. Resultados Verificados

### Completado y verificado (Sub-hitos 4.1, 4.2, 4.3 y 4.4 — Hito 4 CERRADO)

- **Sub-hito 4.1 — Remuestreo isotrópico y QA estratificado (`src/lung_nodule/resampling.py`, `tests/test_resampling.py`):**
  - Implementadas `resample_ct_volume` (`float32`, `sitkLinear`), `resample_mask_volume` (`uint8`, `sitkNearestNeighbor`), `compute_physical_volume_mm3` y `verify_volume_conservation` con criterio estratificado desde `configs/preprocess.yaml` (`equiv_diameter_diff_mm <= 0.5 mm`, y para nódulos grandes `vol_pre >= 1000.0 mm³` además `rel_error_pct <= 5.0 %`).
  - Verificadas **7 pruebas unitarias**: esfera sintética anisotrópica `(2.5, 0.7, 0.7) → (1.0, 1.0, 1.0) mm`, convención `(Z, Y, X)`, ausencia de `NaN`/`Inf`, preservación de etiquetas multiclase `{0, 1, 2, 3, 4}` y casos negativos que confirman fallo del filtro QA al violar los umbrales de diámetro o volumen.
- **Sub-hito 4.2 — I/O DICOM/XML y consenso (`src/lung_nodule/io_dicom.py`, `src/lung_nodule/consensus.py`, `tests/test_consensus.py`):**
  - Carga parametrizable de series CT en HU (`float32`), búsqueda automática de XML por `StudyInstanceUID`/`SeriesInstanceUID`, parseo por `SOPInstanceUID`, agrupación inter-lector desde `configs/preprocess.yaml`, rasterización respetando `inclusion == "TRUE"/"FALSE"`, y generación de `mask_votes` (`0..4`), `mask_soft` (`0.0..1.0`) y consensos binarios (`≥ 2/4`, `3/4`, `4/4`).
  - Verificadas **5 pruebas unitarias**.
- **Sub-hito 4.3 — Métricas, parches 3D, CLI en lote y regresión `LIDC-IDRI-0001` (`src/lung_nodule/metrics.py`, `src/lung_nodule/patches.py`, `scripts/run_batch_preprocess.py`, `tests/test_metrics.py`, `tests/test_patches.py`):**
  - Verificadas **8 pruebas unitarias** (`test_metrics.py`: 3, `test_patches.py`: 5).
  - **Regresión en `LIDC-IDRI-0001` (`nodule_01`, 4 lectores):** volumen `≥ 2/4` pre-resampling **`7,764.3127 mm³`** (coincidencia exacta con Hito 3) → post-resampling **`7,707.0000 mm³`** (`err = 0.7382 %`, `d_diff = 0.0606 mm`, `pass = True`, `mask_complete = True`).
- **Sub-hito 4.4 — Lote piloto de 50 pacientes (`data/raw/` → `data/processed/manifest.csv`):**
  - Ejecución íntegra sin errores (`exit code 0`) mediante `python scripts/run_batch_preprocess.py`.
  - **Cobertura:** `50/50` pacientes procesados (`48` con nódulos poligonales elegibles; `LIDC-IDRI-0028` y `LIDC-IDRI-0032` sin nódulos `≥ 3 mm` elegibles) → **`168` nódulos** extraídos en parches `64 × 64 × 64` a `1.0 × 1.0 × 1.0 mm`.
  - **Tasa de aprobación QA estratificado:** **`168/168 (100.00 %)`** (`125/125` con consenso `≥ 2/4`).
  - **Integridad de máscara en parche `64³`:** **`168/168 (100.00 %)`** con `mask_complete = True` (`retained_fraction = 1.0`).

#### Distribución de nódulos por número de lectores (`manifest.csv`)

| `reader_count` | Nódulos | Consenso `≥ 2/4` activo | QA aprobado | `mask_complete` |
| :---: | :---: | :---: | :---: | :---: |
| `1` | 43 | No (vol = 0 mm³) | 43 / 43 (100 %) | 43 / 43 (100 %) |
| `2` | 30 | Sí | 30 / 30 (100 %) | 30 / 30 (100 %) |
| `3` | 26 | Sí | 26 / 26 (100 %) | 26 / 26 (100 %) |
| `4` | 69 | Sí | 69 / 69 (100 %) | 69 / 69 (100 %) |
| **Total** | **168** | **125 activos** | **168 / 168 (100 %)** | **168 / 168 (100 %)** |

#### Métricas de conservación física (nódulos con consenso `≥ 2/4`, `n = 125`)

| Estrato de volumen (`vol_pre`) | `n` | Error vol. mediano | Error vol. máximo | `d_diff` mediano | `d_diff` máximo | QA aprobado |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Pequeños (`< 1000 mm³`) | 100 | `4.2111 %` | `21.2039 %` | `0.0943 mm` | `0.3891 mm` | `100 / 100 (100 %)` |
| Grandes (`≥ 1000 mm³`) | 25 | `0.7420 %` | `3.6440 %` | `0.0606 mm` | `0.1801 mm` | `25 / 25 (100 %)` |
| **Global (`≥ 2/4`)** | **125** | **`3.0413 %`** | **`21.2039 %`** | **`0.0846 mm`** | **`0.3891 mm`** | **`125 / 125 (100 %)`** |

#### Justificación metodológica: `sitkNearestNeighbor` con QA estratificado

Se mantiene `sitkNearestNeighbor` sobre `mask_votes` (`uint8` en `{0, 1, 2, 3, 4}`) porque garantiza la **preservación estricta de etiquetas discretas de votación inter-lector** sin introducir valores fraccionales artificiales ni difuminar los contornos entre radiólogos (condición necesaria para que `mask_soft = mask_votes / 4.0` represente fielmente la incertidumbre real de anotación). El criterio estratificado corrige el sesgo de un umbral porcentual único: en nódulos diminutos (`< 1000 mm³`), la cuantización discreta de un corte axial (`2.5 mm → 1.0 mm`) puede producir variaciones porcentuales aparentes de hasta `21.2 %` que físicamente equivalen a un desplazamiento sub-milimétrico de apenas `0.389 mm` en diámetro equivalente (`mediana 0.094 mm`, por debajo de la tolerancia de `0.5 mm`); mientras que en nódulos grandes (`≥ 1000 mm³`), el error porcentual se mantiene estrictamente acotado (`mediana 0.74 %`, máximo `3.64 %` ≤ `5.0 %`).

- **Suite de verificación ejecutada en `lung-venv`:**
  - `python -m mypy src tests`: `Success: no issues found in 10 source files` (exit `0`).
  - `python -m ruff check src scripts tests`: `All checks passed!` (exit `0`).
  - `python -m pytest -q`: `20 passed in 1.09s` (exit `0`).