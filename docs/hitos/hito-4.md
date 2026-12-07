# Hito 4: Pipeline Modular, Remuestreo Isotrópico y Procesamiento en Lote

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
- `pyrefly check`, `ruff check src scripts tests` y `pytest -q` pasan sin errores.
- Regresión en `LIDC-IDRI-0001` aprobada (< 3 % error volumétrico, 100 % de vóxeles retenidos).
- `docs/avance_tecnico.md` y `README.md` actualizados.

## 5. Resultados Verificados

### Completado y verificado (Sub-hitos 4.1, 4.2 y 4.3)

- **Sub-hito 4.1 — Remuestreo isotrópico (`src/lung_nodule/resampling.py`, `tests/test_resampling.py`):**
  - Implementadas `resample_ct_volume` (`float32`, `sitkLinear`), `resample_mask_volume` (`uint8`, `sitkNearestNeighbor`), `compute_physical_volume_mm3` y `verify_volume_conservation`.
  - Verificadas **5 pruebas unitarias**: esfera sintética anisotrópica `(2.5, 0.7, 0.7) → (1.0, 1.0, 1.0) mm` con conservación de volumen `< 3 %`, convención estricta `(Z, Y, X)` en volumen asimétrico, ausencia de `NaN`/`Inf`, rechazo de entradas inválidas y preservación de etiquetas multiclase `{0, 1, 2, 3, 4}` sin binarización.
- **Sub-hito 4.2 — I/O DICOM/XML y consenso (`src/lung_nodule/io_dicom.py`, `src/lung_nodule/consensus.py`, `tests/test_consensus.py`):**
  - Implementada carga parametrizable de series CT en HU (`float32`), búsqueda automática de XML LIDC-IDRI por `StudyInstanceUID`/`SeriesInstanceUID`, parseo de contornos vinculados por `SOPInstanceUID`, agrupación inter-lector leída desde `configs/preprocess.yaml`, rasterización con `inclusion == "TRUE"/"FALSE"` y generación de `mask_votes` (`0..4`), `mask_soft` (`0.0..1.0`) y consensos binarios (`≥ 2/4`, `3/4`, `4/4`).
  - Verificadas **5 pruebas unitarias**: carga de `configs/preprocess.yaml`, agrupación multi-lector y separación entre lesiones/sesiones, exclusión invariante al orden con `inclusion == "FALSE"`, y rangos exactos/monotonicidad de votos, mapa suave y consensos binarios.
- **Sub-hito 4.3 — Métricas, parches 3D, CLI en lote y regresión `LIDC-IDRI-0001` (`src/lung_nodule/metrics.py`, `src/lung_nodule/patches.py`, `scripts/run_batch_preprocess.py`, `tests/test_metrics.py`, `tests/test_patches.py`):**
  - Implementadas métricas 3D (`dice_3d`, `iou_3d`, `physical_volume_mm3`, `equivalent_spherical_diameter_mm`), extracción de parches isotrópicos `64 × 64 × 64` con padding seguro (`-1000.0 HU` / `0`), normalización lineal desde `configs/preprocess.yaml`, verificación no bloqueante de integridad (`retained_fraction`, `mask_complete`), generación headless de `preview.png` y orquestador CLI en lote con actualización de `data/processed/manifest.csv`.
  - Verificadas **8 pruebas unitarias adicionales** (`test_metrics.py`: 3, `test_patches.py`: 5).
  - **Regresión real en `LIDC-IDRI-0001`** (`python scripts/run_batch_preprocess.py --patients LIDC-IDRI-0001`):
    - Lesión `nodule_01` (`4` lectores, shape remuestreado `332 × 360 × 360`, parche `64 × 64 × 64`).
    - Volumen consenso `≥ 2/4` pre-resampling: **`7,764.3127 mm³`** (coincidente con `7,764.31 mm³` del Hito 3).
    - Volumen consenso `≥ 2/4` post-resampling (`1.0 × 1.0 × 1.0 mm`): **`7,707.0000 mm³`** (diámetro esférico equivalente: `24.5679 mm → 24.5073 mm`).
    - Error volumétrico: **`57.3127 mm³` (`0.7382 %` < `3.0 %`, `passed=True`)**.
    - Integridad de máscara en parche: `union_gt0 = 9,315/9,315 (1.0)`, `consensus_2de4 = 7,707/7,707 (1.0)`, **`mask_complete=True`**.
- **Verificación de calidad ejecutada en `lung-venv`** *(se utiliza `mypy` en reemplazo de `pyrefly` por bloqueo de Windows Application Control)*:
  - `python -m mypy src tests`: `Success: no issues found in 10 source files` (exit `0`).
  - `ruff check src scripts tests`: `All checks passed!` (exit `0`).
  - `python -m pytest -q`: `18 passed in 0.94s` (exit `0`).

### Pendiente para el cierre del Hito 4

- **Sub-hito 4.4 — Lote piloto (30 pacientes):** Descargar y procesar 30 pacientes de LIDC-IDRI mediante `scripts/run_batch_preprocess.py` sin intervención manual y registrar estadísticas agregadas en esta sección.