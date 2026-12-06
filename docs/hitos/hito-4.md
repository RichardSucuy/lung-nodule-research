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
*(Pendiente de ejecución)*