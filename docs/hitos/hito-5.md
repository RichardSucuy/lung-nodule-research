# Hito 5: Contexto Anatómico Multiclase, Negativos Difíciles, Atributos XML y Splits Anti-Fuga — [EN CURSO]

## 1. Objetivo y diferenciador

Enriquecer el dataset isotrópico `64 × 64 × 64` construido en el Hito 4 con cuatro pilares necesarios para el entrenamiento y la evaluación estratificada de los Hitos 6–7:

1. **Contexto anatómico de 4 clases (`TotalSegmentator`, `task="lung_vessels"`, `ml=True`):** distinguir arterias pulmonares, venas pulmonares, vías aéreas y pared bronquial en el mismo espacio isotrópico `1.0 × 1.0 × 1.0 mm` del CT.
2. **Negativos difíciles reales (`nonNodule` de los XML LIDC-IDRI):** extraer parches `64³` de estructuras marcadas por los radiólogos como no-nódulos (p. ej., bifurcaciones vasculares, cicatrices o estructuras bronquiales), garantizando estrictamente `0` vóxeles de cualquier nódulo positivo del paciente dentro del cubo.
3. **Atributos radiológicos del XML:** agregar por nódulo (mediana/consenso entre lectores) las características clínicas anotadas en LIDC-IDRI (`texture`, `spiculation`, `lobulation`, `margin`, `malignancy`, `subtlety`, `sphericity`, `calcification`) para habilitar evaluación estratificada (p. ej., sólidos vs. subsólidos).
4. **Splits estratificados por paciente (`70 / 15 / 15`):** partición reproducible (`seed: 42`) estrictamente a nivel de `patient_id` (cero fuga de datos), estratificada por presencia de nódulos yuxtavasculares/textura y registrada en `data/processed/splits.json`.

---

## 2. Verificación de `class_map` y esquema anatómico canónico

Verificado directamente en `lung-venv` sobre **`TotalSegmentator 2.18.0`** (`totalsegmentator.map_to_binary.class_map["lung_vessels"]`):

```python
{1: "lung_airways", 2: "lung_airways_wall", 3: "lung_arteries", 4: "lung_veins"}
```

Dado que el orden nativo de TotalSegmentator difiere de nuestro **mapa anatómico canónico (`uint8`)** definido en `GEMINI.md`, toda salida debe verificarse y remapearse explícitamente antes de guardarse en caché o parches:

| Etiqueta cruda (`TotalSegmentator 2.18.0`) | Nombre en `class_map` | Etiqueta canónica (`uint8`) | Nombre canónico |
| :---: | :--- | :---: | :--- |
| `0` | *(fondo)* | **`0`** | `background` |
| `3` | `lung_arteries` | **`1`** | `lung_arteries` |
| `4` | `lung_veins` | **`2`** | `lung_veins` |
| `1` | `lung_airways` | **`3`** | `lung_airways` |
| `2` | `lung_airways_wall` | **`4`** | `lung_airways_wall` |

---

## 3. Contrato de datos y caché (Obligatorios)

Todos los arreglos NumPy mantienen estrictamente la convención de ejes **`(Z, Y, X)`** y el espaciado físico **`(1.0, 1.0, 1.0) mm`**.

### 3.1 Caché anatómica intermedia (por paciente)
- **Ruta:** `data/interim/anatomy/<patient_id>_anatomy_1mm.nii.gz`
- **Formato:** NIfTI (`uint8`, etiquetas canónicas `0..4`), con `shape`, `spacing`, `origin` y `direction` exactamente idénticos al CT remuestreado a `1.0 × 1.0 × 1.0 mm` del paciente.
- **Política:** Si la caché existe y supera la verificación de `shape`/`spacing`, se reutiliza sin re-ejecutar TotalSegmentator.

### 3.2 Parches positivos (`data/processed/<patient_id>/<nodule_id>/`)
Además de los artefactos del Hito 4 (`image_patch_hu.npy`, `image_patch.npy`, `mask_votes.npy`, `mask_soft.npy`, `mask_consensus_2de4.npy`, `preview.png`, `metadata.json`), se añade:
- `anatomy_patch.npy`: `uint8`, shape `(64, 64, 64)`, valores estrictamente en `{0, 1, 2, 3, 4}`, recortado con exactamente los mismos `patch_bounds` que `image_patch.npy` (padding `0` en bordes).

### 3.3 Parches negativos (`data/processed/<patient_id>/negatives/non_nodule_XX/`)
Extraídos a partir de elementos `<nonNodule>` del XML (enlazados por `imageSOP_UID` y coordenadas `(xCoord, yCoord)` transformadas al espacio isotrópico `1.0 mm`):
- `ct_patch.npy`: `float32`, shape `(64, 64, 64)`, normalizado en `[0.0, 1.0]` con los mismos `hu_min`/`hu_max` de `configs/preprocess.yaml` (padding `-1000.0 HU` antes de normalizar).
- `anatomy_patch.npy`: `uint8`, shape `(64, 64, 64)`, valores en `{0, 1, 2, 3, 4}` (padding `0`).
- `metadata.json`: incluye `label: 0`, `source: "xml_nonNodule"`, `patient_id`, `series_instance_uid`, `center_zyx`, `patch_bounds`, `positive_voxels_in_patch: 0` y estadísticas anatómicas del cubo.
- **Reglas de higiene (configurables en YAML):**
  - Verificación obligatoria de **`0` vóxeles** de cualquier máscara positiva (`mask_votes > 0` de cualquier nódulo del paciente) dentro del cubo `64³`; si hay contaminación, el candidato se descarta.
  - Límite máximo de **N negativos por paciente** configurable en `configs/preprocess.yaml` (p. ej. `max_negatives_per_patient: 4` o `6`) para evitar desbalance extremo.

### 3.4 Nuevas columnas en `data/processed/manifest.csv`
Se amplía `manifest.csv` (conservando las columnas del Hito 4) con:
- `sample_type`: `"positive"` o `"negative"`.
- Métricas de relación anatómica (calculadas en el espacio `1.0 mm` sobre la cáscara perinodular / máscara del nódulo):
  - `vessel_shell_contact_frac`: fracción de la cáscara perinodular en contacto con vasos (`anatomy ∈ {1, 2}`).
  - `airway_shell_contact_frac`: fracción de la cáscara perinodular en contacto con vías aéreas (`anatomy ∈ {3, 4}`).
  - `vessel_nodule_overlap_frac`: fracción de vóxeles del consenso `≥ 2/4` solapados con vasos (`anatomy ∈ {1, 2}`).
  - `is_juxtavascular`: booleano (`True`/`False`) determinado por un umbral explícito en `configs/preprocess.yaml` (ej. `juxtavascular_shell_contact_threshold`).
- Atributos radiológicos agregados del XML (mediana entre lectores con anotación válida; vacío/null en negativos):
  - `texture`, `spiculation`, `lobulation`, `margin`, `malignancy`, `subtlety`, `sphericity`, `calcification`.

### 3.5 Esquema de `data/processed/splits.json`
Partición estrictamente a nivel de `patient_id` (`70 %` train / `15 %` val / `15 %` test, `seed: 42`):

```json
{
  "seed": 42,
  "ratios": { "train": 0.70, "val": 0.15, "test": 0.15 },
  "stratification": "patient_level_juxtavascular_and_nodule_presence",
  "patients": {
    "train": ["LIDC-IDRI-0001", "..."],
    "val": ["..."],
    "test": ["..."]
  },
  "summary": {
    "train": { "patients": 0, "positives": 0, "negatives": 0, "juxtavascular": 0, "subsolid": 0 },
    "val":   { "patients": 0, "positives": 0, "negatives": 0, "juxtavascular": 0, "subsolid": 0 },
    "test":  { "patients": 0, "positives": 0, "negatives": 0, "juxtavascular": 0, "subsolid": 0 }
  }
}
```

---

## 4. Plan modular acotado (Sub-hitos 5.1 a 5.4)

1. **Sub-hito 5.1 — Anatomía 4 clases (`src/lung_nodule/anatomy.py` + `tests/test_anatomy.py`):**
   - Wrapper tipado sobre `TotalSegmentator` (`task="lung_vessels"`, `ml=True`, `device="gpu"`), verificación dinámica contra `class_map["lung_vessels"]`, remapeo explícito a etiquetas canónicas `{0..4}`, lectura/escritura de caché en `data/interim/anatomy/` y cálculo de métricas de contacto vascular/vías aéreas (`vessel_shell_contact_frac`, `airway_shell_contact_frac`, `vessel_nodule_overlap_frac`, `is_juxtavascular`).
2. **Sub-hito 5.2 — Negativos `nonNodule` y atributos XML (`io_dicom.py`, `consensus.py`, `patches.py` + tests):**
   - Parseo de `<nonNodule>` y `<characteristics>` en XML LIDC-IDRI, agregación robusta (mediana entre lectores) de los 8 atributos radiológicos, extracción de parches negativos con verificación estricta de `0` vóxeles positivos y tope configurable por paciente.
3. **Sub-hito 5.3 — Splits anti-fuga (`src/lung_nodule/splits.py` + `tests/test_splits.py`):**
   - Generación reproducible (`seed: 42`) de splits `70/15/15` estratificados por paciente y *sanity checks* automáticos garantizando intersección vacía entre `train`, `val` y `test`.
4. **Sub-hito 5.4 — Integración en lote, corrida 50 pacientes y auditoría visual:**
   - Integración en `scripts/run_batch_preprocess.py` (o `scripts/run_hito5_dataset.py`), ejecución sobre los 50 pacientes piloto en `data/raw/`, generación de `data/processed/splits.json` + `manifest.csv` enriquecido y auditoría visual de 10 parches (positivos + negativos).

---

## 5. Criterios de cierre verificables (QA)

- **100 % de alineación geométrica** (`shape` y `spacing` exactos) entre CT remuestreado y mapa anatómico `1.0 mm` en todos los pacientes.
- **100 % de etiquetas canónicas válidas** (`{0, 1, 2, 3, 4}` en `uint8`) verificadas en caché y en todos los `anatomy_patch.npy`.
- **0 parches negativos contaminados** (`positive_voxels_in_patch == 0` en el 100 % de `non_nodule_XX`).
- **0 pacientes compartidos** entre `train`, `val` y `test` en `data/processed/splits.json`.
- Suite completa en verde en `lung-venv`: `python -m mypy src tests`, `python -m ruff check src scripts tests` y `python -m pytest -q`.
- Auditoría visual de 10 parches (positivos y negativos) revisada y documentada en la Sección 6.

---

## 6. Resultados Verificados

### Completado y verificado (Sub-hitos 5.1, 5.2, 5.3 y 5.3b)
- **Sub-hito 5.1 — Configuración, dependencias, módulo anatómico y smoke test (`configs/preprocess.yaml`, `pyproject.toml`, `requirements.txt`, `src/lung_nodule/anatomy.py`, `tests/test_anatomy.py`):**
  - Agregada sección `anatomy` (`task: "lung_vessels"`, `multilabel: true`, `device: "gpu"`, `cache_dir: "data/interim/anatomy"`, `canonical_class_map` `0..4`, `shell_dilation_mm: 2`, `juxtavascular_contact_threshold: 0.05`, `juxtavascular_min_shell_voxels: 25`).
  - Registradas `TotalSegmentator==2.18.0`, `nibabel==5.5.0` e `idc-index==0.13.5` (grupo opcional `[project.optional-dependencies].anatomy` en `pyproject.toml` y versiones exactas en `requirements.txt` sin alterar `torch+cu124`).
  - Implementadas `load_anatomy_config`, `build_canonical_remap`, `remap_anatomy_array`, `segment_lung_anatomy` (con caché comprimida `.nii.gz` y validación estricta de `size`, `spacing`, etiquetas `{0..4}` y volumen vascular `> 0`) y `compute_anatomical_contact` (cáscara euclidiana 3D de 2 mm y manejo seguro de máscaras vacías).
  - Verificadas **6 pruebas unitarias en CPU** (`test_anatomy.py`).
  - **Smoke test real en `LIDC-IDRI-0001` (`segment_lung_anatomy` con `ml=True` + `compute_anatomical_contact` sobre `nodule_01`, RTX 4060 Laptop):**
    - Tiempo inferencia + remapeo + guardado de caché (`ml=True`): **`68.05 s`** | pico VRAM: **`3.728 GB`** | carga posterior desde caché: **`0.153 s`**.
    - Archivo de caché: `data/interim/anatomy/LIDC-IDRI-0001_anatomy_1mm.nii.gz` (**`197.70 KB` / `0.193 MB`**), `shape=(332, 360, 360)`, `spacing=(1.0, 1.0, 1.0) mm`, `dtype=uint8`.
    - Conteo canónico en volumen: `1 (lung_arteries) = 146,741`, `2 (lung_veins) = 159,984`, `3 (lung_airways) = 45,495`, `4 (lung_airways_wall) = 74,777`.
- **Sub-hito 5.2 — Atributos radiológicos XML y negativos `nonNodule` (`configs/preprocess.yaml`, `io_dicom.py`, `consensus.py`, `patches.py`, `tests/test_xml_negatives.py`):**
  - Agregadas secciones `negatives` (`max_negatives_per_patient: 4`, `negative_selection_seed: 42`, `dedup_distance_mm: 5.0`, `pad_value_hu: -1024.0`) y `xml_attributes` (8 campos) en `configs/preprocess.yaml`.
  - Implementada extracción de `<characteristics>` y `<nonNodule>` vinculados por `SOPInstanceUID` en `io_dicom.py`, agregación determinista por mediana y conteo de lectores (`aggregate_group_xml_attributes`) en `consensus.py`, y deduplicación euclidiana (`<= 5 mm`) + extracción `64³` con filtro estricto anti-contaminación y tope determinista en `patches.py`.
  - Verificadas **4 pruebas unitarias en CPU** (`test_xml_negatives.py`).
- **Sub-hito 5.3 — Splits estratificados por paciente y validación anti-fuga (`configs/preprocess.yaml`, `src/lung_nodule/splits.py`, `tests/test_splits.py`):**
  - Agregada sección `splits` (`seed: 42`, `ratios: {train: 0.70, val: 0.15, test: 0.15}`, `output_path: "data/processed/splits.json"`).
  - Implementadas `load_splits_config`, `generate_patient_splits`, `validate_splits` y `save_splits_json`. Verificadas **4 pruebas unitarias en CPU** (`test_splits.py`).
- **Sub-hito 5.3b — Blindaje de calidad de datos pre-batch (`anatomy.py`, `io_dicom.py`, `patches.py`, `configs/preprocess.yaml`):**
  1. **Sesgo de escala en `is_juxtavascular`:** regla actualizada a `(vessel_shell_contact_frac >= 0.05) OR (vessel_overlap_voxels > 0) OR (vessel_shell_voxels >= 25)`. En `LIDC-IDRI-0001 / nodule_01`: **`vessel_shell_voxels = 134`**, **`vessel_overlap_voxels = 93`**, **`is_juxtavascular = True`** (consistente con la inspección visual de `lidc0001_vessels_check.png`).
  2. **Exclusión de micronódulos `< 3 mm` en negativos:** `parse_lidc_xml_small_nodules` extrae `<unblindedReadNodule>` de 1–2 puntos y `extract_clean_negative_patches` rechaza cualquier candidato `nonNodule` con un punto `< 3 mm` dentro del cubo `64³`, registrando motivos separados (`positive_mask_overlap` vs. `small_nodule_point_inside`).
  3. **Priorización de hard negatives por `n_readers`:** al aplicar `max_negatives_per_patient`, se ordena de mayor a menor `n_readers` y `negative_selection_seed` solo desempata candidatos de igual consenso.
  - **Comprobación real en 3 pacientes (sin TotalSegmentator adicional):**
    - `LIDC-IDRI-0001`: `small_<3mm_pts=9`, `nn_raw=13 → nn_dedup=7`, descartados: `positive_mask_overlap=0`, `small_nodule_point_inside=1`, limpios `6`, seleccionados `n_readers=[2, 2, 2, 2]`.
    - `LIDC-IDRI-0011`: `small_<3mm_pts=23`, `nn_raw=31 → nn_dedup=14`, descartados: `positive_mask_overlap=3`, `small_nodule_point_inside=1`, limpios `10`, seleccionados `n_readers=[3, 3, 2, 2]`.
    - `LIDC-IDRI-0049`: `small_<3mm_pts=65`, `nn_raw=47 → nn_dedup=23`, descartados: `positive_mask_overlap=11`, `small_nodule_point_inside=5`, limpios `7`, seleccionados `n_readers=[3, 3, 3, 2]`.
- **Suite de verificación ejecutada en `lung-venv`:**
  - `python -m mypy src tests`: `Success: no issues found in 15 source files` (exit `0`).
  - `python -m ruff check src scripts tests`: `All checks passed!` (exit `0`).
  - `python -m pytest -q`: **`34 passed in 1.60s`** (exit `0`).

### Pendiente de ejecución
- Sub-hito **5.4** (integración en lote, corrida sobre los 50 pacientes piloto y auditoría visual de 10 parches).
