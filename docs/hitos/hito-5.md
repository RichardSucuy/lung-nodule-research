# Hito 5: Contexto Anatómico Multiclase, Negativos Difíciles, Atributos XML y Splits Anti-Fuga — [COMPLETADO]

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

### Completado y verificado (Sub-hitos 5.1, 5.2, 5.3, 5.3b y 5.4 — Hito 5 CERRADO)
- **Sub-hito 5.1 — Módulo anatómico de 4 clases (`configs/preprocess.yaml`, `pyproject.toml`, `requirements.txt`, `src/lung_nodule/anatomy.py`, `tests/test_anatomy.py`):**
  - Remapeo dinámico y verificado de `TotalSegmentator 2.18.0` (`task="lung_vessels"`, `ml=True`) hacia el esquema canónico `uint8` (`0=background`, `1=lung_arteries`, `2=lung_veins`, `3=lung_airways`, `4=lung_airways_wall`), caché comprimida en `data/interim/anatomy/` y contacto perinodular euclidiano (`shell_dilation_mm=2`, `juxtavascular_contact_threshold=0.05`, `juxtavascular_min_shell_voxels=25`).
- **Sub-hito 5.2 y 5.3b — Atributos XML, negativos `nonNodule` y blindaje pre-batch (`io_dicom.py`, `consensus.py`, `patches.py`, `tests/test_xml_negatives.py`):**
  - Extracción determinista por mediana de los 8 atributos radiológicos XML (`168/168 = 100 %` de cobertura).
  - Deduplicación euclidiana (`<= 5.0 mm`), exclusión de contaminación positiva (`positive_mask_overlap`) y de micronódulos `< 3 mm` (`small_nodule_point_inside`), priorización descendente por `n_readers` y tope determinista (`max_negatives_per_patient: 4`, `seed: 42`).
- **Sub-hito 5.3 — Splits estratificados multi-etiqueta anti-fuga (`src/lung_nodule/splits.py`, `tests/test_splits.py`):**
  - Estratificación determinista por `patient_id` (`70/15/15`, `seed: 42`) balanceando presencia de subsólidos (`texture <= 3.0`), contacto yuxtavascular y carga de nódulos, con validación inviolable de cero fuga y 100 % de cobertura.
- **Sub-hito 5.4 — Corrida íntegra de 50 pacientes (`scripts/run_hito5_dataset.py`, `data/processed/manifest.csv`, `data/processed/splits.json`):**
  - **Cobertura total:** **`50 / 50`** pacientes procesados sin fallos (`50/50` cachés en `data/interim/anatomy/`; re-ejecución completa desde caché en `4m59s` sin GPU).
  - **Muestras generadas (`320` totales):** **`168` positivos** (`125` con consenso `≥ 2/4`, `43` de 1 lector) + **`152` negativos limpios** (`n_readers`: `1→14`, `2→92`, `3→37`, `4→9`; `90.8 %` marcados por 2–4 radiólogos).
  - **Integridad y QA (`100 %`):**
    - `anatomy_patch.npy`: **`320 / 320` (`100 %`)** con `dtype=uint8`, `shape=(64, 64, 64)` y etiquetas estrictamente en `{0..4}`.
    - Higiene de negativos: **`0 / 152`** contaminados (`positive_voxels_in_patch == 0` y `small_nodules_in_patch == 0`); descartes de higiene registrados en el lote: **`94`** por `positive_mask_overlap` y **`82`** por `small_nodule_point_inside`.
    - Auditoría visual QA: `10` PNGs generados en `data/processed/qa_hito5_preview/` (`5` positivos + `5` negativos).

#### Auditoría de `is_juxtavascular` por `contact_mask_source` (`n = 168` positivos)

| `contact_mask_source` | `n` | `is_juxtavascular = True` (%) | `False` (%) | `vessel_shell_contact_frac` (med / p75) | `vessel_shell_voxels` (med / p75) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `consensus` (`reader_count ≥ 2`) | 125 | **`52` (`41.60 %`)** | `73` (`58.40 %`) | `0.0029 / 0.0400` | `2.0 / 37.0` |
| `single_reader` (`reader_count == 1`) | 43 | **`15` (`34.88 %`)** | `28` (`65.12 %`) | `0.0000 / 0.0437` | `0.0 / 34.5` |
| **Total positivos** | **168** | **`67` (`39.88 %`)** | **`101` (`60.12 %`)** | — | — |

#### Cobertura de atributos XML (`n = 168` positivos)
- **`168 / 168 (100.00 %)`** no nulos en los 8 campos (`subtlety`, `calcification`, `sphericity`, `margin`, `lobulation`, `spiculation`, `texture`, `malignancy`).
- **Textura:** `145` sólidos (`texture > 3`, `86.31 %`) vs. `23` subsólidos (`texture ≤ 3`, `13.69 %`); en consenso `≥ 2/4` (`n=125`): `115` sólidos vs. `10` subsólidos.

#### Resumen final de `data/processed/splits.json` (`0` fuga, `50/50` cobertura, `seed = 42`)

| Split | Pacientes | Positivos | Consenso `≥ 2/4` | Negativos | Yuxtavasculares | Subsólidos (`texture ≤ 3`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `train` | `34` | `110` | `81` | `107` | `43` | `17` |
| `val` | `8` | `28` | `21` | `20` | `11` | `4` |
| `test` | `8` | `30` | `23` | `25` | `13` | `2` |
| **Total** | **`50`** | **`168`** | **`125`** | **`152`** | **`67`** | **`23`** |

- **Suite de verificación ejecutada en `lung-venv`:**
  - `python -m mypy src tests`: `Success: no issues found in 15 source files` (exit `0`).
  - `python -m ruff check src scripts tests`: `All checks passed!` (exit `0`).
  - `python -m pytest -q`: **`36 passed in 1.50s`** (exit `0`).
