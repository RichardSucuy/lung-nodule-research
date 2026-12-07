# Avance Técnico — Segmentación 3D de Nódulos Pulmonares

Documento maestro de referencia técnica del repositorio `lung-nodule-research`, orientado a la incorporación de nuevos colaboradores y a la trazabilidad metodológica de un futuro artículo científico.

---

## 1. Propósito y alcance

Este proyecto desarrolla un pipeline experimental reproducible para la **detección y segmentación tridimensional de nódulos pulmonares** en tomografías computarizadas (CT) de tórax, integrando progresivamente:

1. Reconstrucción y preprocesamiento volumétrico estandarizado con geometría física verificada.
2. Consolidación de anotaciones multi-lector (LIDC-IDRI) mediante consensos binarios y mapas continuos de acuerdo.
3. Una línea base de detección y segmentación automática 3D.
4. Incorporación explícita del **contexto anatómico vascular 3D** para reducir falsos positivos (vasos y bifurcaciones vasculares).
5. **Estimación de incertidumbre** contrastada con la variabilidad real entre radiólogos.

> **Alcance ético y clínico:** Este repositorio es un **prototipo de investigación de apoyo diagnóstico**. No constituye un sistema clínico ni un dispositivo médico validado y no debe utilizarse para diagnóstico, tratamiento ni toma de decisiones médicas.

---

## 2. Invariantes científicos y entorno

- **Convención de ejes:** Siempre `(Z, Y, X)` en arreglos NumPy y tensores PyTorch. La conversión a `(X, Y, Z)` se restringe únicamente a interfaces geométricas externas (SimpleITK `SetSpacing`/`SetOrigin`/`SetSize` y exportación de mallas PyVista/VTK/STL).
- **Interpolación en remuestreo:** Lineal (`sitkLinear`) para volúmenes CT en unidades Hounsfield (`float32`) y vecino más cercano (`sitkNearestNeighbor`) para cualquier máscara binaria o de etiquetas discretas (`uint8`).
- **Configuración declarativa:** Sin parámetros mágicos ni rutas/UIDs hardcodeados en `src/`; todos los hiperparámetros de preprocesamiento se centralizan en `configs/preprocess.yaml`.
- **Reproducibilidad y prevención de fuga de datos:** Semillas aleatorias fijas en experimentos y partición estricta **por paciente** (0 fuga entre entrenamiento, validación y prueba).
- **Entorno técnico:** Windows, Python `3.12.9`, entorno virtual `lung-venv`, calidad verificada con `mypy`, `ruff` y `pytest`.

---

## 3. Resumen verificado de los Hitos 1–3 (`LIDC-IDRI-0001`)

Los Hitos 1 a 3 establecieron y validaron la línea base de datos sobre el primer caso experimental de la colección pública **LIDC-IDRI** (`LIDC-IDRI-0001`, serie `1.3.6.1.4.1.14519.5.2.1.6279.6001.179049373636438705059720603192`). Los scripts exploratorios originales permanecen archivados en `scripts/legacy_single_case/`.

| Hito | Alcance verificado | Evidencia / Métricas clave |
| :--- | :--- | :--- |
| **Hito 1** (`docs/hitos/hito-1.md`) | Reconstrucción y validación del volumen CT DICOM. | **133 cortes** DICOM válidos (0 descartados), shape `133 × 512 × 512`, espaciado `2.5000 × 0.703125 × 0.703125 mm`, rango `-2048 a 3071 HU`, `SeriesInstanceUID` validado, vistas axial/coronal/sagital verificadas. |
| **Hito 2** (`docs/hitos/hito-2.md`) | Localización del XML y alineación de contornos por `SOPInstanceUID`. | **1,319 XML** revisados (0 errores), coincidencia exacta en `tcia-lidc-xml/185/069.xml`, **4 sesiones de lectura**, 13 registros `unblindedReadNodule` (≥ 3 mm), 0 `< 3 mm`, 13 `nonNodule`; superposición validada del registro 10 (`9` ROIs, `919` puntos) sobre el corte DICOM exacto. |
| **Hito 3** (`docs/hitos/hito-3.md`) | Agrupación inter-lector, máscaras de consenso y malla 3D. | 4 anotaciones agrupadas para una misma lesión (índices `1, 5, 9, 10`), volúmenes individuales `6,609.92–8,458.92 mm³`, **acuerdo inter-lector Dice `0.8450–0.9041`**, consenso experimental `≥ 2/4` (`6,282` vóxeles, `7,764.31 mm³`). Malla Marching Cubes sin suavizar (`3,781` vértices, `7,562` triángulos, `7,711.22 mm³`) con **error volumétrico relativo de `0.68 %`** respecto al volumen voxelizado; exportación en VTP y STL. |

Adicionalmente, en el script exploratorio `08_preparar_parche_3d.py` (archivado en `scripts/legacy_single_case/`) se verificó la extracción de un parche `32 × 64 × 64` en espaciado nativo conservando el 100 % de los vóxeles de los 4 niveles de consenso, lo que motivó el rediseño isotrópico y modular del Hito 4.

---

## 4. Registro de decisiones de diseño — Hito 4

1. **Modularización en `src/lung_nodule/`:** Se migró de scripts monolíticos por caso único a un paquete instalable (`pyproject.toml`, `src/lung_nodule/`) con funciones tipadas, sin rutas ni UIDs fijos, preparado para ejecución en lote sobre múltiples pacientes de LIDC-IDRI.
2. **Remuestreo isotrópico a `1.0 × 1.0 × 1.0 mm` con SimpleITK y QA estratificado:** La resolución nativa de `LIDC-IDRI-0001` presenta una anisotropía de ~3.5× entre el eje axial (`2.5 mm`) y el plano XY (`0.7031 mm`). El remuestreo isotrópico mediante `SimpleITK.ResampleImageFilter` (preservando origen, dirección y espaciado físico) homogeneiza la geometría 3D manteniendo `sitkNearestNeighbor` sobre `mask_votes` para no corromper las etiquetas discretas `{0..4}`. El QA físico en `configs/preprocess.yaml` se estratifica por tamaño: exige siempre `equiv_diameter_diff_mm <= 0.5 mm`, y en nódulos grandes (`vol_pre >= 1000.0 mm³`) exige además `volume_error_pct <= 5.0 %`, evitando falsas alarmas porcentuales en nódulos diminutos con desplazamientos sub-milimétricos.
3. **Parches isotrópicos `64 × 64 × 64` (`64 mm³`):** A `1.0 mm` isotrópico, un cubo de `64³` vóxeles captura nódulos grandes (≥ 30 mm) junto con su contexto perinodular y vascular inmediato, con ventana HU `[-1000.0, 400.0]` normalizada linealmente a `[0.0, 1.0]` (`float32`), padding `-1000.0 HU` en bordes y verificación estricta de que la máscara no sea recortada.
4. **Representación continua `mask_soft` (4 lectores):** Además de los consensos binarios (`≥ 2/4`, `3/4`, `4/4`), se almacena `mask_votes` (`uint8` en `{0, 1, 2, 3, 4}`, preservado con `sitkNearestNeighbor`) y `mask_soft = mask_votes / 4.0` (`float32` en `{0.0, 0.25, 0.50, 0.75, 1.0}`). Esto conserva la incertidumbre aleatoria/epistémica del borde anotado por los radiólogos para el Hito 7.
5. **Adopción de `mypy` en lugar de `pyrefly` en Windows:** Se adoptó `python -m mypy src tests` como verificador estático estándar del repositorio debido a bloqueos de ejecución de binarios de `pyrefly` por políticas de *Windows Application Control*.

---

## 5. Estado actual verificado

- **Completado:** **Hitos 1, 2, 3 y 4** (Hito 4 oficialmente cerrado con lote piloto de 50 pacientes).
- **Módulos implementados y probados en `src/lung_nodule/` y `scripts/`:**
  - `resampling.py` (Sub-hito 4.1): remuestreo isotrópico CT (`float32`, `sitkLinear`), máscaras binarias y multiclase (`uint8`, `sitkNearestNeighbor`) y QA estratificado de conservación volumétrica y de diámetro equivalente.
  - `io_dicom.py` (Sub-hito 4.2): carga parametrizable de series CT DICOM en HU (`float32`), localización automática de XML LIDC-IDRI por `StudyInstanceUID`/`SeriesInstanceUID` y parseo de contornos por `SOPInstanceUID`.
  - `consensus.py` (Sub-hito 4.2): carga de `configs/preprocess.yaml`, agrupación espacial inter-lector (Dice 3D disperso + distancia de centroides), rasterización respetando `inclusion == "TRUE"/"FALSE"`, y generación de `mask_votes`, `mask_soft` y consensos binarios (`≥ 2/4`, `3/4`, `4/4`).
  - `metrics.py`, `patches.py` y `scripts/run_batch_preprocess.py` (Sub-hitos 4.3–4.4): métricas 3D (`dice_3d`, `iou_3d`, volumen físico, diámetro esférico equivalente), extracción de parches `64 × 64 × 64` con padding seguro, normalización HU, verificación no bloqueante de integridad (`mask_complete`), generación de `preview.png` y orquestador CLI en lote con `data/processed/manifest.csv`.
- **Lote piloto verificado (50 pacientes LIDC-IDRI en `data/raw/`):**
  - `50/50` pacientes procesados sin fallos (`48` con nódulos elegibles, `2` sin nódulos `≥ 3 mm` elegibles: `LIDC-IDRI-0028`, `LIDC-IDRI-0032`).
  - **`168` nódulos** generados (`reader_count`: 1→43, 2→30, 3→26, 4→69; `125` con consenso `≥ 2/4` activo).
  - **QA estratificado:** `168/168 (100.00 %)` aprobados; **`mask_complete = True` en `168/168 (100.00 %)`**.
  - Sobre consenso `≥ 2/4` (`n = 125`): error volumétrico mediano `3.0413 %` (pequeños `< 1000 mm³`: `4.2111 %`; grandes `≥ 1000 mm³`: `0.7420 %`, máx. `3.6440 %`) y diferencia en diámetro equivalente mediana **`0.0846 mm`** (máx. **`0.3891 mm`** ≤ `0.5 mm`).
- **Suite de verificación (`lung-venv`):**
  - `python -m mypy src tests`: `Success: no issues found in 15 source files`.
  - `python -m ruff check src scripts tests`: `All checks passed!`.
  - `python -m pytest -q`: **32 passed** (`test_resampling.py`: 7, `test_consensus.py`: 5, `test_metrics.py`: 3, `test_patches.py`: 5, `test_anatomy.py`: 5, `test_xml_negatives.py`: 3, `test_splits.py`: 4).
- **Sub-hitos 5.1, 5.2 y 5.3 completados (`anatomy.py`, `io_dicom.py`, `consensus.py`, `patches.py`, `splits.py`, `configs/preprocess.yaml`):**
  - **5.1:** remapeo dinámico y validado de `TotalSegmentator 2.18.0` (`task="lung_vessels"`, `ml=True`) hacia el esquema canónico `uint8` (`0=background, 1=arteries, 2=veins, 3=airways, 4=airways_wall`), caché comprimida por paciente en `data/interim/anatomy/` (`197.70 KB`, recarga en `0.153 s`) y métricas de contacto perinodular (`shell_dilation_mm=2`, `juxtavascular_contact_threshold=0.05`).
  - **5.2:** extracción de los 8 atributos radiológicos XML (mediana + conteo de lectores) y de candidatos negativos `nonNodule` con deduplicación euclidiana (`<= 5 mm`), filtro estricto anti-contaminación (`0` vóxeles de cualquier nódulo positivo en `64³`) y tope determinista (`max_negatives_per_patient: 4`, `seed: 42`). Verificado en `LIDC-IDRI-0001`: 8 atributos completos en `nodule_01` y `13` `nonNodule` brutos → `7` deduplicados → `0` contaminados → `4` negativos limpios seleccionados.
  - **5.3:** generación y validación estricta de splits estratificados por `patient_id` (`70/15/15`, `seed: 42`) en `src/lung_nodule/splits.py` con fallback determinista ante estratos raros (`< 3` pacientes), resumen cuantitativo por split y verificación inviolable de cero fuga y 100 % de cobertura. Pendiente únicamente Sub-hito 5.4 (integración y corrida sobre los 50 pacientes piloto).
- **Decisión arquitectónica (evolución del Hito 5):** Antes de entrenar modelos de Deep Learning, el **Hito 5** evoluciona hacia la construcción del **dataset enriquecido multi-canal y libre de fuga**: contexto anatómico de 4 clases en caché intermedia (`data/interim/anatomy/`), extracción de negativos difíciles reales (`nonNodule` de los XML con 0 contaminación positiva), agregación de atributos radiológicos XML (para análisis estratificado sólidos vs. subsólidos y aislados vs. yuxtavasculares), splits estrictos por paciente (`70/15/15`, `seed: 42`) y diseño preparado para robustez ante dominio y cortes gruesos.
- **Estado de Deep Learning:** Todavía **no** se ha implementado, entrenado ni evaluado ningún modelo de Deep Learning propio (pasa al Hito 6 tras cerrar el dataset enriquecido del Hito 5).

---

## 6. Hoja de ruta (Hitos 4–7)

| Hito | Objetivo principal | Estado |
| :--- | :--- | :--- |
| **Hito 4** | Pipeline modular, remuestreo isotrópico `1×1×1 mm` y lote piloto de 50 pacientes (`168` nódulos, `100 %` QA y `mask_complete`). | **Completado** |
| **Hito 5** | Contexto anatómico de 4 clases (`TotalSegmentator`), negativos difíciles `nonNodule`, atributos radiológicos XML y splits anti-fuga `70/15/15` (`docs/hitos/hito-5.md`). | **En curso** (contrato y benchmark RTX 4060 listos) |
| **Hito 6** | Línea base 3D U-Net y modelos con contexto anatómico vascular/vías aéreas (evaluación estratificada aislados vs. yuxtavasculares, sólidos vs. subsólidos y robustez ante cortes gruesos). | Propuesto |
| **Hito 7** | Estimación de incertidumbre, calibración contra variabilidad inter-lector (`mask_soft`) y comparativa reproducible. | Propuesto |
