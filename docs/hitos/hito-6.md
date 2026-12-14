# Hito 6: Entrenamiento, Ablación M1 vs. M2, Incertidumbre Calibrada y Pruebas de Dominio — [EN CURSO]

## 1. Objetivo y alcance del piloto

Implementar, entrenar y evaluar de forma reproducible la ablación controlada entre una línea base local (**M1**) y el modelo propuesto con contexto anatómico de 4 clases, supervisión suave e incertidumbre calibrada (**M2**), incluyendo evaluación estratificada, pruebas de estrés a cortes gruesos (`3 mm` y `5 mm`) y validación externa *zero-shot* en **LNDb**.

### Inventario exacto del piloto de entrada (Hito 5)
Dataset congelado en `data/processed/manifest.csv` y `data/processed/splits.json` (`seed: 42`, `0` fuga por paciente, `50/50` cobertura):

| Split | Pacientes | Positivos totales | Consenso `≥ 2/4` | Negativos `nonNodule` | Yuxtavasculares | Subsólidos (`texture ≤ 3`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `train` | `34` | `110` | `81` | `107` | `43` | `17` |
| `val` | `8` | `28` | `21` | `20` | `11` | `4` |
| `test` | `8` | `30` | `23` | `25` | `13` | `2` |
| **Total** | **`50`** | **`168`** | **`125`** | **`152`** | **`67`** | **`23`** |

> **Advertencia metodológica de potencia estadística:** el piloto actual de `50` pacientes (`n = 8` pacientes en `test`, `2` nódulos subsólidos en `test`) tiene como objetivo validar el pipeline end-to-end, la estabilidad de entrenamiento en GPU local y la ablación preliminar `M1` vs. `M2`. La potencia estadística definitiva para inferencia científica y publicación se obtendrá al escalar la cohorte a `200–300+` pacientes en GPU en la nube (Modal Labs `L4`/`A10G`).

---

## 2. Dependencias verificadas en `lung-venv`

Verificación directa en `lung-venv` (Windows, GPU local `NVIDIA GeForce RTX 4060 Laptop GPU`, `8.0 GB` VRAM):

| Paquete | Estado verificado | Observación |
| :--- | :---: | :--- |
| `torch` | `2.6.0+cu124` (`CUDA = True`) | Operativo en GPU RTX 4060 con soporte AMP (`torch.amp`). |
| `scikit-learn` | `1.9.1` | Listo para ROC-AUC, F1 y Brier Score. |
| `scipy` | `1.18.0` | Listo para HD95, transformadas de distancia y filtrado anti-aliasing. |
| `monai` | **NO INSTALADO (decisión cerrada)** | Se implementa la 3D U-Net modular en **PyTorch `2.6.0+cu124` puro** (sin instalar `monai`) usando `InstanceNorm3d` para estabilidad con *batch sizes* 3D pequeños y mayor robustez ante cambio de dominio. |

---

## 3. Contrato de preprocesamiento de tensores y aumentación

Todos los tensores mantienen estrictamente la convención **`(B, C, Z, Y, X)`** con cubos `64 × 64 × 64` a `1.0 × 1.0 × 1.0 mm`:

1. **Normalización fija del CT:** recorte a `[-1000.0, 400.0] HU` y escalado lineal a `[0.0, 1.0]` en `float32` (consistente con `ct_patch.npy` y `configs/preprocess.yaml`).
2. **Codificación anatómica en M2 (one-hot obligatorio):** `anatomy_patch.npy` (`uint8` en `{0..4}`) se convierte al vuelo en **4 canales binarios `float32`**:
   - Canal `1`: `(anatomy == 1)` (`lung_arteries`)
   - Canal `2`: `(anatomy == 2)` (`lung_veins`)
   - Canal `3`: `(anatomy == 3)` (`lung_airways`)
   - Canal `4`: `(anatomy == 4)` (`lung_airways_wall`)
   - **Prohibido** alimentar el mapa anatómico como un único canal escalar `0..4`.
   - Shapes finales de entrada: **`M1` = `(B, 1, 64, 64, 64)`**; **`M2` = `(B, 5, 64, 64, 64)`**.
3. **Aumentación 3D:**
   - Solo en `train`: flips aleatorios en ejes `(Z, Y, X)` y rotaciones discretas de `90°` en planos ortogonales, aplicados de forma **estrictamente sincronizada** sobre `CT`, los 4 canales anatómicos y todas las máscaras objetivo (`mask_consensus`, `mask_soft`).
   - **Cero aumentación** en `val` y `test`.

---

## 4. Definición de modelos y funciones de pérdida (Ablación justa)

Ambos modelos comparten exactamente la misma arquitectura base **3D U-Net en PyTorch puro con `InstanceNorm3d`** (misma profundidad, número de filtros base y bloques convolucionales, dimensionada para `RTX 4060 8 GB` usando `torch.amp.autocast("cuda")` y `GradScaler`), garantizando una comparación justa:

| Componente | **M1 (Baseline)** | **M2 (Propuesto)** |
| :--- | :--- | :--- |
| **Entrada (`in_channels`)** | `1` (`CT`) | `5` (`CT` + 4 canales anatómicos one-hot) |
| **Muestras de entrenamiento** | Positivos con consenso `≥ 2/4` (`n = 81` en `train`; excluye `reader_count == 1` para no entrenar con máscaras vacías) **+ todos los negativos `nonNodule`** (`n = 107`, máscara objetivo `0`) para comparación `AUC`/`F1` 100 % justa | Todos los positivos (`n = 110`, incluyendo `reader_count == 1` con `mask_soft = 0.25`) + todos los negativos `nonNodule` (`n = 107`, máscara objetivo `0`) |
| **Target de segmentación** | Binario `mask_consensus` (`{0, 1}`, ceros en negativos) | Continuo `mask_soft ∈ [0.0, 1.0]` (ceros en negativos) |
| **Cabeza auxiliar de clasificación** | Ninguna | `AdaptiveAvgPool3d(1)` + capa lineal desde el *bottleneck* (`nodule` vs. `nonNodule`) |
| **Incertidumbre** | Determinista (sin MC Dropout) | `Dropout3d` en niveles profundos, activado en inferencia para **MC Dropout** (`T` pasadas estocásticas, p. ej. `T = 20`) |
| **Función de pérdida** | `SoftDice` *(solo sobre positivos `≥ 2/4`)* + `BCEWithLogitsLoss` vóxel a vóxel *(todas las muestras: positivos + negativos)* | `SoftDice` *(solo sobre muestras positivas)* + `BCEWithLogitsLoss` vóxel a vóxel *(todas las muestras)* + `lambda_cls * BCEWithLogitsLoss` *(clasificación)* |

---

## 5. Protocolo de evaluación estratificada (sobre `test`, `n = 8` pacientes)

Todas las métricas se registran con semilla fija (`seed: 42`) y sobre el mismo conjunto `test`:

1. **Segmentación principal (`Dice 3D` y `HD95` en mm):**
   - Evaluada sobre los **`23` nódulos con consenso `≥ 2/4`** en `test` (umbral `0.5` sobre la probabilidad predicha).
   - Desglose estratificado obligatorio:
     - **Aislados vs. Yuxtavasculares** (`is_juxtavascular == False` vs. `True`).
     - **Sólidos vs. Subsólidos** (`texture > 3.0` vs. `texture <= 3.0`).
   - Reporte secundario sobre los `30` positivos totales de `test` (contrastando también `mask_soft`).
2. **Reducción de falsos positivos (`ROC-AUC` y `F1`):**
   - Evaluada sobre los `25` parches negativos `nonNodule` vs. positivos de `test`.
   - Puntaje de **M2**: probabilidad de la cabeza auxiliar `sigmoid(z_cls)`.
   - Puntaje comparable de **M1**: estadístico determinista derivado de su mapa de segmentación (probabilidad máxima o percentil alto `p99.5` en el cubo `64³`).
3. **Calibración e incertidumbre:**
   - **ECE** (*Expected Calibration Error*) y **Brier Score** vóxel a vóxel frente a `mask_soft`.
   - En **M2** con `T` pasadas de MC Dropout: media y varianza predictiva por vóxel, intervalos de confianza (p. ej. IC 95 % / percentiles `p5–p95`) en **diámetro esférico equivalente (mm)** y **volumen (mm³)**, y alertas automáticas cuando el intervalo cruza umbrales clínicos de **Lung-RADS** (`6 mm`, `8 mm`, `15 mm`).
4. **Prueba de estrés ante cortes gruesos (`3 mm` y `5 mm`):**
   - Aplicada a los `8` pacientes de `test`: suavizado gaussiano anti-aliasing en el eje `Z` → submuestreo axial a `3.0 mm` y `5.0 mm` → remuestreo trilineal a `1.0 × 1.0 × 1.0 mm`.
   - **Regla anti-fuga de dominio (obligatoria):** para evaluar **M2**, se **re-ejecuta TotalSegmentator** (`task="lung_vessels"`) sobre los volúmenes degradados a `3 mm` y `5 mm`; queda estrictamente prohibido reutilizar la caché anatómica original de `1 mm`.
5. **Validación externa *zero-shot* en LNDb:**
   - Evaluación fuera de dominio sin reentrenamiento (Sub-hito 6.5) sobre casos de LNDb preprocesados con el mismo pipeline isotrópico.

---

## 6. Plan modular acotado (Sub-hitos 6.1 a 6.5)

1. **Sub-hito 6.1 — Dataset y transformaciones (`configs/train.yaml`, `src/lung_nodule/dataset.py`, `tests/test_dataset.py`):**
   - `Dataset` PyTorch leyendo `manifest.csv` y `splits.json`, codificación one-hot de 4 canales anatómicos, aumentaciones 3D sincronizadas en `train` (y 0 en `val`/`test`) y verificación estricta de shapes/dtypes/rangos.
2. **Sub-hito 6.2 — Arquitectura `M1`/`M2`, pérdidas y smoke test GPU (`src/lung_nodule/models.py`, `src/lung_nodule/losses.py`, `tests/test_models.py`):**
   - Implementación de 3D U-Net compartida (`M1` y `M2`), cabeza de clasificación en bottleneck, `Dropout3d`, pérdida compuesta de `M2` (Soft Dice solo en positivos + BCE global + `lambda_cls * BCE_cls`) y smoke test de 1 paso forward/backward con AMP en RTX 4060.
3. **Sub-hito 6.3 — Entrenamiento y evaluación estratificada (`scripts/train_segmentation.py`, `scripts/eval_stratified.py`):**
   - Entrenamiento reproducible (`seed: 42`) de `M1` y `M2`, guardado de artefactos y tabla comparativa estratificada sobre `test`.
4. **Sub-hito 6.4 — Calibración MC Dropout y estrés `3 mm` / `5 mm` (`src/lung_nodule/uncertainty.py`, `scripts/eval_stress_thick_slice.py`):**
   - Inferencia estocástica (`T` pasadas), ECE/Brier, intervalos de diámetro/volumen con alertas Lung-RADS y degradación `3 mm`/`5 mm` con re-ejecución honesta de TotalSegmentator.
5. **Sub-hito 6.5 — Validación externa *zero-shot* en LNDb y empaquetado para escalado en la nube:**
   - Evaluación *zero-shot* en LNDb y preparación de jobs reproducibles para escalar a `200–300+` pacientes en Modal Labs (`L4`/`A10G`).

---

## 7. Estructura de salidas de experimentos y criterios de cierre QA

Los artefactos de entrenamiento se guardan bajo `models/<exp_name>/` (ignorado por Git):

```text
models/<exp_name>/
├── config.yaml            # Copia exacta de la configuración usada
├── seed.txt               # Semilla fija registrada
├── best.pt                # Mejor checkpoint según métrica de validación
├── last.pt                # Último checkpoint
├── history.csv            # Pérdidas y métricas por época (train/val)
├── curves.png             # Curvas de aprendizaje
├── metrics_test.json      # Métricas estratificadas en test (1 mm)
├── metrics_stress_3mm.json
└── metrics_stress_5mm.json
```

### Criterios de cierre del Hito 6
- `python -m mypy src tests`, `python -m ruff check src scripts tests` y `python -m pytest -q` en verde.
- Semilla fija registrada y verificación explícita de `0` fuga de pacientes entre `train`/`val`/`test`.
- Ablación justa `M1` vs. `M2` completada con métricas estratificadas (aislados vs. yuxtavasculares, sólidos vs. subsólidos), AUC/F1 en `nonNodule`, ECE/Brier, intervalos Lung-RADS y estrés `3 mm`/`5 mm` sin fuga anatómica.
- Resultados documentados en la Sección 8 de este archivo y resumidos en `docs/avance_tecnico.md` y `README.md`.

---

## 8. Resultados Verificados

### Completado y verificado (Sub-hitos 6.1 y 6.2)
- **Sub-hito 6.1 — Configuración, Dataset y pruebas CPU (`configs/train.yaml`, `src/lung_nodule/dataset.py`, `tests/test_dataset.py`):**
  - Confirmado `.gitignore` ignorando `models/` y `*.pt`; cerradas la implementación en PyTorch `2.6.0+cu124` puro con `InstanceNorm3d` (sin `monai`) y la inclusión de negativos `nonNodule` también en el entrenamiento de `M1` para ablación `AUC`/`F1` 100 % justa.
  - Verificadas **5 pruebas unitarias en CPU** (`test_dataset.py`) y los 50 pacientes reales (`M1`: `188/41/48` = `277`; `M2`: `217/48/55` = `320`; `0` NaN/Inf).
- **Sub-hito 6.2 — Arquitectura 3D U-Net `M1`/`M2`, pérdidas y smoke test GPU (`src/lung_nodule/models.py`, `src/lung_nodule/losses.py`, `tests/test_models.py`):**
  - Implementada `LungNoduleUNet3D` en PyTorch puro (`Conv3d + InstanceNorm3d + LeakyReLU + Dropout3d`, canales base `(24, 48, 96, 192)`), helper `enable_mc_dropout` (mantiene `InstanceNorm3d` en `eval()` y activa solo `Dropout3d`) y pérdidas `soft_dice_loss_positives_only`, `compute_m1_loss` y `compute_m2_loss`.
  - Verificadas **6 pruebas unitarias en CPU** (`test_models.py`): shapes `M1`/`M2`, pérdidas finitas en batches mixtos / 100 % positivos / 100 % negativos, `backward()` con gradientes no nulos y estocasticidad de `enable_mc_dropout`.
  - **Smoke test real en GPU (`NVIDIA GeForce RTX 4060 Laptop GPU`, `batch_size=4`, `64³`, AMP):**
    - **M1:** **`3,151,369`** parámetros | pérdida inicial `1.5886` (`finite=True`) | pico VRAM `allocated`: **`0.875 GB`** (`reserved`: `1.270 GB`).
    - **M2:** **`3,154,154`** parámetros (`+0.09 %` vs. M1) | pérdida inicial `1.9277` (`finite=True`) | pico VRAM `allocated`: **`0.945 GB`** (`reserved`: `1.281 GB`).
- **Suite de verificación ejecutada en `lung-venv`:**
  - `python -m mypy src tests`: `Success: no issues found in 20 source files` (exit `0`).
  - `python -m ruff check src scripts tests`: `All checks passed!` (exit `0`).
  - `python -m pytest -q`: **`47 passed in 4.22s`** (exit `0`).

### Pendiente de ejecución
- Sub-hitos **6.3**, **6.4** y **6.5**.
