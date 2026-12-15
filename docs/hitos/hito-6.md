# Hito 6: Entrenamiento, Ablación M1 vs. M2, Incertidumbre Calibrada y Pruebas de Dominio — [PILOTO VALIDADO — PENDIENTE ESCALADO]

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

### Completado y verificado (Sub-hitos 6.1, 6.2, 6.3 y 6.4)
- **Sub-hito 6.1 — Configuración, Dataset y pruebas CPU (`configs/train.yaml`, `src/lung_nodule/dataset.py`, `tests/test_dataset.py`):**
  - Confirmado `.gitignore` ignorando `models/` y `*.pt`; cerradas la implementación en PyTorch `2.6.0+cu124` puro con `InstanceNorm3d` (sin `monai`) y la inclusión de negativos `nonNodule` también en el entrenamiento de `M1` para ablación `AUC`/`F1` 100 % justa.
  - Verificadas **5 pruebas unitarias en CPU** (`test_dataset.py`) y los 50 pacientes reales (`M1`: `188/41/48` = `277`; `M2`: `217/48/55` = `320`; `0` NaN/Inf).
- **Sub-hito 6.2 — Arquitectura 3D U-Net `M1`/`M2`, pérdidas y smoke test GPU (`src/lung_nodule/models.py`, `src/lung_nodule/losses.py`, `tests/test_models.py`):**
  - Implementada `LungNoduleUNet3D` en PyTorch puro (`Conv3d + InstanceNorm3d + LeakyReLU + Dropout3d`, canales base `(24, 48, 96, 192)`), helper `enable_mc_dropout` (mantiene `InstanceNorm3d` en `eval()` y activa solo `Dropout3d`) y pérdidas `soft_dice_loss_positives_only`, `compute_m1_loss` y `compute_m2_loss`.
  - Verificadas **6 pruebas unitarias en CPU** (`test_models.py`) y smoke test GPU (`batch_size=4`, AMP): `M1` (`3,151,369` params, `0.875 GB` VRAM) y `M2` (`3,154,154` params, `0.945 GB` VRAM).
- **Sub-hito 6.3 — Métricas 3D, entrenamiento piloto y evaluación estratificada `M1` vs. `M2` (`src/lung_nodule/metrics.py`, `scripts/train_segmentation.py`, `scripts/eval_stratified.py`, `tests/test_metrics.py`):**
  - **Entrenamiento piloto en RTX 4060 (`seed=42`, `batch_size=4`, `AdamW`, `CosineAnnealingLR`, AMP, `early_stopping_patience=15`):**

| Modelo | Épocas corridas | Mejor época | `train_loss` (mejor) | `val_loss` (mejor) | `val_dice_consensus` | `val_auc` (mejor época) | Tiempo | Pico VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`m1_pilot`** | `60 / 60` | `51` | `0.2147` | `0.2042` | `0.7667` | `0.5238` | `335.7 s` | `0.902 GB` |
| **`m2_pilot`** | `52 / 60` (ES) | `37` | `0.6670` | `0.7866` | `0.7056` | `0.7589` *(pico `0.8098` ep. 40)* | `434.1 s` | `0.972 GB` |

  - **Evaluación estratificada en `test` (`8` pacientes, `models/eval_hito6_pilot_test.json`, modo determinista `eval()`, umbral `0.5`):**

| Estrato / Métrica (`test`) | `n` | **M1 (`m1_pilot`)** | **M2 (`m2_pilot`)** | Diferencia (`M2 - M1`) |
| :--- | :---: | :---: | :---: | :---: |
| **Consenso `≥ 2/4` — Global** (Dice medio / med. / HD95 med.) | `23` | `0.7938` / `0.8140` / `1.25 mm` (`0` vacías) | `0.7516` / `0.7847` / `1.41 mm` (`0` vacías) | `-0.0422` Dice (`+0.17 mm` HD95) |
| **Aislados** (Dice medio / med. / HD95 med.) | `12` | `0.7756` / `0.7914` / `1.41 mm` | `0.7357` / `0.7770` / `1.41 mm` | `-0.0399` Dice |
| **Yuxtavasculares** (Dice medio / med. / HD95 med.) | `11` | `0.8137` / `0.8233` / `1.00 mm` | `0.7690` / `0.8041` / `2.00 mm` | `-0.0447` Dice (`+1.00 mm` HD95) |
| **Sólidos (`texture > 3`)** (Dice medio / med.) | `23` | `0.7938` / `0.8140` | `0.7516` / `0.7847` | `-0.0422` Dice |
| **Subsólidos (`texture ≤ 3`, consenso `≥ 2/4`)** | `0` | `N/A` | `N/A` | Ambos subsólidos en `test` son `reader_count == 1` |
| **Todos los positivos (`mask_soft ≥ 0.25`)** (Dice medio / med. / HD95) | `30` | `0.6818` / `0.7352` / `2.00 mm` | `0.6312` / `0.7201` / `2.00 mm` | `-0.0506` Dice |
| **FP vs. todos los positivos (`M2 cls_head` vs. `M1 seg_p999`)** | `55` | `AUC 0.5200` / `F1 0.6102` / `Spec 0.5600` | **`AUC 0.8653` / `F1 0.8000` / `Spec 0.8800`** | **`+0.3453` AUC / `+0.1898` F1 / `+32.0 pp` Spec** |

- **Sub-hito 6.4 — Calibración MC Dropout (`T=20`), Lung-RADS y estrés controlado `3 mm` / `5 mm` (`src/lung_nodule/uncertainty.py`, `scripts/eval_uncertainty_and_stress.py`, `tests/test_uncertainty.py`):**
  - **Fase A — Diagnóstico de umbral en `val`:** barrido plano `[0.30..0.50]` (`0.7020–0.7056`, óptimo en `0.50`; en `test`: `0.7516` en `0.50` vs. `0.7537` en `0.40`). La caída de Dice de `M2` frente a `M1` **no** es un artefacto de umbral por `mask_soft`, sino pérdida real de segmentación en el piloto `N=50`.
  - **Fase A — Incertidumbre clínica en `test` (`1 mm`, `T=20`):** `6/23` alertas Lung-RADS (`6/8/15 mm`) en consenso `≥ 2/4` (`9/30` en todos los positivos); correlación de Spearman `std_prob` vs. `(1 - Dice)` positiva pero no significativa por `n` reducido (`ROI rho = +0.2352, p = 0.280` en `n=23`; `rho = +0.2934, p = 0.116` en `n=30`).
  - **Fase B — Comparativa completa `1 mm` vs. `3 mm` vs. `5 mm` sobre los `8` pacientes de `test` (TotalSegmentator re-ejecutado sobre cada grosor degradado, caché en `data/interim/stress_test/{3mm,5mm}/`, `0` fuga de `1 mm`):**

| Condición (`test`) | Modelo | Cons. `≥ 2/4` (`n=23`) Dice med./mediana / HD95 / vacías | Todos pos. (`n=30`) Dice med./mediana / HD95 / vacías | FP `nonNodule` (`n=25`) AUC / F1 / Spec | Calibración **ROI activa** (cons. `≥ 2/4`) Brier / ECE |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`1 mm` (nativo)** | **M1** | `0.7938` / `0.8140` / `1.25 mm` / `0` | `0.6818` / `0.7352` / `2.00 mm` / `0` | `0.5200` / `0.6102` / `0.5600` | `0.1302` / `0.2269` |
| **`1 mm` (nativo)** | **M2 (MC)** | `0.7456` / `0.7769` / `1.41 mm`* / `0` | `0.6312`* / `0.7201`* / `2.00 mm`* / `0` | **`0.8600` / `0.8000` / `0.8800`** | `0.1535` / `0.2473` |
| **`3 mm` (estrés)** | **M1** | `0.6650` / `0.6952` / `2.00 mm` / `0` | `0.5818` / `0.6372` / `2.24 mm` / `0` | `0.5387` / `0.6032` / `0.4400` | `0.1859` / `0.2780` |
| **`3 mm` (estrés)** | **M2 (MC)** | `0.6154` / `0.6969` / `2.24 mm` / `0` | `0.5276` / `0.6228` / `2.24 mm` / `2` | **`0.8267` / `0.7170` / `0.8400`** | `0.2087` / `0.2983` |
| **`5 mm` (estrés)** | **M1** | `0.5874` / `0.6513` / `2.24 mm` / `2` | `0.5237` / `0.6064` / `3.00 mm` / `3` | `0.5320` / `0.5938` / `0.4000` | `0.1976` / `0.2810` |
| **`5 mm` (estrés)** | **M2 (MC)** | `0.5556` / `0.6391` / `3.00 mm` / `2` | `0.4972` / `0.5938` / `3.00 mm` / `4` | **`0.8000` / `0.6400` / `0.8400`** | `0.2291` / `0.3059` |

*\*Nota: en `1 mm`, la fila `Todos pos. (n=30)` y HD95 de `M2` provienen de la evaluación determinista (`eval_hito6_pilot_test.json`) con la misma definición `mask_soft ≥ 0.25`.*

  - **Auditoría de monotonicidad de incertidumbre (`1 mm → 3 mm → 5 mm` en `M2_MC`):**
    - `patch_std` (`all_pos`): `0.000123 → 0.000115 → 0.000176` (**NO monótona** en `3 mm`).
    - `mean_roi_std` (`consenso ≥ 2/4`): `0.042186 → 0.039638 → 0.051271` (**NO monótona** en `3 mm`; `all_pos`: `0.047569 → 0.039475 → 0.051462`).
    - **Ancho medio del IC 95 % del diámetro (`consenso ≥ 2/4`, `n=23`):** **`0.6505 mm → 0.7137 mm (+9.7 %) → 1.1959 mm (+83.8 %)`** (**SÍ es estrictamente monótona**). En `all_pos` (`n=30`) cae levemente en `3 mm` (`0.8063 → 0.7930 → 1.2449 mm`) y las alertas Lung-RADS pasan de `9/30 → 6/30 → 8/30` (`6/23 → 5/23 → 6/23` en consenso).
    - **Diagnóstico causal:** (1) los CT nativos de LIDC-IDRI ya suelen tener cortes de `1.25–2.5 mm`, por lo que el suavizado anti-aliasing de `3 mm` (`sigma_z = 1.5 mm`) atenúa ruido cuántico de alta frecuencia y reduce la varianza vóxel a vóxel sin colapsar aún la lesión; a `5 mm` el efecto de volumen parcial sí dispara tanto `roi_std` como `patch_std`; (2) en `3 mm`, `2/30` lesiones de `reader_count == 1` colapsan a `0` vóxeles predichos (`n_empty_preds = 2`), generando `std = 0` e `IC 95 % = [0, 0]` (subconfianza colapsada a fondo).
  - **Sub-hito 6.4b — Control de ablación `M1_cls` (`1` canal CT + `cls_head` + `mask_soft`, `seed=42`, sin canales anatómicos):**
    - Entrenado `m1_cls_pilot` en RTX 4060 (`3,151,562` params, mejor época `46/60`, `val_dice=0.7591`, `val_auc=0.7804`, `399.5 s`, `0.950 GB` VRAM) y evaluado sobre `1 mm`, `3 mm` y `5 mm` reutilizando las mismas cachés anatómicas (`models/eval_hito6_m1_cls_{uncertainty,stress}.json`).
    - **Comparativa causal `M1` vs. `M1_cls` vs. `M2` (`test`, `8` pacientes, `T=20` MC Dropout):**

| Grosor | Modelo | Dice cons. `≥ 2/4` (`n=23`) | HD95 med. (`n=23`) | `n_empty` (`n=30`) | FP `nonNodule` (`n=25`): AUC / F1 / Spec | ROI activa Brier / ECE (`n=23`) | Ancho IC 95 % diám. (`n=23`) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1 mm`** | **M1** (`1c`, sin `cls`) | **`0.7938`** | **`1.25 mm`** | `0` | `0.5200` / `0.6102` / `0.5600` (`11` FP) | **`0.1302`** / **`0.2269`** | `N/A` |
| **`1 mm`** | **M1_cls** (`1c + cls`) | `0.7710` | `1.41 mm` | `0` | `0.7400` / `0.7213` / `0.6400` (`9` FP) | `0.1548` / `0.2583` | `0.5025 mm` |
| **`1 mm`** | **M2** (`5c + cls`) | `0.7456` | `1.41 mm` | `0` | **`0.8600` / `0.8000` / `0.8800` (`3` FP)** | `0.1535` / `0.2473` | `0.6505 mm` |
| **`3 mm`** | **M1** (`1c`, sin `cls`) | **`0.6650`** | **`2.00 mm`** | **`0`** | `0.5387` / `0.6032` / `0.4400` (`14` FP) | **`0.1859`** / **`0.2780`** | `N/A` |
| **`3 mm`** | **M1_cls** (`1c + cls`) | `0.6423` | **`2.00 mm`** | `2` | `0.7280` / **`0.7213`** / `0.6400` (`9` FP) | `0.2063` / `0.2994` | `0.5410 mm` |
| **`3 mm`** | **M2** (`5c + cls`) | `0.6154` | `2.24 mm` | `2` | **`0.8267`** / `0.7170` / **`0.8400` (`4` FP)** | `0.2087` / `0.2983` | `0.7137 mm` |
| **`5 mm`** | **M1** (`1c`, sin `cls`) | **`0.5874`** | **`2.24 mm`** | **`3`** | `0.5320` / `0.5938` / `0.4000` (`15` FP) | **`0.1976`** / **`0.2810`** | `N/A` |
| **`5 mm`** | **M1_cls** (`1c + cls`) | `0.5725` | `2.83 mm` | `4` | `0.7213` / **`0.6780`** / `0.6400` (`9` FP) | `0.2283` / `0.3167` | `0.5869 mm` |
| **`5 mm`** | **M2** (`5c + cls`) | `0.5556` | `3.00 mm` | `4` | **`0.8000`** / `0.6400` / **`0.8400` (`4` FP)** | `0.2291` / `0.3059` | `1.1959 mm` |

    - **Veredicto honesto de la ablación `M1_cls` vs. `M2`:**
      - **Dónde sumó claramente la anatomía de 4 clases:** sobre el control exacto `M1_cls` (misma `cls_head`, mismas muestras y `mask_soft`), los 4 canales anatómicos aportan **`+0.120` ROC-AUC en `1 mm`**, **`+0.099` en `3 mm`** y **`+0.079` en `5 mm`**, con **`+20` a `+24 pp` de especificidad** (`0.84–0.88` vs. `0.64`, recortando falsos positivos de `9/25` a `3–4/25`), además de mejor ECE en ROI activa y una respuesta de incertidumbre (IC 95 % de diámetro) mucho más sensible a la degradación (`+83.8 %` en `M2` vs. `+16.8 %` en `M1_cls` de `1 → 5 mm`).
      - **Dónde restó la anatomía en el piloto `N=50`:** en segmentación (`Dice` `-0.017` a `-0.027` respecto a `M1_cls` en `1/3/5 mm`) y en sensibilidad de clasificación en `5 mm` (`0.533` vs. `0.667`, dejando `F1` de `0.640` vs. `0.678`). Esto indica que fusionar 4 canales anatómicos desde la capa inicial de entrada con solo `34` pacientes en `train` penaliza ligeramente la segmentación y requiere escalar al cohorte completo (`200–300+` pacientes) o evaluar fusión tardía en el *bottleneck*.
  - **Sub-hito 6.4c — Fusión tardía (`M2_late`), filtro simétrico de componente conexa y calibración `val` a sensibilidad `≥ 90 %` (`scripts/eval_4way_ablation.py`, `models/eval_hito6_4way_ablation.json`):**
    - Entrenado `m2_late_pilot` en RTX 4060 (`3,222,698` params, `+2.2 %` vs. `M1`, mejor época `41/60`, `val_dice=0.7635`, `val_auc=0.7054`, `460.2 s`, `0.965 GB` VRAM): U-Net de segmentación usa exclusivamente CT (1 canal) y rama anatómica ligera 3D (4 canales → `8³`) se concatena únicamente en `cls_head`.
    - **Comparativa simétrica de 4 vías (`test`, `8` pacientes, `T=20` MC Dropout, umbral calibrado en `val` sin mirar `test`):**

| Grosor | Modelo | Dice cons. `≥ 2/4` (`raw → cc`) | HD95 med. (`raw → cc`) | ROC-AUC | Calibrado `val` (`Sens ≥ 90 %`): `thr` → Test `Sens` / `Spec` (`FP/25`) | ROI activa Brier / ECE | IC 95 % ancho (`n=23`) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1 mm`** | **M1** | `0.7938 → 0.7969` | `1.25 → 1.25 mm` | `0.5200` | `0.0007` → `0.900` / `0.000` (`25/25`) | **`0.1302` / `0.2269`** | `N/A` |
| **`1 mm`** | **M1_cls** | `0.7710 → 0.7729` | `1.41 → 1.41 mm` | `0.7400` | `0.3065` → `0.867` / **`0.440`** (`14/25`) | `0.1548` / `0.2583` | `0.5025 mm` |
| **`1 mm`** | **M2_early** | `0.7456 → 0.7517` | `1.41 → 1.41 mm` | **`0.8600`** | `0.1942` → **`0.967`** / `0.320` (`17/25`) | `0.1535` / `0.2473` | `0.6506 mm` |
| **`1 mm`** | **M2_late** | `0.7757 → 0.7807` | `1.41 → 1.37 mm` | `0.7600` | `0.2244` → `0.933` / `0.240` (`19/25`) | `0.1533` / `0.2543` | `0.4629 mm` |
| **`3 mm`** | **M1** | `0.6650 → 0.6650` | `2.00 → 2.00 mm` | `0.5387` | `0.0007` → `0.900` / `0.000` (`25/25`) | **`0.1859` / `0.2780`** | `N/A` |
| **`3 mm`** | **M1_cls** | `0.6423 → 0.6423` | `2.00 → 2.00 mm` | `0.7280` | `0.3065` → `0.867` / **`0.440`** (`14/25`) | `0.2063` / `0.2994` | `0.5410 mm` |
| **`3 mm`** | **M2_early** | `0.6154 → 0.6154` | `2.24 → 2.24 mm` | **`0.8267`** | `0.1942` → **`0.933`** / `0.280` (`18/25`) | `0.2087` / `0.2983` | `0.7137 mm` |
| **`3 mm`** | **M2_late** | `0.6526 → 0.6528` | `2.00 → 2.00 mm` | `0.7560` | `0.2244` → `0.900` / `0.360` (`16/25`) | `0.2035` / `0.2973` | `0.5079 mm` |
| **`5 mm`** | **M1** | `0.5874 → 0.5875` | `2.24 → 2.24 mm` | `0.5320` | `0.0007` → `0.867` / `0.000` (`25/25`) | **`0.1976` / `0.2810`** | `N/A` |
| **`5 mm`** | **M1_cls** | `0.5727 → 0.5727` | `2.83 → 2.83 mm` | `0.7213` | `0.3065` → `0.867` / **`0.480`** (`13/25`) | `0.2282` / `0.3171` | `0.5236 mm` |
| **`5 mm`** | **M2_early** | `0.5558 → 0.5580` | `3.00 → 2.83 mm` | **`0.7920`** | `0.1942` → **`0.933`** / `0.400` (`15/25`) | `0.2298` / `0.3086` | `1.1096 mm` |
| **`5 mm`** | **M2_late** | `0.5859 → 0.5861` | `2.24 → 2.24 mm` | `0.7173` | `0.2244` → `0.900` / `0.400` (`15/25`) | `0.2218` / `0.3118` | `0.5537 mm` |

    - **Veredicto honesto del Sub-hito 6.4c:**
      - **`M2_late` recupera casi toda la segmentación** (`+0.030` a `+0.037` Dice sobre `M2_early` en `1/3/5 mm`, prácticamente empatando con `M1` en `5 mm`: `0.5861` vs. `0.5875`), **pero pierde la ventaja de clasificación de la fusión temprana** (`AUC 0.760/0.756/0.717` vs. `M2_early 0.860/0.827/0.792`), demostrando que la discriminación de *mimics* vasculares requiere interacción espacial CT–anatomía en alta resolución y no solo concatenación tardía en `8³`.
      - El filtro simétrico `keep_central_connected_component` produce mejoras pequeñas y limpias (`+0.002` a `+0.006` Dice en `1 mm`, reducción de HD95 en `M2_late` `1 mm` y `M2_early` `5 mm`) sin degradar ningún caso.
      - Bajo umbral calibrado en `val` (`Sens ≥ 90 %`), `M1` colapsa a `Spec = 0.000` (`25/25` FP), mientras `M2_early` sostiene sensibilidad `93.3–96.7 %` en `test`; no obstante, calibrar el percentil 10 sobre solo `28` positivos en `val` penaliza la especificidad (`0.28–0.40` vs. `0.84–0.88` a umbral `0.5`), confirmando la necesidad de escalar a `200–300+` pacientes.
- **Suite de verificación ejecutada en `lung-venv`:**
  - `python -m mypy src tests`: `Success: no issues found in 22 source files` (exit `0`).
  - `python -m ruff check src scripts tests`: `All checks passed!` (exit `0`).
  - `python -m pytest -q`: **`55 passed in 4.85s`** (exit `0`).

### Pendiente de ejecución (Deuda científica para cierre del Hito 6)
- Sub-hito **6.5**: blindaje de ingesta (`~888` pacientes limpios de LIDC-IDRI), reentrenamiento de la ablación de 4 vías con potencia estadística real en subsólidos y calibración estable en `val`, más evaluación externa *zero-shot* única en **LNDb**. Ver contrato completo en [docs/deuda_cientifica_y_escalado.md](../deuda_cientifica_y_escalado.md).
