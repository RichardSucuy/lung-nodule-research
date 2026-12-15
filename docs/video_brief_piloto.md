# Brief Editorial para Video Técnico en Remotion — Validación Piloto (`N = 50`)

**Duración objetivo:** `75–85 segundos` (`1920 × 1080`, `30 fps`, estética técnica sobria sobre fondo oscuro `#0F172A`).  
**Propósito:** Divulgación científica y demostración de avance técnico del proyecto **UTMACH · ALIDIA (Machala, El Oro, Ecuador)** sobre el corte congelado del **piloto `N = 50` (Hito 6: `[PILOTO VALIDADO — PENDIENTE ESCALADO]`)**.

---

## 1. Reglas editoriales estrictas (Prohibición de *overclaiming*)

1. **Etiqueta obligatoria de alcance:** En la pantalla inicial y en la escena de métricas debe aparecer de forma explícita: **`Validación piloto (N = 50 pacientes, test n = 8) — Herramienta experimental de apoyo a segunda lectura, no dispositivo clínico validado`**.
2. **Prohibido afirmar superioridad global de `M2`:** Debe mostrarse con igual claridad **dónde gana `M2_early`** (reducción de falsos positivos `nonNodule`: `ROC-AUC 0.860 → 0.827 → 0.792`, `+0.08` a `+0.12` sobre `M1_cls`) y **dónde pierde en el piloto `N=50`** (Dice 3D frente a `M1`: `0.752` vs. `0.797` en `1 mm`).
3. **Prohibido mencionar resultados en LNDb o en `888` pacientes como completados:** Ambos son trabajo futuro explícito de la escena de cierre.
4. **Trazabilidad total:** Ningún número puede redondearse artificialmente hacia arriba ni inventarse; todas las cifras provienen de `data/processed/manifest.csv`, `data/processed/splits.json`, `models/eval_hito6_uncertainty.json` y `models/eval_hito6_4way_ablation.json`.

---

## 2. Inventario exacto de assets para copiar a `public/` en Remotion

Copiar estos **8 archivos PNG** desde `exports/video_assets/` hacia `public/assets/` del repositorio de Remotion:

| Archivo en `exports/video_assets/` | Contenido verificado | Escena sugerida |
| :--- | :--- | :---: |
| `3d_anatomy_LIDC-IDRI-0027_nodule_02.png` | Render 3D PyVista: predicción `M2_early` (`Dice 0.773`) + arterias (cian), venas (azul), vías aéreas (verde); `Diam 8.48 mm`, `IC95 [7.69, 9.04]`, **alerta Lung-RADS `8.0 mm`** | Escena 3 / 4 |
| `3d_uncertainty_LIDC-IDRI-0027_nodule_02.png` | Superficie 3D coloreada por incertidumbre epistémica (`std_prob`, MC `T=20`) + vasos de referencia | Escena 4 |
| `3d_anatomy_LIDC-IDRI-0039_nodule_02.png` | Render 3D PyVista de nódulo **yuxtavascular** (`M2_early Dice 0.812` vs. `M1 0.806`, `Diam 6.87 mm`, `IC95 [6.71, 6.96]`) | Escena 3 |
| `3d_uncertainty_LIDC-IDRI-0039_nodule_02.png` | Superficie 3D yuxtavascular coloreada por `std_prob` (concentración de incertidumbre en interfaz vascular) | Escena 4 |
| `chart_4way_ablation_1_3_5mm.png` | Gráfica 3 paneles (`1920×720`): Dice 3D (`cc`), ROC-AUC `nonNodule` (`n=25`) y ancho IC 95 % (`mm`) en `1 → 3 → 5 mm` | Escena 5 |
| `axial_01_lungrads_alert_LIDC-IDRI-0027_nodule_02.png` | 4 paneles axiales: CT, `mask_soft` real, contornos GT/M1/M2 y mapa de calor `std_prob` (caso alerta `8 mm`) | Escena 2 / 4 |
| `axial_02_juxtavascular_LIDC-IDRI-0039_nodule_02.png` | 4 paneles axiales de caso yuxtavascular | Escena 2 |
| `axial_03_high_dice_LIDC-IDRI-0039_nodule_05.png` | 4 paneles axiales de caso con alto acuerdo de segmentación | Escena 2 |

---

## 3. Guion estructurado por escenas (`80 segundos`)

### Escena 1 — Apertura y problema clínico (`0:00 – 0:10`, `10 s`)
- **Visual:** Título tipográfico limpio sobre fondo `#0F172A` + badge `UTMACH · ALIDIA · Piloto N=50`.
- **Texto en pantalla:**
  - *Caracterización 3D de Nódulos Pulmonares con Contexto Anatómico e Incertidumbre Calibrada*
  - Subtítulo: *Prototipo experimental de apoyo a segunda lectura en TC (no dispositivo clínico).*
- **Locución / narración:** En tomografía torácica, los vasos sanguíneos adyacentes generan falsos positivos y el grosor de corte varía entre hospitales. Construimos un pipeline 3D reproducible que integra anatomía vascular, variabilidad real entre radiólogos e incertidumbre cuantificada.

### Escena 2 — Datos verificados y rigor sin fuga (`0:10 – 0:22`, `12 s`)
- **Visual:** Transición hacia `axial_02_juxtavascular_LIDC-IDRI-0039_nodule_02.png` y `axial_03_high_dice_LIDC-IDRI-0039_nodule_05.png` con contadores animados.
- **Cifras verificadas en pantalla:**
  - `50` pacientes LIDC-IDRI · `320` parches isotrópicos `64³` (`1.0 × 1.0 × 1.0 mm`)
  - `168` positivos (`125` consenso `≥ 2/4` · `67` yuxtavasculares) + `152` negativos difíciles `nonNodule` (`0` contaminación positiva ni micronódulos `< 3 mm`)
  - Partición estricta por paciente (`34 / 8 / 8`, `seed = 42`, **`0` fuga**) · `55` pruebas automatizadas en verde.

### Escena 3 — Contexto anatómico 3D de 4 clases (`0:22 – 0:36`, `14 s`)
- **Visual:** Zoom suave sobre `3d_anatomy_LIDC-IDRI-0039_nodule_02.png` y luego `3d_anatomy_LIDC-IDRI-0027_nodule_02.png`.
- **Texto en pantalla:**
  - 4 clases canónicas (`TotalSegmentator`): **Arterias (cian)** · **Venas (azul)** · **Vías aéreas y pared (verde)** · **Nódulo predicho (coral)**.
  - Caso yuxtavascular `LIDC-IDRI-0039/nodule_02`: `M2_early Dice = 0.812` (`M1 = 0.806`), `Diámetro = 6.87 mm (IC 95 % [6.71, 6.96])`.

### Escena 4 — Incertidumbre MC Dropout (`T = 20`) y alertas Lung-RADS (`0:36 – 0:50`, `14 s`)
- **Visual:** Split-screen con `axial_01_lungrads_alert_LIDC-IDRI-0027_nodule_02.png` y `3d_uncertainty_LIDC-IDRI-0027_nodule_02.png` (pasando luego a `3d_uncertainty_LIDC-IDRI-0039_nodule_02.png`).
- **Texto en pantalla:**
  - Caso `LIDC-IDRI-0027/nodule_02`: `Diámetro = 8.48 mm`, **`IC 95 % [7.69, 9.04] mm`** → **Alerta de cruce de umbral Lung-RADS (`8.0 mm`)**.
  - En `test` (`1 mm`): `6 / 23` nódulos con consenso `≥ 2/4` activan alerta de frontera (`6 / 8 / 15 mm`).
  - Bajo degradación `1 → 3 → 5 mm`, el ancho medio del IC 95 % crece de forma monótona: `0.651 → 0.714 → 1.110 mm`.

### Escena 5 — Ablación causal de 4 vías y estrés `1 → 3 → 5 mm` (`0:50 – 1:08`, `18 s`)
- **Visual:** Pantalla completa de `chart_4way_ablation_1_3_5mm.png` con llamadas secuenciales a los 3 paneles.
- **Cifras verificadas en pantalla (balance honesto):**
  - **Ganancia causal de los 4 canales anatómicos (`nonNodule` FP, `n=25`):** `M2_early` logra **`ROC-AUC 0.860 (1 mm) · 0.827 (3 mm) · 0.792 (5 mm)`**, superando en **`+0.08` a `+0.12` AUC** al control exacto sin anatomía `M1_cls` (`0.740 · 0.728 · 0.721`) y a `M1` (`0.520 · 0.539 · 0.532`).
  - **Compromiso real en el piloto `N=50`:** en segmentación (`Dice cc`, `n=23`), `M1` (`0.797 · 0.665 · 0.588`) y `M2_late` (`0.781 · 0.653 · 0.586`) superan a `M2_early` (`0.752 · 0.615 · 0.558`), mostrando que la fusión tardía protege el Dice pero pierde la ventaja de clasificación (`AUC 0.760 → 0.717`).

### Escena 6 — Hoja de ruta honesta y cierre (`1:08 – 1:20`, `12 s`)
- **Visual:** Línea de tiempo limpia con 3 hitos futuros + afiliación UTMACH · ALIDIA + URL del repositorio.
- **Texto en pantalla:**
  1. **Escalado a `~888` pacientes limpios de LIDC-IDRI** (blindaje de ingesta, potencia real en subsólidos y calibración estable en `val`).
  2. **Evaluación externa *zero-shot* única en LNDb** (mantenida virgen).
  3. **Hito 7:** Aplicación web abierta con visor 3D interactivo y reporte con intervalos Lung-RADS.
- **Nota al pie:** *Código abierto para investigación reproducible · Datos LIDC-IDRI bajo licencia CC BY 3.0.*
