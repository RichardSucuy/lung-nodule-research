# Deuda Científica y Plan de Escalado (Hito 6: Piloto `N=50` → Cohorte Completo)

**Estado del Hito 6:** `[PILOTO VALIDADO — PENDIENTE ESCALADO]`  
**Fecha de corte:** 2026-12-15 · Cohorte piloto congelado: `50` pacientes LIDC-IDRI (`320` muestras: `168` positivos, `152` negativos `nonNodule`; splits `34/8/8`, `seed=42`, `0` fuga).

---

## 1. Por qué NO se cierra el Hito 6 con el piloto `N=50`

El piloto de 50 pacientes cumplió su objetivo de ingeniería y validación causal preliminar: confirmó el pipeline end-to-end sin fuga de datos, demostró la contribución causal de los 4 canales anatómicos en rechazo de falsos positivos (`M2_early` vs. `M1_cls`: `+0.079` a `+0.120` ROC-AUC en `1/3/5 mm`) y reveló el compromiso arquitectónico entre fusión temprana (`M2_early`) y fusión tardía (`M2_late`).

Sin embargo, **no tiene potencia estadística suficiente para validez clínica ni publicación (MICCAI / LXAI)** por cuatro razones objetivas verificadas en nuestros datos:

1. **Estrato subsólido vacío en consenso `≥ 2/4` en `test` (`n = 0`):** los `2` nódulos subsólidos (`texture ≤ 3.0`) que cayeron en el split `test` (`LIDC-IDRI-0006/nodule_04` y `LIDC-IDRI-0026/nodule_02`) tienen `reader_count == 1`. No es posible reportar Dice/HD95 en subsólidos con consenso multi-lector sin escalar la cohorte.
2. **Alta varianza en la calibración de umbral clínico (`Sens ≥ 90 %`):** calibrar el percentil 10 de sensibilidad sobre solo `28` positivos en `val` hace que un único caso difícil desplace el umbral de `M2_early` a `0.1942`, desplomando su especificidad en `test` de `0.880` (a `0.5`) a `0.320` (a `0.1942`). Con `~130` pacientes en `val` (`~350+` positivos), el punto operativo de alta sensibilidad será estable.
3. **Correlación incertidumbre–error sin significancia estadística todavía:** `Spearman(std_prob, 1 - Dice)` en `test` dio signo positivo consistente (`rho = +0.235, p = 0.280` en `n=23`; `rho = +0.293, p = 0.116` en `n=30`), pero requiere `n > 100` nódulos de prueba para validar significancia (`p < 0.05`) e intervalos de confianza estrechos.
4. **Brecha de segmentación de `M2_early` en régimen de pocos datos (`N=34` train):** con solo `34` pacientes en entrenamiento, inyectar 5 canales y doble tarea penaliza `-0.025` a `-0.048` en Dice respecto a `M1_cls`/`M1`. Escalar a `~620` pacientes en `train` permite verificar si esta brecha desaparece o si conviene una arquitectura híbrida (p. ej. atención/gating anatómico multiescala).

---

## 2. Deuda técnica de ingesta para escalar a `~888` pacientes limpios de LIDC-IDRI

Antes de correr el preprocesamiento sobre la colección completa de LIDC-IDRI (`1,010` pacientes en TCIA/IDC, de los cuales `~888` cumplen criterios estándar LUNA16/LIDC de calidad CT), es obligatorio blindar `src/lung_nodule/io_dicom.py` y el orquestador batch con tres salvaguardas:

1. **Cuarentena automática de DICOMs corruptos o incompletos:**
   - Capturar excepciones de lectura (`InvalidDicomError`, falta de `ImagePositionPatient`, saltos anómalos de espaciado Z o cortes faltantes dentro de una serie) sin abortar el lote completo.
   - Registrar todo paciente/serie descartado en un archivo explícito `data/processed/quarantine.csv` con `patient_id`, `series_uid` y `reason`.
2. **Selección determinista de serie CT en estudios multiserie:**
   - En LIDC-IDRI muchos pacientes contienen múltiples series (scout/localizer, reconstrucciones mediastinales vs. pulmonares, estudios longitudinales).
   - Seleccionar únicamente la serie axial CT (`Modality == "CT"`, orientación axial válida, ≥ 40 cortes) cuyo `SeriesInstanceUID` coincida exactamente con el XML de anotaciones LIDC-IDRI.
3. **Filtro de grosor de corte nativo `≤ 3.0 mm`:**
   - Excluir de entrenamiento/evaluación base los estudios con `slice_thickness > 3.0 mm` (estándar LUNA16) para evitar mezclar cortes gruesos nativos dentro del conjunto limpio de `1 mm` y no contaminar el experimento controlado de degradación `1 mm → 3 mm → 5 mm`.

---

## 3. Reentrenamiento de la ablación de 4 vías a escala completa

Sobre los `~888` pacientes limpios (splits estrictos por paciente `70/15/15` → aprox. `622` train / `133` val / `133` test, `seed=42`, `0` fuga):

- Reentrenar en igualdad de condiciones los 4 modelos ya implementados y verificados:
  1. **`M1`** (1 canal CT, consenso `≥ 2/4`, sin `cls_head`).
  2. **`M1_cls`** (1 canal CT, `mask_soft`, con `cls_head` y MC Dropout).
  3. **`M2_early`** (5 canales CT + anatomía en entrada temprana, `mask_soft`, `cls_head` y MC Dropout).
  4. **`M2_late`** (segmentación solo CT + rama anatómica tardía en `8³` para `cls_head`).
- Evaluar significancia estadística pareada por paciente/nódulo (bootstrap estratificado / Wilcoxon pareado) sobre:
  - Dice 3D y HD95 (con `keep_central_connected_component` simétrico) en **aislados vs. yuxtavasculares** y **sólidos vs. subsólidos** (con suficiente `n` en consenso `≥ 2/4`).
  - Reducción de falsos positivos `nonNodule` (ROC-AUC y especificidad al umbral calibrado en `val` `Sens ≥ 90 %`).
  - Calibración en ROI activa (Brier/ECE), correlación Spearman `std_prob` vs. `(1 - Dice)` y respuesta de ancho de IC 95 % bajo degradación `3 mm` y `5 mm`.
  - Extender a múltiples semillas (`seed ∈ {42, 1337, 2027}`) en la corrida final publicable.

---

## 4. Evaluación externa *zero-shot* única sobre LNDb (mantenida virgen)

- **Regla inviolable:** el conjunto externo **LNDb** (*Lung Nodule Database*) se mantiene **completamente virgen** durante toda la fase de desarrollo, selección de arquitectura y ajuste de umbrales en LIDC-IDRI.
- Solo una vez congelados los checkpoints definitivos del cohorte completo `~888` y sus umbrales calibrados en `val` de LIDC-IDRI, se ejecutará una **única evaluación *zero-shot*** (sin reentrenamiento ni ajuste de hiperparámetros) reportando Dice, HD95, ROC-AUC, sensibilidad/especificidad al umbral congelado y calibración de incertidumbre fuera de dominio.

---

## 5. Estrategia de cómputo (RTX 4060 local vs. Modal Labs)

| Fase | Volumen estimado | GPU local (`RTX 4060 8 GB`) | GPU en la nube (`Modal Labs L4 / A10G`) |
| :--- | :--- | :--- | :--- |
| **TotalSegmentator 4 clases (`~888` pac.)** | `~888` CT (`~57 s/pac.` local) | `~14 h` continuas (viable en tandas reanudables de 50–100 pac. gracias a `data/interim/anatomy/`) | `~1.5–2.5 h` en paralelo (4–8 workers L4), caché persistida en Volume |
| **Entrenamiento 4 modelos (`M1`, `M1_cls`, `M2_early`, `M2_late`)** | `~3,000+` parches (`60` épocas, AMP) | `~1.5–2.0 h` por modelo (`~6–8 h` los 4) | `~20–30 min` por modelo en A10G/L4 (permite multi-seed) |
| **Estrés `3 mm` + `5 mm` sobre `test` (`~133` pac.)** | `266` corridas TotalSegmentator | `~4.2 h` en tandas reanudables (`data/interim/stress_test/`) | `~30–45 min` en paralelo |

**Recomendación operativa:** aprovechar el diseño 100 % reanudable por caché (`data/interim/anatomy/` y `data/interim/stress_test/`) para depurar el blindaje de ingesta localmente en una tanda de 100 pacientes en RTX 4060, y ejecutar el escalado a `~888` pacientes + entrenamiento multi-seed en **Modal Labs (`L4`/`A10G`)**.
