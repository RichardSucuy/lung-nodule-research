# Segmentación 3D de Nódulos Pulmonares

**Estado:** Trabajo en desarrollo (Hito 5 en curso) | **Afiliación:** UTMACH - ALIDIA (Machala, Ecuador).

> **Alcance:** Herramienta experimental de apoyo a la investigación y segunda lectura 3D por ROI. No constituye un dispositivo médico validado para diagnóstico clínico autónomo y no debe utilizarse para decisiones terapéuticas.

---

## Propósito y diferenciación científica

1. **Producto objetivo:** Asistente reproducible de caracterización tridimensional de nódulos pulmonares orientado a la realidad clínica de Latinoamérica, donde coexisten adquisiciones CT con cortes heterogéneos y una alta necesidad de soporte para segunda lectura.
2. **Contexto anatómico de 4 clases:** Segmentación explícita de `lung_arteries`, `lung_veins`, `lung_airways` y `lung_airways_wall` mediante `TotalSegmentator 2.18.0` (remapeo canónico `uint8` `0..4`), combinada con negativos difíciles reales (`nonNodule` de LIDC-IDRI) y atributos radiológicos del XML (`texture`, `spiculation`, `lobulation`, `margin`, `malignancy`, `subtlety`, `sphericity`, `calcification`).
3. **Incertidumbre con significado clínico:** Consenso suave de 4 radiólogos (`mask_soft`) combinado con *MC Dropout*, traducido a intervalos de confianza en diámetro/volumen y alertas de zona límite frente a umbrales de guías clínicas (Lung-RADS).
4. **Robustez ante cambio de dominio:** Evaluación controlada bajo degradación a cortes gruesos (`3 mm` y `5 mm`) y validación externa *zero-shot* fuera de dominio.

---

## Arquitectura del pipeline (End-to-End)

```mermaid
flowchart LR
    A["DICOM + XML<br/>(LIDC-IDRI)"] --> B["Consenso 4 lectores<br/>+ Atributos + nonNodule"]
    B --> C["Resampling isotrópico<br/>(1×1×1 mm)"]
    C --> D["TotalSegmentator<br/>4 clases anatómicas"]
    C --> E["Parches 64³<br/>+ Splits por paciente"]
    D --> E
    E --> F["3D U-Net M1 vs. M2<br/>+ MC Dropout"]
    F --> G["Estrés 3–5 mm<br/>+ Test Externo LNDb"]
    G --> H["Visor 3D<br/>+ Reporte Clínico"]
```

---

## Diseño experimental (Hito 6)

| Configuración | Arquitectura y entradas | Objetivo / Salidas |
| :--- | :--- | :--- |
| **M1 (Baseline)** | 3D U-Net (`PyTorch` / `MONAI`), 1 canal (`CT` normalizado) | Segmentación binaria sobre consenso `≥ 2/4`. |
| **M2 (Propuesto)** | 3D U-Net (`PyTorch` / `MONAI`), `CT` + mapa anatómico de 4 clases | Target suave `mask_soft`, clasificación `nodule` vs. `nonNodule` e incertidumbre por *MC Dropout*. |

**Evaluación estratificada obligatoria (semilla fija, cero fuga por paciente):**
- **Segmentación:** Dice 3D y HD95 estratificados en nódulos aislados vs. yuxtavasculares y sólidos vs. subsólidos.
- **Reducción de falsos positivos:** AUC y F1 sobre negativos difíciles reales (`nonNodule`).
- **Calibración de incertidumbre:** ECE y Brier Score frente a la variabilidad inter-lector.
- **Dominio y generalización:** pruebas de estrés bajo degradación a cortes de `3 mm` y `5 mm`, más evaluación externa *zero-shot* en LNDb.

---

## Conjuntos de datos

| Rol | Conjunto de datos | Fuente / Licencia | Alcance |
| :--- | :--- | :--- | :--- |
| **Actual** (entrenamiento y validación interna) | **LIDC-IDRI** | [NCI Imaging Data Commons (IDC)](https://portal.imaging.datacommons.cancer.gov/) / [TCIA LIDC-IDRI](https://www.cancerimagingarchive.net/collection/lidc-idri/) · `CC BY 3.0` | Piloto actual: `50` pacientes / `168` nódulos. Escalado planificado: `200–300+` pacientes. |
| **Siguiente** (validación externa *zero-shot*) | **LNDb** (Lung Nodule Database) | [LNDb Grand Challenge](https://lndb.grand-challenge.org/) | Evaluación fuera de dominio sin reentrenamiento. |

---

## Evidencia visual verificada (`LIDC-IDRI-0001`)

### 1. Reconstrucción de superficie 3D (Hito 3)
![Reconstrucción de malla 3D de LIDC-IDRI-0001](docs/assets/lidc0001_mesh_3d.png)

*Superficie Marching Cubes del consenso `≥ 2/4` (`7,764.31 mm³` voxelizado vs. `7,711.22 mm³` en malla, error relativo `0.68 %`). Izquierda: malla original sin suavizar con aristas (referencia geométrica). Derecha: suavizado ligero para visualización.*

### 2. Parche isotrópico `64³` y acuerdo inter-lector (Hito 4)
![Parche 64x64x64 y votos inter-lector de LIDC-IDRI-0001](docs/assets/lidc0001_patch_preview.png)

*Planos axial (`z=30`), coronal (`y=32`) y sagital (`x=32`) a `1.0 × 1.0 × 1.0 mm`. Gris: CT normalizado (`[-1000, 400] HU → [0, 1]`). Mapa `turbo`: votos de radiólogos (`1` azul/cian a `4` rojo). Contorno rojo: consenso `≥ 2/4` (`mask_complete = True`, error volumétrico `0.74 %`, `d_diff = 0.061 mm`).*

### 3. Alineación de contexto vascular con TotalSegmentator (Benchmark Hito 5)
![Alineación de vasos pulmonares TotalSegmentator en LIDC-IDRI-0001](docs/assets/lidc0001_vessels_check.png)

*Verificación espacial en los tres planos ortogonales de `nodule_01` (`64³`). Gris: CT isotrópico. Cian: unión vascular (`lung_arteries | lung_veins`, `6,140` vóxeles en el parche, `2.34 %`). Contorno rojo: consenso `≥ 2/4` (`93` vóxeles de contacto/solapamiento, `1.21 %` del nódulo).*

---

## Hoja de ruta (Hitos 1–7)

| Hito | Estado | Objetivo / Entregable clave | Criterio de verificación |
| :--- | :---: | :--- | :--- |
| **Hito 1** | `[COMPLETADO]` | Reconstrucción y validación de volumen CT DICOM (`LIDC-IDRI-0001`). | `133` cortes válidos (`133×512×512`), rango `-2048..3071 HU`, `SeriesInstanceUID` verificado. |
| **Hito 2** | `[COMPLETADO]` | Localización de XML y enlace de contornos por `SOPInstanceUID`. | `1,319` XML revisados (`0` errores), `4` sesiones alineadas sobre DICOM exacto. |
| **Hito 3** | `[COMPLETADO]` | Agrupación inter-lector, máscaras de consenso y malla 3D (`VTP`/`STL`). | Dice inter-lector `0.8450–0.9041`, error volumétrico de malla `0.68 %`. |
| **Hito 4** | `[COMPLETADO]` | Pipeline modular (`src/lung_nodule/`), resampling `1³ mm`, QA estratificado y lote piloto. | `50` pacientes, `168` nódulos, `100 %` QA estratificado (`d_diff` máx. `0.389 mm`), `100 %` `mask_complete`, `20` tests en verde. |
| **Hito 5** | `[EN CURSO]` | Contexto anatómico 4 clases (`TotalSegmentator`), negativos `nonNodule`, atributos XML y splits anti-fuga `70/15/15`. | Contrato cerrado (`docs/hitos/hito-5.md`) + benchmark RTX 4060 (`56.9 s/paciente`, `1.96 GB` VRAM). Cierre: `0` negativos contaminados, `0` fuga entre splits, `100 %` alineación. |
| **Hito 6** | `[PENDIENTE]` | Entrenamiento y comparación `M1` (Baseline) vs. `M2` (contexto anatómico + `mask_soft` + `nonNodule` + *MC Dropout*). | Métricas estratificadas (aislados vs. yuxtavasculares, sólidos vs. subsólidos), AUC/F1 en `nonNodule` y pruebas de estrés `3–5 mm`. |
| **Hito 7** | `[PENDIENTE]` | Calibración de incertidumbre, validación externa *zero-shot* en LNDb y visor 3D / reporte clínico experimental. | ECE/Brier verificados, evaluación externa sin reentrenamiento y reporte reproducible con intervalos de confianza. |

---

## Stack técnico, infraestructura y estructura del repositorio

- **Stack:** `Python 3.12`, `SimpleITK`, `TotalSegmentator 2.18.0`, `PyTorch` / `MONAI`, `PyVista`, `pytest`, `mypy`, `ruff`.
- **Infraestructura:** Piloto de 50 pacientes en GPU local (`NVIDIA GeForce RTX 4060 Laptop 8 GB`); escalado a `200–300+` pacientes y entrenamientos finales en GPU en la nube (`Modal Labs L4 / A10G`).

```text
configs/                     Parámetros declarativos (preprocess.yaml)
data/                        Datos raw, interim y processed (ignorado por Git)
docs/
├── avance_tecnico.md        Decisiones de diseño (ADR) e historial técnico
├── assets/                  Figuras ligeras de referencia (LIDC-IDRI-0001)
└── hitos/                   Contratos y resultados verificados (hito-1..5.md)
scripts/                     Orquestadores CLI y scripts legacy_single_case/
src/lung_nodule/             Paquete modular y tipado del pipeline
tests/                       Suite de pruebas unitarias (pytest)
GEMINI.md                    Invariantes científicos y protocolo de trabajo
```

### Verificación en `lung-venv` (Windows)

```powershell
.\lung-venv\Scripts\Activate.ps1
.\lung-venv\Scripts\python.exe -m pip install -e .

.\lung-venv\Scripts\python.exe -m mypy src tests
.\lung-venv\Scripts\python.exe -m ruff check src scripts tests
.\lung-venv\Scripts\python.exe -m pytest -q
```

### Navegación documental
- [docs/avance_tecnico.md](docs/avance_tecnico.md) — Registro de decisiones de diseño, estado verificado y contexto metodológico.
- [docs/hitos/hito-1.md](docs/hitos/hito-1.md) · [docs/hitos/hito-2.md](docs/hitos/hito-2.md) · [docs/hitos/hito-3.md](docs/hitos/hito-3.md) · [docs/hitos/hito-4.md](docs/hitos/hito-4.md) · [docs/hitos/hito-5.md](docs/hitos/hito-5.md) — Contratos técnicos y resultados verificados por fase.
- [GEMINI.md](GEMINI.md) — Invariantes técnicos obligatorios y protocolo de verificación.

---

## Contribuciones y colaboración

Se invita a investigadores, desarrolladores y especialistas en radiología o neumología a colaborar mediante *Issues*, *Pull Requests* o contacto directo con el equipo. El software resultante de esta investigación se compartirá como aplicación abierta con el propósito de aportar tanto a la investigación reproducible como a la práctica técnica y clínica de segunda lectura.

---

## Equipo y contacto

| Integrante | Afiliación | Perfiles | Correo |
| :--- | :--- | :--- | :--- |
| **Ing. Richard Sucuy** (Contacto principal) | UTMACH - ALIDIA | [LinkedIn](https://www.linkedin.com/in/richard-sucuy-zhingre/) · [Google Scholar](https://scholar.google.com/citations?hl=es&user=27UWaoYAAAAJ) | richarsucuy@hotmail.com |
| **Ing. Karla Aguilar** | Beesmart - ALIDIA | [LinkedIn](https://www.linkedin.com/in/karla160401/) | raliuga2001@gmail.com |
| **Est. Josué Malla** | UTMACH - ALIDIA - REINTE Club | [LinkedIn](https://www.linkedin.com/in/manuel-josue-malla/) | mmalla1@outlook.com |
| **PhD. Eduardo Tusa** | UTMACH | [LinkedIn](https://www.linkedin.com/in/eduardo-tusa/) · [Google Scholar](https://scholar.google.com/citations?hl=es&user=ocQ7xzUAAAAJ&hl=es) | — |

---

## Licencia y atribución de datos

El código de este repositorio se distribuye para fines de investigación abierta (sujeto a la licencia definida en el repositorio).

Los datos de imágenes y anotaciones utilizados provienen de la colección **LIDC-IDRI**, distribuida bajo licencia **Creative Commons Attribution 3.0 Unported (`CC BY 3.0`)** a través de The Cancer Imaging Archive (TCIA) y NCI Imaging Data Commons (IDC).

> *The authors acknowledge the National Cancer Institute and the Foundation for the National Institutes of Health, and their critical role in the creation of the free publicly available LIDC/IDRI Database used in this study.*
