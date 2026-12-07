# Segmentación 3D de Nódulos Pulmonares

Prototipo de investigación reproducible para la **segmentación tridimensional de nódulos pulmonares en CT torácico**, combinando **contexto anatómico vascular/vías aéreas** (para reducir falsos positivos) y **estimación de incertidumbre inter-lector** a partir de múltiples radiólogos de **LIDC-IDRI**.

> **Alcance y uso responsable:** Herramienta experimental de apoyo diagnóstico para investigación académica. **No** constituye un sistema clínico ni un dispositivo médico validado y no debe emplearse para diagnóstico, tratamiento ni toma de decisiones médicas.

---

## Arquitectura del pipeline (End-to-End)

```mermaid
flowchart LR
    A["DICOM + XML<br/>(LIDC-IDRI)"] --> B["Consenso 4 lectores<br/>(mask_votes + mask_soft)"]
    B --> C["Resampling isotrópico<br/>(1×1×1 mm, QA estratificado)"]
    C --> D["Contexto anatómico<br/>(vasos / vías aéreas)"]
    C --> E["Parches 64³<br/>(CT HU norm + máscaras)"]
    D --> E
    E --> F["3D U-Net + Incertidumbre<br/>(Hitos 5–7, próximo)"]
    F --> G["Visor 3D<br/>(VTP / STL / overlays)"]
```

---

## Galería de resultados verificados (`LIDC-IDRI-0001`)

### 1. Reconstrucción de superficie 3D (Hito 3)
![Reconstrucción de malla 3D de LIDC-IDRI-0001](docs/assets/lidc0001_mesh_3d.png)

*Malla Marching Cubes generada desde el consenso `≥ 2/4` (`7,764.31 mm³` voxelizado vs. `7,711.22 mm³` en malla, error relativo `0.68 %`). Izquierda (gris azulado con aristas): malla original sin suavizar usada como referencia geométrica. Derecha (rojo): versión con suavizado ligero para visualización.*

### 2. Parche isotrópico `64³` y mapa de acuerdo inter-lector (Hito 4)
![Parche 64x64x64 y votos inter-lector de LIDC-IDRI-0001](docs/assets/lidc0001_patch_preview.png)

*Tres planos ortogonales (axial `z=30`, coronal `y=32`, sagital `x=32`) del parche isotrópico `64 × 64 × 64` a `1.0 mm`. Fondo en escala de grises: CT normalizado (`[-1000, 400] HU → [0, 1]`). Mapa de calor `turbo`: número de radiólogos por vóxel (`1` azul/cian a `4` rojo). Contorno rojo: consenso binario `≥ 2/4` (`mask_complete = True`, error de volumen `0.74 %`, `d_diff = 0.061 mm`).*

### 3. Alineación de contexto vascular con TotalSegmentator (Benchmark pre-Hito 6)
![Alineación de vasos pulmonares TotalSegmentator en LIDC-IDRI-0001](docs/assets/lidc0001_vessels_check.png)

*Verificación de alineación espacial en los tres planos ortogonales de `nodule_01` (`64³`). Fondo gris: CT isotrópico. Cian semitransparente: unión vascular (`lung_arteries | lung_veins`, `6,140` vóxeles en el parche, `2.34 %`) inferida con TotalSegmentator (`56.94 s`, pico VRAM `1.957 GB` en RTX 4060 Laptop). Contorno rojo: consenso `≥ 2/4` del nódulo (`93` vóxeles de contacto/solapamiento en el borde vascular, `1.21 %` del nódulo).*

---

## Estado del proyecto y métricas clave

**Punto actual:** **Hito 4 cerrado** (`50/50` pacientes procesados en lote, `168` nódulos extraídos en parches `64³`, **`100 %` QA estratificado** y **`100 %` `mask_complete`**, `20` pruebas unitarias aprobadas) y **benchmark de TotalSegmentator (`lung_vessels`) validado en GPU RTX 4060**. Todavía no hay modelos de Deep Learning entrenados ni evaluados.

| Hito | Alcance | Estado | Métricas verificadas |
| :--- | :--- | :---: | :--- |
| **Hito 1** | Reconstrucción y validación CT DICOM (`LIDC-IDRI-0001`) | Completado | `133` cortes válidos (`133×512×512`), rango `-2048..3071 HU` |
| **Hito 2** | Localización XML y enlace de contornos por `SOPInstanceUID` | Completado | `1,319` XML revisados, `4` sesiones de lectura alineadas |
| **Hito 3** | Consenso inter-lector y reconstrucción 3D (VTP / STL) | Completado | Dice inter-lector `0.8450–0.9041`, error malla `0.68 %` |
| **Hito 4** | Pipeline modular, resampling `1³ mm`, QA estratificado y lote piloto | **Completado** | `50` pacientes, `168` nódulos, `100 %` QA (`d_diff` máx. `0.389 mm`), `20` tests |
| **Hito 5** | Línea base de segmentación 3D (Deep Learning, split por paciente) | Pendiente | — |
| **Hito 6** | Integración de contexto vascular/vías aéreas y reducción de FP | Pendiente | Benchmark `lung_vessels` validado (`56.9 s`, `1.96 GB` VRAM) |
| **Hito 7** | Estimación de incertidumbre calibrada con `mask_soft` y comparativa | Pendiente | — |

---

## Guía de navegación documental

- **[docs/avance_tecnico.md](docs/avance_tecnico.md):** Documento maestro técnico con decisiones de diseño (ADR), invariantes científicos, historial verificado y hoja de ruta hacia publicación científica.
- **Bitácora de contratos y resultados por fase:**
  - [docs/hitos/hito-1.md](docs/hitos/hito-1.md) — Validación DICOM y reconstrucción volumétrica CT.
  - [docs/hitos/hito-2.md](docs/hitos/hito-2.md) — Recuperación XML y alineación de contornos por `SOPInstanceUID`.
  - [docs/hitos/hito-3.md](docs/hitos/hito-3.md) — Agrupación multi-lector, consenso y generación de mallas 3D.
  - [docs/hitos/hito-4.md](docs/hitos/hito-4.md) — Contratos de datos `64³`, QA estratificado y tablas completas del lote piloto de 50 pacientes.
- **[GEMINI.md](GEMINI.md):** Reglas de entorno, invariantes científicos y protocolo de verificación del repositorio.

---

## Inicio rápido

### Estructura del repositorio

```text
configs/                     Parámetros declarativos (preprocess.yaml)
data/                        Datos raw y processed (no versionados)
docs/
├── avance_tecnico.md        Documento maestro técnico y decisiones de diseño
├── assets/                  Figuras ligeras de referencia (LIDC-IDRI-0001)
└── hitos/                   Contratos y resultados verificados (hito-1..4.md)
outputs/                     Artefactos exploratorios (no versionados)
scripts/
├── legacy_single_case/      Scripts exploratorios archivados (Hitos 1–3)
└── run_batch_preprocess.py  Orquestador CLI de preprocesamiento en lote
src/lung_nodule/             Paquete modular (io_dicom, resampling, consensus, patches, metrics)
tests/                       Suite de pruebas unitarias (pytest)
```

### Instalación y verificación (`lung-venv` en Windows)

```powershell
.\lung-venv\Scripts\Activate.ps1
.\lung-venv\Scripts\python.exe -m pip install -e .

.\lung-venv\Scripts\python.exe -m mypy src tests
.\lung-venv\Scripts\python.exe -m ruff check src scripts tests
.\lung-venv\Scripts\python.exe -m pytest -q
```

Para procesar pacientes descargados en `data/raw/`:

```powershell
.\lung-venv\Scripts\python.exe scripts\run_batch_preprocess.py --patients LIDC-IDRI-0001
```
