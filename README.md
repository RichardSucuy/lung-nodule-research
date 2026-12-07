# Caracterización 3D de Nódulos Pulmonares con Contexto Anatómico e Incertidumbre Clínica

**Estado:** Trabajo en desarrollo (Hito 5 en curso) | Machala, El Oro, Ecuador

- **Ing. Richard Sucuy¹˒²** (Contacto principal) [![LinkedIn](https://img.shields.io/badge/LinkedIn-0A66C2?style=flat-square&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/richard-sucuy-zhingre/) [![Google Scholar](https://img.shields.io/badge/Google_Scholar-4285F4?style=flat-square&logo=googlescholar&logoColor=white)](https://scholar.google.com/citations?hl=es&user=27UWaoYAAAAJ) [![Email](https://img.shields.io/badge/Email-4B5563?style=flat-square)](mailto:richarsucuy@hotmail.com)
- **Ing. Karla Aguilar²˒³** [![LinkedIn](https://img.shields.io/badge/LinkedIn-0A66C2?style=flat-square&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/karla160401/)
- **Est. Josué Malla¹˒²˒⁴** [![LinkedIn](https://img.shields.io/badge/LinkedIn-0A66C2?style=flat-square&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/manuel-josue-malla/)
- **PhD. Eduardo Tusa¹** [![LinkedIn](https://img.shields.io/badge/LinkedIn-0A66C2?style=flat-square&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/eduardo-tusa/) [![Google Scholar](https://img.shields.io/badge/Google_Scholar-4285F4?style=flat-square&logo=googlescholar&logoColor=white)](https://scholar.google.com/citations?user=ocQ7xzUAAAAJ&hl=es)

¹ UTMACH · ² ALIDIA · ³ Beesmart · ⁴ REINTE Club

---

## Resumen, alcance y doble misión

> **Alcance:** Herramienta experimental de apoyo a la investigación y segunda lectura 3D por ROI. No constituye un dispositivo médico validado para diagnóstico clínico autónomo y no debe emplearse para tomar decisiones terapéuticas.

Este proyecto construye un pipeline reproducible de caracterización tridimensional de nódulos pulmonares en CT torácico con una doble misión:

1. **Producto abierto de impacto regional:** Desarrollar y compartir una aplicación web reproducible de caracterización 3D y apoyo diagnóstico orientada a especialistas y a la realidad hospitalaria de Machala, El Oro y Latinoamérica (adquisiciones con cortes heterogéneos y necesidad de segunda lectura).
2. **Investigación científica:** Producir una evaluación experimental rigurosa orientada a divulgación en **MICCAI 2027** (*Main Track* / *Workshop UNSURE*) y **LatinX in AI (LXAI) @ ICML 2027**.

---

## Evidencia visual verificada (`LIDC-IDRI-0001`)

<table>
  <tr>
    <td width="33%" valign="top">
      <img src="docs/assets/lidc0001_mesh_3d.png" alt="Malla 3D de LIDC-IDRI-0001" width="100%" />
      <p><strong>Malla 3D volumétrica (Hito 3).</strong> Superficie Marching Cubes del consenso &ge; 2/4 (7,764.31 mm&sup3; voxelizado vs. 7,711.22 mm&sup3; en malla, error relativo 0.68 %). Izquierda: referencia geométrica sin suavizar; derecha: suavizado ligero para visualización.</p>
    </td>
    <td width="33%" valign="top">
      <img src="docs/assets/lidc0001_patch_preview.png" alt="Parche 64x64x64 isotrópico de LIDC-IDRI-0001" width="100%" />
      <p><strong>Consenso de 4 lectores en 3 planos isotrópicos 1 mm&sup3; (Hito 4).</strong> Parche 64&sup3; (axial z=30, coronal y=32, sagital x=32). Mapa <code>turbo</code>: votos 1–4; contorno rojo: consenso &ge; 2/4 (<code>mask_complete=True</code>, error 0.74 %, d_diff 0.061 mm).</p>
    </td>
    <td width="33%" valign="top">
      <img src="docs/assets/lidc0001_vessels_check.png" alt="Alineación CT y vasos sanguíneos en LIDC-IDRI-0001" width="100%" />
      <p><strong>Alineación CT + vasos sanguíneos (Benchmark Hito 5).</strong> Parche 64&sup3; con unión vascular (<code>lung_arteries | lung_veins</code>, cian, 6,140 vóxeles) de TotalSegmentator y consenso &ge; 2/4 (rojo, 93 vóxeles de contacto, 1.21 % del nódulo).</p>
    </td>
  </tr>
</table>

---

## Pilares técnicos y diferenciación científica

- **Contexto anatómico de 4 clases:** Segmentación explícita de `lung_arteries`, `lung_veins`, `lung_airways` y `lung_airways_wall` mediante `TotalSegmentator 2.18.0` con remapeo canónico `uint8` (`0..4`), complementada con negativos difíciles reales (`nonNodule` de LIDC-IDRI) y los 8 atributos radiológicos del XML (`texture`, `spiculation`, `lobulation`, `margin`, `malignancy`, `subtlety`, `sphericity`, `calcification`).
- **Incertidumbre con significado clínico:** Consenso suave de 4 radiólogos (`mask_soft`) combinado con *MC Dropout*, traducido a intervalos de confianza en diámetro y volumen físico y a alertas automáticas en zonas límite de guías clínicas (Lung-RADS).
- **Robustez ante cambio de dominio:** Evaluación controlada bajo degradación a protocolos de cortes gruesos (`3 mm` y `5 mm`) y validación externa *zero-shot* fuera de dominio.

---

## Arquitectura del pipeline

```mermaid
flowchart LR
    A["DICOM + XML<br/>(LIDC-IDRI)"] --> B["Consenso 4 lectores<br/>+ Atributos + nonNodule"]
    B --> C["Resampling<br/>1×1×1 mm"]
    C --> D["TotalSegmentator<br/>4 clases"]
    C --> E["Parches 64³<br/>+ Splits por paciente"]
    D --> E
    E --> F["3D U-Net M1 vs. M2<br/>+ MC Dropout"]
    F --> G["Estrés 3–5 mm<br/>+ Test Externo LNDb"]
    G --> H["Visor 3D<br/>+ Reporte Clínico"]
```

---

## Diseño experimental (Hito 6)

| Modelo | Arquitectura y entradas | Supervisión y salidas |
| :--- | :--- | :--- |
| **M1 (Baseline)** | 3D U-Net (`PyTorch` / `MONAI`), 1 canal (`CT`) | Máscara binaria de consenso `≥ 2/4`. |
| **M2 (Propuesto)** | 3D U-Net (`PyTorch` / `MONAI`), `CT` + contexto anatómico 4 clases | Target suave `mask_soft`, clasificación `nodule` vs. `nonNodule` y estimación de incertidumbre por *MC Dropout*. |

**Evaluación estratificada (semilla fija, cero fuga por paciente):**
- **Segmentación:** Dice 3D y HD95 en nódulos aislados vs. yuxtavasculares y sólidos vs. subsólidos.
- **Reducción de falsos positivos:** AUC y F1 sobre negativos difíciles reales (`nonNodule`).
- **Calibración:** ECE y Brier Score frente a la variabilidad inter-lector.
- **Generalización y dominio:** pruebas de degradación a cortes de `3 mm` y `5 mm`, más test externo *zero-shot* en LNDb.

---

## Conjuntos de datos

| Uso | Dataset | Fuente y licencia | Cobertura |
| :--- | :--- | :--- | :--- |
| **Actual** (entrenamiento y validación interna) | **LIDC-IDRI** | [NCI Imaging Data Commons (IDC)](https://portal.imaging.datacommons.cancer.gov/) / [TCIA LIDC-IDRI](https://www.cancerimagingarchive.net/collection/lidc-idri/) · `CC BY 3.0` | Piloto actual: `50` pacientes / `168` nódulos. Escalado planificado: `200–300+` pacientes. |
| **Siguiente** (validación externa *zero-shot*) | **LNDb** (Lung Nodule Database) | [LNDb Grand Challenge](https://lndb.grand-challenge.org/) | Evaluación fuera de dominio sin reentrenamiento. |

---

## Hoja de ruta completa (Hitos 1–7)

| Hito | Estado | Entregable clave | Criterio de verificación |
| :--- | :---: | :--- | :--- |
| **Hito 1** | `[COMPLETADO]` | Reconstrucción y validación CT DICOM (`LIDC-IDRI-0001`). | `133` cortes válidos (`133×512×512`), rango `-2048..3071 HU`, `SeriesInstanceUID` verificado. |
| **Hito 2** | `[COMPLETADO]` | Localización XML y enlace de contornos por `SOPInstanceUID`. | `1,319` XML revisados (`0` errores), `4` sesiones alineadas sobre DICOM exacto. |
| **Hito 3** | `[COMPLETADO]` | Consenso inter-lector y reconstrucción de malla 3D (`VTP`/`STL`). | Dice inter-lector `0.8450–0.9041`, error volumétrico de malla `0.68 %`. |
| **Hito 4** | `[COMPLETADO]` | Pipeline modular (`src/lung_nodule/`), resampling `1³ mm`, QA estratificado y lote piloto. | `50` pacientes, `168` nódulos, `100 %` QA estratificado (`d_diff` máx. `0.389 mm`), `100 %` `mask_complete`, `20` tests en verde. |
| **Hito 5** | `[EN CURSO]` | Contexto anatómico 4 clases (`TotalSegmentator`), negativos `nonNodule`, atributos XML y splits anti-fuga `70/15/15`. | Contrato cerrado (`docs/hitos/hito-5.md`) + benchmark RTX 4060 (`56.9 s/paciente`, `1.96 GB` VRAM). Cierre: `0` negativos contaminados, `0` fuga entre splits, `100 %` alineación. |
| **Hito 6** | `[PENDIENTE]` | Entrenamiento y comparación `M1` vs. `M2` con evaluación estratificada y degradación `3 mm`/`5 mm`. | Métricas estratificadas (aislados vs. yuxtavasculares, sólidos vs. subsólidos), AUC/F1 en `nonNodule` y estrés `3–5 mm`. |
| **Hito 7** | `[PENDIENTE]` | Calibración de incertidumbre, test externo *zero-shot* en LNDb, visor 3D y reporte clínico experimental. | ECE/Brier verificados, evaluación externa sin reentrenamiento y aplicación web reproducible. |

---

## Stack técnico, infraestructura, estructura y verificación

- **Stack:** `Python 3.12`, `SimpleITK`, `TotalSegmentator 2.18.0`, `PyTorch` / `MONAI`, `PyVista`, `pytest`, `mypy`, `ruff`.
- **Infraestructura:** Piloto de 50 casos en GPU local (`NVIDIA GeForce RTX 4060 8 GB`); escalado a `200–300+` casos y entrenamiento final en GPU en la nube (`Modal Labs L4 / A10G`).

```text
configs/                     Parámetros declarativos (preprocess.yaml)
data/                        Datos raw, interim y processed (ignorado por Git)
docs/
├── avance_tecnico.md        Decisiones de diseño (ADR) e historial técnico
├── assets/                  Figuras ligeras de referencia (LIDC-IDRI-0001)
└── hitos/                   Contratos y resultados verificados (hito-1..5.md)
scripts/                     Orquestadores CLI y scripts legacy_single_case/
src/lung_nodule/             Paquete modular y tipado del pipeline
tests/                       Pruebas unitarias (pytest)
GEMINI.md                    Invariantes técnicos y protocolo de verificación
```

### Verificación en `lung-venv`

```powershell
.\lung-venv\Scripts\Activate.ps1
.\lung-venv\Scripts\python.exe -m pip install -e .

.\lung-venv\Scripts\python.exe -m mypy src tests
.\lung-venv\Scripts\python.exe -m ruff check src scripts tests
.\lung-venv\Scripts\python.exe -m pytest -q
```

### Navegación documental
- [docs/avance_tecnico.md](docs/avance_tecnico.md) — Decisiones de diseño e historial técnico verificado.
- [docs/hitos/hito-1.md](docs/hitos/hito-1.md) · [docs/hitos/hito-2.md](docs/hitos/hito-2.md) · [docs/hitos/hito-3.md](docs/hitos/hito-3.md) · [docs/hitos/hito-4.md](docs/hitos/hito-4.md) · [docs/hitos/hito-5.md](docs/hitos/hito-5.md) — Contratos y resultados por fase.
- [GEMINI.md](GEMINI.md) — Invariantes científicos y reglas del repositorio.

---

## Contribuciones, licencia y atribución de datos

Se invita a investigadores, desarrolladores y especialistas en radiología o neumología a colaborar mediante *Issues*, *Pull Requests* o contacto directo (`richarsucuy@hotmail.com`). El sistema resultante se compartirá como aplicación abierta para apoyar tanto a la comunidad técnica como a la práctica clínica de segunda lectura.

El código de este repositorio se distribuye para fines de investigación abierta conforme a la licencia del repositorio. Los datos de imágenes y anotaciones de **LIDC-IDRI** se utilizan bajo licencia **Creative Commons Attribution 3.0 Unported (`CC BY 3.0`)** vía TCIA y NCI Imaging Data Commons (IDC).

> *The authors acknowledge the National Cancer Institute and the Foundation for the National Institutes of Health, and their critical role in the creation of the free publicly available LIDC/IDRI Database used in this study.*
