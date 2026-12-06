# Segmentación 3D de nódulos pulmonares

Investigación experimental sobre detección y segmentación tridimensional de nódulos pulmonares en tomografías computarizadas, con reducción de falsos positivos basada en anatomía vascular y estimación de incertidumbre.

> Prototipo de investigación de apoyo diagnóstico. No constituye un sistema clínico ni un dispositivo médico validado.

## Problema

Los sistemas de detección asistida pueden confundir vasos sanguíneos, bifurcaciones vasculares y otras estructuras torácicas con nódulos pulmonares. Esto genera falsos positivos y aumenta el número de regiones que deben ser revisadas.

Además, una predicción sin estimación de incertidumbre no comunica claramente cuándo el modelo produce resultados inestables.

## Pregunta de investigación

¿Puede el contexto anatómico vascular tridimensional, combinado con estimación de incertidumbre, reducir falsos positivos en la detección de nódulos pulmonares sin disminuir significativamente la sensibilidad del sistema?

## Hipótesis

- La incorporación explícita de relaciones anatómicas entre candidatos a nódulo, vasos sanguíneos y estructuras pulmonares permitirá reducir falsos positivos frente a un modelo basado únicamente en la apariencia local.
- La estimación de incertidumbre permitirá identificar predicciones inestables que deben priorizarse para revisión.

## Objetivo general

Desarrollar y evaluar un pipeline reproducible para detectar y segmentar nódulos pulmonares en CT, utilizando contexto anatómico vascular y estimación de incertidumbre para reducir falsos positivos.

## Dataset

Se utiliza la colección pública **LIDC-IDRI** (The Cancer Imaging Archive), que contiene tomografías torácicas anotadas por hasta cuatro radiólogos por caso.

Primer caso experimental validado (Hitos 1–3):

```text
PatientID: LIDC-IDRI-0001
Volumen CT: 133 × 512 × 512 vóxeles (Z, Y, X)
Espaciado nativo: 2.5000 × 0.703125 × 0.703125 mm
SeriesInstanceUID: 1.3.6.1.4.1.14519.5.2.1.6279.6001.179049373636438705059720603192
XML correspondiente: data/raw/annotations/tcia-lidc-xml/185/069.xml
```

Las carpetas `data/` y `outputs/` no se versionan en Git por tamaño y reproducibilidad.

## Estructura del proyecto

```text
configs/                     Parámetros declarativos del pipeline (preprocess.yaml)
data/                        Datos originales (raw/) y procesados (processed/), no versionados
docs/
├── avance_tecnico.md        Documento maestro técnico y registro de decisiones
└── hitos/                   Bitácora verificada por hito (hito-1.md .. hito-4.md)
notebooks/                   Exploración experimental
outputs/                     Artefactos generados por scripts exploratorios, no versionados
scripts/
├── legacy_single_case/      Scripts exploratorios validados de los Hitos 1–3 (01..08)
└── run_batch_preprocess.py  Orquestador en lote del Hito 4 (pendiente)
src/lung_nodule/             Paquete modular y tipado del pipeline
├── io_dicom.py              Carga DICOM en HU y localización/parseo XML LIDC-IDRI
├── resampling.py            Remuestreo isotrópico 1×1×1 mm (SimpleITK) y verificación volumétrica
├── consensus.py             Agrupación inter-lector, mask_votes, mask_soft y consensos binarios
├── patches.py               Extracción de parches 64×64×64 (pendiente)
└── metrics.py               Métricas de evaluación volumétrica/superficial (pendiente)
tests/                       Pruebas unitarias (pytest)
GEMINI.md                    Reglas, invariantes científicos y protocolo de trabajo
pyproject.toml               Empaquetado y configuración de pytest, ruff y mypy
requirements.txt             Dependencias congeladas del entorno
```

## Entorno, instalación y verificación

El desarrollo utiliza **Windows**, **Python 3.12.9** y el entorno virtual local `lung-venv`.

1. Activar el entorno virtual e instalar el paquete en modo editable:

```powershell
.\lung-venv\Scripts\Activate.ps1
.\lung-venv\Scripts\python.exe -m pip install -e .
```

2. Ejecutar los controles obligatorios de calidad y pruebas:

```powershell
.\lung-venv\Scripts\python.exe -m mypy src tests
.\lung-venv\Scripts\ruff.exe check src scripts tests
.\lung-venv\Scripts\pytest.exe -q
```

Estado verificado actual de la suite: `mypy` sin errores (8 archivos), `ruff` sin errores y `pytest` con **10 pruebas aprobadas**.

## Estado de hitos

| Hito | Descripción | Estado | Documentación |
| :--- | :--- | :--- | :--- |
| **Hito 1** | Reconstrucción y validación del volumen CT (`LIDC-IDRI-0001`) | Completado | [hito-1.md](docs/hitos/hito-1.md) |
| **Hito 2** | Localización de XML y alineación de contornos por `SOPInstanceUID` | Completado | [hito-2.md](docs/hitos/hito-2.md) |
| **Hito 3** | Agrupación inter-lector (Dice `0.8450–0.9041`), consenso y malla 3D (`0.68 %` error) | Completado | [hito-3.md](docs/hitos/hito-3.md) |
| **Hito 4** | Pipeline modular, remuestreo isotrópico `1×1×1 mm` y procesamiento en lote | **En progreso** (4.1 y 4.2 verificados; faltan `patches.py`, `metrics.py`, `run_batch_preprocess.py`, regresión y lote piloto) | [hito-4.md](docs/hitos/hito-4.md) |
| **Hito 5** | Línea base de detección y segmentación automática 3D (Deep Learning) | Pendiente | — |
| **Hito 6** | Contexto anatómico vascular 3D y reducción de falsos positivos | Pendiente | — |
| **Hito 7** | Estimación de incertidumbre y comparación frente a líneas base | Pendiente | — |

Para el detalle completo de métricas verificadas y decisiones de arquitectura, consultar [docs/avance_tecnico.md](docs/avance_tecnico.md).

## Limitaciones actuales

- Los resultados sobre datos reales corresponden todavía a un único caso (`LIDC-IDRI-0001`); el procesamiento en lote de 30 pacientes está en construcción dentro del Hito 4.
- No existe aún ningún modelo de Deep Learning entrenado ni evaluado.
- No se ha realizado validación externa ni clínica.

## Uso responsable

Los resultados son exclusivamente experimentales. No deben utilizarse para diagnóstico, tratamiento ni toma de decisiones clínicas.
