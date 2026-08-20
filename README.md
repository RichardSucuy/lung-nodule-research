# Segmentación 3D de nódulos pulmonares

Investigación experimental sobre detección y segmentación tridimensional de nódulos pulmonares en tomografías computarizadas, con reducción de falsos positivos basada en anatomía vascular y estimación de incertidumbre.

> Prototipo de investigación. No constituye un sistema diagnóstico ni un dispositivo médico validado.

## Problema

Los sistemas de detección asistida pueden confundir vasos sanguíneos, bifurcaciones vasculares y otras estructuras torácicas con nódulos pulmonares. Esto genera falsos positivos y aumenta el número de regiones que deben ser revisadas.

Además, una predicción sin estimación de incertidumbre no comunica claramente cuándo el modelo produce resultados inestables.

## Pregunta de investigación

¿Puede el contexto anatómico vascular tridimensional, combinado con estimación de incertidumbre, reducir falsos positivos en la detección de nódulos pulmonares sin disminuir significativamente la sensibilidad del sistema?

## Hipótesis

La incorporación explícita de relaciones anatómicas entre candidatos a nódulo, vasos sanguíneos y estructuras pulmonares permitirá reducir falsos positivos frente a un modelo basado únicamente en la apariencia local.

La estimación de incertidumbre permitirá identificar predicciones inestables que deben priorizarse para revisión.

## Objetivo general

Desarrollar y evaluar un pipeline reproducible para detectar y segmentar nódulos pulmonares en CT, utilizando contexto anatómico vascular y estimación de incertidumbre para reducir falsos positivos.

## Objetivos específicos

1. Reconstruir volúmenes CT a partir de series DICOM.
2. Recuperar y consolidar las anotaciones de los radiólogos.
3. Construir máscaras y representaciones tridimensionales de los nódulos.
4. Implementar una línea base de detección y segmentación.
5. Incorporar información anatómica vascular para clasificar candidatos.
6. Estimar la incertidumbre de las predicciones.
7. Comparar el método propuesto con líneas base reproducibles.

## Dataset

Se utiliza inicialmente **LIDC-IDRI**, una colección pública de tomografías torácicas con anotaciones realizadas por varios radiólogos.

Primer caso experimental:

```text
PatientID: LIDC-IDRI-0001
Volumen CT: 133 × 512 × 512 vóxeles
Espaciado: 2.5000 × 0.7031 × 0.7031 mm
```

## Obtención de los datos

Las carpetas `data/` y `outputs/` no se incluyen en GitHub por su tamaño y porque contienen datos originales o artefactos reproducibles.

Para obtener el caso utilizado:

1. Ingresar a la colección **LIDC-IDRI** de The Cancer Imaging Archive.
2. Abrir la opción `Search` de la fila `Images`.
3. Filtrar la colección `LIDC-IDRI` y la modalidad `CT`.
4. Seleccionar una sola serie del paciente `LIDC-IDRI-0001`.
5. Descargar el manifiesto.
6. Abrir el manifiesto con **TCIA Data Retriever**.
7. Guardar los archivos descargados bajo:

```text
data/raw/LIDC-IDRI-0001/
```

También se debe descargar el paquete:

```text
Radiologist Annotations/Segmentations
```

Descomprimir sus XML en:

```text
data/raw/annotations/
```

La serie utilizada en los experimentos tiene el identificador:

```text
SeriesInstanceUID:
1.3.6.1.4.1.14519.5.2.1.6279.6001.179049373636438705059720603192
```

El XML correspondiente fue localizado en:

```text
data/raw/annotations/tcia-lidc-xml/185/069.xml
```

Los scripts buscan los archivos recursivamente, por lo que se puede conservar la estructura interna generada por TCIA Data Retriever.

## Pipeline previsto

```text
CT en formato DICOM
        ↓
reconstrucción del volumen
        ↓
anotaciones de radiólogos
        ↓
agrupación y consenso
        ↓
máscara 3D del nódulo
        ↓
detección de candidatos
        ↓
segmentación tridimensional
        ↓
análisis del contexto vascular
        ↓
reducción de falsos positivos
        ↓
estimación de incertidumbre
```

## Estructura del proyecto

```text
data/        Datos originales y preparados, no versionados
docs/        Documentación técnica por hito
notebooks/   Exploración experimental
outputs/     Resultados generados, no versionados
scripts/     Pipeline reproducible numerado
README.md    Descripción general de la investigación
sync.sh      Utilidad local para respaldar cambios en GitHub
```

## Entorno

El desarrollo inicial utiliza:

```text
Sistema operativo: Windows
Python: 3.12.9
Entorno virtual: lung-venv
```

Dependencias empleadas hasta el Hito 2:

```text
numpy
scipy
matplotlib
pydicom
SimpleITK
scikit-image
pyvista
```

## Ejecución actual

Con el entorno virtual activado:

```powershell
python scripts\01_validar_ct.py
python scripts\02_localizar_xml.py
python scripts\03_listar_nodulos.py
python scripts\04_visualizar_nodulo10.py
```

Los scripts generan nuevamente los archivos necesarios dentro de `outputs/`.

## Documentación

- docs/hito-1.md: reconstrucción y validación del volumen CT.
- docs/hito-2.md: recuperación y visualización de las anotaciones médicas.
- docs/hito-3.md: consenso entre lectores y reconstrucción tridimensional del nódulo.


## Estado

Completado hasta el **Hito 3**:

- Volumen CT reconstruido y validado.
- Anotaciones de cuatro lectores agrupadas para una misma lesión.
- Máscaras individuales y niveles de consenso generados.
- Consenso experimental `≥ 2/4` seleccionado.
- Nódulo reconstruido como malla 3D y exportado en formatos VTP y STL.

El siguiente hito corresponde a implementar una primera línea base automática de segmentación y compararla con las máscaras de consenso.


## Archivos no incluidos

Por tamaño y reproducibilidad, el repositorio no versiona:

```text
data/
outputs/
lung-venv/
```

Los resultados pueden regenerarse ejecutando los scripts en orden después de descargar LIDC-IDRI.

## Sincronización con GitHub

El archivo `sync.sh` automatiza el respaldo local del código:

```bash
#!/bin/bash

git add .
git commit -m "Backup $(date '+%Y-%m-%d %H:%M:%S')" || true
git push origin main
```

Desde Git Bash:

```bash
./sync.sh
```

Este script agrega los cambios, crea un commit con fecha y hora y los envía a la rama `main`. No forma parte del pipeline experimental.

## Limitaciones actuales

- Solo se ha procesado un caso de LIDC-IDRI.
- El consenso `≥ 2/4` es una elección experimental, no una referencia clínica definitiva.
- No existe todavía un modelo automático entrenado o evaluado.
- No se ha realizado validación externa, clínica ni con datos ecuatorianos.


## Uso responsable

Los resultados son exclusivamente experimentales. No deben utilizarse para diagnóstico, tratamiento ni toma de decisiones clínicas.
``