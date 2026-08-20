# Segmentación 3D de nódulos pulmonares

Investigación experimental sobre detección y segmentación tridimensional de nódulos pulmonares en tomografías computarizadas, con reducción de falsos positivos basada en anatomía vascular y estimación de incertidumbre.

> Prototipo de investigación. No constituye un sistema diagnóstico ni un dispositivo médico validado.

## Problema

Los sistemas de detección asistida pueden confundir vasos sanguíneos, bifurcaciones vasculares y otras estructuras torácicas con nódulos pulmonares. Esto genera falsos positivos y aumenta el número de regiones que deben ser revisadas.

Además, una predicción sin estimación de incertidumbre no comunica claramente cuándo el modelo presenta resultados inestables o poco fiables.

## Pregunta de investigación

¿Puede el contexto anatómico vascular tridimensional, combinado con estimación de incertidumbre, reducir falsos positivos en la detección de nódulos pulmonares sin disminuir de forma significativa la sensibilidad del sistema?

## Hipótesis

La incorporación explícita de relaciones anatómicas entre candidatos a nódulo, vasos sanguíneos y estructuras pulmonares permitirá reducir falsos positivos frente a un modelo basado únicamente en la apariencia local del candidato.

La estimación de incertidumbre permitirá, además, identificar predicciones inestables que deberían priorizarse para revisión.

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

Se utiliza inicialmente **LIDC-IDRI**, una colección pública de tomografías torácicas con anotaciones de lesiones realizadas por varios radiólogos.

El primer caso experimental corresponde a:

```text
PatientID: LIDC-IDRI-0001
Volumen CT: 133 × 512 × 512 vóxeles
Espaciado: 2.5000 × 0.7031 × 0.7031 mm
```

## Pipeline previsto

```text
CT en formato DICOM
        ↓
reconstrucción del volumen
        ↓
anotaciones de radiólogos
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
data/        Datos originales y preparados
docs/        Documentación técnica por hito
notebooks/   Exploración experimental
outputs/     Figuras, volúmenes, máscaras y mallas
scripts/     Pipeline reproducible numerado
```
Nota: Por limitaciones de tamaño y buenas prácticas de control de versiones, este repositorio no incluye las carpetas de datos crudos (data/), salidas generadas (outputs/) ni entornos virtuales. El código, la estructura y las dependencias necesarias se encuentran disponibles para reproducir íntegramente el flujo de trabajo utilizando los datos correspondientes.


## Documentación

- docs/hito-1.md
- Hito 2: recuperación de anotaciones médicas

## Estado

Hito 1 completado. Se reconstruyó y validó el volumen CT del caso `LIDC-IDRI-0001`.

## Limitaciones actuales

- Solo se ha validado un caso.
- Todavía no se han procesado las anotaciones XML.
- No existe aún un modelo entrenado.
- No se ha realizado validación clínica ni evaluación con datos ecuatorianos.

## Uso responsable

Los resultados serán exclusivamente experimentales. No deben utilizarse para diagnóstico, tratamiento ni toma de decisiones clínicas.
