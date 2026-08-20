# Detección y segmentación 3D de nódulos pulmonares

Prototipo de investigación para la detección y segmentación tridimensional de nódulos pulmonares en tomografías computarizadas, con una futura reducción de falsos positivos basada en anatomía vascular y estimación de incertidumbre.

> **Estado:** prototipo experimental en desarrollo. No corresponde a un sistema clínico ni diagnóstico validado.

---

## 1. Objetivo general

Desarrollar y evaluar un pipeline de inteligencia artificial capaz de:

1. Detectar candidatos a nódulos pulmonares en tomografías computarizadas.
2. Reducir falsos positivos mediante información anatómica vascular.
3. Segmentar tridimensionalmente los nódulos identificados.
4. Cuantificar características como volumen, diámetro y geometría.
5. Estimar la incertidumbre asociada a las predicciones.

La investigación comenzará validando los datos, las anotaciones médicas y la reconstrucción volumétrica antes de entrenar modelos.

---

## 2. Alcance actual

El desarrollo se realizará por hitos independientes y verificables.

```text
Hito 1: reconstrucción y validación del volumen CT       [COMPLETADO]
Hito 2: extracción de anotaciones de los radiólogos      [PENDIENTE]
Hito 3: construcción de la máscara 3D del nódulo         [PENDIENTE]
Hito 4: generación de la malla tridimensional            [PENDIENTE]
Hito 5: segmentación automática con IA                   [PENDIENTE]
Hito 6: reducción de falsos positivos                    [PENDIENTE]
Hito 7: estimación de incertidumbre                      [PENDIENTE]
```

En el primer hito todavía no se entrenó ningún modelo de inteligencia artificial. El propósito fue verificar que los datos médicos pueden reconstruirse correctamente antes de procesar las anotaciones o desarrollar la segmentación automática.

---

## 3. Dataset

Se utiliza la colección pública **LIDC-IDRI**, que contiene tomografías computarizadas de tórax con lesiones pulmonares anotadas por radiólogos.

### Caso inicial

```text
PatientID:
LIDC-IDRI-0001

StudyInstanceUID:
1.3.6.1.4.1.14519.5.2.1.6279.6001.298806137288633453246975630178

SeriesInstanceUID:
1.3.6.1.4.1.14519.5.2.1.6279.6001.179049373636438705059720603192
```

### Estructura de los datos

```text
data/
└── raw/
    ├── LIDC-IDRI-0001/
    │   └── 30178/
    │       └── 03192/
    │           ├── 02d4eaa3-2c40-4782-a86d-1465065ce2f6.dcm
    │           ├── 05b232bb-e671-41cd-9cee-0f390f2652ef.dcm
    │           ├── 061a42aa-5116-4bc7-8ebd-f444249d05e9.dcm
    │           └── ...
    │
    └── annotations/
        ├── 161-resubmitted-correction-3-9-12.xml
        ├── metadata.csv
        └── tcia-lidc-xml/
```

Los archivos `.dcm` representan los cortes individuales de la tomografía. Los archivos XML contienen las anotaciones realizadas por los radiólogos y se procesarán en el siguiente hito.

---

## 4. Entorno de desarrollo

```text
Sistema operativo: Windows
Editor: Visual Studio Code
Python: 3.12.9
Entorno virtual: lung-venv
GPU disponible: NVIDIA GeForce RTX 4060 Laptop
```

### Dependencias instaladas

```text
NumPy
SciPy
Matplotlib
pydicom
SimpleITK
scikit-image
PyVista
```

### Activación del entorno

Desde PowerShell:

```powershell
cd D:\lung-nodule-research
.\lung-venv\Scripts\Activate.ps1
```

El prompt debe mostrar:

```text
(lung-venv) PS D:\lung-nodule-research>
```

---

## 5. Estructura actual del proyecto

```text
lung-nodule-research/
├── data/
│   └── raw/
│       ├── LIDC-IDRI-0001/
│       └── annotations/
├── lung-venv/
├── notebooks/
├── outputs/
├── scripts/
│   └── 01_validar_ct.py
└── README.md
```

### Función de los directorios

- `data/raw/`: datos originales sin modificar.
- `scripts/`: scripts reproducibles del pipeline.
- `notebooks/`: exploraciones y análisis interactivos futuros.
- `outputs/`: volúmenes, metadatos, máscaras, figuras y mallas generadas.
- `lung-venv/`: entorno virtual local de Python.

Los datos originales no deben renombrarse ni modificarse manualmente.

---

# Hito 1: reconstrucción y validación del volumen CT

## 6. Objetivo

Comprobar que los archivos DICOM descargados forman una serie CT válida y reconstruir correctamente el volumen tridimensional antes de procesar las anotaciones médicas.

El hito debía verificar:

1. La existencia de los archivos DICOM.
2. La modalidad médica de la serie.
3. La coincidencia del `SeriesInstanceUID`.
4. El orden anatómico de los cortes.
5. La dimensionalidad del volumen.
6. El espaciado físico entre vóxeles.
7. La conversión de intensidades a unidades Hounsfield.
8. La visualización del tórax en los tres planos anatómicos.

---

## 7. Entrada

La serie CT se encuentra en:

```text
data/raw/LIDC-IDRI-0001/30178/03192/
```

Ejemplo de archivo:

```text
data/raw/LIDC-IDRI-0001/30178/03192/0a56ff89-83ec-4b15-a27f-78786dbd8f01.dcm
```

El directorio contiene 133 archivos DICOM correspondientes a una única serie CT.

---

## 8. Script utilizado

```text
scripts/01_validar_ct.py
```

### Ejecución

Desde la raíz del proyecto y con el entorno virtual activado:

```powershell
python scripts\01_validar_ct.py
```

### Validación sintáctica previa

```powershell
python -m py_compile scripts\01_validar_ct.py
```

Si el comando no muestra ningún mensaje, el archivo no contiene errores de sintaxis.

---

## 9. Proceso realizado

El script ejecutó las siguientes operaciones:

1. Buscó recursivamente archivos con extensión `.dcm`.
2. Leyó las cabeceras DICOM.
3. Filtró los archivos cuya modalidad era `CT`.
4. Agrupó los archivos por `SeriesInstanceUID`.
5. Seleccionó la serie correspondiente al manifiesto descargado.
6. Ordenó los cortes mediante su posición anatómica.
7. Leyó las matrices de píxeles.
8. Aplicó `RescaleSlope` y `RescaleIntercept`.
9. Convirtió las intensidades a unidades Hounsfield.
10. Apiló los cortes en un volumen NumPy tridimensional.
11. Calculó el espaciado físico del volumen.
12. Generó vistas axial, coronal y sagital.
13. Guardó el volumen, los metadatos y la figura de comprobación.

La conversión a unidades Hounsfield se realizó mediante:

```text
HU = píxel × RescaleSlope + RescaleIntercept
```

---

## 10. Resultados

```text
Archivos DICOM encontrados: 133
Series CT válidas: 1
Archivos descartados: 0
Cortes válidos y ordenados: 133
Modalidad: CT
Paciente DICOM: LIDC-IDRI-0001
Serie objetivo encontrada: Sí
```

### Dimensiones del volumen

```text
Z × Y × X = 133 × 512 × 512 vóxeles
```

Donde:

- `Z = 133`: número de cortes tomográficos.
- `Y = 512`: número de filas de cada corte.
- `X = 512`: número de columnas de cada corte.

### Espaciado físico

```text
Z × Y × X = 2.5000 × 0.7031 × 0.7031 mm
```

Esto significa:

- Separación entre cortes: `2.5000 mm`.
- Altura de cada píxel: `0.7031 mm`.
- Anchura de cada píxel: `0.7031 mm`.

### Rango de intensidades

```text
-2048 a 3071 HU
```

### Serie validada

```text
1.3.6.1.4.1.14519.5.2.1.6279.6001.179049373636438705059720603192
```

El identificador coincide exactamente con la serie indicada en el manifiesto de descarga.

---

## 11. Visualización obtenida

![Vistas axial, coronalvistas_ct.png

La figura muestra tres secciones bidimensionales extraídas del volumen tridimensional:

### Vista axial

Es un corte horizontal del cuerpo, observado convencionalmente desde los pies hacia la cabeza.

En este experimento se mostró:

```text
Axial | corte 66
```

El corte 66 corresponde aproximadamente a la mitad de los 133 cortes disponibles.

### Vista coronal

Representa el tórax de frente.

En este experimento se mostró:

```text
Coronal | fila 256
```

La fila 256 corresponde al centro de las 512 filas del volumen.

### Vista sagital

Representa el tórax lateralmente o de perfil.

En este experimento se mostró:

```text
Sagital | columna 256
```

La columna 256 corresponde al centro de las 512 columnas del volumen.

Estas tres imágenes no constituyen todavía una segmentación. Son planos anatómicos extraídos de un único volumen 3D.

---

## 12. Archivos generados

### Volumen tridimensional

```text
outputs/LIDC-IDRI-0001_volumen.npy
```

Contiene la tomografía completa como un arreglo NumPy tridimensional con orden de ejes:

```text
Z, Y, X
```

Su forma es:

```text
(133, 512, 512)
```

### Metadatos técnicos

```text
outputs/LIDC-IDRI-0001_metadata.json
```

Contiene:

- Identificador del paciente.
- `StudyInstanceUID`.
- `SeriesInstanceUID`.
- Modalidad.
- Dimensiones del volumen.
- Espaciado físico.
- Rango de unidades Hounsfield.
- Tipo de dato.
- Índices utilizados en las vistas de control.

### Figura de control

```text
outputs/LIDC-IDRI-0001_vistas_ct.png
```

Contiene las vistas axial, coronal y sagital con ventana pulmonar.

---

## 13. Interpretación del resultado

Los datos ya forman un volumen tridimensional, aunque la figura generada solo muestra tres secciones bidimensionales.

```text
133 cortes 2D ordenados
          ↓
volumen CT de 133 × 512 × 512
          ↓
vistas axial, coronal y sagital
```

Para obtener una representación tridimensional de un nódulo similar a una superficie médica o malla, primero debe construirse una máscara que indique qué vóxeles pertenecen al nódulo.

```text
Volumen CT
    +
Contornos anotados por radiólogos
    ↓
Máscara binaria 3D
    ↓
Superficie o malla 3D
```

Por tanto, todavía no corresponde generar una malla del nódulo, porque las anotaciones XML no han sido relacionadas con los cortes DICOM.

---

## 14. Validación del hito

| Criterio | Estado |
|---|---|
| Archivos DICOM localizados | Completado |
| Serie CT identificada | Completado |
| `SeriesInstanceUID` validado | Completado |
| Cortes ordenados anatómicamente | Completado |
| Conversión a unidades Hounsfield | Completado |
| Volumen NumPy generado | Completado |
| Espaciado físico registrado | Completado |
| Vistas axial, coronal y sagital generadas | Completado |
| Anotaciones XML procesadas | Pendiente |
| Máscara del nódulo generada | Pendiente |
| Malla tridimensional generada | Pendiente |

---

## 15. Conclusión del hito 1

La serie descargada corresponde al paciente `LIDC-IDRI-0001` y coincide con el `SeriesInstanceUID` esperado.

Los 133 archivos DICOM fueron identificados, agrupados y ordenados correctamente. A partir de ellos se reconstruyó un volumen CT de:

```text
133 × 512 × 512 vóxeles
```

El volumen conserva información física de espaciado:

```text
2.5000 × 0.7031 × 0.7031 mm
```

También se verificó un rango de intensidades entre:

```text
-2048 y 3071 HU
```

El resultado confirma que la adquisición puede utilizarse en los siguientes experimentos. El hito 1 queda completado y constituye la base reproducible para procesar las anotaciones de los radiólogos.

---

# Próximo hito

## 16. Hito 2: recuperación de anotaciones médicas

### Objetivo

Relacionar la serie CT validada con los archivos XML de las anotaciones realizadas por los radiólogos.

### Proceso previsto

```text
SeriesInstanceUID del CT
          ↓
búsqueda dentro de los XML
          ↓
identificación del XML correspondiente
          ↓
lectura de sesiones de los radiólogos
          ↓
identificación de nódulos ≥ 3 mm
          ↓
extracción de contornos por corte
          ↓
superposición sobre la tomografía
```

### Resultado esperado

El siguiente hito deberá producir:

1. Número de sesiones de lectura encontradas.
2. Número de nódulos anotados.
3. Radiólogos que marcaron cada nódulo.
4. Cortes DICOM relacionados con cada contorno.
5. Imagen del nódulo resaltado sobre el CT.
6. Información necesaria para construir posteriormente una máscara 3D.

Todavía no se realizará:

- Entrenamiento de modelos.
- Detección automática.
- Reducción de falsos positivos.
- Clasificación de malignidad.
- Estimación de incertidumbre.
- Uso clínico.

---

## 17. Reproducibilidad

Todos los resultados deben poder reconstruirse ejecutando los scripts numerados en orden:

```text
scripts/01_validar_ct.py
scripts/02_extraer_anotaciones.py
scripts/03_construir_mascara_3d.py
...
```

Cada script debe:

1. Leer los datos originales sin modificarlos.
2. Guardar los resultados dentro de `outputs/`.
3. Mostrar un resumen verificable en consola.
4. Registrar identificadores, dimensiones y parámetros relevantes.
5. Detenerse con un mensaje claro ante inconsistencias.

---

## 18. Consideraciones éticas y clínicas

Este repositorio contiene un prototipo de investigación basado en datos públicos y desidentificados.

Los resultados:

- No constituyen un diagnóstico.
- No sustituyen la evaluación de un profesional de la salud.
- No deben utilizarse para tomar decisiones clínicas.
- No han sido validados con población ecuatoriana.
- No han sido evaluados prospectivamente.
- No representan un dispositivo médico aprobado.

Cualquier futura evaluación con datos locales o participación de profesionales deberá considerar los procedimientos institucionales y éticos correspondientes.

---

## 19. Licencia y atribución del dataset

La investigación utiliza datos de LIDC-IDRI distribuidos por The Cancer Imaging Archive.

La publicación o producto académico resultante deberá incluir la cita oficial del dataset y el reconocimiento solicitado por sus responsables.

Reconocimiento indicado por el dataset:

> The authors acknowledge the National Cancer Institute and the Foundation for the National Institutes of Health, and their critical role in the creation of the free publicly available LIDC/IDRI Database used in this study.

---

## 20. Estado del proyecto

```text
Último hito completado:
Reconstrucción y validación del volumen CT.

Paciente:
LIDC-IDRI-0001

Siguiente hito:
Extracción y visualización de las anotaciones de los radiólogos.
```