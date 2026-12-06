# Hito 2: recuperación y visualización de anotaciones médicas

## Objetivo

Relacionar la serie CT del paciente `LIDC-IDRI-0001` con las anotaciones XML de los radiólogos, identificar los nódulos registrados y visualizar un contorno médico sobre el corte DICOM correspondiente.

## Entradas

### Serie CT

```text
PatientID:
LIDC-IDRI-0001

StudyInstanceUID:
1.3.6.1.4.1.14519.5.2.1.6279.6001.298806137288633453246975630178

SeriesInstanceUID:
1.3.6.1.4.1.14519.5.2.1.6279.6001.179049373636438705059720603192
```

### Archivos utilizados

```text
data/raw/LIDC-IDRI-0001/**/*.dcm
data/raw***notations/tcia-lidc-xml/185/069.***
outputs/LIDC-IDRI-0001_volumen.***
```

## Scripts

```text
script***2_localizar_xml.py
scripts/03_li***r_nodulos.py
scripts/04_visualiz***nodulo10.py
```

## Proceso

****** Localización del XML

Se revisa*** recursivamente los XML descarga*** y se compararon sus identificad***s con el `StudyInstanceUID` y `S***esInstanceUID` de la tomografía.***esultado:

```text
XML revisados***319
XML coincidente: data/raw/an***ations/tcia-lidc-xml/185/069.xml***udyInstanceUID correcto: Sí
Seri***nstanceUID correcto: Sí
Sesiones*** lectura: 4
```

### 2. Inventar***de anotaciones

Se recor***ron las cuatro***siones de lectura y se identific***n los elementos `unblindedReadNo***e`.

Resultado:

```text
Anotaci***s de nódulos >= 3 mm: 13
An*****ones de nódulos < 3 mm: 0
Marcas***asificadas como no nódulo: 13
``***Los 13 registros corresponden a ***taciones individuales de los rad***ogos y no deben interpretarse to***ía como 13 lesiones diferentes.
*** observó un grupo de anotaciones***n rangos espaciales similares:

***text
Nodule 001     8 ROI   Z: -***.0 a -107.5 mm
IL057_127364   7 ***   Z: -***.5 a -107.5 mm
***14***127   ***ROI   Z: -125.0 a -107.5 mm
ID 0***        9 ROI   Z***125.0 a -105.0 mm
```

La proxim***d espacial sugiere que podrían r***esentar lecturas diferentes de u***misma lesión. Esta correspondenc***deberá***mprobarse mediante sol***miento espacial antes*** construir una máscara de consen***

### 3. Selección experimental
*** seleccionó inicialmente el regi***o con índice global `***, perteneciente a la cuarta***sión de lectura:

```text
Nodule***: 0
Sesión de lectura: 4
ROI vál***s: 9
Rango Z: -***.0 a -105.0 mm
Puntos*** contorno: 919
***

La selección se realizó***rque contiene el mayor número de***I***la mayor extensión axial***tre las anotaciones encontradas.***## 4. Extracción***l contorno

Cada ROI contiene:

***text
imageZposition
image***_UID
inclusion
edge******oord
y***rd***`

Los pares `(xCoord, yCoord)` ***resentan los puntos del contorno***rcado por el radiólogo sobre un ***te de la tomografía.

Para evita***rrores de alineación, cada ROI s***elacionó con su archivo DICOM me***nte `imageSOP_UID` y `SOPInstanc***D`, no mediante el nombre del ar***vo ni el índice del volumen.

##***. Visual***ción***e visualizó el ROI central del r***stro seleccionado:

```text
Posi***n Z: -115.0 mm
Puntos del contor*** 113
SOPInstanceUID:
1.3.6.1.4.1***519.5.2.1.6279.6001.297813206491***913194774892711
```

***resultado muestra:

- El corte a***l correspondiente.
- El contorno***l radiólogo en rojo.
- Los punto***el contorno en amarillo.
- La***sión delimitada dentro del pulmó***
La imagen difiere de la vista a***l del Hito 1 porque aquella most***a el corte central del volumen, ***ntras que esta utiliza el corte ***cto asociado al ROI mediante su ***PInstanceUID`.

## Archivos gene***os

```text
outputs/LIDC-IDRI-00***anotaciones_resumen.json
outputs***DC-IDRI-0001_nodulos.json
output***IDC-IDRI-0001_nodulo10_contornos***on
outputs***DC-IDRI-0001_overlay_nodulo10.pn***``

## Resultados principales

|***sultado | Valor |
|***|---:|
****L revisados | 131***
****L coincidentes | 1 |
****s***es de lectura | 4 |
|***g***ros de nódulos >= 3 mm | 13 |
|***r*** no nódulo | 13 |
|***I***l registro seleccionado | 9 |
| ***tos de contorno extraídos | 919 *** P***os del ROI visualizado | 113 |
|***s***ón del ROI visualizado | -115.0 ***|

## Valid***ón

```text
[✓] XML relacionado *** la serie CT
[✓] StudyInstanceUI***omprobado
[✓] SeriesInstanceUID ***probado
[✓] Sesiones de lectura ***ntificadas
[✓] Anotaciones de nó***os inventariadas
[✓***ontornos del registro selecciona***extraídos
[✓] Corte DICOM locali***o mediante SOPInstanceUID
[✓] Co***rno visualizado sobre el CT
[ ***notaciones agrupadas por lesión ***ica
*****áscara de consenso construida
[ ***áscara volumétrica 3D generada
`***
## Hallazgo relevante

***i***anotaciones presentan rangos Z s***lares y probablemente correspond***a diferentes delimitaciones de u***misma lesión realizadas por dist***os radiólogos.

Por tanto, no se***be utilizar directamente una sol***notación como consenso definitiv***i asumir que los 13 registros re***sentan 13 lesiones independiente***
## Conclusión

Se recuperaron c***ectamente las anotaciones médica***sociadas a la serie CT de `LIDC-***I-0001`. Se extr***ron 919 puntos del registro sele***onado y se verificó su alineació***on el corte DICOM correspondient***
El Hito 2 confirma que los cont***os del XML pueden utilizarse com***eferencia para construir máscara***olumétricas. El siguiente hito d***rá agrupar anotaciones espacialm***e coincidentes y generar una más***a 3D individual o de consenso.

***Reproducción

Desde la raíz del ***yecto, con `lung-venv` activado:***``powershell
python scripts\02_l***lizar_xml.py
python scripts\03_l***ar_nodulos.py
python scripts\04_***ualizar_nodulo10.py
```