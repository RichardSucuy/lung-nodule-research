# Hito 3: consenso entre lectores y reconstrucción 3D

## Objetivo

Agrupar las anotaciones que representan una misma lesión pulmonar, construir máscaras volumétricas por lector, generar niveles de consenso y convertir la máscara seleccionada en una malla tridimensional con dimensiones físicas.

## Entradas

```text
data/raw/LIDC-IDRI-0001/**/*.dcm
data/raw/annotations/tcia***dc-xml/***/069.xml
```

***ntificadores de las anotaciones ***eccionadas:

```text***dice 1:  sesión*** Nodule 001
Índice***  sesión 2, IL057_127364
***ice 9:  sesión 3, MI014_12127
***ice***: sesión 4, ID 0
***

## Scripts

```text
scripts/05***rupar_anotaciones.py
scripts/06_***struir_mascara_consenso.py
scrip***07_generar_malla_3d.py
```

---
*** 1. Agrupación espacial de anota***nes

Las anot***ones fueron convert***s en máscaras por corte y compar***s mediante:

***olapamiento espacial.
- Dice***idimensional disperso*** Dist***ia entre***ntroides.
- Diferencia en posici***axial.
- Separ***ón***r sesión de lectura.

### Result***

```text***upo 1
├── Sesión 1: Nodule 001
├***Sesión 2: IL057_127364
├***Sesión 3: MI014_12127
└── Sesión*** ID 0
```

*** cuatro anotaciones corresponden***pacialmente a una misma lesión y***presentan las delimitaciones ind***ndientes*** cuatro lectores.

Las anotacion***restantes del XML no fueron incl***as porque no tenían suficientes ***tos para formar máscaras poligon***s volumétricas.

Archivo generad***
```text
outputs/LIDC-IDRI-0001_***pos_anotaciones.json
```

---

#***. Máscaras por lector

Se constr*** una máscara tridimensional inde***diente para cada lector usando:
***`text
imageSOP_UID
***ge***sition
xCoord
yCoord
inclusion
`***
Cada ROI fue relacionado con su***rte DICOM mediante `SOPInstanceU***.

### Resultados individuales

***ector | Anotación | Vóxeles | Vo***en | Cortes |
|---:|---|---:***-:|---:|
| 1 | Nodule 001 | 6.84*** 8.458,92 mm³ | 8 |
| *** IL057_127364 | 5.348 | 6.609,92***³ | 7 |
| *** MI014_12127 | 5.733 | 7.085,77 ******8 |
| 4 | ID 0 | 6.408 | 7.920,0***m³ | 9 |

La vari***ón entre lectores refleja difere***as en*** delimitación de los bordes de l***esión.

### Acuerdo Dice

```tex***ector 1 vs 2: 0,8450
Lector***vs 3: 0,8787
***tor 1 vs 4: 0,8886
***tor 2 vs 3: 0,9041
***tor 2 vs 4: 0,8653
L***or***vs 4: 0,8973
```

***Dice entre lectores*** encuentra entre `0,8450` y `0,9***`.

***

## 3. Máscaras de consenso

***generaron cuatro niveles de cons***o:

```text
>= 1/4: incluido por*** menos un lector
>= ***: incluido por al menos dos lect***s
>=***4: incluido por al menos tres le***res
>= 4/4: incluido por los cua*** lectores
```

### Resultados

|***nsenso | Vóxeles | Volumen | Cor*** |
|---:|---:|---:|---:|
*** 1/4 | 7***8 | 9.366,12 mm³ | 9 |
*** 2/4 | 6.282 | 7.764,31 mm³ | ***
| ≥***4 | 5.594 | 6.913,97 mm³ | 8***|**** | 4.879 | 6.030,26 mm³ | 7 |

***seleccionó experimentalmente el ***senso:

```text
>= 2/4
```

***vó*** pertenece a esta***scara cuando al menos dos de los***atro lectores lo incluyeron.

Es***selección no se considera una***rdad clínica definitiva. Las más***as****** y `4/4` se conservaron***ra análisis de sensibilidad.

##***isualización

La imagen de contr***contiene:

- Cont***o rojo de la máscara de consenso*** 2/4`.
- Mapa de acuerdo entre l***ores.
- Valores entre `1` y `4` ***ún el número de lectores que inc***eron cada píxel.

Archivo genera***

```text
outputs/LIDC-IDRI-0001***nsenso_overlay.png
```

---

## ***Malla tridimensional

La máscara*** consenso `≥ 2/4` fue convertida*** una superficie triangular media*** Marching Cubes.

El espaciado f***co utilizado fue:

```text
Z × Y***X:
2,5000 × 0,7031 × 0,7031 mm
`***
Aplicar el espaciado DICOM evit***eformar la geometría, especialme*** en el eje Z.

###***sultados de la malla original

`***ext
Vértices: 3.781
Triángulos: ***62
Área superficial: 2.703,14 mm***olumen*** la malla: 7.711,22 mm³
Dimensio******× Y × Z: 27,42 × 33,75 × 20,00 m***``

******mparación de volumen

```text
Vo***en basado en vóxeles: 7.764,31 m***Volumen de la malla:       7.711*** mm³
****rencia absoluta:          53,09 ***
Diferencia relativa:           ***8 %
```

***diferencia corresponde a la apro***ación de la frontera voxelizada ***iante una superficie triangular.***## Versiones conservadas

- Mall***riginal sin suavizar para refere***a geométrica.
- M***a con suavizado ligero para visu***zación.
- Máscara volumétrica or***nal sin modificaciones.

El suav***do no se utiliza como referencia***incipal para las mediciones.

--***## Archivos generados

### Agrup***ón

```***t
outputs/LIDC-IDRI-0001_grupos_***taciones.json
```

*** Máscaras individuales

```***t
outputs/LIDC-IDRI-0001_mascara***ctor1.npy
outputs*****-IDRI-0001_mascara_lector2.npy
o***uts/LIDC-IDRI-0001_mascara_lecto***npy
outputs/L***-IDRI-0001_mascara_lector4.npy
`***
### Consensos

```text***tputs/LIDC-IDRI-0001_mascara_con***so_1de4.npy
***puts/LIDC-IDRI-0001_mascara_cons***o_2de4.npy
outputs/LIDC-IDRI-000***ascara_consenso_3de4.npy
outputs***DC-IDRI-0001_mascara_consenso_4d***npy
outputs/LIDC-IDRI-0001_conse***_metadata.json
outputs***DC-IDRI-0001_consenso_overlay.pn***``

### Malla 3D

******t
outputs/LIDC-IDRI-0001_nodulo_***senso_3d_sin_suavizar.vtp
output***IDC-IDRI-0001_nodulo_consenso_3d***p
outputs*****-IDRI-0001_nodulo_consenso_3d.st***utputs/LIDC-IDRI-0001_nodulo_mal***3d.png
outputs***DC-IDRI-0001_nodulo_malla_metada***json
``***---

## Validación

```***t
[✓] Anotaciones agrupadas por ***ión física
[✓] Cuatro lectores r***esentados
[✓***áscaras individuales construidas***] Acuerdo Dice calculado
[✓***onsensos 1/4, 2/4, 3/4 y 4/4 gen***dos
*** Consenso experimental 2/4 selec***nado
[✓] Malla tridimensional ge***ada
*** Espaciado físico aplicado
[✓***olumen voxelizado y volumen de m***a comparados
[✓] Exportación VTP***STL completada
*****## Hallazgos principales

1. Las***otaciones `1`, `5`, `9` y `10` r***esentan una misma lesión delimit*** por cuatro lectores.
2. El acue*** entre lectores es alto, aunque ***sten diferencias en los bordes y*** la extensión axial.
3. El volum***individual varía entre `6.609,92*** `8.458,92 mm³`.
4. El consenso ***2/4` produce un volumen de `7.76***1 mm³`.
5. La reconstrucción tri***ular conserva el volumen con una***ferencia relativa de `0,68 %`.
6***l desacuerdo entre lectores pued***tilizarse posteriormente como re***encia para estudiar incertidumbr***
## Conclusión

Se obtuvo una se***ntación tridimensional de refere***a basada en el consenso de cuatr***ectores.

La lesión fue represen***a como:

```text
Máscaras indivi***les
        ↓
mapa de acuerdo
  ***   ↓***scara*** consenso
        ↓***perficie***iangular 3D
``******resultado constituye la referenc***experimental contra la que podrá***ompararse futuras predicciones a***máticas.

## Reproducción

Desde*** raíz del proyecto, con `lung-ve*** activado:

```powershell
python***ripts\05_agrupar_anotaciones.py
***hon scripts\06_construir_mascara***nsenso.py
python scripts\07_gene***_malla_3d.py
```

## Próximo hit***Implement***una primera línea base automátic***e segmentación y compararla con *** máscaras de consenso mediante:
***`text
Dice
IoU
distancia de supe***cie
volumen
sens***lidad*** nivel de consenso
``***```***