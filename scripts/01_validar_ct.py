"""
Hito 1: reconstrucción y validación del CT LIDC-IDRI-0001.

Genera:
- outputs/LIDC-IDRI-0001_volumen.npy
- outputs/LIDC-IDRI-0001_metadata.json
- outputs/LIDC-IDRI-0001_vistas_ct.png
"""

from collections import defaultdict
from pathlib import Path
import json
import sys

import matplotlib.pyplot as plt
import numpy as np
import pydicom
from pydicom.errors import InvalidDicomError


# ============================================================
# CONFIGURACIÓN
# ============================================================

PATIENT_ID = "LIDC-IDRI-0001"

TARGET_SERIES_UID = (
    "1.3.6.1.4.1.14519.5.2.1."
    "6279.6001.179049373636438705059720603192"
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DICOM_ROOT = PROJECT_ROOT / "data" / "raw" / PATIENT_ID
OUTPUT_DIR = PROJECT_ROOT / "outputs"


# ============================================================
# FUNCIONES
# ============================================================

def buscar_dicom():
    if not DICOM_ROOT.exists():
        raise FileNotFoundError(
            f"No existe la carpeta DICOM:\n{DICOM_ROOT}"
        )

    archivos = sorted(DICOM_ROOT.rglob("*.dcm"))

    if not archivos:
        raise FileNotFoundError(
            f"No se encontraron archivos .dcm en:\n{DICOM_ROOT}"
        )

    return archivos


def agrupar_series(archivos):
    series = defaultdict(list)
    descartados = 0

    for ruta in archivos:
        try:
            ds = pydicom.dcmread(
                str(ruta),
                stop_before_pixels=True,
                force=False
            )
        except (InvalidDicomError, OSError, ValueError):
            descartados += 1
            continue

        modalidad = str(getattr(ds, "Modality", "")).upper()
        series_uid = str(
            getattr(ds, "SeriesInstanceUID", "")
        ).strip()

        if modalidad == "CT" and series_uid:
            series[series_uid].append(ruta)
        else:
            descartados += 1

    if not series:
        raise RuntimeError(
            "No se encontró ninguna serie válida con modalidad CT."
        )

    return dict(series), descartados


def seleccionar_serie(series):
    print("\nSeries CT encontradas:")

    for uid, archivos in sorted(
        series.items(),
        key=lambda elemento: len(elemento[1]),
        reverse=True
    ):
        ds = pydicom.dcmread(
            str(archivos[0]),
            stop_before_pixels=True
        )

        descripcion = str(
            getattr(ds, "SeriesDescription", "Sin descripción")
        )

        print(f"\nCortes: {len(archivos)}")
        print(f"Descripción: {descripcion}")
        print(f"SeriesInstanceUID: {uid}")

    if TARGET_SERIES_UID in series:
        print("\nSe encontró exactamente la serie del metadata.csv.")
        return TARGET_SERIES_UID, series[TARGET_SERIES_UID]

    uid_mayor = max(
        series,
        key=lambda uid: len(series[uid])
    )

    print(
        "\nADVERTENCIA: no se encontró el UID objetivo."
        "\nSe utilizará la serie CT con más archivos."
    )

    return uid_mayor, series[uid_mayor]


def obtener_posicion_z(ds):
    if hasattr(ds, "ImagePositionPatient"):
        posicion = ds.ImagePositionPatient

        if posicion is not None and len(posicion) >= 3:
            return float(posicion[2])

    if hasattr(ds, "SliceLocation"):
        return float(ds.SliceLocation)

    if hasattr(ds, "InstanceNumber"):
        return float(ds.InstanceNumber)

    raise ValueError(
        "El corte no tiene posición anatómica ni número de instancia."
    )


def ordenar_cortes(archivos):
    cortes = []

    for ruta in archivos:
        ds = pydicom.dcmread(
            str(ruta),
            stop_before_pixels=True
        )

        try:
            posicion_z = obtener_posicion_z(ds)
        except (ValueError, TypeError):
            continue

        cortes.append((posicion_z, ruta))

    if not cortes:
        raise RuntimeError(
            "No fue posible ordenar los cortes DICOM."
        )

    cortes.sort(key=lambda elemento: elemento[0])

    return cortes


def construir_volumen(cortes):
    imagenes_hu = []
    datasets = []
    posiciones_z = []
    forma_esperada = None
    total = len(cortes)

    print(f"\nProcesando {total} cortes...")

    for indice, (posicion_z, ruta) in enumerate(cortes, start=1):
        try:
            ds = pydicom.dcmread(str(ruta))
            pixeles = ds.pixel_array.astype(np.float32)
        except Exception as error:
            raise RuntimeError(
                f"No se pudo leer:\n{ruta}\nDetalle: {error}"
            ) from error

        if pixeles.ndim != 2:
            raise RuntimeError(
                f"Se esperaba una imagen 2D y se obtuvo {pixeles.shape}."
            )

        if forma_esperada is None:
            forma_esperada = pixeles.shape

        if pixeles.shape != forma_esperada:
            raise RuntimeError(
                "Los cortes no tienen dimensiones consistentes."
                f"\nEsperado: {forma_esperada}"
                f"\nEncontrado: {pixeles.shape}"
                f"\nArchivo: {ruta}"
            )

        slope = float(getattr(ds, "RescaleSlope", 1.0))
        intercept = float(getattr(ds, "RescaleIntercept", 0.0))

        imagen_hu = pixeles * slope + intercept
        imagen_hu = np.rint(imagen_hu).astype(np.int16)

        imagenes_hu.append(imagen_hu)
        datasets.append(ds)
        posiciones_z.append(posicion_z)

        if indice == 1 or indice % 25 == 0 or indice == total:
            print(f"Procesados: {indice}/{total}")

    volumen = np.stack(imagenes_hu, axis=0)

    return volumen, datasets, posiciones_z


def calcular_espaciado(datasets, posiciones_z):
    primer_ds = datasets[0]

    pixel_spacing = getattr(
        primer_ds,
        "PixelSpacing",
        [1.0, 1.0]
    )

    spacing_y = float(pixel_spacing[0])
    spacing_x = float(pixel_spacing[1])

    posiciones = np.asarray(
        sorted(set(posiciones_z)),
        dtype=np.float64
    )

    spacing_z = None

    if len(posiciones) >= 2:
        diferencias = np.abs(np.diff(posiciones))
        diferencias = diferencias[diferencias > 1e-6]

        if len(diferencias) > 0:
            spacing_z = float(np.median(diferencias))

    if spacing_z is None:
        spacing_z = float(
            getattr(
                primer_ds,
                "SpacingBetweenSlices",
                getattr(primer_ds, "SliceThickness", 1.0)
            )
        )

    return (
        abs(spacing_z),
        abs(spacing_y),
        abs(spacing_x)
    )


def ventana_pulmonar(imagen):
    centro = -600.0
    ancho = 1500.0

    minimo = centro - ancho / 2.0
    maximo = centro + ancho / 2.0

    resultado = np.clip(
        imagen.astype(np.float32),
        minimo,
        maximo
    )

    resultado = (resultado - minimo) / (maximo - minimo)

    return resultado


def guardar_vistas(volumen, ruta_salida):
    indice_z = volumen.shape[0] // 2
    indice_y = volumen.shape[1] // 2
    indice_x = volumen.shape[2] // 2

    axial = ventana_pulmonar(
        volumen[indice_z, :, :]
    )

    coronal = ventana_pulmonar(
        volumen[:, indice_y, :]
    )

    sagital = ventana_pulmonar(
        volumen[:, :, indice_x]
    )

    figura, ejes = plt.subplots(
        1,
        3,
        figsize=(15, 5),
        constrained_layout=True
    )

    ejes[0].imshow(
        axial,
        cmap="gray",
        origin="lower"
    )
    ejes[0].set_title(f"Axial | corte {indice_z}")
    ejes[0].axis("off")

    ejes[1].imshow(
        coronal,
        cmap="gray",
        origin="lower",
        aspect="auto"
    )
    ejes[1].set_title(f"Coronal | fila {indice_y}")
    ejes[1].axis("off")

    ejes[2].imshow(
        sagital,
        cmap="gray",
        origin="lower",
        aspect="auto"
    )
    ejes[2].set_title(f"Sagital | columna {indice_x}")
    ejes[2].axis("off")

    figura.suptitle(
        f"{PATIENT_ID} | Ventana pulmonar",
        fontsize=14
    )

    figura.savefig(
        ruta_salida,
        dpi=180,
        bbox_inches="tight"
    )

    plt.show()
    plt.close(figura)

    return indice_z, indice_y, indice_x


def convertir_texto(ds, atributo):
    valor = getattr(ds, atributo, None)

    if valor is None:
        return None

    return str(valor)


def guardar_metadata(
    volumen,
    datasets,
    serie_uid,
    espaciado,
    indices,
    ruta_salida
):
    primer_ds = datasets[0]

    metadata = {
        "patient_id_dicom": convertir_texto(
            primer_ds,
            "PatientID"
        ),
        "study_instance_uid": convertir_texto(
            primer_ds,
            "StudyInstanceUID"
        ),
        "series_instance_uid": serie_uid,
        "serie_objetivo_encontrada": (
            serie_uid == TARGET_SERIES_UID
        ),
        "modalidad": convertir_texto(
            primer_ds,
            "Modality"
        ),
        "descripcion_serie": convertir_texto(
            primer_ds,
            "SeriesDescription"
        ),
        "fabricante": convertir_texto(
            primer_ds,
            "Manufacturer"
        ),
        "orden_ejes": ["z", "y", "x"],
        "dimensiones_zyx": [
            int(valor) for valor in volumen.shape
        ],
        "espaciado_mm_zyx": [
            float(valor) for valor in espaciado
        ],
        "numero_cortes": int(volumen.shape[0]),
        "hu_minimo": int(volumen.min()),
        "hu_maximo": int(volumen.max()),
        "hu_promedio": float(volumen.mean()),
        "dtype": str(volumen.dtype),
        "indices_vistas_zyx": [
            int(valor) for valor in indices
        ]
    }

    with ruta_salida.open(
        "w",
        encoding="utf-8"
    ) as archivo:
        json.dump(
            metadata,
            archivo,
            indent=4,
            ensure_ascii=False
        )

    return metadata


def main():
    print("=" * 65)
    print("VALIDACIÓN DEL VOLUMEN CT")
    print("=" * 65)

    print(f"Python: {sys.version.split()[0]}")
    print(f"Proyecto: {PROJECT_ROOT}")
    print(f"Ruta DICOM: {DICOM_ROOT}")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    archivos = buscar_dicom()

    print(f"\nArchivos .dcm encontrados: {len(archivos)}")

    series, descartados = agrupar_series(archivos)

    print(f"Series CT válidas: {len(series)}")
    print(f"Archivos descartados: {descartados}")

    serie_uid, archivos_serie = seleccionar_serie(series)
    cortes = ordenar_cortes(archivos_serie)

    print(f"\nCortes válidos y ordenados: {len(cortes)}")

    volumen, datasets, posiciones_z = construir_volumen(cortes)

    espaciado = calcular_espaciado(
        datasets,
        posiciones_z
    )

    ruta_volumen = (
        OUTPUT_DIR / f"{PATIENT_ID}_volumen.npy"
    )

    ruta_metadata = (
        OUTPUT_DIR / f"{PATIENT_ID}_metadata.json"
    )

    ruta_imagen = (
        OUTPUT_DIR / f"{PATIENT_ID}_vistas_ct.png"
    )

    np.save(ruta_volumen, volumen)

    indices = guardar_vistas(
        volumen,
        ruta_imagen
    )

    metadata = guardar_metadata(
        volumen,
        datasets,
        serie_uid,
        espaciado,
        indices,
        ruta_metadata
    )

    dimensiones = metadata["dimensiones_zyx"]
    spacing = metadata["espaciado_mm_zyx"]

    print("\n" + "=" * 65)
    print("VALIDACIÓN COMPLETADA")
    print("=" * 65)

    print(
        f"Paciente DICOM: "
        f"{metadata['patient_id_dicom']}"
    )

    print(
        f"Modalidad: "
        f"{metadata['modalidad']}"
    )

    print(
        f"Número de cortes: "
        f"{metadata['numero_cortes']}"
    )

    print(
        "Dimensiones Z x Y x X: "
        f"{dimensiones[0]} x "
        f"{dimensiones[1]} x "
        f"{dimensiones[2]}"
    )

    print(
        "Espaciado Z x Y x X: "
        f"{spacing[0]:.4f} x "
        f"{spacing[1]:.4f} x "
        f"{spacing[2]:.4f} mm"
    )
 
 
    print(
        "Rango HU: "
        f"{metadata['hu_minimo']} a "
        f"{metadata['hu_maximo']}"
    )

    print(
        "Serie objetivo encontrada: "
        f"{metadata['serie_objetivo_encontrada']}"
    )

    print(
        "SeriesInstanceUID: "
        f"{metadata['series_instance_uid']}"
    )

    print("\nArchivos generados:")
    print(f"Volumen: {ruta_volumen}")
    print(f"Metadatos: {ruta_metadata}")
    print(f"Imagen: {ruta_imagen}")

    print("=" * 65)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print("\n" + "=" * 65)
        print("ERROR DURANTE LA VALIDACIÓN")
        print("=" * 65)
        print(f"{type(error).__name__}: {error}")
        print("=" * 65)
        sys.exit(1)
