from pathlib import Path
import json
import sys
import xml.etree.ElementTree as ET

import matplotlib.pyplot as plt
import pydicom


PATIENT_ID = "LIDC-IDRI-0001"
TARGET_GLOBAL_INDEX = 10

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DICOM_ROOT = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / PATIENT_ID
)

XML_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "annotations"
    / "tcia-lidc-xml"
    / "185"
    / "069.xml"
)

OUTPUT_DIR = PROJECT_ROOT / "outputs"

OUTPUT_JSON = (
    OUTPUT_DIR
    / f"{PATIENT_ID}_nodulo10_contornos.json"
)

OUTPUT_PNG = (
    OUTPUT_DIR
    / f"{PATIENT_ID}_overlay_nodulo10.png"
)


def nombre_local(tag):
    return tag.rsplit("}", 1)[-1]


def buscar_texto(elemento, nombre):
    for hijo in elemento.iter():
        if nombre_local(hijo.tag) == nombre:
            return (hijo.text or "").strip()

    return None


def extraer_puntos(roi):
    puntos = []

    for edge_map in roi.iter():
        if nombre_local(edge_map.tag) != "edgeMap":
            continue

        x_texto = buscar_texto(
            edge_map,
            "xCoord"
        )

        y_texto = buscar_texto(
            edge_map,
            "yCoord"
        )

        if x_texto is None or y_texto is None:
            continue

        puntos.append(
            [
                int(x_texto),
                int(y_texto)
            ]
        )

    return puntos


def extraer_nodulo_objetivo(root):
    indice_global = 0
    sesion_indice = 0

    for sesion in root.iter():
        if nombre_local(
            sesion.tag
        ) != "readingSession":
            continue

        sesion_indice += 1

        for nodulo in sesion:
            if nombre_local(
                nodulo.tag
            ) != "unblindedReadNodule":
                continue

            indice_global += 1

            if indice_global != TARGET_GLOBAL_INDEX:
                continue

            nodule_id = buscar_texto(
                nodulo,
                "noduleID"
            )

            rois = []

            for roi in nodulo:
                if nombre_local(roi.tag) != "roi":
                    continue

                z_texto = buscar_texto(
                    roi,
                    "imageZposition"
                )

                sop_uid = buscar_texto(
                    roi,
                    "imageSOP_UID"
                )

                inclusion = buscar_texto(
                    roi,
                    "inclusion"
                )

                puntos = extraer_puntos(roi)

                if (
                    z_texto is None
                    or sop_uid is None
                    or not puntos
                ):
                    continue

                rois.append(
                    {
                        "z_mm": float(z_texto),
                        "sop_instance_uid": sop_uid,
                        "inclusion": inclusion,
                        "numero_puntos": len(puntos),
                        "puntos_xy": puntos
                    }
                )

            if not rois:
                raise RuntimeError(
                    "El nodulo objetivo no contiene "
                    "ROI validos con puntos."
                )

            rois.sort(
                key=lambda item: item["z_mm"]
            )

            return {
                "indice_global": indice_global,
                "sesion_lectura": sesion_indice,
                "nodule_id": nodule_id,
                "numero_roi": len(rois),
                "total_puntos": sum(
                    roi["numero_puntos"]
                    for roi in rois
                ),
                "rois": rois
            }

    raise RuntimeError(
        "No se encontro el nodulo con indice "
        f"global {TARGET_GLOBAL_INDEX}."
    )


def indexar_dicom_por_sop():
    archivos = sorted(
        DICOM_ROOT.rglob("*.dcm")
    )

    if not archivos:
        raise FileNotFoundError(
            "No se encontraron DICOM en:\n"
            f"{DICOM_ROOT}"
        )

    indice = {}

    for ruta in archivos:
        ds = pydicom.dcmread(
            str(ruta),
            stop_before_pixels=True
        )

        sop_uid = str(
            getattr(
                ds,
                "SOPInstanceUID",
                ""
            )
        ).strip()

        if sop_uid:
            indice[sop_uid] = ruta

    if not indice:
        raise RuntimeError(
            "No se pudieron indexar los DICOM "
            "por SOPInstanceUID."
        )

    return indice


def elegir_roi_central(rois):
    return rois[len(rois) // 2]


def aplicar_ventana_pulmonar(pixel_array, ds):
    slope = float(
        getattr(ds, "RescaleSlope", 1.0)
    )

    intercept = float(
        getattr(ds, "RescaleIntercept", 0.0)
    )

    hu = (
        pixel_array.astype("float32")
        * slope
        + intercept
    )

    centro = -600.0
    ancho = 1500.0

    minimo = centro - ancho / 2.0
    maximo = centro + ancho / 2.0

    hu = hu.clip(
        minimo,
        maximo
    )

    return (
        hu - minimo
    ) / (
        maximo - minimo
    )


def guardar_overlay(roi, ruta_dicom):
    ds = pydicom.dcmread(
        str(ruta_dicom)
    )

    imagen = aplicar_ventana_pulmonar(
        ds.pixel_array,
        ds
    )

    puntos = roi["puntos_xy"]

    xs = [
        punto[0]
        for punto in puntos
    ]

    ys = [
        punto[1]
        for punto in puntos
    ]

    if puntos[0] != puntos[-1]:
        xs.append(xs[0])
        ys.append(ys[0])

    figura, eje = plt.subplots(
        figsize=(8, 8)
    )

    eje.imshow(
        imagen,
        cmap="gray",
        origin="upper"
    )

    eje.plot(
        xs,
        ys,
        color="red",
        linewidth=2
    )

    eje.scatter(
        xs[:-1],
        ys[:-1],
        color="yellow",
        s=5
    )

    eje.set_title(
        f"{PATIENT_ID} | "
        f"Nodulo 10 | "
        f"Z={roi['z_mm']:.1f} mm"
    )

    eje.axis("off")

    figura.tight_layout()

    figura.savefig(
        OUTPUT_PNG,
        dpi=200,
        bbox_inches="tight"
    )

    plt.show()
    plt.close(figura)


def main():
    print("=" * 68)
    print("HITO 2.4 - CONTORNO DEL NODULO SOBRE EL CT")
    print("=" * 68)

    print(
        f"Python: "
        f"{sys.version.split()[0]}"
    )

    print(f"XML: {XML_PATH}")
    print(f"DICOM: {DICOM_ROOT}")

    if not XML_PATH.exists():
        raise FileNotFoundError(
            "No existe el XML:\n"
            f"{XML_PATH}"
        )

    root = ET.parse(
        XML_PATH
    ).getroot()

    nodulo = extraer_nodulo_objetivo(
        root
    )

    indice_dicom = indexar_dicom_por_sop()

    roi_central = elegir_roi_central(
        nodulo["rois"]
    )

    sop_uid = roi_central[
        "sop_instance_uid"
    ]

    if sop_uid not in indice_dicom:
        raise RuntimeError(
            "El SOPInstanceUID del ROI central "
            "no aparece en los DICOM descargados:\n"
            f"{sop_uid}"
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    resultado = {
        "patient_id": PATIENT_ID,
        **nodulo,
        "roi_visualizado": roi_central,
        "dicom_visualizado": str(
            indice_dicom[sop_uid]
        )
    }

    with OUTPUT_JSON.open(
        "w",
        encoding="utf-8"
    ) as archivo:
        json.dump(
            resultado,
            archivo,
            indent=4,
            ensure_ascii=False
        )

    guardar_overlay(
        roi_central,
        indice_dicom[sop_uid]
    )

    print("\n" + "=" * 68)
    print("RESULTADO")
    print("=" * 68)

    print(
        f"Indice global: "
        f"{nodulo['indice_global']}"
    )

    print(
        f"Sesion de lectura: "
        f"{nodulo['sesion_lectura']}"
    )

    print(
        f"Nodule ID: "
        f"{nodulo['nodule_id']}"
    )

    print(
        f"ROI validos: "
        f"{nodulo['numero_roi']}"
    )

    print(
        f"Puntos totales: "
        f"{nodulo['total_puntos']}"
    )

    print(
        f"ROI visualizado Z: "
        f"{roi_central['z_mm']} mm"
    )

    print(
        "Puntos del ROI visualizado: "
        f"{roi_central['numero_puntos']}"
    )

    print(
        f"SOPInstanceUID coincidente: "
        f"{sop_uid}"
    )

    print(f"JSON: {OUTPUT_JSON}")
    print(f"Imagen: {OUTPUT_PNG}")
    print("=" * 68)


if __name__ == "__main__":
    try:
        main()

    except Exception as error:
        print("\n" + "=" * 68)
        print("ERROR EN LA VISUALIZACION")
        print("=" * 68)

        print(
            f"{type(error).__name__}: "
            f"{error}"
        )

        print("=" * 68)
        sys.exit(1)