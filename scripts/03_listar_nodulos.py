from pathlib import Path
import json
import sys
import xml.etree.ElementTree as ET

PROJECT_ROOT = Path(__file__).resolve().parent.parent

XML_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "annotations"
    / "tcia-lidc-xml"
    / "185"
    / "069.xml"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "LIDC-IDRI-0001_nodulos.json"
)


def nombre_local(tag):
    return tag.rsplit("}", 1)[-1]


def encontrar_hijos(elemento, nombre):
    return [
        hijo
        for hijo in elemento
        if nombre_local(hijo.tag) == nombre
    ]


def buscar_texto(elemento, nombre):
    for hijo in elemento.iter():
        if nombre_local(hijo.tag) == nombre:
            return (
                hijo.text.strip()
                if hijo.text
                else None
            )
    return None


def main():

    print("=" * 60)
    print("HITO 2.2 - LISTADO DE NODULOS")
    print("=" * 60)

    if not XML_PATH.exists():
        raise FileNotFoundError(
            f"No existe:\n{XML_PATH}"
        )

    tree = ET.parse(XML_PATH)
    root = tree.getroot()

    nodulos = []

    indice_global = 1

    for reading_session in root.iter():

        if nombre_local(
            reading_session.tag
        ) != "readingSession":
            continue

        for nodule in reading_session:

            if nombre_local(
                nodule.tag
            ) != "unblindedReadNodule":
                continue

            nodule_id = buscar_texto(
                nodule,
                "noduleID"
            )

            roi_list = [
                roi
                for roi in nodule.iter()
                if nombre_local(roi.tag) == "roi"
            ]

            cortes = []

            for roi in roi_list:

                z = buscar_texto(
                    roi,
                    "imageZposition"
                )

                if z is not None:
                    cortes.append(float(z))

            cortes = sorted(
                list(set(cortes))
            )

            datos = {
                "indice": indice_global,
                "nodule_id": nodule_id,
                "contornos": len(roi_list),
                "numero_cortes": len(cortes),
                "primer_z": (
                    cortes[0]
                    if cortes
                    else None
                ),
                "ultimo_z": (
                    cortes[-1]
                    if cortes
                    else None
                )
            }

            nodulos.append(datos)

            indice_global += 1

    print(
        f"\nTotal nodulos encontrados: "
        f"{len(nodulos)}"
    )

    for n in nodulos:

        print("\n-------------------------")
        print(
            f"Nodulo {n['indice']}"
        )

        print(
            f"ID: {n['nodule_id']}"
        )

        print(
            f"Contornos: {n['contornos']}"
        )

        print(
            f"Cortes únicos: "
            f"{n['numero_cortes']}"
        )

        print(
            f"Primer Z: "
            f"{n['primer_z']}"
        )

        print(
            f"Último Z: "
            f"{n['ultimo_z']}"
        )

    with OUTPUT_PATH.open(
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            nodulos,
            f,
            indent=4,
            ensure_ascii=False
        )

    print("\n")
    print(
        f"JSON guardado:\n{OUTPUT_PATH}"
    )

    print("=" * 60)


if __name__ == "__main__":
    try:
        main()

    except Exception as error:

        print("\nERROR:")
        print(type(error).__name__)
        print(error)

        sys.exit(1)
