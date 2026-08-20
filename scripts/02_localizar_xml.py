from pathlib import Path
import json
import sys
import xml.etree.ElementTree as ET


PATIENT_ID = "LIDC-IDRI-0001"

TARGET_STUDY_UID = (
    "1.3.6.1.4.1.14519.5.2.1."
    "6279.6001.298806137288633453246975630178"
)

TARGET_SERIES_UID = (
    "1.3.6.1.4.1.14519.5.2.1."
    "6279.6001.179049373636438705059720603192"
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

ANNOTATIONS_ROOT = (
    PROJECT_ROOT / "data" / "raw" / "annotations"
)

OUTPUT_DIR = PROJECT_ROOT / "outputs"

OUTPUT_JSON = (
    OUTPUT_DIR
    / f"{PATIENT_ID}_anotaciones_resumen.json"
)


def local_name(tag):
    """
    Elimina el namespace XML y devuelve el nombre de la etiqueta.
    """

    return tag.rsplit("}", 1)[-1]


def normalizar(texto):
    """
    Elimina espacios innecesarios de un valor XML.
    """

    return (texto or "").strip()


def textos_por_nombre(root, nombres):
    """
    Recupera los textos de etiquetas cuyos nombres coincidan.
    """

    nombres = {
        nombre.lower()
        for nombre in nombres
    }

    valores = []

    for elemento in root.iter():
        nombre_elemento = local_name(
            elemento.tag
        ).lower()

        if nombre_elemento in nombres:
            valor = normalizar(elemento.text)

            if valor:
                valores.append(valor)

    return valores


def contar_elementos(root, nombre):
    """
    Cuenta elementos XML ignorando namespaces.
    """

    objetivo = nombre.lower()

    return sum(
        1
        for elemento in root.iter()
        if local_name(elemento.tag).lower() == objetivo
    )


def analizar_xml(ruta):
    """
    Lee un XML y obtiene sus UID y conteos preliminares.
    """

    try:
        tree = ET.parse(ruta)
        root = tree.getroot()

    except (ET.ParseError, OSError) as error:
        return {
            "ruta": str(ruta),
            "error": str(error)
        }

    study_uids = textos_por_nombre(
        root,
        {
            "StudyInstanceUID",
            "StudyInstanceUid"
        }
    )

    series_uids = textos_por_nombre(
        root,
        {
            "SeriesInstanceUID",
            "SeriesInstanceUid"
        }
    )

    coincide_serie = (
        TARGET_SERIES_UID in series_uids
    )

    coincide_estudio = (
        TARGET_STUDY_UID in study_uids
    )

    return {
        "ruta": str(ruta),
        "coincide_serie": coincide_serie,
        "coincide_estudio": coincide_estudio,
        "study_instance_uids": sorted(
            set(study_uids)
        ),
        "series_instance_uids": sorted(
            set(series_uids)
        ),
        "sesiones_lectura": contar_elementos(
            root,
            "readingSession"
        ),
        "nodulos_mayores_igual_3mm": contar_elementos(
            root,
            "unblindedReadNodule"
        ),
        "nodulos_menores_3mm": contar_elementos(
            root,
            "smallNodule"
        ),
        "marcas_no_nodulo": contar_elementos(
            root,
            "nonNodule"
        )
    }


def main():
    print("=" * 68)
    print("HITO 2.1 - LOCALIZACION DEL XML DE ANOTACIONES")
    print("=" * 68)

    print(f"Python: {sys.version.split()[0]}")
    print(
        f"Carpeta de anotaciones: "
        f"{ANNOTATIONS_ROOT}"
    )
    print(
        f"Serie objetivo: "
        f"{TARGET_SERIES_UID}"
    )

    if not ANNOTATIONS_ROOT.exists():
        raise FileNotFoundError(
            "No existe la carpeta de anotaciones:\n"
            f"{ANNOTATIONS_ROOT}"
        )

    archivos_xml = sorted(
        ANNOTATIONS_ROOT.rglob("*.xml")
    )

    print(
        f"Archivos XML encontrados: "
        f"{len(archivos_xml)}"
    )

    if not archivos_xml:
        raise FileNotFoundError(
            "No se encontraron archivos XML dentro de:\n"
            f"{ANNOTATIONS_ROOT}"
        )

    coincidencias = []
    errores = []

    for indice, ruta in enumerate(
        archivos_xml,
        start=1
    ):
        resultado = analizar_xml(ruta)

        if "error" in resultado:
            errores.append(resultado)

        elif resultado["coincide_serie"]:
            coincidencias.append(resultado)

        if (
            indice == 1
            or indice % 100 == 0
            or indice == len(archivos_xml)
        ):
            print(
                f"Revisados: {indice}/"
                f"{len(archivos_xml)}"
            )

    if not coincidencias:
        raise RuntimeError(
            "No se encontro ningun XML cuyo "
            "SeriesInstanceUID coincida con la "
            "serie CT objetivo."
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    resumen = {
        "patient_id": PATIENT_ID,
        "study_instance_uid_objetivo": (
            TARGET_STUDY_UID
        ),
        "series_instance_uid_objetivo": (
            TARGET_SERIES_UID
        ),
        "xml_revisados": len(archivos_xml),
        "xml_con_error": len(errores),
        "xml_coincidentes": len(coincidencias),
        "coincidencias": coincidencias
    }

    with OUTPUT_JSON.open(
        "w",
        encoding="utf-8"
    ) as archivo:
        json.dump(
            resumen,
            archivo,
            indent=4,
            ensure_ascii=False
        )

    print("\n" + "=" * 68)
    print("XML COINCIDENTE ENCONTRADO")
    print("=" * 68)

    for numero, resultado in enumerate(
        coincidencias,
        start=1
    ):
        print(f"Coincidencia {numero}:")

        print(
            f"  Ruta: "
            f"{resultado['ruta']}"
        )

        print(
            f"  Estudio correcto: "
            f"{resultado['coincide_estudio']}"
        )

        print(
            f"  Serie correcta: "
            f"{resultado['coincide_serie']}"
        )

        print(
            f"  Sesiones de lectura: "
            f"{resultado['sesiones_lectura']}"
        )

        print(
            "  Nodulos >= 3 mm: "
            f"{resultado['nodulos_mayores_igual_3mm']}"
        )

        print(
            "  Nodulos < 3 mm: "
            f"{resultado['nodulos_menores_3mm']}"
        )

        print(
            "  Marcas no nodulo: "
            f"{resultado['marcas_no_nodulo']}"
        )

    print(
        f"Resumen guardado: "
        f"{OUTPUT_JSON}"
    )

    print("=" * 68)


if __name__ == "__main__":
    try:
        main()

    except Exception as error:
        print("\n" + "=" * 68)
        print("ERROR AL LOCALIZAR LAS ANOTACIONES")
        print("=" * 68)

        print(
            f"{type(error).__name__}: "
            f"{error}"
        )

        print("=" * 68)
        sys.exit(1)