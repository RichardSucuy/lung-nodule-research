from pathlib import Path
from collections import defaultdict
import json
import sys
import xml.etree.ElementTree as ET

import matplotlib.pyplot as plt
import numpy as np
import pydicom
from skimage.draw import polygon


PATIENT_ID = "LIDC-IDRI-0001"
TARGET_INDICES = {1, 5, 9, 10}
CONSENSUS_THRESHOLD = 2

ROOT = Path(__file__).resolve().parent.parent

DICOM_ROOT = (
    ROOT
    / "data"
    / "raw"
    / PATIENT_ID
)

XML_PATH = (
    ROOT
    / "data"
    / "raw"
    / "annotations"
    / "tcia-lidc-xml"
    / "185"
    / "069.xml"
)

OUTPUT_DIR = ROOT / "outputs"


def lname(tag):
    return tag.rsplit("}", 1)[-1]


def text_of(element, name):
    for child in element.iter():
        if lname(child.tag) == name:
            return (child.text or "").strip()

    return None


def points_of(roi):
    points = []

    for edge in roi.iter():
        if lname(edge.tag) != "edgeMap":
            continue

        x = text_of(edge, "xCoord")
        y = text_of(edge, "yCoord")

        if x is not None and y is not None:
            points.append(
                (
                    int(x),
                    int(y)
                )
            )

    return points


def load_dicom_index():
    records = []

    for path in DICOM_ROOT.rglob("*.dcm"):
        ds = pydicom.dcmread(
            str(path),
            stop_before_pixels=True
        )

        sop = str(
            getattr(
                ds,
                "SOPInstanceUID",
                ""
            )
        ).strip()

        position = getattr(
            ds,
            "ImagePositionPatient",
            None
        )

        if (
            sop
            and position is not None
            and len(position) >= 3
        ):
            records.append(
                (
                    float(position[2]),
                    sop,
                    path,
                    ds
                )
            )

    if not records:
        raise RuntimeError(
            "No se encontraron cortes DICOM validos."
        )

    records.sort(
        key=lambda item: item[0]
    )

    sop_to_zindex = {
        sop: index
        for index, (_, sop, _, _) in enumerate(records)
    }

    first_ds = records[0][3]

    rows = int(first_ds.Rows)
    cols = int(first_ds.Columns)

    pixel_spacing = [
        float(value)
        for value in first_ds.PixelSpacing
    ]

    z_positions = np.asarray(
        [
            item[0]
            for item in records
        ],
        dtype=float
    )

    z_diffs = np.abs(
        np.diff(z_positions)
    )

    z_diffs = z_diffs[
        z_diffs > 1e-6
    ]

    if len(z_diffs):
        spacing_z = float(
            np.median(z_diffs)
        )
    else:
        spacing_z = float(
            first_ds.SliceThickness
        )

    spacing_zyx = (
        spacing_z,
        pixel_spacing[0],
        pixel_spacing[1]
    )

    shape = (
        len(records),
        rows,
        cols
    )

    return (
        records,
        sop_to_zindex,
        shape,
        spacing_zyx
    )


def extract_reader_masks(
    shape,
    sop_to_zindex
):
    root = ET.parse(
        XML_PATH
    ).getroot()

    masks = {}
    metadata = {}

    global_index = 0
    session_index = 0

    for session in root.iter():
        if lname(
            session.tag
        ) != "readingSession":
            continue

        session_index += 1

        for nodule in session:
            if lname(
                nodule.tag
            ) != "unblindedReadNodule":
                continue

            global_index += 1

            if global_index not in TARGET_INDICES:
                continue

            volume = np.zeros(
                shape,
                dtype=bool
            )

            included = defaultdict(list)
            excluded = defaultdict(list)

            for roi in nodule:
                if lname(roi.tag) != "roi":
                    continue

                sop = text_of(
                    roi,
                    "imageSOP_UID"
                )

                points = points_of(roi)

                inclusion = (
                    text_of(roi, "inclusion")
                    or "TRUE"
                ).upper()

                if (
                    sop not in sop_to_zindex
                    or len(points) < 3
                ):
                    continue

                slice_index = (
                    sop_to_zindex[sop]
                )

                xs = np.asarray(
                    [
                        point[0]
                        for point in points
                    ],
                    dtype=float
                )

                ys = np.asarray(
                    [
                        point[1]
                        for point in points
                    ],
                    dtype=float
                )

                rr, cc = polygon(
                    ys,
                    xs,
                    shape=shape[1:]
                )

                if inclusion == "TRUE":
                    included[
                        slice_index
                    ].append((rr, cc))
                else:
                    excluded[
                        slice_index
                    ].append((rr, cc))

            for slice_index, polygons in included.items():
                for rr, cc in polygons:
                    volume[
                        slice_index,
                        rr,
                        cc
                    ] = True

            for slice_index, polygons in excluded.items():
                for rr, cc in polygons:
                    volume[
                        slice_index,
                        rr,
                        cc
                    ] = False

            masks[global_index] = volume

            metadata[global_index] = {
                "session": session_index,
                "nodule_id": text_of(
                    nodule,
                    "noduleID"
                ),
                "voxel_count": int(
                    volume.sum()
                ),
                "slice_count": int(
                    np.count_nonzero(
                        volume.any(
                            axis=(1, 2)
                        )
                    )
                )
            }

    missing = (
        TARGET_INDICES
        - set(masks)
    )

    if missing:
        raise RuntimeError(
            "Faltan anotaciones objetivo: "
            f"{sorted(missing)}"
        )

    return masks, metadata


def dice(mask_a, mask_b):
    denominator = (
        int(mask_a.sum())
        + int(mask_b.sum())
    )

    if denominator == 0:
        return 1.0

    intersection = int(
        np.logical_and(
            mask_a,
            mask_b
        ).sum()
    )

    return (
        2.0
        * intersection
        / denominator
    )


def window_lung(image, ds):
    slope = float(
        getattr(
            ds,
            "RescaleSlope",
            1.0
        )
    )

    intercept = float(
        getattr(
            ds,
            "RescaleIntercept",
            0.0
        )
    )

    hu = (
        image.astype(np.float32)
        * slope
        + intercept
    )

    low = -1350.0
    high = 150.0

    return np.clip(
        (hu - low) / (high - low),
        0.0,
        1.0
    )


def save_overlay(
    records,
    vote_volume,
    consensus
):
    areas = consensus.sum(
        axis=(1, 2)
    )

    if areas.max() == 0:
        raise RuntimeError(
            "La mascara de consenso esta vacia."
        )

    z_index = int(
        np.argmax(areas)
    )

    _, _, dicom_path, _ = records[
        z_index
    ]

    ds = pydicom.dcmread(
        str(dicom_path)
    )

    image = window_lung(
        ds.pixel_array,
        ds
    )

    figure, axes = plt.subplots(
        1,
        2,
        figsize=(12, 6),
        constrained_layout=True
    )

    axes[0].imshow(
        image,
        cmap="gray",
        origin="upper"
    )

    axes[0].contour(
        consensus[z_index],
        levels=[0.5],
        colors="red",
        linewidths=2
    )

    axes[0].set_title(
        "Consenso >= "
        f"{CONSENSUS_THRESHOLD}/4 "
        f"| corte {z_index}"
    )

    axes[0].axis("off")

    axes[1].imshow(
        image,
        cmap="gray",
        origin="upper"
    )

    heatmap = axes[1].imshow(
        vote_volume[z_index],
        cmap="turbo",
        vmin=0,
        vmax=4,
        alpha=np.where(
            vote_volume[z_index] > 0,
            0.65,
            0.0
        ),
        origin="upper"
    )

    axes[1].set_title(
        "Acuerdo entre lectores (0 a 4)"
    )

    axes[1].axis("off")

    figure.colorbar(
        heatmap,
        ax=axes[1],
        fraction=0.046,
        pad=0.04
    )

    output = (
        OUTPUT_DIR
        / f"{PATIENT_ID}_consenso_overlay.png"
    )

    figure.savefig(
        output,
        dpi=200,
        bbox_inches="tight"
    )

    plt.show()
    plt.close(figure)

    return output, z_index


def main():
    print("=" * 72)
    print(
        "HITO 3.2 - CONSTRUCCION "
        "DE MASCARAS Y CONSENSO"
    )
    print("=" * 72)

    print(
        f"Python: "
        f"{sys.version.split()[0]}"
    )

    if not XML_PATH.exists():
        raise FileNotFoundError(
            f"No existe el XML: {XML_PATH}"
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    (
        records,
        sop_to_zindex,
        shape,
        spacing
    ) = load_dicom_index()

    masks, reader_metadata = (
        extract_reader_masks(
            shape,
            sop_to_zindex
        )
    )

    ordered_indices = sorted(
        masks
    )

    stack = np.stack(
        [
            masks[index]
            for index in ordered_indices
        ],
        axis=0
    )

    votes = stack.sum(
        axis=0
    ).astype(np.uint8)

    consensus_masks = {
        threshold: votes >= threshold
        for threshold in (1, 2, 3, 4)
    }

    voxel_volume_mm3 = float(
        np.prod(spacing)
    )

    pairwise = []

    for position_a in range(
        len(ordered_indices)
    ):
        for position_b in range(
            position_a + 1,
            len(ordered_indices)
        ):
            index_a = ordered_indices[
                position_a
            ]

            index_b = ordered_indices[
                position_b
            ]

            pairwise.append(
                {
                    "indices": [
                        index_a,
                        index_b
                    ],
                    "dice": round(
                        dice(
                            masks[index_a],
                            masks[index_b]
                        ),
                        6
                    )
                }
            )

    for index in ordered_indices:
        session = reader_metadata[
            index
        ]["session"]

        output = (
            OUTPUT_DIR
            / (
                f"{PATIENT_ID}_"
                f"mascara_lector{session}.npy"
            )
        )

        np.save(
            output,
            masks[index].astype(np.uint8)
        )

        reader_metadata[
            index
        ]["volume_mm3"] = round(
            reader_metadata[index][
                "voxel_count"
            ]
            * voxel_volume_mm3,
            4
        )

        reader_metadata[
            index
        ]["output"] = str(output)

    consensus_outputs = {}

    for threshold, mask in consensus_masks.items():
        output = (
            OUTPUT_DIR
            / (
                f"{PATIENT_ID}_"
                f"mascara_consenso_"
                f"{threshold}de4.npy"
            )
        )

        np.save(
            output,
            mask.astype(np.uint8)
        )

        voxel_count = int(
            mask.sum()
        )

        consensus_outputs[
            threshold
        ] = {
            "voxel_count": voxel_count,
            "volume_mm3": round(
                voxel_count
                * voxel_volume_mm3,
                4
            ),
            "slice_count": int(
                np.count_nonzero(
                    mask.any(
                        axis=(1, 2)
                    )
                )
            ),
            "output": str(output)
        }

    (
        overlay_path,
        selected_slice
    ) = save_overlay(
        records,
        votes,
        consensus_masks[
            CONSENSUS_THRESHOLD
        ]
    )

    result = {
        "patient_id": PATIENT_ID,
        "shape_zyx": list(shape),
        "spacing_mm_zyx": list(spacing),
        "voxel_volume_mm3": (
            voxel_volume_mm3
        ),
        "target_annotation_indices": (
            ordered_indices
        ),
        "reader_masks": {
            str(key): value
            for key, value
            in reader_metadata.items()
        },
        "pairwise_dice": pairwise,
        "consensus": {
            str(key): value
            for key, value
            in consensus_outputs.items()
        },
        "selected_consensus_threshold": (
            CONSENSUS_THRESHOLD
        ),
        "overlay_slice_index": (
            selected_slice
        ),
        "overlay_output": str(
            overlay_path
        )
    }

    metadata_path = (
        OUTPUT_DIR
        / f"{PATIENT_ID}_consenso_metadata.json"
    )

    with metadata_path.open(
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            result,
            file,
            indent=2,
            ensure_ascii=False
        )

    print(
        f"Forma Z x Y x X: "
        f"{shape}"
    )

    print(
        "Espaciado Z x Y x X: "
        "{:.4f} x {:.4f} x {:.4f} mm".format(
            *spacing
        )
    )

    print("\nMascaras individuales:")

    for index in ordered_indices:
        info = reader_metadata[index]

        print(
            f"Idx {index} | "
            f"lector {info['session']} | "
            f"{info['nodule_id']} | "
            f"{info['voxel_count']} voxeles | "
            f"{info['volume_mm3']:.2f} mm3 | "
            f"{info['slice_count']} cortes"
        )

    print("\nDice entre lectores:")

    for item in pairwise:
        print(
            f"{item['indices'][0]} "
            f"vs {item['indices'][1]}: "
            f"{item['dice']:.4f}"
        )

    print("\nMascaras de consenso:")

    for threshold in (1, 2, 3, 4):
        info = consensus_outputs[
            threshold
        ]

        print(
            f">= {threshold}/4: "
            f"{info['voxel_count']} voxeles | "
            f"{info['volume_mm3']:.2f} mm3 | "
            f"{info['slice_count']} cortes"
        )

    print(
        "\nConsenso experimental seleccionado: "
        f">= {CONSENSUS_THRESHOLD}/4"
    )

    print(
        f"Metadatos: "
        f"{metadata_path}"
    )

    print(
        f"Imagen: "
        f"{overlay_path}"
    )

    print("=" * 72)


if __name__ == "__main__":
    try:
        main()

    except Exception as error:
        print("\n" + "=" * 72)
        print(
            "ERROR AL CONSTRUIR EL CONSENSO"
        )
        print("=" * 72)

        print(
            f"{type(error).__name__}: "
            f"{error}"
        )

        print("=" * 72)
        sys.exit(1)
