from pathlib import Path
import json
import sys

import matplotlib.pyplot as plt
import numpy as np


PATIENT_ID = "LIDC-IDRI-0001"

PATCH_SHAPE_ZYX = (
    32,
    64,
    64
)

HU_MIN = -1000.0
HU_MAX = 400.0

ROOT = Path(__file__).resolve().parent.parent
OUTPUTS = ROOT / "outputs"

PROCESSED_DIR = (
    ROOT
    / "data"
    / "processed"
    / PATIENT_ID
)

VOLUME_PATH = (
    OUTPUTS
    / f"{PATIENT_ID}_volumen.npy"
)

CT_METADATA_PATH = (
    OUTPUTS
    / f"{PATIENT_ID}_metadata.json"
)

CONSENSUS_METADATA_PATH = (
    OUTPUTS
    / f"{PATIENT_ID}_consenso_metadata.json"
)

MASK_PATHS = {
    1: (
        OUTPUTS
        / f"{PATIENT_ID}_mascara_consenso_1de4.npy"
    ),
    2: (
        OUTPUTS
        / f"{PATIENT_ID}_mascara_consenso_2de4.npy"
    ),
    
    3: (
        OUTPUTS
        / f"{PATIENT_ID}_mascara_consenso_3de4.npy"
    ),
    4: (
        OUTPUTS
        / f"{PATIENT_ID}_mascara_consenso_4de4.npy"
    )
}

IMAGE_HU_OUTPUT = (
    PROCESSED_DIR
    / "image_patch_hu.npy"
)

IMAGE_NORMALIZED_OUTPUT = (
    PROCESSED_DIR
    / "image_patch.npy"
)

PREVIEW_OUTPUT = (
    PROCESSED_DIR
    / "preview.png"
)

METADATA_OUTPUT = (
    PROCESSED_DIR
    / "metadata.json"
)


def load_json(path):
    if not path.exists():
        raise FileNotFoundError(
            "No existe el archivo requerido:\n"
            f"{path}"
        )

    with path.open(
        "r",
        encoding="utf-8"
    ) as file:
        return json.load(file)


def load_inputs():
    if not VOLUME_PATH.exists():
        raise FileNotFoundError(
            "No existe el volumen CT:\n"
            f"{VOLUME_PATH}"
        )

    volume = np.load(
        VOLUME_PATH
    )

    masks = {}

    for threshold, path in MASK_PATHS.items():
        if not path.exists():
            raise FileNotFoundError(
                "No existe la máscara "
                f"{threshold}/4:\n{path}"
            )

        masks[threshold] = np.load(
            path
        ).astype(bool)

    if volume.ndim != 3:
        raise RuntimeError(
            "El volumen CT no es 3D: "
            f"{volume.shape}"
        )

    for threshold, mask in masks.items():
        if mask.shape != volume.shape:
            raise RuntimeError(
                "Forma incompatible para máscara "
                f"{threshold}/4: "
                f"CT={volume.shape}, "
                f"máscara={mask.shape}"
            )

        if not mask.any():
            raise RuntimeError(
                f"La máscara {threshold}/4 está vacía."
            )

    ct_metadata = load_json(
        CT_METADATA_PATH
    )

    consensus_metadata = load_json(
        CONSENSUS_METADATA_PATH
    )

    spacing = tuple(
        float(value)
        for value
        in consensus_metadata["spacing_mm_zyx"]
    )

    return (
        volume,
        masks,
        ct_metadata,
        consensus_metadata,
        spacing
    )


def bbox_from_mask(mask):
    coordinates = np.argwhere(
        mask
    )

    minimum = coordinates.min(
        axis=0
    )

    maximum_exclusive = (
        coordinates.max(axis=0)
        + 1
    )

    return (
        minimum.astype(int),
        maximum_exclusive.astype(int)
    )


def centered_patch_bounds(
    center_zyx,
    patch_shape,
    volume_shape
):
    start = np.floor(
        center_zyx
        - np.asarray(patch_shape) / 2.0
    ).astype(int)

    end = (
        start
        + np.asarray(
            patch_shape,
            dtype=int
        )
    )

    source_start = np.maximum(
        start,
        0
    )

    source_end = np.minimum(
        end,
        np.asarray(
            volume_shape,
            dtype=int
        )
    )

    destination_start = (
        source_start
        - start
    )

    destination_end = (
        destination_start
        + (
            source_end
            - source_start
        )
    )

    return (
        start,
        end,
        source_start,
        source_end,
        destination_start,
        destination_end
    )


def extract_patch(
    array,
    patch_shape,
    source_start,
    source_end,
    destination_start,
    destination_end,
    fill_value
):
    patch = np.full(
        patch_shape,
        fill_value,
        dtype=array.dtype
    )

    source_slices = tuple(
        slice(
            int(source_start[axis]),
            int(source_end[axis])
        )
        for axis in range(3)
    )

    destination_slices = tuple(
        slice(
            int(destination_start[axis]),
            int(destination_end[axis])
        )
        for axis in range(3)
    )

    patch[
        destination_slices
    ] = array[
        source_slices
    ]

    return patch


def normalize_hu(image_hu):
    clipped = np.clip(
        image_hu.astype(np.float32),
        HU_MIN,
        HU_MAX
    )

    normalized = (
        clipped
        - HU_MIN
    ) / (
        HU_MAX
        - HU_MIN
    )

    return normalized.astype(
        np.float32
    )


def verify_masks_not_cut(
    full_masks,
    patch_masks
):
    verification = {}

    for threshold in (
        1,
        2,
        3,
        4
    ):
        full_voxels = int(
            full_masks[threshold].sum()
        )

        patch_voxels = int(
            patch_masks[threshold].sum()
        )

        if full_voxels:
            retained_fraction = (
                patch_voxels
                / full_voxels
            )
        else:
            retained_fraction = 0.0

        verification[threshold] = {
            "full_voxels": full_voxels,
            "patch_voxels": patch_voxels,
            "retained_fraction": (
                retained_fraction
            ),
            "complete": (
                full_voxels
                == patch_voxels
            )
        }

        if full_voxels != patch_voxels:
            raise RuntimeError(
                "La máscara "
                f"{threshold}/4 fue recortada: "
                f"{patch_voxels}/"
                f"{full_voxels} vóxeles conservados."
            )

    return verification


def save_preview(
    image_patch,
    mask_patch
):
    areas = mask_patch.sum(
        axis=(1, 2)
    )

    central_z = int(
        np.argmax(areas)
    )

    coordinates = np.argwhere(
        mask_patch
    )

    center = np.rint(
        coordinates.mean(axis=0)
    ).astype(int)

    central_y = int(
        center[1]
    )

    central_x = int(
        center[2]
    )

    views = [
        (
            image_patch[
                central_z
            ],
            mask_patch[
                central_z
            ],
            "Axial",
            central_z
        ),
        (
            image_patch[
                :,
                central_y,
                :
            ],
            mask_patch[
                :,
                central_y,
                :
            ],
            "Coronal",
            central_y
        ),
        (
            image_patch[
                :,
                :,
                central_x
            ],
            mask_patch[
                :,
                :,
                central_x
            ],
            "Sagital",
            central_x
        )
    ]

    figure, axes = plt.subplots(
        1,
        3,
        figsize=(15, 5),
        constrained_layout=True
    )

    for axis, (
        image,
        mask,
        title,
        index
    ) in zip(
        axes,
        views
    ):
        axis.imshow(
            image,
            cmap="gray",
            origin="upper",
            aspect="auto"
        )

        if mask.any():
            axis.contour(
                mask,
                levels=[0.5],
                colors="red",
                linewidths=1.5
            )

        axis.set_title(
            f"{title} | índice {index}"
        )

        axis.axis("off")

    figure.suptitle(
        (
            f"{PATIENT_ID} | "
            f"parche {PATCH_SHAPE_ZYX} | "
            "consenso >= 2/4"
        ),
        fontsize=13
    )

    figure.savefig(
        PREVIEW_OUTPUT,
        dpi=180,
        bbox_inches="tight"
    )

    plt.show()
    plt.close(figure)

    return {
        "axial_z": central_z,
        "coronal_y": central_y,
        "sagittal_x": central_x
    }


def main():
    print("=" * 72)
    print(
        "HITO 4.1 - PREPARACIÓN "
        "DEL PARCHE 3D"
    )
    print("=" * 72)

    print(
        f"Python: "
        f"{sys.version.split()[0]}"
    )

    (
        volume,
        masks,
        ct_metadata,
        consensus_metadata,
        spacing
    ) = load_inputs()

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Se centra el parche usando la unión 1/4
    # para conservar toda la variabilidad
    # observada entre los lectores.
    bbox_min, bbox_max = bbox_from_mask(
        masks[1]
    )

    center = (
        bbox_min
        + bbox_max
        - 1
    ) / 2.0

    (
        requested_start,
        requested_end,
        source_start,
        source_end,
        destination_start,
        destination_end
    ) = centered_patch_bounds(
        center,
        PATCH_SHAPE_ZYX,
        volume.shape
    )

    image_patch_hu = extract_patch(
        volume,
        PATCH_SHAPE_ZYX,
        source_start,
        source_end,
        destination_start,
        destination_end,
        fill_value=int(HU_MIN)
    ).astype(np.int16)

    image_patch = normalize_hu(
        image_patch_hu
    )

    patch_masks = {}

    for threshold in (
        1,
        2,
        3,
        4
    ):
        patch_masks[
            threshold
        ] = extract_patch(
            masks[
                threshold
            ].astype(np.uint8),
            PATCH_SHAPE_ZYX,
            source_start,
            source_end,
            destination_start,
            destination_end,
            fill_value=0
        ).astype(np.uint8)

    verification = (
        verify_masks_not_cut(
            masks,
            patch_masks
        )
    )

    np.save(
        IMAGE_HU_OUTPUT,
        image_patch_hu
    )

    np.save(
        IMAGE_NORMALIZED_OUTPUT,
        image_patch
    )

    mask_outputs = {}

    for threshold in (
        2,
        3,
        4
    ):
        output = (
            PROCESSED_DIR
            / (
                "mask_consensus_"
                f"{threshold}de4.npy"
            )
        )

        np.save(
            output,
            patch_masks[threshold]
        )

        mask_outputs[
            threshold
        ] = str(output)

    preview_indices = save_preview(
        image_patch,
        patch_masks[2].astype(bool)
    )

    physical_size_mm = [
        float(
            PATCH_SHAPE_ZYX[axis]
            * spacing[axis]
        )
        for axis in range(3)
    ]

    metadata = {
        "patient_id": PATIENT_ID,
        "source_volume": str(
            VOLUME_PATH
        ),
        "source_shape_zyx": [
            int(value)
            for value in volume.shape
        ],
        "patch_shape_zyx": list(
            PATCH_SHAPE_ZYX
        ),
        "spacing_mm_zyx": list(
            spacing
        ),
        "patch_physical_size_mm_zyx": (
            physical_size_mm
        ),
        "normalization": {
            "method": "linear_clip",
            "hu_min": HU_MIN,
            "hu_max": HU_MAX,
            "output_range": [
                0.0,
                1.0
            ]
        },
        "reference_for_centering": (
            "consensus_1de4_union"
        ),
        "reference_bbox_min_zyx": (
            bbox_min.tolist()
        ),
        "reference_bbox_max_exclusive_zyx": (
            bbox_max.tolist()
        ),
        "center_zyx_float": (
            center.tolist()
        ),
        "requested_patch_start_zyx": (
            requested_start.tolist()
        ),
        "requested_patch_end_exclusive_zyx": (
            requested_end.tolist()
        ),
        "source_start_zyx": (
            source_start.tolist()
        ),
        "source_end_exclusive_zyx": (
            source_end.tolist()
        ),
        "destination_start_zyx": (
            destination_start.tolist()
        ),
        "destination_end_exclusive_zyx": (
            destination_end.tolist()
        ),
        "mask_integrity": {
            str(key): value
            for key, value
            in verification.items()
        },
        "preview_indices_zyx": (
            preview_indices
        ),
        "outputs": {
            "image_patch_hu": str(
                IMAGE_HU_OUTPUT
            ),
            "image_patch_normalized": str(
                IMAGE_NORMALIZED_OUTPUT
            ),
            "masks": {
                str(key): value
                for key, value
                in mask_outputs.items()
            },
            "preview": str(
                PREVIEW_OUTPUT
            )
        },
        "source_metadata": {
            "series_instance_uid": (
                ct_metadata.get(
                    "series_instance_uid"
                )
            ),
            "selected_consensus_threshold": (
                consensus_metadata.get(
                    "selected_consensus_threshold"
                )
            )
        }
    }

    with METADATA_OUTPUT.open(
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            metadata,
            file,
            indent=2,
            ensure_ascii=False
        )

    print(
        f"Volumen original: "
        f"{volume.shape}"
    )

    print(
        f"Parche generado: "
        f"{image_patch.shape}"
    )

    print(
        "Tamaño físico Z x Y x X: "
        "{:.2f} x {:.2f} x {:.2f} mm".format(
            *physical_size_mm
        )
    )

    print(
        f"Rango HU del parche: "
        f"{int(image_patch_hu.min())} "
        f"a {int(image_patch_hu.max())}"
    )

    print(
        "Rango normalizado: "
        f"{float(image_patch.min()):.4f} "
        f"a {float(image_patch.max()):.4f}"
    )

    print("\nIntegridad de máscaras:")

    for threshold in (
        1,
        2,
        3,
        4
    ):
        info = verification[
            threshold
        ]

        print(
            f">= {threshold}/4: "
            f"{info['patch_voxels']}/"
            f"{info['full_voxels']} "
            "vóxeles | "
            f"completa={info['complete']}"
        )

    print("\nArchivos generados:")

    print(
        f"CT HU: "
        f"{IMAGE_HU_OUTPUT}"
    )

    print(
        f"CT normalizado: "
        f"{IMAGE_NORMALIZED_OUTPUT}"
    )

    for threshold in (
        2,
        3,
        4
    ):
        print(
            f"Máscara {threshold}/4: "
            f"{mask_outputs[threshold]}"
        )

    print(
        f"Vista de control: "
        f"{PREVIEW_OUTPUT}"
    )

    print(
        f"Metadatos: "
        f"{METADATA_OUTPUT}"
    )

    print("=" * 72)


if __name__ == "__main__":
    try:
        main()

    except Exception as error:
        print("\n" + "=" * 72)

        print(
            "ERROR AL PREPARAR "
            "EL PARCHE 3D"
        )

        print("=" * 72)

        print(
            f"{type(error).__name__}: "
            f"{error}"
        )

        print("=" * 72)
        sys.exit(1)
