from pathlib import Path
import json
import sys

import numpy as np
import pyvista as pv
from skimage.measure import marching_cubes


PATIENT_ID = "LIDC-IDRI-0001"
CONSENSUS_THRESHOLD = 2

SMOOTH_ITERATIONS = 20
SMOOTH_RELAXATION = 0.08
PADDING_VOXELS = 2

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "outputs"

MASK_PATH = (
    OUTPUT_DIR
    / (
        f"{PATIENT_ID}_mascara_consenso_"
        f"{CONSENSUS_THRESHOLD}de4.npy"
    )
)

METADATA_INPUT = (
    OUTPUT_DIR
    / f"{PATIENT_ID}_consenso_metadata.json"
)

RAW_VTP = (
    OUTPUT_DIR
    / (
        f"{PATIENT_ID}_"
        "nodulo_consenso_3d_sin_suavizar.vtp"
    )
)

SMOOTH_VTP = (
    OUTPUT_DIR
    / f"{PATIENT_ID}_nodulo_consenso_3d.vtp"
)

SMOOTH_STL = (
    OUTPUT_DIR
    / f"{PATIENT_ID}_nodulo_consenso_3d.stl"
)

SCREENSHOT = (
    OUTPUT_DIR
    / f"{PATIENT_ID}_nodulo_malla_3d.png"
)

METADATA_OUTPUT = (
    OUTPUT_DIR
    / f"{PATIENT_ID}_nodulo_malla_metadata.json"
)


def load_inputs():
    if not MASK_PATH.exists():
        raise FileNotFoundError(
            "No existe la mascara:\n"
            f"{MASK_PATH}"
        )

    if not METADATA_INPUT.exists():
        raise FileNotFoundError(
            "No existen los metadatos:\n"
            f"{METADATA_INPUT}"
        )

    mask = np.load(
        MASK_PATH
    ).astype(bool)

    with METADATA_INPUT.open(
        "r",
        encoding="utf-8"
    ) as file:
        metadata = json.load(file)

    spacing = tuple(
        float(value)
        for value
        in metadata["spacing_mm_zyx"]
    )

    if mask.ndim != 3:
        raise RuntimeError(
            "La mascara debe ser tridimensional."
        )

    if not mask.any():
        raise RuntimeError(
            "La mascara de consenso esta vacia."
        )

    return mask, spacing


def crop_mask(mask):
    coordinates = np.argwhere(mask)

    minimum = np.maximum(
        coordinates.min(axis=0)
        - PADDING_VOXELS,
        0
    )

    maximum = np.minimum(
        coordinates.max(axis=0)
        + PADDING_VOXELS
        + 1,
        mask.shape
    )

    slices = tuple(
        slice(
            int(minimum[index]),
            int(maximum[index])
        )
        for index in range(3)
    )

    cropped = mask[slices]

    return (
        cropped,
        minimum.astype(int),
        maximum.astype(int)
    )


def build_mesh(
    cropped_mask,
    offset_zyx,
    spacing_zyx
):
    padded = np.pad(
        cropped_mask.astype(np.uint8),
        1,
        mode="constant"
    )

    (
        vertices_zyx,
        triangles,
        _,
        _
    ) = marching_cubes(
        padded,
        level=0.5,
        spacing=spacing_zyx,
        allow_degenerate=False
    )

    spacing_array = np.asarray(
        spacing_zyx,
        dtype=float
    )

    offset_mm_zyx = (
        np.asarray(
            offset_zyx,
            dtype=float
        )
        * spacing_array
    )

    # El padding añadió un vóxel por cada lado.
    vertices_zyx = (
        vertices_zyx
        - spacing_array
        + offset_mm_zyx
    )

    # Marching Cubes devuelve Z, Y, X.
    # PyVista utiliza X, Y, Z.
    points_xyz = vertices_zyx[
        :,
        [2, 1, 0]
    ]

    faces = np.hstack(
        [
            np.full(
                (
                    triangles.shape[0],
                    1
                ),
                3,
                dtype=np.int64
            ),
            triangles
        ]
    ).ravel()

    mesh = pv.PolyData(
        points_xyz,
        faces
    )

    mesh.clean(
        inplace=True
    )

    mesh.compute_normals(
        cell_normals=True,
        point_normals=True,
        consistent_normals=True,
        auto_orient_normals=True,
        inplace=True
    )

    return mesh


def mesh_measurements(mesh):
    bounds = mesh.bounds
    center = mesh.center

    return {
        "vertices": int(
            mesh.n_points
        ),
        "triangles": int(
            mesh.n_cells
        ),
        "surface_area_mm2": float(
            mesh.area
        ),
        "mesh_volume_mm3": float(
            abs(mesh.volume)
        ),
        "dimensions_mm_xyz": [
            float(bounds[1] - bounds[0]),
            float(bounds[3] - bounds[2]),
            float(bounds[5] - bounds[4])
        ],
        "center_xyz_mm": [
            float(value)
            for value in center
        ],
        "bounds_xyz_mm": [
            float(value)
            for value in bounds
        ]
    }


def save_screenshot(
    raw_mesh,
    smooth_mesh
):
    plotter = pv.Plotter(
        shape=(1, 2),
        off_screen=True,
        window_size=[1400, 700]
    )

    plotter.subplot(0, 0)

    plotter.add_text(
        "Malla original",
        font_size=14
    )

    plotter.add_mesh(
        raw_mesh,
        color="lightsteelblue",
        smooth_shading=False,
        show_edges=True
    )

    plotter.add_axes()
    plotter.view_isometric()

    plotter.subplot(0, 1)

    plotter.add_text(
        "Suavizado ligero",
        font_size=14
    )

    plotter.add_mesh(
        smooth_mesh,
        color="tomato",
        smooth_shading=True
    )

    plotter.add_axes()
    plotter.view_isometric()

    plotter.link_views()

    plotter.show(
        screenshot=str(SCREENSHOT),
        auto_close=True
    )


def show_interactive(mesh):
    plotter = pv.Plotter(
        window_size=[1000, 800]
    )

    plotter.add_text(
        (
            f"{PATIENT_ID} | "
            f"consenso >= "
            f"{CONSENSUS_THRESHOLD}/4"
        ),
        font_size=13
    )

    plotter.add_mesh(
        mesh,
        color="tomato",
        smooth_shading=True,
        show_edges=False
    )

    plotter.add_axes()
    plotter.view_isometric()
    plotter.show()


def main():
    print("=" * 72)
    print("HITO 3.3 - GENERACION DE MALLA 3D")
    print("=" * 72)

    print(
        f"Python: "
        f"{sys.version.split()[0]}"
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    mask, spacing = load_inputs()

    (
        cropped,
        crop_min,
        crop_max
    ) = crop_mask(mask)

    raw_mesh = build_mesh(
        cropped,
        crop_min,
        spacing
    )

    smooth_mesh = raw_mesh.smooth(
        n_iter=SMOOTH_ITERATIONS,
        relaxation_factor=SMOOTH_RELAXATION,
        boundary_smoothing=False,
        feature_smoothing=False
    )

    smooth_mesh.compute_normals(
        consistent_normals=True,
        auto_orient_normals=True,
        inplace=True
    )

    raw_mesh.save(RAW_VTP)
    smooth_mesh.save(SMOOTH_VTP)
    smooth_mesh.save(SMOOTH_STL)

    raw_info = mesh_measurements(
        raw_mesh
    )

    smooth_info = mesh_measurements(
        smooth_mesh
    )

    voxel_volume = (
        int(mask.sum())
        * float(np.prod(spacing))
    )

    save_screenshot(
        raw_mesh,
        smooth_mesh
    )

    result = {
        "patient_id": PATIENT_ID,
        "consensus_threshold": (
            f">= {CONSENSUS_THRESHOLD}/4"
        ),
        "mask_path": str(MASK_PATH),
        "mask_shape_zyx": [
            int(value)
            for value in mask.shape
        ],
        "mask_voxels": int(
            mask.sum()
        ),
        "spacing_mm_zyx": list(
            spacing
        ),
        "voxel_based_volume_mm3": (
            voxel_volume
        ),
        "crop_min_zyx": (
            crop_min.tolist()
        ),
        "crop_max_exclusive_zyx": (
            crop_max.tolist()
        ),
        "raw_mesh": raw_info,
        "smoothed_mesh": smooth_info,
        "smoothing": {
            "iterations": (
                SMOOTH_ITERATIONS
            ),
            "relaxation_factor": (
                SMOOTH_RELAXATION
            ),
            "measurement_policy": (
                "La malla sin suavizar es la "
                "referencia geometrica; la "
                "suavizada es para visualizacion."
            )
        },
        "outputs": {
            "raw_vtp": str(RAW_VTP),
            "smooth_vtp": str(
                SMOOTH_VTP
            ),
            "smooth_stl": str(
                SMOOTH_STL
            ),
            "screenshot": str(
                SCREENSHOT
            )
        }
    }

    with METADATA_OUTPUT.open(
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
        f"Mascara: {mask.shape} | "
        f"{int(mask.sum())} voxeles"
    )

    print(
        "Espaciado Z x Y x X: "
        "{:.4f} x {:.4f} x {:.4f} mm".format(
            *spacing
        )
    )

    print("\nMalla sin suavizar:")

    print(
        f"Vertices: "
        f"{raw_info['vertices']}"
    )

    print(
        f"Triangulos: "
        f"{raw_info['triangles']}"
    )

    print(
        f"Area: "
        f"{raw_info['surface_area_mm2']:.2f} mm2"
    )

    print(
        "Volumen de malla: "
        f"{raw_info['mesh_volume_mm3']:.2f} mm3"
    )

    print(
        "Dimensiones X x Y x Z: "
        "{:.2f} x {:.2f} x {:.2f} mm".format(
            *raw_info["dimensions_mm_xyz"]
        )
    )

    print(
        "Volumen basado en voxeles: "
        f"{voxel_volume:.2f} mm3"
    )

    print("\nArchivos:")

    print(
        f"VTP original: "
        f"{RAW_VTP}"
    )

    print(
        f"VTP suavizado: "
        f"{SMOOTH_VTP}"
    )

    print(
        f"STL suavizado: "
        f"{SMOOTH_STL}"
    )

    print(
        f"Captura: "
        f"{SCREENSHOT}"
    )

    print(
        f"Metadatos: "
        f"{METADATA_OUTPUT}"
    )

    print("=" * 72)

    show_interactive(
        smooth_mesh
    )


if __name__ == "__main__":
    try:
        main()

    except Exception as error:
        print("\n" + "=" * 72)
        print("ERROR AL GENERAR LA MALLA")
        print("=" * 72)

        print(
            f"{type(error).__name__}: "
            f"{error}"
        )

        print("=" * 72)
        sys.exit(1)
