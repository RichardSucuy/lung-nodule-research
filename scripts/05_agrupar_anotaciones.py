from pathlib import Path
from collections import defaultdict, deque
import json
import math
import sys
import xml.etree.ElementTree as ET

import numpy as np
from skimage.draw import polygon


PATIENT_ID = "LIDC-IDRI-0001"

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

OUTPUT_DIR = PROJECT_ROOT / "outputs"

OUTPUT_JSON = (
    OUTPUT_DIR
    / f"{PATIENT_ID}_grupos_anotaciones.json"
)

IMAGE_ROWS = 512
IMAGE_COLS = 512

MIN_DICE_TO_LINK = 0.10
MAX_CENTROID_DISTANCE_PX = 15.0
MAX_Z_GAP_MM = 2.5


def local_name(tag):
    return tag.rsplit("}", 1)[-1]


def text_of(element, name):
    for child in element.iter():
        if local_name(child.tag) == name:
            return (child.text or "").strip()

    return None


def extract_points(roi):
    points = []

    for edge in roi.iter():
        if local_name(edge.tag) != "edgeMap":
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


def contour_to_mask(points):
    mask = np.zeros(
        (IMAGE_ROWS, IMAGE_COLS),
        dtype=bool
    )

    if len(points) < 3:
        return mask

    xs = np.asarray(
        [point[0] for point in points],
        dtype=float
    )

    ys = np.asarray(
        [point[1] for point in points],
        dtype=float
    )

    rr, cc = polygon(
        ys,
        xs,
        shape=mask.shape
    )

    mask[rr, cc] = True

    return mask


def extract_annotations(root):
    annotations = []
    global_index = 0
    session_index = 0

    for session in root.iter():
        if local_name(
            session.tag
        ) != "readingSession":
            continue

        session_index += 1

        for nodule in session:
            if local_name(
                nodule.tag
            ) != "unblindedReadNodule":
                continue

            global_index += 1
            rois = []

            for roi in nodule:
                if local_name(roi.tag) != "roi":
                    continue

                inclusion = (
                    text_of(roi, "inclusion")
                    or "TRUE"
                ).upper()

                z_text = text_of(
                    roi,
                    "imageZposition"
                )

                sop_uid = text_of(
                    roi,
                    "imageSOP_UID"
                )

                points = extract_points(roi)

                if (
                    z_text is None
                    or sop_uid is None
                    or len(points) < 3
                ):
                    continue

                rois.append(
                    {
                        "z_mm": float(z_text),
                        "sop_uid": sop_uid,
                        "inclusion": inclusion,
                        "points": points,
                        "mask": contour_to_mask(points)
                    }
                )

            if rois:
                annotations.append(
                    {
                        "global_index": global_index,
                        "session": session_index,
                        "nodule_id": text_of(
                            nodule,
                            "noduleID"
                        ),
                        "rois": rois
                    }
                )

    return annotations


def effective_slice_masks(annotation):
    by_sop = defaultdict(
        lambda: np.zeros(
            (IMAGE_ROWS, IMAGE_COLS),
            dtype=bool
        )
    )

    z_by_sop = {}

    for roi in annotation["rois"]:
        sop = roi["sop_uid"]

        z_by_sop[sop] = roi["z_mm"]

        if roi["inclusion"] == "TRUE":
            by_sop[sop] |= roi["mask"]
        else:
            by_sop[sop] &= ~roi["mask"]

    return dict(by_sop), z_by_sop


def annotation_stats(annotation):
    masks, z_map = effective_slice_masks(
        annotation
    )

    coords = []
    voxel_count = 0

    for sop, mask in masks.items():
        ys, xs = np.nonzero(mask)

        voxel_count += int(mask.sum())

        if len(xs):
            z = z_map[sop]

            coords.extend(
                (
                    float(x),
                    float(y),
                    float(z)
                )
                for x, y in zip(xs, ys)
            )

    if not coords:
        centroid = [
            None,
            None,
            None
        ]

        bbox = None

    else:
        array = np.asarray(
            coords,
            dtype=float
        )

        centroid = array.mean(
            axis=0
        ).tolist()

        bbox = {
            "x_min": float(
                array[:, 0].min()
            ),
            "x_max": float(
                array[:, 0].max()
            ),
            "y_min": float(
                array[:, 1].min()
            ),
            "y_max": float(
                array[:, 1].max()
            ),
            "z_min_mm": float(
                array[:, 2].min()
            ),
            "z_max_mm": float(
                array[:, 2].max()
            )
        }

    return {
        "voxel_count_sparse": voxel_count,
        "centroid_xyz": centroid,
        "bbox": bbox,
        "roi_count": len(
            annotation["rois"]
        ),
        "slice_count": len(masks)
    }


def pair_metrics(annotation_a, annotation_b):
    masks_a, _ = effective_slice_masks(
        annotation_a
    )

    masks_b, _ = effective_slice_masks(
        annotation_b
    )

    common_slices = (
        set(masks_a)
        & set(masks_b)
    )

    intersection = sum(
        int(
            np.logical_and(
                masks_a[sop],
                masks_b[sop]
            ).sum()
        )
        for sop in common_slices
    )

    size_a = sum(
        int(mask.sum())
        for mask in masks_a.values()
    )

    size_b = sum(
        int(mask.sum())
        for mask in masks_b.values()
    )

    if size_a + size_b:
        dice = (
            2.0
            * intersection
            / (size_a + size_b)
        )
    else:
        dice = 0.0

    stats_a = annotation_stats(
        annotation_a
    )

    stats_b = annotation_stats(
        annotation_b
    )

    centroid_a = stats_a[
        "centroid_xyz"
    ]

    centroid_b = stats_b[
        "centroid_xyz"
    ]

    if (
        centroid_a[0] is None
        or centroid_b[0] is None
    ):
        distance_xy = math.inf
        distance_z = math.inf

    else:
        distance_xy = math.hypot(
            centroid_a[0] - centroid_b[0],
            centroid_a[1] - centroid_b[1]
        )

        distance_z = abs(
            centroid_a[2]
            - centroid_b[2]
        )

    linked = (
        annotation_a["session"]
        != annotation_b["session"]
        and (
            dice >= MIN_DICE_TO_LINK
            or (
                distance_xy
                <= MAX_CENTROID_DISTANCE_PX
                and distance_z
                <= MAX_Z_GAP_MM
            )
        )
    )

    return {
        "dice_sparse_3d": round(
            dice,
            6
        ),
        "intersection_voxels": (
            intersection
        ),
        "common_slices": len(
            common_slices
        ),
        "centroid_distance_xy_px": (
            None
            if math.isinf(distance_xy)
            else round(distance_xy, 4)
        ),
        "centroid_distance_z_mm": (
            None
            if math.isinf(distance_z)
            else round(distance_z, 4)
        ),
        "linked": linked
    }


def connected_groups(
    annotations,
    comparisons
):
    graph = defaultdict(set)

    for comparison in comparisons:
        if comparison["metrics"]["linked"]:
            index_a, index_b = (
                comparison[
                    "annotation_indices"
                ]
            )

            graph[index_a].add(index_b)
            graph[index_b].add(index_a)

    groups = []
    visited = set()

    all_indices = [
        annotation["global_index"]
        for annotation in annotations
    ]

    for start in all_indices:
        if start in visited:
            continue

        queue = deque([start])
        visited.add(start)
        group = []

        while queue:
            current = queue.popleft()
            group.append(current)

            for neighbor in graph[current]:
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append(neighbor)

        groups.append(
            sorted(group)
        )

    return groups


def main():
    print("=" * 72)
    print(
        "HITO 3.1 - AGRUPACION ESPACIAL "
        "DE ANOTACIONES"
    )
    print("=" * 72)

    print(
        f"Python: "
        f"{sys.version.split()[0]}"
    )

    print(f"XML: {XML_PATH}")

    if not XML_PATH.exists():
        raise FileNotFoundError(
            "No existe el XML:\n"
            f"{XML_PATH}"
        )

    root = ET.parse(
        XML_PATH
    ).getroot()

    annotations = extract_annotations(
        root
    )

    print(
        "Anotaciones con ROI validos: "
        f"{len(annotations)}"
    )

    stats = {
        annotation["global_index"]:
        annotation_stats(annotation)
        for annotation in annotations
    }

    comparisons = []

    for position_a in range(
        len(annotations)
    ):
        for position_b in range(
            position_a + 1,
            len(annotations)
        ):
            annotation_a = annotations[
                position_a
            ]

            annotation_b = annotations[
                position_b
            ]

            metrics = pair_metrics(
                annotation_a,
                annotation_b
            )

            comparisons.append(
                {
                    "annotation_indices": [
                        annotation_a[
                            "global_index"
                        ],
                        annotation_b[
                            "global_index"
                        ]
                    ],
                    "metrics": metrics
                }
            )

    groups = connected_groups(
        annotations,
        comparisons
    )

    annotation_by_index = {
        annotation["global_index"]:
        annotation
        for annotation in annotations
    }

    output_groups = []

    for group_number, indices in enumerate(
        groups,
        start=1
    ):
        members = []

        for index in indices:
            annotation = (
                annotation_by_index[index]
            )

            members.append(
                {
                    "global_index": index,
                    "session": annotation[
                        "session"
                    ],
                    "nodule_id": annotation[
                        "nodule_id"
                    ],
                    **stats[index]
                }
            )

        reader_sessions = sorted(
            {
                member["session"]
                for member in members
            }
        )

        output_groups.append(
            {
                "group_id": group_number,
                "annotation_indices": indices,
                "reader_sessions": (
                    reader_sessions
                ),
                "reader_count": len(
                    reader_sessions
                ),
                "members": members
            }
        )

    result = {
        "patient_id": PATIENT_ID,
        "method": {
            "image_shape_yx": [
                IMAGE_ROWS,
                IMAGE_COLS
            ],
            "minimum_dice_to_link": (
                MIN_DICE_TO_LINK
            ),
            "maximum_centroid_distance_xy_px": (
                MAX_CENTROID_DISTANCE_PX
            ),
            "maximum_z_gap_mm": (
                MAX_Z_GAP_MM
            ),
            "same_session_links_allowed": False,
            "note": (
                "Agrupacion experimental; "
                "debe validarse visualmente "
                "antes de crear consenso."
            )
        },
        "annotation_count": len(
            annotations
        ),
        "group_count": len(
            output_groups
        ),
        "groups": output_groups,
        "pairwise_comparisons": comparisons
    }

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    with OUTPUT_JSON.open(
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            result,
            file,
            indent=2,
            ensure_ascii=False
        )

    print("\nGrupos encontrados:")

    for group in output_groups:
        labels = [
            (
                f"S{member['session']}:"
                f"{member['nodule_id']} "
                f"(idx {member['global_index']})"
            )
            for member in group["members"]
        ]

        print(
            f"Grupo {group['group_id']}: "
            f"{group['reader_count']} "
            "lector(es) | "
            + "; ".join(labels)
        )

    strongest = max(
        output_groups,
        key=lambda group: (
            group["reader_count"],
            len(group["members"])
        )
    )

    print("\nGrupo con mayor acuerdo:")

    print(
        f"Grupo: "
        f"{strongest['group_id']}"
    )

    print(
        "Lectores representados: "
        f"{strongest['reader_count']}"
    )

    print(
        f"Indices: "
        f"{strongest['annotation_indices']}"
    )

    print(f"JSON: {OUTPUT_JSON}")
    print("=" * 72)


if __name__ == "__main__":
    try:
        main()

    except Exception as error:
        print("\n" + "=" * 72)
        print("ERROR EN LA AGRUPACION")
        print("=" * 72)

        print(
            f"{type(error).__name__}: "
            f"{error}"
        )

        print("=" * 72)
        sys.exit(1)
