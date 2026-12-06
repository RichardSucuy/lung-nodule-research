"""Pruebas unitarias para agrupación espacial, exclusión y consenso en `lung_nodule.consensus`."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from lung_nodule.consensus import (
    GroupingConfig,
    build_consensus_masks,
    group_reader_annotations,
    load_preprocess_configs,
    rasterize_annotation_volume,
)
from lung_nodule.io_dicom import ReaderNoduleAnnotation, ROIContour


def _square_points(x0: int, y0: int, x1: int, y1: int) -> tuple[tuple[int, int], ...]:
    """Genera los cuatro vértices de un polígono rectangular en orden (x, y)."""
    return ((x0, y0), (x1, y0), (x1, y1), (x0, y1))


def _make_box_annotation(
    global_index: int,
    session_index: int,
    nodule_id: str,
    z_slices: tuple[int, ...],
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    z_spacing_mm: float = 2.5,
) -> ReaderNoduleAnnotation:
    """Crea una anotación sintética con contornos rectangulares en los cortes indicados."""
    pts = _square_points(x0, y0, x1, y1)
    rois = tuple(
        ROIContour(
            sop_instance_uid=f"sop_{z}",
            z_index=z,
            z_mm=float(z) * z_spacing_mm,
            inclusion=True,
            points_xy=pts,
        )
        for z in z_slices
    )
    return ReaderNoduleAnnotation(
        global_index=global_index,
        session_index=session_index,
        nodule_id=nodule_id,
        rois=rois,
    )


def test_load_preprocess_configs_from_yaml() -> None:
    """Verifica la carga de parámetros desde configs/preprocess.yaml."""
    config_path = Path(__file__).resolve().parent.parent / "configs" / "preprocess.yaml"
    grouping_cfg, consensus_cfg = load_preprocess_configs(config_path)

    assert grouping_cfg.min_dice_3d == 0.10
    assert grouping_cfg.max_centroid_xy_px == 15.0
    assert grouping_cfg.max_centroid_z_mm == 2.5
    assert consensus_cfg.min_readers_for_nodule == 1
    assert consensus_cfg.save_soft_probability is True


def test_group_reader_annotations_separates_lesions_and_sessions() -> None:
    """Agrupa 4 lectores sobre la misma lesión, separa otra lejana y no enlaza misma sesión."""
    # Lesión A: 4 lectores distintos solapados alrededor de (20..40, 20..40)
    a1 = _make_box_annotation(1, 1, "L1_A", (4, 5, 6), 20, 20, 40, 40)
    a2 = _make_box_annotation(2, 2, "L2_A", (4, 5, 6), 22, 22, 38, 38)
    a3 = _make_box_annotation(3, 3, "L3_A", (5, 6), 24, 24, 36, 36)
    a4 = _make_box_annotation(4, 4, "L4_A", (5,), 26, 26, 34, 34)

    # Lesión B: lejana en XY y Z, anotada por sesión 1 y sesión 2
    b1 = _make_box_annotation(5, 1, "L1_B", (10, 11), 80, 80, 96, 96)
    b2 = _make_box_annotation(6, 2, "L2_B", (10, 11), 82, 82, 94, 94)

    groups = group_reader_annotations(
        annotations=[a1, a2, a3, a4, b1, b2],
        image_shape_yx=(128, 128),
        config=GroupingConfig(min_dice_3d=0.10, max_centroid_xy_px=15.0, max_centroid_z_mm=2.5),
    )

    assert len(groups) == 2
    assert groups[0].reader_count == 4
    assert groups[0].reader_sessions == (1, 2, 3, 4)
    assert groups[1].reader_count == 2
    assert groups[1].reader_sessions == (1, 2)


def test_same_session_annotations_are_never_linked() -> None:
    """Dos anotaciones de la misma sesión de lectura nunca se agrupan aunque se solapen."""
    ann1 = _make_box_annotation(1, 1, "S1_A", (5,), 20, 20, 40, 40)
    ann2 = _make_box_annotation(2, 1, "S1_B", (5,), 21, 21, 39, 39)

    groups = group_reader_annotations(
        annotations=[ann1, ann2],
        image_shape_yx=(64, 64),
        config=GroupingConfig(),
    )

    assert len(groups) == 2
    assert all(g.reader_count == 1 for g in groups)


def test_rasterization_respects_inclusion_false_exclusion() -> None:
    """Confirma que inclusion == False sustrae el agujero interno sin depender del orden."""
    hole_roi = ROIContour(
        sop_instance_uid="sop_5",
        z_index=5,
        z_mm=12.5,
        inclusion=False,
        points_xy=_square_points(20, 20, 30, 30),
    )
    outer_roi = ROIContour(
        sop_instance_uid="sop_5",
        z_index=5,
        z_mm=12.5,
        inclusion=True,
        points_xy=_square_points(10, 10, 40, 40),
    )
    # Se coloca primero el ROI de exclusión para validar orden invariante
    ann = ReaderNoduleAnnotation(
        global_index=1,
        session_index=1,
        nodule_id="donut",
        rois=(hole_roi, outer_roi),
    )

    volume = rasterize_annotation_volume(ann, volume_shape_zyx=(10, 64, 64))

    assert volume.dtype == np.bool_
    assert bool(volume[5, 15, 15]) is True  # Dentro del contorno exterior
    assert bool(volume[5, 25, 25]) is False  # Excluido por inclusion == False
    assert bool(volume[5, 5, 5]) is False  # Fuera del contorno


def test_consensus_votes_soft_and_binary_ranges() -> None:
    """Valida rangos exactos de mask_votes (0..4), mask_soft (0..1) y consensos binarios."""
    # 4 lectores concéntricos para garantizar presencia de los 5 niveles de voto {0, 1, 2, 3, 4}
    r1 = _make_box_annotation(1, 1, "R1", (4, 5, 6), 10, 10, 50, 50)
    r2 = _make_box_annotation(2, 2, "R2", (4, 5, 6), 16, 16, 44, 44)
    r3 = _make_box_annotation(3, 3, "R3", (5, 6), 22, 22, 38, 38)
    r4 = _make_box_annotation(4, 4, "R4", (5,), 26, 26, 34, 34)

    groups = group_reader_annotations(
        annotations=[r1, r2, r3, r4],
        image_shape_yx=(64, 64),
        config=GroupingConfig(),
    )
    assert len(groups) == 1

    consensus = build_consensus_masks(
        group=groups[0],
        volume_shape_zyx=(12, 64, 64),
        thresholds=(2, 3, 4),
        total_readers=4,
    )

    assert consensus.reader_count == 4
    assert consensus.mask_votes.dtype == np.uint8
    assert set(np.unique(consensus.mask_votes).tolist()) == {0, 1, 2, 3, 4}

    assert consensus.mask_soft.dtype == np.float32
    assert np.all(np.isfinite(consensus.mask_soft))
    assert float(consensus.mask_soft.min()) == 0.0
    assert float(consensus.mask_soft.max()) == 1.0
    assert set(np.unique(consensus.mask_soft).tolist()) == {0.0, 0.25, 0.5, 0.75, 1.0}

    m2 = consensus.binary_masks[2]
    m3 = consensus.binary_masks[3]
    m4 = consensus.binary_masks[4]
    for mask in (m2, m3, m4):
        assert mask.dtype == np.uint8
        assert set(np.unique(mask).tolist()) == {0, 1}

    # Monotonicidad estricta de consensos: 4/4 ⊆ 3/4 ⊆ 2/4
    assert np.all(m4 <= m3)
    assert np.all(m3 <= m2)
    assert int(m4.sum()) < int(m3.sum()) < int(m2.sum())
