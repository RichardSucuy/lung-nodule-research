"""Pruebas unitarias en CPU para atributos XML y negativos `nonNodule` (Sub-hito 5.2)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from lung_nodule.consensus import (
    NoduleGroup,
    aggregate_group_xml_attributes,
    load_xml_attributes_config,
)
from lung_nodule.io_dicom import (
    DEFAULT_XML_ATTRIBUTES,
    NonNoduleMark,
    ReaderNoduleAnnotation,
    SmallNoduleMark,
    parse_lidc_xml_contours,
    parse_lidc_xml_non_nodules,
    parse_lidc_xml_small_nodules,
)
from lung_nodule.patches import (
    IntensityConfig,
    NegativesConfig,
    PatchConfig,
    deduplicate_non_nodules,
    extract_clean_negative_patches,
    load_negatives_config,
)

SAMPLE_XML = """<?xml version="1.0" encoding="UTF-8"?>
<LidcReadMessage xmlns="http://www.nih.gov">
  <readingSession>
    <unblindedReadNodule>
      <noduleID>N1</noduleID>
      <characteristics>
        <subtlety>5</subtlety>
        <calcification>6</calcification>
        <sphericity>3</sphericity>
        <margin>4</margin>
        <lobulation>2</lobulation>
        <spiculation>4</spiculation>
        <texture>5</texture>
        <malignancy>5</malignancy>
      </characteristics>
      <roi>
        <imageZposition>-100.0</imageZposition>
        <imageSOP_UID>SOP_10</imageSOP_UID>
        <inclusion>TRUE</inclusion>
        <edgeMap><xCoord>10</xCoord><yCoord>10</yCoord></edgeMap>
        <edgeMap><xCoord>20</xCoord><yCoord>10</yCoord></edgeMap>
        <edgeMap><xCoord>20</xCoord><yCoord>20</yCoord></edgeMap>
      </roi>
    </unblindedReadNodule>
    <nonNodule>
      <nonNoduleID>NN_1</nonNoduleID>
      <imageZposition>-150.0</imageZposition>
      <imageSOP_UID>SOP_20</imageSOP_UID>
      <locus><xCoord>40</xCoord><yCoord>50</yCoord></locus>
    </nonNodule>
  </readingSession>
  <readingSession>
    <unblindedReadNodule>
      <noduleID>N2</noduleID>
      <characteristics>
        <subtlety>3</subtlety>
        <calcification>6</calcification>
        <sphericity>5</sphericity>
        <margin>2</margin>
        <lobulation>4</lobulation>
        <spiculation>2</spiculation>
        <texture>5</texture>
      </characteristics>
      <roi>
        <imageZposition>-100.0</imageZposition>
        <imageSOP_UID>SOP_10</imageSOP_UID>
        <inclusion>TRUE</inclusion>
        <edgeMap><xCoord>10</xCoord><yCoord>10</yCoord></edgeMap>
        <edgeMap><xCoord>20</xCoord><yCoord>10</yCoord></edgeMap>
        <edgeMap><xCoord>20</xCoord><yCoord>20</yCoord></edgeMap>
      </roi>
    </unblindedReadNodule>
  </readingSession>
</LidcReadMessage>
"""


def test_load_subhito_52_configs_from_yaml() -> None:
    """Verifica la carga de `negatives` y `xml_attributes` desde configs/preprocess.yaml."""
    cfg_path = Path(__file__).resolve().parent.parent / "configs" / "preprocess.yaml"
    neg_cfg = load_negatives_config(cfg_path)
    attr_cfg = load_xml_attributes_config(cfg_path)

    assert neg_cfg.max_negatives_per_patient == 4
    assert neg_cfg.negative_selection_seed == 42
    assert neg_cfg.dedup_distance_mm == 5.0
    assert neg_cfg.pad_value_hu == -1024.0
    assert attr_cfg.fields == DEFAULT_XML_ATTRIBUTES
    assert len(attr_cfg.fields) == 8


def test_parse_and_aggregate_xml_attributes_with_missing() -> None:
    """Valida extracción XML y mediana determinista incluyendo atributos faltantes (-> None)."""
    # Caso A: parseo desde XML sintético con 2 lectores (lector 2 omite malignancy)
    sop_map = {"SOP_10": 10, "SOP_20": 20}
    tmp_xml = Path(__file__).resolve().parent / "_tmp_test_52.xml"
    try:
        tmp_xml.write_text(SAMPLE_XML, encoding="utf-8")
        anns = parse_lidc_xml_contours(tmp_xml, sop_map)
        nn_marks = parse_lidc_xml_non_nodules(tmp_xml, sop_map)
    finally:
        if tmp_xml.exists():
            tmp_xml.unlink()

    assert len(anns) == 2
    assert len(nn_marks) == 1
    assert nn_marks[0].z_index == 20
    assert (nn_marks[0].x_px, nn_marks[0].y_px) == (40, 50)

    group = NoduleGroup(
        group_id=1,
        annotations=tuple(anns),
        reader_sessions=(1, 2),
        reader_count=2,
    )
    agg = aggregate_group_xml_attributes(group, DEFAULT_XML_ATTRIBUTES)
    assert agg.medians["subtlety"] == pytest.approx(4.0)
    assert agg.medians["calcification"] == pytest.approx(6.0)
    assert agg.medians["sphericity"] == pytest.approx(4.0)
    assert agg.medians["margin"] == pytest.approx(3.0)
    assert agg.medians["lobulation"] == pytest.approx(3.0)
    assert agg.medians["spiculation"] == pytest.approx(3.0)
    assert agg.medians["texture"] == pytest.approx(5.0)
    assert agg.medians["malignancy"] == pytest.approx(5.0)
    assert agg.counts["malignancy"] == 1
    assert agg.counts["subtlety"] == 2

    # Caso B: atributo ausente en todos los lectores -> None y conteo 0
    empty_ann = ReaderNoduleAnnotation(
        global_index=99, session_index=1, nodule_id="no_attrs", rois=(), characteristics={}
    )
    empty_group = NoduleGroup(
        group_id=2, annotations=(empty_ann,), reader_sessions=(1,), reader_count=1
    )
    agg_empty = aggregate_group_xml_attributes(empty_group, DEFAULT_XML_ATTRIBUTES)
    assert all(val is None for val in agg_empty.medians.values())
    assert all(cnt == 0 for cnt in agg_empty.counts.values())


def test_negative_extraction_rejects_contaminated_and_caps_clean() -> None:
    """Rechaza cualquier nonNodule con >=1 vóxel positivo, deduplica y aplica tope determinista."""
    vol_ct = np.full((180, 180, 180), -700.0, dtype=np.float32)
    pos_union = np.zeros((180, 180, 180), dtype=np.uint8)
    # 1 solo vóxel positivo en (50, 50, 50)
    pos_union[50, 50, 50] = 1

    # 1) Dos marcas muy cercanas (<= 5 mm) en (40, 40, 40) y (41, 41, 40) -> deduplican a 1
    #    y su cubo 64³ cubre [8..72]³, tocando el vóxel positivo (50, 50, 50) -> CONTAMINADO
    # 2) 4 marcas limpias bien separadas (incluyendo una cerca del borde para probar padding)
    marks = [
        NonNoduleMark(1, 1, "nn_cont_a", "s1", z_index=40, z_mm=-40.0, x_px=40, y_px=40),
        NonNoduleMark(2, 2, "nn_cont_b", "s2", z_index=40, z_mm=-40.0, x_px=41, y_px=41),
        NonNoduleMark(3, 1, "nn_clean_1", "s3", z_index=140, z_mm=-140.0, x_px=140, y_px=140),
        NonNoduleMark(4, 2, "nn_clean_1_dup", "s4", z_index=141, z_mm=-141.0, x_px=140, y_px=140),
        NonNoduleMark(5, 1, "nn_clean_2", "s5", z_index=140, z_mm=-140.0, x_px=10, y_px=140),
        NonNoduleMark(6, 1, "nn_clean_3", "s6", z_index=140, z_mm=-140.0, x_px=140, y_px=10),
        NonNoduleMark(7, 1, "nn_clean_4", "s7", z_index=10, z_mm=-10.0, x_px=140, y_px=140),
    ]

    dedup = deduplicate_non_nodules(
        marks, spacing_before_zyx=(1.0, 1.0, 1.0), spacing_after_zyx=(1.0, 1.0, 1.0),
        dedup_distance_mm=5.0,
    )
    assert len(dedup) == 5  # 7 brutos -> 5 deduplicados

    neg_cfg = NegativesConfig(
        max_negatives_per_patient=2,
        negative_selection_seed=42,
        dedup_distance_mm=5.0,
        pad_value_hu=-1024.0,
    )
    summary_a = extract_clean_negative_patches(
        ct_volume_hu=vol_ct,
        positive_union_mask=pos_union,
        non_nodule_marks=marks,
        spacing_before_zyx=(1.0, 1.0, 1.0),
        spacing_after_zyx=(1.0, 1.0, 1.0),
        patch_config=PatchConfig(size_zyx=(64, 64, 64)),
        intensity_config=IntensityConfig(hu_min=-1000.0, hu_max=400.0),
        negatives_config=neg_cfg,
    )
    summary_b = extract_clean_negative_patches(
        ct_volume_hu=vol_ct,
        positive_union_mask=pos_union,
        non_nodule_marks=marks,
        spacing_before_zyx=(1.0, 1.0, 1.0),
        spacing_after_zyx=(1.0, 1.0, 1.0),
        patch_config=PatchConfig(size_zyx=(64, 64, 64)),
        intensity_config=IntensityConfig(hu_min=-1000.0, hu_max=400.0),
        negatives_config=neg_cfg,
    )

    assert summary_a.raw_count == 7
    assert summary_a.deduplicated_count == 5
    assert len(summary_a.rejected_candidates) == 1
    assert summary_a.rejected_candidates[0].reason == "positive_mask_overlap"
    assert summary_a.rejected_candidates[0].positive_voxels_in_patch == 1

    assert summary_a.clean_candidates_count == 4
    assert len(summary_a.selected_patches) == 2  # Tope max_negatives_per_patient=2

    # Determinismo exacto con seed=42
    assert [p.center_zyx for p in summary_a.selected_patches] == [
        p.center_zyx for p in summary_b.selected_patches
    ]
    for p in summary_a.selected_patches:
        assert p.ct_patch.shape == (64, 64, 64)
        assert p.ct_patch.dtype == np.float32
        assert np.all(np.isfinite(p.ct_patch))
        assert p.positive_voxels_in_patch == 0


def test_rejects_small_nodule_point_inside_cube_and_prioritizes_readers(tmp_path: Path) -> None:
    """Rechaza nonNodule con micronódulo <3 mm dentro y prioriza mayor n_readers."""
    # 1. Verificar parseo XML de micronódulo < 3 mm (1 punto edgeMap)
    xml_small = """<?xml version="1.0" encoding="UTF-8"?>
    <LidcReadMessage xmlns="http://www.nih.gov">
      <readingSession>
        <unblindedReadNodule>
          <noduleID>Small_1</noduleID>
          <roi>
            <imageZposition>-50.0</imageZposition>
            <imageSOP_UID>SOP_50</imageSOP_UID>
            <inclusion>TRUE</inclusion>
            <edgeMap><xCoord>52</xCoord><yCoord>52</yCoord></edgeMap>
          </roi>
        </unblindedReadNodule>
      </readingSession>
    </LidcReadMessage>
    """
    xml_path = tmp_path / "small.xml"
    xml_path.write_text(xml_small, encoding="utf-8")
    small_marks = parse_lidc_xml_small_nodules(xml_path, {"SOP_50": 50})
    assert len(small_marks) == 1
    assert (small_marks[0].z_index, small_marks[0].y_px, small_marks[0].x_px) == (50, 52, 52)

    # 2. Volumen con union_mask completamente vacía (0 vóxeles positivos >= 3 mm),
    #    pero un micronódulo < 3 mm en (50, 52, 52) contamina el nonNodule en (50, 50, 50)
    vol_ct = np.full((180, 180, 180), -700.0, dtype=np.float32)
    pos_union = np.zeros((180, 180, 180), dtype=np.uint8)

    marks = [
        # Contaminado por micronódulo < 3 mm
        NonNoduleMark(1, 1, "nn_small_hit", "s0", z_index=50, z_mm=-50.0, x_px=50, y_px=50),
        # Limpio con 1 lector
        NonNoduleMark(2, 1, "nn_1r_a", "s1", z_index=140, z_mm=-140.0, x_px=20, y_px=140),
        # Limpio con 1 lector
        NonNoduleMark(3, 1, "nn_1r_b", "s2", z_index=140, z_mm=-140.0, x_px=140, y_px=20),
        # Limpio con 2 lectores (cluster <= 5 mm)
        NonNoduleMark(4, 1, "nn_2r_a", "s3", z_index=140, z_mm=-140.0, x_px=140, y_px=140),
        NonNoduleMark(5, 2, "nn_2r_b", "s4", z_index=141, z_mm=-141.0, x_px=141, y_px=140),
        # Limpio con 3 lectores (cluster <= 5 mm)
        NonNoduleMark(6, 1, "nn_3r_a", "s5", z_index=20, z_mm=-20.0, x_px=140, y_px=140),
        NonNoduleMark(7, 2, "nn_3r_b", "s6", z_index=20, z_mm=-20.0, x_px=141, y_px=140),
        NonNoduleMark(8, 3, "nn_3r_c", "s7", z_index=21, z_mm=-21.0, x_px=140, y_px=141),
    ]

    summary = extract_clean_negative_patches(
        ct_volume_hu=vol_ct,
        positive_union_mask=pos_union,
        non_nodule_marks=marks,
        spacing_before_zyx=(1.0, 1.0, 1.0),
        spacing_after_zyx=(1.0, 1.0, 1.0),
        patch_config=PatchConfig(size_zyx=(64, 64, 64)),
        intensity_config=IntensityConfig(hu_min=-1000.0, hu_max=400.0),
        negatives_config=NegativesConfig(
            max_negatives_per_patient=2,
            negative_selection_seed=42,
            dedup_distance_mm=5.0,
            pad_value_hu=-1024.0,
        ),
        small_nodule_marks=[
            SmallNoduleMark(1, 1, "Small_1", "SOP_50", z_index=50, z_mm=-50.0, x_px=52, y_px=52)
        ],
    )

    assert len(summary.rejected_candidates) == 1
    assert summary.rejected_candidates[0].reason == "small_nodule_point_inside"
    assert summary.rejected_candidates[0].small_nodules_in_patch == 1

    # Debe seleccionar estrictamente los de 3 y 2 lectores, descartando los de 1 lector
    assert len(summary.selected_patches) == 2
    assert [p.n_readers for p in summary.selected_patches] == [3, 2]
