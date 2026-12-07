"""Pruebas unitarias en CPU para `lung_nodule.anatomy` (sin GPU ni TotalSegmentator)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk

from lung_nodule.anatomy import (
    AnatomyConfig,
    build_canonical_remap,
    compute_anatomical_contact,
    load_anatomy_config,
    remap_anatomy_array,
    segment_lung_anatomy,
)


def test_load_anatomy_config_from_preprocess_yaml() -> None:
    """Verifica la carga de parámetros de `anatomy` desde configs/preprocess.yaml."""
    config_path = Path(__file__).resolve().parent.parent / "configs" / "preprocess.yaml"
    cfg = load_anatomy_config(config_path)

    assert cfg.task == "lung_vessels"
    assert cfg.multilabel is True
    assert cfg.device == "gpu"
    assert cfg.cache_dir == Path("data/interim/anatomy")
    assert cfg.shell_dilation_mm == 2
    assert cfg.juxtavascular_contact_threshold == 0.05
    assert cfg.juxtavascular_min_shell_voxels == 25
    assert cfg.canonical_class_map == {
        0: "background",
        1: "lung_arteries",
        2: "lung_veins",
        3: "lung_airways",
        4: "lung_airways_wall",
    }


def test_build_canonical_remap_and_array_remapping() -> None:
    """Valida remapeo exacto TotalSegmentator 2.18.0 → esquema canónico {0..4}."""
    raw_class_map = {
        1: "lung_airways",
        2: "lung_airways_wall",
        3: "lung_arteries",
        4: "lung_veins",
    }
    lut = build_canonical_remap(raw_class_map)
    assert lut == {0: 0, 1: 3, 2: 4, 3: 1, 4: 2}

    raw_arr = np.zeros((4, 4, 4), dtype=np.int16)
    raw_arr[0, 0, 0] = 3  # arteries -> 1
    raw_arr[0, 0, 1] = 4  # veins -> 2
    raw_arr[0, 0, 2] = 1  # airways -> 3
    raw_arr[0, 0, 3] = 2  # airways_wall -> 4

    remapped = remap_anatomy_array(raw_arr, lut)
    assert remapped.dtype == np.uint8
    assert int(remapped[0, 0, 0]) == 1
    assert int(remapped[0, 0, 1]) == 2
    assert int(remapped[0, 0, 2]) == 3
    assert int(remapped[0, 0, 3]) == 4
    assert set(np.unique(remapped).tolist()) == {0, 1, 2, 3, 4}


def test_build_canonical_remap_fails_on_incomplete_class_map() -> None:
    """Lanza ValueError explícito si falta alguna de las 4 clases esperadas."""
    incomplete = {1: "lung_airways", 3: "lung_arteries", 4: "lung_veins"}
    with pytest.raises(ValueError, match="lung_airways_wall"):
        build_canonical_remap(incomplete)


def test_contact_isolated_juxtavascular_overlap_and_empty() -> None:
    """Valida geometría de contacto en parches sintéticos 64³ (aislado, yuxtavascular, vacío)."""
    nodule = np.zeros((64, 64, 64), dtype=np.uint8)
    nodule[28:36, 28:36, 28:36] = 1  # cubo 8×8×8 en el centro

    # 1. Nódulo aislado (vaso lejos del shell de 2 mm)
    anat_isolated = np.zeros((64, 64, 64), dtype=np.uint8)
    anat_isolated[0:5, 0:5, 0:5] = 1  # arteria muy lejana
    res_iso = compute_anatomical_contact(
        nodule, anat_isolated, shell_dilation_mm=2, juxtavascular_threshold=0.05
    )
    assert res_iso.is_juxtavascular is False
    assert res_iso.vessel_shell_contact_frac == 0.0
    assert res_iso.vessel_nodule_overlap_frac == 0.0
    assert res_iso.nodule_voxels == 512

    # 2. Nódulo yuxtavascular (vasos adyacentes en el shell de 2 mm, sin solapamiento interno)
    anat_juxta = np.zeros((64, 64, 64), dtype=np.uint8)
    anat_juxta[28:36, 28:36, 36:38] = 1  # arteria tocando toda una cara del nódulo
    anat_juxta[28:36, 28:36, 26:28] = 2  # vena tocando la cara opuesta
    anat_juxta[26:28, 28:36, 28:36] = 3  # vía aérea tocando cara superior
    res_juxta = compute_anatomical_contact(
        nodule, anat_juxta, shell_dilation_mm=2, juxtavascular_threshold=0.05
    )
    assert res_juxta.is_juxtavascular is True
    assert res_juxta.vessel_shell_contact_frac >= 0.05
    assert res_juxta.airway_shell_contact_frac > 0.0
    assert res_juxta.vessel_nodule_overlap_frac == 0.0

    # 3. Nódulo con absorción/solapamiento vascular interno
    anat_overlap = np.zeros((64, 64, 64), dtype=np.uint8)
    anat_overlap[30:34, 30:34, 30:34] = 1  # 64 vóxeles dentro del nódulo de 512
    res_ov = compute_anatomical_contact(
        nodule, anat_overlap, shell_dilation_mm=2, juxtavascular_threshold=0.05
    )
    assert res_ov.vessel_nodule_overlap_frac == pytest.approx(64.0 / 512.0)

    # 4. Máscara vacía (caso típico de nódulos con 1 solo lector en consenso >= 2/4)
    empty_nodule = np.zeros((64, 64, 64), dtype=np.uint8)
    res_empty = compute_anatomical_contact(
        empty_nodule, anat_juxta, shell_dilation_mm=2, juxtavascular_threshold=0.05
    )
    assert res_empty.nodule_voxels == 0
    assert res_empty.shell_voxels == 0
    assert res_empty.vessel_shell_contact_frac == 0.0
    assert res_empty.airway_shell_contact_frac == 0.0
    assert res_empty.vessel_nodule_overlap_frac == 0.0
    assert res_empty.vessel_shell_voxels == 0
    assert res_empty.vessel_overlap_voxels == 0
    assert res_empty.is_juxtavascular is False


def test_large_nodule_focal_contact_is_juxtavascular() -> None:
    """Un nódulo grande con contacto focal (<5% cáscara pero >=25 vóxeles u overlap>0) es True."""
    nodule = np.zeros((64, 64, 64), dtype=np.uint8)
    nodule[20:44, 20:44, 20:44] = 1  # cubo grande 24×24×24 (shell > 6000 vóxeles)

    # Caso A: 30 vóxeles vasculares en la cáscara (< 0.5% de cáscara, pero >= 25 vóxeles)
    anat_focal = np.zeros((64, 64, 64), dtype=np.uint8)
    anat_focal[20:25, 20:26, 44:45] = 1  # 5*6*1 = 30 vóxeles pegados a la cara x=44
    res_focal = compute_anatomical_contact(
        nodule,
        anat_focal,
        shell_dilation_mm=2,
        juxtavascular_threshold=0.05,
        juxtavascular_min_shell_voxels=25,
    )
    assert res_focal.vessel_shell_contact_frac < 0.05
    assert res_focal.vessel_shell_voxels == 30
    assert res_focal.vessel_overlap_voxels == 0
    assert res_focal.is_juxtavascular is True

    # Caso B: 1 solo vóxel de solapamiento interno (vessel_overlap_voxels > 0)
    anat_ov = np.zeros((64, 64, 64), dtype=np.uint8)
    anat_ov[32, 32, 32] = 2
    res_ov = compute_anatomical_contact(
        nodule,
        anat_ov,
        shell_dilation_mm=2,
        juxtavascular_threshold=0.05,
        juxtavascular_min_shell_voxels=25,
    )
    assert res_ov.vessel_shell_voxels == 0
    assert res_ov.vessel_overlap_voxels == 1
    assert res_ov.is_juxtavascular is True


def test_segment_lung_anatomy_rejects_mismatched_cache(tmp_path: Path) -> None:
    """Lanza ValueError si la caché existente no coincide en shape o spacing con ct_sitk."""
    ct_arr = np.zeros((16, 16, 16), dtype=np.float32)
    ct_sitk = sitk.GetImageFromArray(ct_arr)
    ct_sitk.SetSpacing((1.0, 1.0, 1.0))

    cfg = AnatomyConfig(cache_dir=tmp_path)

    # Caso A: shape incompatible
    bad_shape_arr = np.zeros((16, 16, 12), dtype=np.uint8)
    bad_shape_img = sitk.GetImageFromArray(bad_shape_arr)
    bad_shape_img.SetSpacing((1.0, 1.0, 1.0))
    sitk.WriteImage(bad_shape_img, str(tmp_path / "PAT_BAD_SHAPE_anatomy_1mm.nii.gz"))

    with pytest.raises(ValueError, match="Shape incompatible"):
        segment_lung_anatomy(ct_sitk, "PAT_BAD_SHAPE", cfg)

    # Caso B: spacing incompatible
    bad_spacing_arr = np.zeros((16, 16, 16), dtype=np.uint8)
    bad_spacing_img = sitk.GetImageFromArray(bad_spacing_arr)
    bad_spacing_img.SetSpacing((1.0, 1.0, 2.5))
    sitk.WriteImage(bad_spacing_img, str(tmp_path / "PAT_BAD_SP_anatomy_1mm.nii.gz"))

    with pytest.raises(ValueError, match="Spacing incompatible"):
        segment_lung_anatomy(ct_sitk, "PAT_BAD_SP", cfg)

    # Caso C: caché válida coincide y se carga sin invocar TotalSegmentator
    good_arr = np.zeros((16, 16, 16), dtype=np.uint8)
    good_arr[4:8, 4:8, 4:8] = 1
    good_img = sitk.GetImageFromArray(good_arr)
    good_img.SetSpacing((1.0, 1.0, 1.0))
    sitk.WriteImage(good_img, str(tmp_path / "PAT_OK_anatomy_1mm.nii.gz"))

    loaded = segment_lung_anatomy(ct_sitk, "PAT_OK", cfg)
    assert loaded.GetSize() == ct_sitk.GetSize()
    assert loaded.GetPixelID() == sitk.sitkUInt8
