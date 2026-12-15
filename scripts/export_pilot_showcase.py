"""Exportador de assets 2D/3D reales del piloto N=50 para video técnico en Remotion."""

from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyvista as pv
import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from numpy.typing import NDArray
from scipy.ndimage import map_coordinates
from skimage.measure import marching_cubes

from lung_nodule.dataset import (
    encode_anatomy_onehot,
    load_train_config,
    normalize_ct_hu,
)
from lung_nodule.metrics import (
    compute_dice_3d,
    keep_central_connected_component,
)
from lung_nodule.models import DEFAULT_CHANNELS, LungNoduleUNet3D
from lung_nodule.uncertainty import check_lungrads_boundary_alert, predict_mc_dropout

DEFAULT_CASES: tuple[str, ...] = (
    "LIDC-IDRI-0027/nodule_02",
    "LIDC-IDRI-0039/nodule_02",
)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _load_ckpt(ckpt_path: Path, device: torch.device) -> LungNoduleUNet3D:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    ch = tuple(int(v) for v in ckpt.get("channels", list(DEFAULT_CHANNELS)))
    channels = (ch[0], ch[1], ch[2], ch[3])
    model = LungNoduleUNet3D(
        mode=ckpt["mode"],
        channels=channels,
        dropout_p=float(ckpt.get("dropout_p", 0.0)),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


def _binary_to_pv_mesh(
    mask_zyx: NDArray[Any],
    level: float = 0.5,
    smooth_iters: int = 15,
) -> pv.PolyData | None:
    """Extrae malla Marching Cubes convirtiendo explícitamente de `(Z, Y, X)` a `(X, Y, Z)`."""
    vol = np.asarray(mask_zyx, dtype=np.float32)
    if float(vol.max()) <= level or float(vol.min()) >= level:
        return None
    # Padding de 1 vóxel en ceros para cerrar superficies que toquen el borde del cubo 64³
    padded = np.pad(vol, pad_width=1, mode="constant", constant_values=0.0)
    verts_zyx, faces, _, _ = marching_cubes(padded, level=level, spacing=(1.0, 1.0, 1.0))
    verts_zyx = verts_zyx - 1.0
    # Invariante GEMINI.md: (Z, Y, X) -> (X, Y, Z) únicamente al exportar/renderizar mallas
    verts_xyz = verts_zyx[:, [2, 1, 0]].astype(np.float32)
    pv_faces = np.hstack(
        [np.full((faces.shape[0], 1), 3, dtype=np.int64), faces.astype(np.int64)]
    ).ravel()
    mesh = pv.PolyData(verts_xyz, pv_faces)
    if smooth_iters > 0 and mesh.n_points > 0:
        mesh = mesh.smooth(n_iter=smooth_iters, relaxation_factor=0.1)
    return mesh


def _render_anatomy_3d(
    out_path: Path,
    nodule_prob: NDArray[np.float32],
    anatomy_u8: NDArray[np.uint8],
    title: str,
) -> bool:
    """Renderiza malla 3D de predicción M2_early + arterias (cian), venas (azul), vías (verde)."""
    pred_cc = keep_central_connected_component((nodule_prob >= 0.5).astype(np.uint8))
    nod_mesh = _binary_to_pv_mesh(pred_cc, level=0.5, smooth_iters=20)
    if nod_mesh is None:
        return False

    art_mesh = _binary_to_pv_mesh((anatomy_u8 == 1).astype(np.float32), level=0.5, smooth_iters=15)
    vein_mesh = _binary_to_pv_mesh((anatomy_u8 == 2).astype(np.float32), level=0.5, smooth_iters=15)
    air_mesh = _binary_to_pv_mesh(
        ((anatomy_u8 == 3) | (anatomy_u8 == 4)).astype(np.float32), level=0.5, smooth_iters=15
    )

    plotter = pv.Plotter(off_screen=True, window_size=(1400, 1000))
    plotter.set_background("#0F172A")

    plotter.add_mesh(
        nod_mesh,
        color="#FF5E5B",
        opacity=0.92,
        smooth_shading=True,
        specular=0.35,
        label="Nódulo predicho (M2_early)",
    )
    if art_mesh is not None:
        plotter.add_mesh(
            art_mesh,
            color="#00E5FF",
            opacity=0.45,
            smooth_shading=True,
            label="Arterias pulmonares",
        )
    if vein_mesh is not None:
        plotter.add_mesh(
            vein_mesh,
            color="#3B82F6",
            opacity=0.45,
            smooth_shading=True,
            label="Venas pulmonares",
        )
    if air_mesh is not None:
        plotter.add_mesh(
            air_mesh,
            color="#22C55E",
            opacity=0.35,
            smooth_shading=True,
            label="Vías aéreas y pared",
        )

    plotter.add_legend(bcolor="#1E293B", face="circle", size=(0.24, 0.20))
    plotter.add_text(title, position="upper_left", font_size=12, color="white")
    plotter.view_isometric()
    plotter.camera.zoom(1.15)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plotter.screenshot(str(out_path))
    plotter.close()
    return True


def _render_uncertainty_3d(
    out_path: Path,
    nodule_prob: NDArray[np.float32],
    std_prob: NDArray[np.float32],
    anatomy_u8: NDArray[np.uint8],
    title: str,
) -> bool:
    """Renderiza superficie 3D del nódulo coloreada por incertidumbre epistémica (`std_prob`)."""
    pred_cc = keep_central_connected_component((nodule_prob >= 0.5).astype(np.uint8))
    nod_mesh = _binary_to_pv_mesh(pred_cc, level=0.5, smooth_iters=15)
    if nod_mesh is None:
        return False

    # Muestrear std_prob en cada vértice de la superficie (invirtiendo XYZ -> ZYX)
    pts_xyz = np.asarray(nod_mesh.points, dtype=np.float64)
    coords_zyx = np.vstack([pts_xyz[:, 2], pts_xyz[:, 1], pts_xyz[:, 0]])
    surface_std = map_coordinates(std_prob.astype(np.float64), coords_zyx, order=1, mode="nearest")
    nod_mesh["std_prob"] = np.clip(surface_std, 0.0, 1.0).astype(np.float32)

    vessels_mesh = _binary_to_pv_mesh(
        ((anatomy_u8 == 1) | (anatomy_u8 == 2)).astype(np.float32), level=0.5, smooth_iters=12
    )

    plotter = pv.Plotter(off_screen=True, window_size=(1400, 1000))
    plotter.set_background("#0F172A")

    vmax = max(0.12, float(np.percentile(surface_std, 99)))
    plotter.add_mesh(
        nod_mesh,
        scalars="std_prob",
        cmap="magma",
        clim=[0.0, vmax],
        smooth_shading=True,
        scalar_bar_args={
            "title": "Incertidumbre epistémica (std MC T=20)",
            "color": "white",
            "title_font_size": 14,
            "label_font_size": 12,
        },
    )
    if vessels_mesh is not None:
        plotter.add_mesh(
            vessels_mesh,
            color="#38BDF8",
            opacity=0.18,
            smooth_shading=True,
            label="Vasos adyacentes (referencia)",
        )

    plotter.add_text(title, position="upper_left", font_size=12, color="white")
    plotter.view_isometric()
    plotter.camera.zoom(1.18)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plotter.screenshot(str(out_path))
    plotter.close()
    return True


def _render_4way_ablation_chart(ablation_json: Path, out_path: Path) -> None:
    """Genera gráfica limpia de 3 paneles (1920x720) de la ablación 4 vías en 1/3/5 mm."""
    data = json.loads(ablation_json.read_text(encoding="utf-8"))
    thicknesses = ["1mm", "3mm", "5mm"]
    x_pos = np.arange(len(thicknesses))

    models_meta = [
        ("m1", "M1 (Baseline CT)", "#94A3B8", "o"),
        ("m1_cls", "M1_cls (CT + cls)", "#38BDF8", "s"),
        ("m2_early", "M2_early (5c + cls)", "#F97316", "D"),
        ("m2_late", "M2_late (Late Fusion)", "#22C55E", "^"),
    ]

    fig = Figure(figsize=(16, 6.0), dpi=120, facecolor="#0F172A")
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 3)

    for ax in axes:
        ax.set_facecolor("#1E293B")
        ax.tick_params(colors="#E2E8F0", labelsize=10)
        ax.grid(True, linestyle="--", alpha=0.25, color="#94A3B8")
        for spine in ax.spines.values():
            spine.set_color("#475569")

    # Panel 1: Dice 3D (consenso >= 2/4, posprocesado cc)
    for key, label, color, marker in models_meta:
        vals = [data["thicknesses"][t][key]["dice_c2_cc"] for t in thicknesses]
        axes[0].plot(x_pos, vals, label=label, color=color, marker=marker, linewidth=2.4, ms=7)
    axes[0].set_title("Segmentación: Dice 3D (Cons. ≥ 2/4, n=23)", color="white", fontsize=11.5)
    axes[0].set_xticks(x_pos, ["1 mm", "3 mm", "5 mm"])
    axes[0].set_ylabel("Dice 3D (posprocesado cc)", color="#E2E8F0")
    axes[0].set_ylim(0.50, 0.85)

    # Panel 2: ROC-AUC en falsos positivos nonNodule (n=25)
    for key, label, color, marker in models_meta:
        vals = [data["thicknesses"][t][key]["cls_at_05"]["roc_auc"] for t in thicknesses]
        axes[1].plot(x_pos, vals, label=label, color=color, marker=marker, linewidth=2.4, ms=7)
    axes[1].set_title("Rechazo FP nonNodule: ROC-AUC (n=25)", color="white", fontsize=11.5)
    axes[1].set_xticks(x_pos, ["1 mm", "3 mm", "5 mm"])
    axes[1].set_ylabel("ROC-AUC", color="#E2E8F0")
    axes[1].set_ylim(0.45, 0.92)
    axes[1].legend(
        facecolor="#0F172A", edgecolor="#475569", labelcolor="white", fontsize=9, loc="lower left"
    )

    # Panel 3: Crecimiento del ancho medio IC 95 % del diámetro (mm)
    for key, label, color, marker in models_meta[1:]:  # M1 no tiene MC Dropout
        vals = [data["thicknesses"][t][key]["ci95_width_c2_mm"] for t in thicknesses]
        axes[2].plot(x_pos, vals, label=label, color=color, marker=marker, linewidth=2.4, ms=7)
    axes[2].set_title("Incertidumbre: Ancho IC 95 % Diámetro (mm)", color="white", fontsize=11.5)
    axes[2].set_xticks(x_pos, ["1 mm", "3 mm", "5 mm"])
    axes[2].set_ylabel("Ancho medio IC 95 % (mm)", color="#E2E8F0")
    axes[2].set_ylim(0.35, 1.25)

    fig.suptitle(
        "Ablación Piloto N=50 (Test n=8 pac., seed=42, MC T=20) — Estrés Controlado 1 → 3 → 5 mm",
        color="white",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor=fig.get_facecolor(), bbox_inches="tight")


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Exporta assets 2D/3D del piloto N=50.")
    parser.add_argument("--config", type=Path, default=root / "configs" / "train.yaml")
    parser.add_argument("--m1-ckpt", type=Path, default=root / "models" / "m1_pilot" / "best.pt")
    parser.add_argument("--m2-ckpt", type=Path, default=root / "models" / "m2_pilot" / "best.pt")
    parser.add_argument(
        "--ablation-json", type=Path, default=root / "models" / "eval_hito6_4way_ablation.json"
    )
    parser.add_argument(
        "--qa-dir", type=Path, default=root / "models" / "qa_hito6_uncertainty"
    )
    parser.add_argument("--out-dir", type=Path, default=root / "exports" / "video_assets")
    parser.add_argument("--cases", nargs="+", default=list(DEFAULT_CASES))
    args = parser.parse_args()

    cfg = load_train_config(args.config)
    _set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    manifest_df = pd.read_csv(cfg.manifest_path)
    m1 = _load_ckpt(args.m1_ckpt, device)
    m2 = _load_ckpt(args.m2_ckpt, device)
    hu_min, hu_max = cfg.ct_window_hu

    args.out_dir.mkdir(parents=True, exist_ok=True)
    exported: dict[str, Any] = {"cases": [], "charts": [], "axial_qa": []}

    for case_id in args.cases:
        pid, nid = case_id.split("/", 1)
        row_df = manifest_df[
            (manifest_df["patient_id"].astype(str) == pid)
            & (manifest_df["nodule_id"].astype(str) == nid)
        ]
        if row_df.empty:
            raise ValueError(f"Caso no encontrado en manifest.csv: {case_id}")
        sample_dir = Path(str(row_df.iloc[0]["output_dir"]))

        ct_hu = np.load(sample_dir / "image_patch_hu.npy").astype(np.float32)
        ct_norm = normalize_ct_hu(ct_hu, hu_min=hu_min, hu_max=hu_max)
        anat_u8 = np.load(sample_dir / "anatomy_patch.npy").astype(np.uint8)
        anat_oh = encode_anatomy_onehot(anat_u8)
        mask_soft = np.load(sample_dir / "mask_soft.npy").astype(np.float32)
        target_c2 = (mask_soft >= 0.5).astype(np.uint8)

        x_5c = torch.from_numpy(
            np.concatenate([ct_norm[np.newaxis, ...], anat_oh], axis=0)[np.newaxis, ...]
        ).to(device)
        x_1c = x_5c[:, :1]

        with torch.no_grad():
            m1_prob = torch.sigmoid(m1(x_1c).seg_logits.float())[0, 0].cpu().numpy()
        m2_mc = predict_mc_dropout(
            m2, x_5c, n_samples=cfg.training.mc_samples, threshold=0.5, use_amp=cfg.training.amp
        )

        m1_dice = compute_dice_3d((m1_prob >= 0.5).astype(np.uint8), target_c2)
        m2_dice = compute_dice_3d((m2_mc.mean_prob >= 0.5).astype(np.uint8), target_c2)
        lr = check_lungrads_boundary_alert(
            m2_mc.diameter_ci95_mm[0], m2_mc.diameter_ci95_mm[1]
        )
        alert_str = (
            f"ALERTA Lung-RADS {lr['crossed_thresholds_mm']} mm"
            if lr["alert"]
            else "Sin cruce Lung-RADS"
        )
        safe = case_id.replace("/", "_")
        title_anat = (
            f"{case_id} | M2_early Dice={m2_dice:.3f} (M1={m1_dice:.3f}) | "
            f"Diam={m2_mc.diameter_mean_mm:.1f} mm "
            f"IC95=[{m2_mc.diameter_ci95_mm[0]:.1f}, {m2_mc.diameter_ci95_mm[1]:.1f}] | {alert_str}"
        )
        title_unc = (
            f"{case_id} | Superficie M2_early coloreada por std (MC T={cfg.training.mc_samples})"
        )

        anat_png = args.out_dir / f"3d_anatomy_{safe}.png"
        unc_png = args.out_dir / f"3d_uncertainty_{safe}.png"
        _render_anatomy_3d(anat_png, m2_mc.mean_prob, anat_u8, title_anat)
        _render_uncertainty_3d(unc_png, m2_mc.mean_prob, m2_mc.std_prob, anat_u8, title_unc)

        exported["cases"].append(
            {
                "case_id": case_id,
                "m1_dice": round(m1_dice, 4),
                "m2_mc_dice": round(m2_dice, 4),
                "diameter_mean_mm": round(m2_mc.diameter_mean_mm, 3),
                "diameter_ci95_mm": [
                    round(m2_mc.diameter_ci95_mm[0], 3),
                    round(m2_mc.diameter_ci95_mm[1], 3),
                ],
                "lungrads_alert": bool(lr["alert"]),
                "lungrads_crossed_mm": lr["crossed_thresholds_mm"],
                "anatomy_3d_png": anat_png.name,
                "uncertainty_3d_png": unc_png.name,
            }
        )

    # Gráfica 4 vías en 1/3/5 mm
    chart_png = args.out_dir / "chart_4way_ablation_1_3_5mm.png"
    _render_4way_ablation_chart(args.ablation_json, chart_png)
    exported["charts"].append(chart_png.name)

    # Copiar PNGs axiales verificados de Fase A
    if args.qa_dir.exists():
        for src_png in sorted(args.qa_dir.glob("*.png")):
            dst_png = args.out_dir / f"axial_{src_png.name}"
            shutil.copy2(src_png, dst_png)
            exported["axial_qa"].append(dst_png.name)

    manifest_out = args.out_dir / "assets_manifest.json"
    with manifest_out.open("w", encoding="utf-8") as f:
        json.dump(exported, f, indent=2, ensure_ascii=False)

    print(f"Assets exportados en: {args.out_dir}")
    for key in ("cases", "charts", "axial_qa"):
        print(f"  {key}: {exported[key]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
