"""Publication-grade ParaView/VTK (PyVista) 3D CFD visualization for patient-specific CTA hepatic arterial trees.

Renders:
  1. Open-cap smooth Phong-shaded 3D arterial STL surfaces mapped with TAWSS (Pa) + zoomed 50% LHA throat inset.
  2. Translucent glass arterial wall + peak-systolic 3D velocity streamlines (when vel_3d_*.npz exists).
  3. ParaView-ready .vtp (surface TAWSS) and .vti (3D velocity grid) exports in paraview_exports/ + README_ParaView.txt.
  4. Preview composite (preview_{cid}_TAWSS_3D.png) and final multi-panel Figure S3 (PNG + scrubbed PDF).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import numpy as np
import pandas as pd
import pyvista as pv
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from PIL import Image

BASE_DIR = pathlib.Path("/home/lemonr/lft_aicu/patient_specific_cta_cfd")
REF_DIR = BASE_DIR / "ref_cfd_3d0d"
PARAVIEW_DIR = BASE_DIR / "paraview_exports"
RENDER_DIR = BASE_DIR / "vtk_renders"

pv.OFF_SCREEN = True


def _compute_broadside_camera(tree_npz, zoom_scale: float = 1.0):
    """Compute a true right-handed 3D anatomical anterior camera (PHA bottom, RHA left, LHA right)."""
    p_in, p_L, p_R = tree_npz["p_in"], tree_npz["p_L"], tree_npz["p_R"]
    pts = np.vstack([p_in, p_L, p_R])
    center = pts.mean(axis=0)
    apex = p_in[-1]
    u_in = p_in[0] - apex; u_in /= max(1e-9, np.linalg.norm(u_in))
    u_L = p_L[-1] - apex;  u_L  /= max(1e-9, np.linalg.norm(u_L))
    u_R = p_R[-1] - apex;  u_R  /= max(1e-9, np.linalg.norm(u_R))

    # Screen UP: opposite of PHA inlet blended with bifurcation branches (PHA enters from bottom)
    u_up = (-u_in) + 0.6 * (u_L + u_R)
    u_up /= max(1e-9, np.linalg.norm(u_up))

    # Screen RIGHT: RHA -> LHA orthogonalized against u_up (RHA on viewer left, LHA on viewer right)
    u_right = u_L - u_R
    u_right = u_right - np.dot(u_right, u_up) * u_up
    u_right /= max(1e-9, np.linalg.norm(u_right))

    # Right-handed camera position vector (forward = -cam_dir => forward x u_up = u_right)
    cam_dir = np.cross(u_right, u_up)
    cam_dir /= max(1e-9, np.linalg.norm(cam_dir))

    span = float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0)))
    dist = 1.92 * span * zoom_scale
    cam_pos = center + dist * cam_dir
    return [tuple(cam_pos), tuple(center), tuple(u_up)]


def _add_anatomical_labels(pl: pv.Plotter, tree_npz, font_size: int = 24):
    """Add crisp PHA, RHA, and LHA labels near the open vessel ends."""
    p_in, p_L, p_R = tree_npz["p_in"], tree_npz["p_L"], tree_npz["p_R"]
    n_in = tree_npz["n_in_flow"] / max(1e-9, np.linalg.norm(tree_npz["n_in_flow"]))
    n_L = tree_npz["n_L_flow"] / max(1e-9, np.linalg.norm(tree_npz["n_L_flow"]))
    n_R = tree_npz["n_R_flow"] / max(1e-9, np.linalg.norm(tree_npz["n_R_flow"]))
    pts = np.vstack([
        p_in[0] + 0.5 * n_in,
        p_R[-1] - 0.5 * n_R,
        p_L[-1] - 0.5 * n_L,
    ])
    pl.add_point_labels(
        pts,
        ["PHA", "RHA", "LHA"],
        font_size=font_size,
        text_color="#0F172A",
        bold=True,
        shape_color="white",
        shape_opacity=0.80,
        show_points=False,
        always_visible=True,
    )


def _clip_open_caps(stl_mesh: pv.PolyData, tree_npz) -> pv.PolyData:
    """Clip closed SDF rounded caps at the 3 true inlet/outlet planes for open vascular-surgery cross-sections."""
    p_in, r_in, n_in = tree_npz["p_in"], tree_npz["r_in"], tree_npz["n_in_flow"]
    p_L, r_L, n_L = tree_npz["p_L"], tree_npz["r_L_S50"], tree_npz["n_L_flow"]
    p_R, r_R, n_R = tree_npz["p_R"], tree_npz["r_R"], tree_npz["n_R_flow"]
    n_in = n_in / np.linalg.norm(n_in)
    n_L = n_L / np.linalg.norm(n_L)
    n_R = n_R / np.linalg.norm(n_R)

    c_in, c_L, c_R = p_in[0], p_L[-1], p_R[-1]
    pts = stl_mesh.points
    # Keep only triangles whose centroid is NOT an overshoot cap
    cc = stl_mesh.cell_centers().points
    drop_in = (np.dot(cc - c_in, n_in) < 0.0) & (np.linalg.norm(cc - c_in, axis=1) < 2.2 * r_in[0])
    drop_L = (np.dot(cc - c_L, n_L) > 0.0) & (np.linalg.norm(cc - c_L, axis=1) < 2.2 * r_L[-1])
    drop_R = (np.dot(cc - c_R, n_R) > 0.0) & (np.linalg.norm(cc - c_R, axis=1) < 2.2 * r_R[-1])
    keep_ids = np.where(~(drop_in | drop_L | drop_R))[0]
    clipped = stl_mesh.extract_cells(keep_ids).extract_surface(algorithm="dataset_surface").clean()
    return clipped


def _map_tawss_to_stl(stl_mesh: pv.PolyData, field_npz, k: int = 12, smooth_iters: int = 2):
    """Map discrete LBM wall TAWSS probes onto smooth STL surface vertices via IDW + Laplacian smoothing."""
    ok = field_npz["ok"].astype(bool)
    wpts = np.column_stack([field_npz["wx_mm"][ok], field_npz["wy_mm"][ok], field_npz["wz_mm"][ok]])
    tawss = field_npz["tawss_Pa"][ok].astype(np.float64)
    hi_clip = float(np.percentile(tawss, 99.5))
    tawss_disp = np.clip(tawss, 0.0, hi_clip)

    tree = cKDTree(wpts)
    dists, idxs = tree.query(stl_mesh.points, k=k, workers=8)
    weights = 1.0 / ((dists + 0.12) ** 2)
    weights /= weights.sum(axis=1, keepdims=True)
    v_tawss = np.sum(tawss_disp[idxs] * weights, axis=1)

    if smooth_iters > 0 and stl_mesh.n_cells > 0:
        faces = stl_mesh.faces.reshape(-1, 4)[:, 1:]
        n_pts = stl_mesh.n_points
        nbr_sum = np.zeros(n_pts, dtype=np.float64)
        nbr_cnt = np.zeros(n_pts, dtype=np.float64)
        edges = np.vstack([
            faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]],
            faces[:, [1, 0]], faces[:, [2, 1]], faces[:, [0, 2]],
        ])
        for _ in range(smooth_iters):
            nbr_sum.fill(0.0)
            nbr_cnt.fill(0.0)
            np.add.at(nbr_sum, edges[:, 0], v_tawss[edges[:, 1]])
            np.add.at(nbr_cnt, edges[:, 0], 1.0)
            valid = nbr_cnt > 0
            avg = np.where(valid, nbr_sum / np.maximum(1.0, nbr_cnt), v_tawss)
            v_tawss = 0.65 * v_tawss + 0.35 * avg

    out = stl_mesh.copy()
    out = out.compute_normals(point_normals=True, cell_normals=False, auto_orient_normals=True, consistent_normals=True)
    out.point_data["TAWSS_Pa"] = v_tawss.astype(np.float32)
    return out


def render_tawss_surface(
    cid: str,
    state_id: str,
    clim: tuple[float, float] = (0.0, 12.0),
    dx_mm: float = 0.115,
    export_vtp: bool = True,
) -> tuple[pathlib.Path, pathlib.Path]:
    """Render open-cap 3D TAWSS surface + zoomed 50% LHA throat inset, and export ParaView .vtp."""
    RENDER_DIR.mkdir(parents=True, exist_ok=True)
    PARAVIEW_DIR.mkdir(parents=True, exist_ok=True)

    stl_mesh = pv.read(str(BASE_DIR / f"{cid}_S50.stl"))
    field_npz = np.load(BASE_DIR / f"field_3d_{cid}_{state_id}_dx{dx_mm:.3f}.npz")
    tree_npz = np.load(BASE_DIR / f"{cid}_tree.npz")

    open_mesh = _clip_open_caps(stl_mesh, tree_npz)
    surf = _map_tawss_to_stl(open_mesh, field_npz)
    vtp_path = PARAVIEW_DIR / f"{cid}_{state_id}_surface_TAWSS.vtp"
    if export_vtp:
        surf.save(str(vtp_path))

    cam_main = _compute_broadside_camera(tree_npz, zoom_scale=1.0)
    throat_pos = tree_npz["throat_pos_mm"].astype(np.float64)

    pl = pv.Plotter(off_screen=True, window_size=(1400, 1200))
    pl.set_background("white")
    pl.enable_anti_aliasing("msaa")
    pl.add_mesh(
        surf,
        scalars="TAWSS_Pa",
        cmap="turbo",
        clim=clim,
        smooth_shading=True,
        specular=0.35,
        specular_power=25.0,
        ambient=0.22,
        diffuse=0.78,
        backface_culling=False,
        show_scalar_bar=True,
        scalar_bar_args=dict(
            title="TAWSS (Pa)",
            vertical=True,
            position_x=0.84,
            position_y=0.18,
            width=0.055,
            height=0.62,
            title_font_size=26,
            label_font_size=22,
            color="#111111",
            fmt="%.1f",
            n_labels=5,
        ),
    )
    _add_anatomical_labels(pl, tree_npz, font_size=24)
    pl.camera_position = cam_main
    main_png = RENDER_DIR / f"{cid}_{state_id}_tawss_main.png"
    pl.screenshot(str(main_png), transparent_background=False)
    pl.close()

    cam_pos0, _, up0 = cam_main
    view_dir = np.array(cam_pos0) - np.array(cam_main[1])
    view_dir /= np.linalg.norm(view_dir)
    cam_zoom = [tuple(throat_pos + 17.5 * view_dir), tuple(throat_pos), up0]

    pl_z = pv.Plotter(off_screen=True, window_size=(700, 700))
    pl_z.set_background("#F8FAFC")
    pl_z.enable_anti_aliasing("msaa")
    pl_z.add_mesh(
        surf,
        scalars="TAWSS_Pa",
        cmap="turbo",
        clim=clim,
        smooth_shading=True,
        specular=0.35,
        specular_power=25.0,
        ambient=0.22,
        diffuse=0.78,
        backface_culling=False,
        show_scalar_bar=False,
    )
    pl_z.camera_position = cam_zoom
    zoom_png = RENDER_DIR / f"{cid}_{state_id}_tawss_throat.png"
    pl_z.screenshot(str(zoom_png), transparent_background=False)
    pl_z.close()

    return main_png, zoom_png


def render_streamlines(
    cid: str,
    state_id: str,
    clim_speed: tuple[float, float] = (0.0, 1.2),
    dx_mm: float = 0.115,
    export_vti: bool = True,
) -> pathlib.Path | None:
    """Render translucent open-cap 3D vessel shell + peak-systolic 3D velocity streamlines, and export .vti."""
    vel_path = BASE_DIR / f"vel_3d_{cid}_{state_id}_dx{dx_mm:.3f}.npz"
    if not vel_path.exists():
        return None
    RENDER_DIR.mkdir(parents=True, exist_ok=True)
    PARAVIEW_DIR.mkdir(parents=True, exist_ok=True)

    tree_npz = np.load(BASE_DIR / f"{cid}_tree.npz")
    stl_mesh = _clip_open_caps(pv.read(str(BASE_DIR / f"{cid}_S50.stl")), tree_npz).compute_normals(
        point_normals=True, cell_normals=False, auto_orient_normals=True
    )
    vnpz = np.load(vel_path)

    nx, ny, nz = int(vnpz["nx"]), int(vnpz["ny"]), int(vnpz["nz"])
    x0, y0, z0, dx = float(vnpz["x0"]), float(vnpz["y0"]), float(vnpz["z0"]), float(vnpz["dx_mm"])
    coords = vnpz["coords"]
    u_full = np.zeros((nx, ny, nz, 3), dtype=np.float32)
    u_full[coords[:, 0], coords[:, 1], coords[:, 2], 0] = vnpz["ux_m_s"]
    u_full[coords[:, 0], coords[:, 1], coords[:, 2], 1] = vnpz["uy_m_s"]
    u_full[coords[:, 0], coords[:, 1], coords[:, 2], 2] = vnpz["uz_m_s"]
    spd_full = np.linalg.norm(u_full, axis=-1).astype(np.float32)

    grid = pv.ImageData(dimensions=(nx, ny, nz), origin=(x0, y0, z0), spacing=(dx, dx, dx))
    grid.point_data["Velocity_m_s"] = u_full.reshape(-1, 3, order="F")
    grid.point_data["Speed_m_s"] = spd_full.reshape(-1, order="F")

    if export_vti:
        grid.save(str(PARAVIEW_DIR / f"{cid}_{state_id}_peak_velocity.vti"))

    p_in = tree_npz["p_in"]
    r_in = float(tree_npz["r_in"][min(8, len(p_in) - 1)]) * 0.78
    n_in = tree_npz["n_in_flow"]
    t_vec = n_in / max(1e-9, np.linalg.norm(n_in))
    seed_center = p_in[0] + 2.0 * t_vec
    seed_disc = pv.Disc(center=seed_center, normal=t_vec, inner=0.05, outer=r_in, r_res=5, c_res=24)

    streams = grid.streamlines_from_source(
        seed_disc,
        vectors="Velocity_m_s",
        integration_direction="forward",
        max_length=120.0,
        initial_step_length=0.14,
        terminal_speed=1e-4,
        max_steps=8000,
    )
    tubes = streams.tube(radius=0.075) if streams.n_points > 0 else streams

    cam_main = _compute_broadside_camera(tree_npz, zoom_scale=1.0)
    pl = pv.Plotter(off_screen=True, window_size=(1400, 1200))
    pl.set_background("white")
    pl.enable_anti_aliasing("msaa")
    pl.add_mesh(
        stl_mesh,
        color="#94A3B8",
        opacity=0.20,
        smooth_shading=True,
        specular=0.45,
        specular_power=30.0,
        backface_culling=False,
    )
    pl.add_mesh(
        tubes,
        scalars="Speed_m_s",
        cmap="turbo",
        clim=clim_speed,
        smooth_shading=True,
        specular=0.30,
        show_scalar_bar=True,
        scalar_bar_args=dict(
            title="Velocity (m/s)",
            vertical=True,
            position_x=0.84,
            position_y=0.18,
            width=0.055,
            height=0.62,
            title_font_size=26,
            label_font_size=22,
            color="#111111",
            fmt="%.2f",
            n_labels=5,
        ),
    )
    _add_anatomical_labels(pl, tree_npz, font_size=24)
    pl.camera_position = cam_main
    out_png = RENDER_DIR / f"{cid}_{state_id}_streamlines.png"
    pl.screenshot(str(out_png), transparent_background=False)
    pl.close()
    return out_png


def build_preview(cid: str):
    """Build a vascular-surgery-style TAWSS 3D preview sheet for all currently completed states of cid."""
    df = pd.read_csv(BASE_DIR / "patient_specific_cfd_results.csv")
    sub = df[(df["cid"] == cid) & (df["dx_mm"] == 0.115)].copy()
    if len(sub) == 0:
        raise RuntimeError(f"No dx=0.115 completed results yet for {cid}")

    state_order = ["S50_comp_only", "S50_d20_r0_COfix", "S50_d20_r1_NE", "S50_d20_r1_SYSiso"]
    sub["ord"] = sub["state_id"].map({s: i for i, s in enumerate(state_order)}).fillna(99)
    sub = sub.sort_values("ord")

    n_panels = len(sub)
    fig, axes = plt.subplots(1, n_panels, figsize=(6.2 * n_panels, 6.2), dpi=220)
    if n_panels == 1:
        axes = [axes]

    for ax, (_, row) in zip(axes, sub.iterrows()):
        sid = row["state_id"]
        main_png, zoom_png = render_tawss_surface(cid, sid, clim=(0.0, 12.0))
        ax.imshow(Image.open(main_png))
        ax.axis("off")

        dq_str = f" | ΔQ_L: {row['dQ_L_pct_vs_comp']:+.1f}%" if pd.notna(row["dQ_L_pct_vs_comp"]) and sid != "S50_comp_only" else ""
        ax.set_title(
            f"{row['label']}\nQ_L={row['Q_L_mL_min']:.1f} mL/min{dq_str} | Throat TAWSS={row['TAWSS_throat_Pa']:.2f} Pa",
            fontsize=10.5, fontweight="bold", pad=8, color="#0F172A",
        )
        ax_ins = ax.inset_axes([0.02, 0.04, 0.30, 0.30])
        ax_ins.imshow(Image.open(zoom_png))
        ax_ins.set_xticks([]); ax_ins.set_yticks([])
        for sp in ax_ins.spines.values():
            sp.set_edgecolor("#1E293B")
            sp.set_linewidth(1.3)
        ax_ins.set_title("50% LHA Throat", fontsize=8, fontweight="bold", pad=2, color="#1E293B")

    fig.suptitle(
        f"Patient-Specific CTA 3D-0D CFD Preview — {cid} (ParaView/VTK Smooth TAWSS Surface)",
        fontsize=13, fontweight="bold", y=0.98, color="#0F172A",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = BASE_DIR / f"preview_{cid}_TAWSS_3D.png"
    fig.savefig(out_path, dpi=220, metadata={"Software": ""})
    plt.close(fig)
    print(f"Saved preview: {out_path}", flush=True)


def build_final_figure():
    """Render all 3 patients' TAWSS + streamlines, export .vtp/.vti + README, and build Fig S3."""
    geoms = json.loads((BASE_DIR / "patient_geometries.json").read_text())
    df = pd.read_csv(BASE_DIR / "patient_specific_cfd_results.csv")
    ref_df = pd.read_csv(REF_DIR / "coupled_3d0d_pulsatile_results.csv")
    cids = [g["cid"] for g in geoms]

    # Write README_ParaView.txt
    PARAVIEW_DIR.mkdir(parents=True, exist_ok=True)
    (PARAVIEW_DIR / "README_ParaView.txt").write_text(
        "ParaView 5.x Quick-Start Guide\n"
        "==============================\n"
        "1. Open *_surface_TAWSS.vtp in ParaView -> Color by 'TAWSS_Pa' (Turbo colormap, 0-12 Pa).\n"
        "2. Open *_peak_velocity.vti -> Apply 'Stream Tracer' filter (Vectors: Velocity_m_s) + 'Tube' filter,\n"
        "   while setting the corresponding .vtp surface Opacity to 0.20 for translucent vessel-wall rendering.\n",
        encoding="utf-8",
    )

    # Render Panel A: 3 patients TAWSS under S50 + Remifentanil (and export .vti streamlines if available)
    tawss_imgs = {}
    for g in geoms:
        cid = g["cid"]
        tawss_imgs[cid] = render_tawss_surface(cid, "S50_d20_r0_COfix", clim=(0.0, 12.0))
        render_streamlines(cid, "S50_d20_r0_COfix", clim_speed=(0.0, 1.2))

    # Render Panel B: Exemplar patient (Patient 1) 3D streamlines across 4 hemodynamic states
    ex_cid = cids[0]
    states_4 = [
        ("S50_comp_only", "Compressed Baseline (S=0.50)"),
        ("S50_d20_r0_COfix", "+ Remifentanil (d=0.20)"),
        ("S50_d20_r1_NE", "+ Remifentanil + NE (T2)"),
        ("S50_d20_r1_SYSiso", "+ SYS-only Control"),
    ]
    stream_imgs = {}
    for sid, _ in states_4:
        sp = render_streamlines(ex_cid, sid, clim_speed=(0.0, 1.2))
        if sp is not None:
            stream_imgs[sid] = sp

    # Build Figure S3
    fig = plt.figure(figsize=(17.5, 16.5), dpi=300, facecolor="white")
    gs = GridSpec(3, 12, figure=fig, height_ratios=[1.08, 1.02, 0.92], hspace=0.28, wspace=0.35)

    # Row 0 (Panel A): 3 real CTA patients (4 cols each)
    for idx, g in enumerate(geoms[:3]):
        cid = g["cid"]
        ax = fig.add_subplot(gs[0, idx * 4 : (idx + 1) * 4])
        main_png, zoom_png = tawss_imgs[cid]
        ax.imshow(Image.open(main_png))
        ax.axis("off")
        row_r = df[(df["cid"] == cid) & (df["state_id"] == "S50_d20_r0_COfix") & (df["dx_mm"] == 0.115)].iloc[0]
        ax.set_title(
            f"Patient {idx + 1} ({cid}, z={g['zooms_mm'][2]:.2f} mm)\n"
            f"D_PHA={g['D_PHA_mm']:.2f}, D_LHA={g['D_LHA_mm']:.2f}, D_RHA={g['D_RHA_mm']:.2f} mm, θ={g['bifurcation_angle_deg']:.0f}°\n"
            f"Remifentanil ΔQ_LHA = {row_r['dQ_L_pct_vs_comp']:+.1f}% | Throat TAWSS = {row_r['TAWSS_throat_Pa']:.2f} Pa",
            fontsize=10.0, fontweight="bold", pad=6, color="#0F172A",
        )
        ins_bounds = [0.02, 0.61, 0.30, 0.30] if cid == "BDMAP_00001257" else [0.02, 0.04, 0.30, 0.30]
        ax_ins = ax.inset_axes(ins_bounds)
        ax_ins.imshow(Image.open(zoom_png))
        ax_ins.set_xticks([]); ax_ins.set_yticks([])
        for sp in ax_ins.spines.values():
            sp.set_edgecolor("#1E293B"); sp.set_linewidth(1.2)
        ax_ins.set_title("50% LHA Throat", fontsize=7.5, fontweight="bold", pad=2)

    # Row 1 (Panel B): Exemplar patient 3D streamlines across 4 states (3 cols each)
    for idx, (sid, stitle) in enumerate(states_4):
        ax = fig.add_subplot(gs[1, idx * 3 : (idx + 1) * 3])
        if sid in stream_imgs:
            ax.imshow(Image.open(stream_imgs[sid]))
        else:
            main_png, _ = render_tawss_surface(ex_cid, sid, clim=(0.0, 12.0))
            ax.imshow(Image.open(main_png))
        ax.axis("off")
        row_s = df[(df["cid"] == ex_cid) & (df["state_id"] == sid) & (df["dx_mm"] == 0.115)].iloc[0]
        dq = f" ({row_s['dQ_L_pct_vs_comp']:+.1f}%)" if sid != "S50_comp_only" else ""
        ax.set_title(
            f"{stitle}\nQ_L={row_s['Q_L_mL_min']:.1f} mL/min{dq}",
            fontsize=10.0, fontweight="bold", pad=5, color="#0F172A",
        )

    # Row 2 Left (Panel C1): Quantitative ΔQ_LHA (%) & ΔQ_RHA (%) across Idealized vs Patients 1-3 (cols 0..4)
    ax_c1 = fig.add_subplot(gs[2, 0:4])
    # Idealized reference values from coupled_3d0d_pulsatile_results.csv
    id_base = float(ref_df[ref_df["case_id"] == "S50_comp_only"]["Q_L_mL_min"].iloc[0])
    id_rem = float(ref_df[ref_df["case_id"] == "S50_d20_r0_COfix"]["Q_L_mL_min"].iloc[0])
    id_ne = float(ref_df[ref_df["case_id"] == "S50_d20_r1_NE"]["Q_L_mL_min"].iloc[0])
    id_sys = float(ref_df[ref_df["case_id"] == "S50_d20_r1_SYSiso"]["Q_L_mL_min"].iloc[0])
    ideal_dq = {
        "S50_d20_r0_COfix": 100.0 * (id_rem - id_base) / id_base,
        "S50_d20_r1_NE": 100.0 * (id_ne - id_base) / id_base,
        "S50_d20_r1_SYSiso": 100.0 * (id_sys - id_base) / id_base,
    }
    labels_x = ["Idealized\nBifurcation"] + [f"Patient {i+1}\n({c[-4:]})" for i, c in enumerate(cids[:3])]
    x_pos = np.arange(len(labels_x))
    w = 0.25
    st_keys = [
        ("S50_d20_r0_COfix", "+ Remifentanil (r=0)", "#7B1113"),
        ("S50_d20_r1_NE", "+ Remi + NE (T2)", "#B45309"),
        ("S50_d20_r1_SYSiso", "+ SYS-only Control", "#1D4ED8"),
    ]
    for k_i, (sk, slbl, col) in enumerate(st_keys):
        vals = [ideal_dq[sk]]
        for c in cids[:3]:
            vals.append(float(df[(df["cid"] == c) & (df["state_id"] == sk) & (df["dx_mm"] == 0.115)]["dQ_L_pct_vs_comp"].iloc[0]))
        bars = ax_c1.bar(x_pos + (k_i - 1) * w, vals, width=w, color=col, label=slbl, edgecolor="black", linewidth=0.6)
        for b, v in zip(bars, vals):
            va = "top" if v < 0 else "bottom"
            dy = -0.8 if v < 0 else 0.6
            ax_c1.text(b.get_x() + b.get_width() / 2, v + dy, f"{v:+.1f}%", ha="center", va=va, fontsize=7.5, fontweight="bold")
    ax_c1.axhline(0.0, color="black", lw=0.9)
    ax_c1.set_xticks(x_pos); ax_c1.set_xticklabels(labels_x, fontsize=9)
    ax_c1.set_ylabel("ΔQ_LHA vs S=0.50 Baseline (%)", fontsize=9.5, fontweight="bold")
    ax_c1.set_title("C1. Patient-Specific vs Idealized LHA Flow Sensitivity", fontsize=10.5, fontweight="bold")
    ax_c1.set_ylim(-34, 24)
    ax_c1.legend(fontsize=8, loc="upper left", frameon=True)
    ax_c1.grid(axis="y", ls=":", alpha=0.5)

    # Row 2 Middle (Panel C2): Pulsatile Q_L(t) waveforms for Patient 1 (cols 5..9)
    ax_c2 = fig.add_subplot(gs[2, 5:9])
    ph_t = np.linspace(0, 100, 24, endpoint=False)
    wf_styles = [
        ("S50_comp_only", "Compressed Baseline", "#334155", "--"),
        ("S50_d20_r0_COfix", "+ Remifentanil", "#7B1113", "-"),
        ("S50_d20_r1_NE", "+ Remi + NE (T2)", "#B45309", "-."),
        ("S50_d20_r1_SYSiso", "+ SYS-only Control", "#1D4ED8", "-"),
    ]
    for sk, slbl, col, ls in wf_styles:
        fnpz = np.load(BASE_DIR / f"field_3d_{ex_cid}_{sk}_dx0.115.npz")
        ax_c2.plot(ph_t, fnpz["Q_L_wave"], color=col, ls=ls, lw=2.0, label=slbl)
    ax_c2.set_xlabel("Cardiac Cycle Phase (%)", fontsize=9.5, fontweight="bold")
    ax_c2.set_ylabel("Q_LHA(t) (mL/min)", fontsize=9.5, fontweight="bold")
    ax_c2.set_title(f"C2. Pulsatile LHA Waveform ({ex_cid})", fontsize=10.5, fontweight="bold")
    ax_c2.legend(fontsize=8, loc="upper right", frameon=True)
    ax_c2.grid(True, ls=":", alpha=0.5)

    # Row 2 Right (Panel C3): Numerical QC & Grid Convergence Summary Table (cols 9..12)
    ax_c3 = fig.add_subplot(gs[2, 9:12])
    ax_c3.axis("off")
    fine_row = df[(df["cid"] == ex_cid) & (df["state_id"] == "S50_d20_r0_COfix_fine")]
    coarse_row = df[(df["cid"] == ex_cid) & (df["state_id"] == "S50_d20_r0_COfix") & (df["dx_mm"] == 0.115)].iloc[0]
    fine_str = (
        f"dx=0.095 mm: Q_L={fine_row['Q_L_mL_min'].iloc[0]:.2f} mL/min "
        f"(Δ={fine_row['dQ_L_pct_vs_comp'].iloc[0]:+.2f}%)"
        if len(fine_row) else "N/A"
    )
    tbl_lines = [
        "Numerical Verification & Mesh Independence",
        "-------------------------------------------",
        f"Patients: {len(cids)} real tumor-free arterial CTAs",
        f"Slice thickness: 0.50 - 0.70 mm",
        f"Target compression: A_min / A_0 = 50.0%",
        f"Max mass balance err: {df['mass_err_mean_pct'].max():.3f}% (<0.5%)",
        f"Peak Mach number: {df['mach_peak'].max():.3f} (<0.25)",
        "",
        f"Grid Refinement ({ex_cid}, Remi):",
        f"  dx=0.115 mm: Q_L={coarse_row['Q_L_mL_min']:.2f} mL/min (Δ={coarse_row['dQ_L_pct_vs_comp']:+.2f}%)",
        f"  {fine_str}",
    ]
    ax_c3.text(
        0.02, 0.92, "\n".join(tbl_lines),
        va="top", ha="left", fontsize=8.8, family="monospace",
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=1.2),
    )

    fig.text(0.015, 0.965, "A", fontsize=16, fontweight="bold", color="#0F172A")
    fig.text(0.015, 0.635, "B", fontsize=16, fontweight="bold", color="#0F172A")
    fig.text(0.015, 0.305, "C", fontsize=16, fontweight="bold", color="#0F172A")
    fig.suptitle(
        "Patient-Specific Thin-Slice CTA 3D-0D Pulsatile CFD Sensitivity Analysis (3 Real Hepatic Arterial Trees)",
        fontsize=14.5, fontweight="bold", y=0.988, color="#0F172A",
    )

    out_png = BASE_DIR / "fig_S3_patient_specific_cta_cfd.png"
    out_pdf = BASE_DIR / "fig_S3_patient_specific_cta_cfd.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches="tight", metadata={"Software": ""})
    fig.savefig(out_pdf, dpi=300, bbox_inches="tight", metadata={"Creator": "", "Producer": "", "Title": "", "Author": ""})
    plt.close(fig)
    print(f"Saved final Figure S3: {out_png} and {out_pdf}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview", type=str, default=None, help="Patient CID to render immediate TAWSS preview")
    parser.add_argument("--final", action="store_true", help="Render full 3-patient Figure S3 + ParaView exports")
    args = parser.parse_args()
    if args.preview:
        build_preview(args.preview)
    if args.final:
        build_final_figure()


if __name__ == "__main__":
    main()
