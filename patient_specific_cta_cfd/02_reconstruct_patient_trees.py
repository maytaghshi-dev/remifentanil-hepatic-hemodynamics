#!/usr/bin/env python3
"""Step 3: Patient-specific 3D hepatic arterial tree reconstruction, Taubin smoothing,
Couinaud S2/S3 vs S5-S8 anatomical LHA/RHA assignment, FWHM diameter calibration,
and exact smooth 50% LHA cross-sectional area compression (S = 0.50).
"""
from __future__ import annotations

import heapq
import json
import math
import pathlib
import sys
import numpy as np
import nibabel as nib
from scipy import ndimage as ndi
from scipy.interpolate import splprep, splev
from scipy.spatial import cKDTree
from skimage.measure import label, marching_cubes
from skimage.morphology import skeletonize
import trimesh
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SUMMARY_JSON = pathlib.Path("/home/lemonr/lft_aicu/patient_specific_cta_cfd/cta_screening_summary.json")
RAW_IMG_DIR = pathlib.Path("/mnt/hdd3/patient_specific_cta_raw/images_selected")
RAW_MSK_DIR = pathlib.Path("/mnt/hdd3/patient_specific_cta_raw/masks_0929_1160")
OUT_DIR = pathlib.Path("/home/lemonr/lft_aicu/patient_specific_cta_cfd")


def _dijkstra(adj: list[list[tuple[int, float]]], start: int):
    n = len(adj)
    dist = np.full(n, np.inf, dtype=np.float64)
    parent = np.full(n, -1, dtype=np.int32)
    dist[start] = 0.0
    pq = [(0.0, start)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue
        for v, w in adj[u]:
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd
                parent[v] = u
                heapq.heappush(pq, (nd, v))
    return dist, parent


def _trace_path(parent: np.ndarray, target: int) -> list[int]:
    path = []
    cur = int(target)
    while cur >= 0:
        path.append(cur)
        cur = int(parent[cur])
    path.reverse()
    return path


def _trim_arc(pts: np.ndarray, rads: np.ndarray, max_len_mm: float, from_end: bool = False):
    """Trim polyline to at most max_len_mm (from start if from_end=False, or keeping last max_len_mm if from_end=True)."""
    ds = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(ds)])
    if s[-1] <= max_len_mm:
        return pts, rads
    if from_end:
        s_cut = s[-1] - max_len_mm
        keep = s >= s_cut
        return pts[keep], rads[keep]
    else:
        keep = s <= max_len_mm
        return pts[keep], rads[keep]


def _resample_spline(pts_mm: np.ndarray, rads_mm: np.ndarray, n_out: int = 120, smooth_s: float = 1.2):
    keep = [0]
    for i in range(1, len(pts_mm)):
        if np.linalg.norm(pts_mm[i] - pts_mm[keep[-1]]) > 0.15:
            keep.append(i)
    pts = pts_mm[keep]
    rads = rads_mm[keep]
    if len(pts) < 4:
        t = np.linspace(0, 1, len(pts))
        tu = np.linspace(0, 1, n_out)
        out_p = np.column_stack([np.interp(tu, t, pts[:, k]) for k in range(3)])
        out_r = np.interp(tu, t, rads)
    else:
        k_deg = min(3, len(pts) - 1)
        tck, u = splprep([pts[:, 0], pts[:, 1], pts[:, 2]], s=smooth_s * len(pts), k=k_deg)
        tu = np.linspace(0, 1, n_out)
        out_p = np.column_stack(splev(tu, tck))
        out_r = np.interp(tu, u, rads)
    out_r = ndi.gaussian_filter1d(out_r, sigma=max(2.0, n_out / 22.0), mode="nearest")
    ds = np.linalg.norm(np.diff(out_p, axis=0), axis=1)
    s_arr = np.concatenate([[0.0], np.cumsum(ds)])
    return out_p, out_r, s_arr


def _append_collar(pts: np.ndarray, rads: np.ndarray, at_start: bool, collar_len: float = 3.5, n_col: int = 18):
    if at_start:
        t_vec = pts[0] - pts[min(5, len(pts) - 1)]
        t_vec = t_vec / max(1e-9, np.linalg.norm(t_vec))
        s_vals = np.linspace(collar_len, 0.0, n_col, endpoint=False)
        ext_p = pts[0][None, :] + s_vals[:, None] * t_vec[None, :]
        ext_r = np.full(n_col, rads[0])
        return np.vstack([ext_p, pts]), np.concatenate([ext_r, rads]), -t_vec  # inward flow unit vector
    else:
        t_vec = pts[-1] - pts[max(0, len(pts) - 6)]
        t_vec = t_vec / max(1e-9, np.linalg.norm(t_vec))
        s_vals = np.linspace(collar_len / n_col, collar_len, n_col)
        ext_p = pts[-1][None, :] + s_vals[:, None] * t_vec[None, :]
        ext_r = np.full(n_col, rads[-1])
        return np.vstack([pts, ext_p]), np.concatenate([rads, ext_r]), t_vec  # outward flow unit vector


def _smin(a: np.ndarray, b: np.ndarray, k: float = 0.55) -> np.ndarray:
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b * (1.0 - h) + a * h - k * h * (1.0 - h)


def _tube_sdf_chunked(pts: np.ndarray, rads: np.ndarray, gx: np.ndarray, gy: np.ndarray, gz: np.ndarray) -> np.ndarray:
    p_flat = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
    tree = cKDTree(pts)
    dists, idx = tree.query(p_flat, workers=16)
    return (dists - rads[idx]).reshape(gx.shape)


def _ensure_couinaud_masks(cid: str) -> None:
    import subprocess
    need = [
        f"{cid}/segmentations/liver_segment_5.nii.gz",
        f"{cid}/segmentations/liver_segment_6.nii.gz",
        f"{cid}/segmentations/liver_segment_7.nii.gz",
        f"{cid}/segmentations/liver_segment_8.nii.gz",
        f"{cid}/segmentations/pancreas_head.nii.gz",
    ]
    missing = [n for n in need if not (RAW_MSK_DIR / n).exists()]
    if missing:
        for tar_name in ["masks_0929_1160.tar.gz"]:
            tp = RAW_MSK_DIR.parent / tar_name
            if tp.exists():
                subprocess.run(["tar", "-xzf", str(tp), "-C", str(RAW_MSK_DIR), *missing], check=False)


def reconstruct_patient(cid: str, info: dict) -> dict:
    _ensure_couinaud_masks(cid)
    sl = tuple(slice(a, b) for a, b in info["roi_slices"])
    ct = np.asarray(nib.as_closest_canonical(nib.load(str(RAW_IMG_DIR / cid / "ct.nii.gz"))).dataobj, dtype=np.float32)[sl]
    zooms = np.array(info["zooms_mm"], dtype=np.float64)

    def load_m(fn):
        p = RAW_MSK_DIR / cid / "segmentations" / fn
        if not p.exists():
            return np.zeros_like(ct, dtype=bool)
        return np.asarray(nib.as_closest_canonical(nib.load(str(p))).dataobj)[sl] > 0.5

    caa = load_m("celiac_aa.nii.gz")
    ctk = load_m("celiac_trunk.nii.gz")
    pv = load_m("portal_vein_and_splenic_vein.nii.gz")
    aorta = load_m("aorta.nii.gz")
    liver = load_m("liver.nii.gz")
    ls23 = load_m("liver_segment_2.nii.gz") | load_m("liver_segment_3.nii.gz")
    ls58 = (
        load_m("liver_segment_5.nii.gz")
        | load_m("liver_segment_6.nii.gz")
        | load_m("liver_segment_7.nii.gz")
        | load_m("liver_segment_8.nii.gz")
    )
    pan_head = load_m("pancreas_head.nii.gz")

    ctk_x = int(np.median(np.where(ctk)[0]))
    dist_caa = ndi.distance_transform_edt(~caa, sampling=zooms)
    dist_liv = ndi.distance_transform_edt(~liver, sampling=zooms)

    # FWHM arterial threshold to suppress partial-volume inflation & exclude bone/portal/pancreas_head GDA
    fwhm_thr = max(info["lo_hu"], 0.5 * (info["celiac_aa_p90_hu"] + info["liver_median_hu"]))
    search_zone = (dist_caa <= 3.5) | ((dist_liv <= 8.0) & (dist_caa <= 28.0))
    bone_excl = ct > 420.0
    pv_excl = pv & (~caa)
    aorta_excl = ndi.binary_dilation(aorta, iterations=1) & (~ctk)
    pan_excl = pan_head & (~caa)

    cand = (((ct >= fwhm_thr) & search_zone & (~bone_excl) & (~pv_excl) & (~aorta_excl) & (~pan_excl)) | caa | ctk)
    cand[: max(0, ctk_x - 2), :, :] = False
    lbl, _ = label(cand, return_num=True)
    sizes = np.bincount(lbl.ravel())
    sizes[0] = 0
    hep = ndi.binary_closing(lbl == int(np.argmax(sizes)), iterations=1)

    # FWHM lumen for realistic partial-volume-corrected hydraulic radii
    fwhm_lumen = hep & (ct >= fwhm_thr)
    edt_fwhm = ndi.distance_transform_edt(fwhm_lumen, sampling=zooms)
    edt_hep = ndi.distance_transform_edt(hep, sampling=zooms)
    # Use FWHM radius where lumen is >0, fallback gently to 0.78*hep radius where thin
    rad_vol = np.where(edt_fwhm > 0.0, edt_fwhm, 0.78 * edt_hep)

    skel = skeletonize(hep)
    pts_ijk = np.argwhere(skel)
    pts_mm = pts_ijk * zooms[None, :]
    rads_raw = np.clip(rad_vol[skel], 1.00, 2.25)

    idx_map = {tuple(p): i for i, p in enumerate(pts_ijk)}
    n_sk = len(pts_ijk)
    adj: list[list[tuple[int, float]]] = [[] for _ in range(n_sk)]
    for i, (ix, iy, iz) in enumerate(pts_ijk):
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    if dx == 0 and dy == 0 and dz == 0:
                        continue
                    j = idx_map.get((int(ix + dx), int(iy + dy), int(iz + dz)))
                    if j is not None:
                        w = float(np.linalg.norm((pts_ijk[j] - pts_ijk[i]) * zooms))
                        adj[i].append((j, w))

    ctk_cen_mm = np.argwhere(ctk).mean(axis=0) * zooms
    root_idx = int(np.argmin(np.linalg.norm(pts_mm - ctk_cen_mm[None, :], axis=1)))
    dist_from_root, parent = _dijkstra(adj, root_idx)
    deg = np.array([len(a) for a in adj])
    ep_idxs = np.where((deg == 1) & np.isfinite(dist_from_root) & (dist_from_root > 12.0))[0]
    assert len(ep_idxs) >= 2, f"{cid}: fewer than 2 distal endpoints ({len(ep_idxs)})"

    # Couinaud left-lobe (S2/S3) vs right-lobe (S5-S8) centroids in ROI mm
    ls23_cen_mm = np.argwhere(ls23).mean(axis=0) * zooms
    ls58_cen_mm = np.argwhere(ls58).mean(axis=0) * zooms if ls58.any() else (ls23_cen_mm + np.array([50.0, -30.0, 0.0]))

    # Pair endpoints into true (LHA, RHA), rejecting descending GDA branches (z_end < z_apex - 8 mm)
    paths = {int(ep): _trace_path(parent, int(ep)) for ep in ep_idxs}
    best_pair = None
    best_score = -1e9
    for i_a, ep_a in enumerate(ep_idxs):
        pa = paths[int(ep_a)]
        for ep_b in ep_idxs[i_a + 1 :]:
            pb = paths[int(ep_b)]
            k = 0
            while k < len(pa) and k < len(pb) and pa[k] == pb[k]:
                k += 1
            apex_pos = k - 1
            if apex_pos < 3:
                continue
            apex_pt = pts_mm[pa[apex_pos]]
            # Reject deep descending GDA branches dropping > 14 mm below bifurcation apex
            if pts_mm[ep_a][2] < apex_pt[2] - 14.0 or pts_mm[ep_b][2] < apex_pt[2] - 14.0:
                continue
            len_a = dist_from_root[ep_a] - dist_from_root[pa[apex_pos]]
            len_b = dist_from_root[ep_b] - dist_from_root[pb[apex_pos]]
            if len_a < 8.5 or len_b < 8.5:
                continue
            va = pts_mm[ep_a] - apex_pt
            vb = pts_mm[ep_b] - apex_pt
            va_u = va / max(1e-9, np.linalg.norm(va))
            vb_u = vb / max(1e-9, np.linalg.norm(vb))
            ang_deg = math.degrees(math.acos(np.clip(float(np.dot(va_u, vb_u)), -1.0, 1.0)))
            if ang_deg < 20.0 or ang_deg > 160.0:
                continue

            # True LHA vs RHA directional score toward Couinaud S2/S3 vs S5-S8
            u_L_target = ls23_cen_mm - apex_pt; u_L_target /= max(1e-9, np.linalg.norm(u_L_target))
            u_R_target = ls58_cen_mm - apex_pt; u_R_target /= max(1e-9, np.linalg.norm(u_R_target))
            # Score of (a=LHA, b=RHA) vs (b=LHA, a=RHA)
            sc_ab = float(np.dot(va_u, u_L_target) + np.dot(vb_u, u_R_target))
            sc_ba = float(np.dot(vb_u, u_L_target) + np.dot(va_u, u_R_target))
            if sc_ab >= sc_ba:
                lha_ep, rha_ep, align_sc = int(ep_a), int(ep_b), sc_ab
            else:
                lha_ep, rha_ep, align_sc = int(ep_b), int(ep_a), sc_ba

            # Reward realistic bifurcation inside/near hilum + strong S2/S3 vs S5-S8 alignment
            score = 18.0 * align_sc + min(len_a, len_b) + 0.25 * (len_a + len_b) + 0.15 * ang_deg
            if score > best_score:
                best_score = score
                best_pair = (pa[: apex_pos + 1], lha_ep, rha_ep, apex_pos)

    assert best_pair is not None, f"{cid}: failed to find valid non-GDA LHA/RHA bifurcation"
    trunk_nodes, lha_ep, rha_ep, apex_pos = best_pair
    lha_nodes = paths[lha_ep][apex_pos:]
    rha_nodes = paths[rha_ep][apex_pos:]

    # Trim perihilar domain cleanly: PHA inlet <= 20 mm, LHA/RHA outlets <= 26 mm
    p_in_raw, r_in_raw = _trim_arc(pts_mm[trunk_nodes], rads_raw[trunk_nodes], max_len_mm=20.0, from_end=True)
    p_L_raw, r_L_raw = _trim_arc(pts_mm[lha_nodes], rads_raw[lha_nodes], max_len_mm=26.0, from_end=False)
    p_R_raw, r_R_raw = _trim_arc(pts_mm[rha_nodes], rads_raw[rha_nodes], max_len_mm=26.0, from_end=False)

    p_in, r_in, s_in = _resample_spline(p_in_raw, r_in_raw, n_out=110, smooth_s=1.0)
    p_L, r_L, s_L = _resample_spline(p_L_raw, r_L_raw, n_out=140, smooth_s=1.0)
    p_R, r_R, s_R = _resample_spline(p_R_raw, r_R_raw, n_out=140, smooth_s=1.0)

    apex_mm = p_in[-1].copy()
    p_L[0] = apex_mm
    p_R[0] = apex_mm

    idx_L_t = int(np.searchsorted(s_L, min(6.0, s_L[-1] * 0.5)))
    idx_R_t = int(np.searchsorted(s_R, min(6.0, s_R[-1] * 0.5)))
    t_L0 = p_L[idx_L_t] - p_L[0]; t_L0 /= max(1e-9, np.linalg.norm(t_L0))
    t_R0 = p_R[idx_R_t] - p_R[0]; t_R0 /= max(1e-9, np.linalg.norm(t_R0))
    bif_angle_deg = math.degrees(math.acos(np.clip(float(np.dot(t_L0, t_R0)), -1.0, 1.0)))

    D_PHA_mm = float(2.0 * np.median(r_in))
    D_LHA_mm = float(2.0 * np.median(r_L))
    D_RHA_mm = float(2.0 * np.median(r_R))
    tort_PHA = float(s_in[-1] / max(1e-6, np.linalg.norm(p_in[-1] - p_in[0])))
    tort_LHA = float(s_L[-1] / max(1e-6, np.linalg.norm(p_L[-1] - p_L[0])))
    tort_RHA = float(s_R[-1] / max(1e-6, np.linalg.norm(p_R[-1] - p_R[0])))

    p_in_c, r_in_c, n_in_flow = _append_collar(p_in, r_in, at_start=True, collar_len=3.5, n_col=18)
    p_L_c, r_L_c, n_L_flow = _append_collar(p_L, r_L, at_start=False, collar_len=3.5, n_col=18)
    p_R_c, r_R_c, n_R_flow = _append_collar(p_R, r_R, at_start=False, collar_len=3.5, n_col=18)

    s_L_c = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p_L_c, axis=0), axis=1))])
    s0_throat = min(max(3.8, 2.3 * D_LHA_mm), s_L[-1] * 0.52)
    half_span = 3.0
    u_th = (s_L_c - s0_throat) / half_span
    pinch = np.where(np.abs(u_th) < 1.0, 0.5 * (1.0 + np.cos(math.pi * u_th)), 0.0)
    r_L_S50 = r_L_c * np.sqrt(1.0 - 0.50 * pinch)

    idx_min = int(np.argmin(r_L_S50 / r_L_c))
    area_ratio_pct = float((r_L_S50[idx_min] / r_L_c[idx_min]) ** 2 * 100.0)
    assert 49.0 <= area_ratio_pct <= 51.0, f"{cid}: area ratio {area_ratio_pct:.2f}% outside 50±1%"

    # Shift coordinates so apex = (0, 0, 0)
    p_in_c = p_in_c - apex_mm
    p_L_c = p_L_c - apex_mm
    p_R_c = p_R_c - apex_mm
    ls23_rel = (np.argwhere(ls23)[::15] * zooms - apex_mm)
    ls58_rel = (np.argwhere(ls58)[::25] * zooms - apex_mm) if ls58.any() else np.empty((0, 3))

    all_pts = np.vstack([p_in_c, p_L_c, p_R_c])
    pad_mm = 3.5
    bmin = all_pts.min(axis=0) - pad_mm
    bmax = all_pts.max(axis=0) + pad_mm
    dx_qc = 0.16
    xs = np.arange(bmin[0], bmax[0] + dx_qc, dx_qc)
    ys = np.arange(bmin[1], bmax[1] + dx_qc, dx_qc)
    zs = np.arange(bmin[2], bmax[2] + dx_qc, dx_qc)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")

    sdf_in = _tube_sdf_chunked(p_in_c, r_in_c, gx, gy, gz)
    sdf_R = _tube_sdf_chunked(p_R_c, r_R_c, gx, gy, gz)
    sdf_L_nat = _tube_sdf_chunked(p_L_c, r_L_c, gx, gy, gz)
    sdf_L_s50 = _tube_sdf_chunked(p_L_c, r_L_S50, gx, gy, gz)

    sdf_nat = _smin(sdf_in, _smin(sdf_L_nat, sdf_R, k=0.55), k=0.55)
    sdf_s50 = _smin(sdf_in, _smin(sdf_L_s50, sdf_R, k=0.55), k=0.55)

    for tag, sdf_arr in [("native", sdf_nat), ("S50", sdf_s50)]:
        verts, faces, _, _ = marching_cubes(sdf_arr, level=0.0, spacing=(dx_qc, dx_qc, dx_qc))
        verts += np.array([xs[0], ys[0], zs[0]])
        tm = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
        trimesh.smoothing.filter_taubin(tm, lamb=0.5, nu=-0.53, iterations=8)
        tm.export(str(OUT_DIR / f"{cid}_{tag}.stl"))

    np.savez_compressed(
        OUT_DIR / f"{cid}_tree.npz",
        p_in=p_in_c, r_in=r_in_c, n_in_flow=n_in_flow,
        p_L=p_L_c, r_L_nat=r_L_c, r_L_S50=r_L_S50, n_L_flow=n_L_flow,
        p_R=p_R_c, r_R=r_R_c, n_R_flow=n_R_flow,
        s0_throat=np.array([s0_throat]),
        throat_pos_mm=p_L_c[idx_min],
    )

    fig = plt.figure(figsize=(12.8, 4.3))
    ax1 = fig.add_subplot(131, projection="3d")
    ax1.plot(p_in_c[:, 0], p_in_c[:, 1], p_in_c[:, 2], "k-", lw=2.2, label="PHA/CHA")
    ax1.plot(p_L_c[:, 0], p_L_c[:, 1], p_L_c[:, 2], color="#7B1113", lw=2.2, label="LHA (S=0.50)")
    ax1.plot(p_R_c[:, 0], p_R_c[:, 1], p_R_c[:, 2], color="#4D4D4D", lw=2.2, label="RHA")
    tp = p_L_c[idx_min]
    ax1.scatter([tp[0]], [tp[1]], [tp[2]], c="#D62728", s=55, zorder=10, label="50% throat")
    ax1.set_title(f"{cid} 3D Centerlines (θ={bif_angle_deg:.1f}°)", fontsize=9.5)
    ax1.legend(fontsize=7.5, loc="best")

    ax2 = fig.add_subplot(132)
    if len(ls23_rel) > 0:
        ax2.scatter(ls23_rel[:, 0], ls23_rel[:, 1], s=1.0, c="#4C72B0", alpha=0.18, label="Left lobe (S2/S3)")
    if len(ls58_rel) > 0:
        ax2.scatter(ls58_rel[:, 0], ls58_rel[:, 1], s=1.0, c="#999999", alpha=0.14, label="Right lobe (S5-S8)")
    tm_s50 = trimesh.load(str(OUT_DIR / f"{cid}_S50.stl"))
    v = tm_s50.vertices
    ax2.scatter(v[::3, 0], v[::3, 1], c="#7B1113", s=1.2, alpha=0.55)
    ax2.scatter([tp[0]], [tp[1]], c="black", marker="x", s=70, lw=2, label="50% LHA throat")
    ax2.set_xlim(bmin[0] - 10, bmax[0] + 15)
    ax2.set_ylim(bmin[1] - 10, bmax[1] + 15)
    ax2.set_aspect("equal")
    ax2.set_title("Axial S2/S3 vs S5-S8 & S=0.50 surface", fontsize=9.5)
    ax2.set_xlabel("x (mm)")
    ax2.set_ylabel("y (mm)")
    ax2.legend(fontsize=7.0, loc="best")

    ax3 = fig.add_subplot(133)
    ax3.plot(s_L_c, 2.0 * r_L_c, "--", color="#666666", lw=1.4, label="Native LHA D(s)")
    ax3.plot(s_L_c, 2.0 * r_L_S50, "-", color="#7B1113", lw=2.0, label="Compressed S=0.50 D(s)")
    ax3.axvline(s0_throat, color="k", ls=":", lw=1.0)
    ax3.set_title(f"LHA FWHM Profile (Amin/A0={area_ratio_pct:.1f}%)", fontsize=9.5)
    ax3.set_xlabel("Arc length from apex (mm)")
    ax3.set_ylabel("Diameter (mm)")
    ax3.legend(fontsize=7.5)

    plt.tight_layout()
    qc_mesh = OUT_DIR / f"qc_mesh_{cid}.png"
    plt.savefig(qc_mesh, dpi=150)
    plt.close(fig)

    geom = {
        "cid": cid,
        "zooms_mm": info["zooms_mm"],
        "aorta_median_hu": info["aorta_median_hu"],
        "celiac_aa_median_hu": info["celiac_aa_median_hu"],
        "liver_lesion_vox": info["liver_lesion_vox"],
        "D_PHA_mm": round(D_PHA_mm, 3),
        "D_LHA_mm": round(D_LHA_mm, 3),
        "D_RHA_mm": round(D_RHA_mm, 3),
        "bifurcation_angle_deg": round(bif_angle_deg, 1),
        "tortuosity_PHA": round(tort_PHA, 3),
        "tortuosity_LHA": round(tort_LHA, 3),
        "tortuosity_RHA": round(tort_RHA, 3),
        "L_PHA_mm": round(float(s_in[-1]), 1),
        "L_LHA_mm": round(float(s_L[-1]), 1),
        "L_RHA_mm": round(float(s_R[-1]), 1),
        "throat_arc_mm": round(float(s0_throat), 2),
        "A_min_over_A0_pct": round(area_ratio_pct, 2),
        "qc_mesh_png": str(qc_mesh),
    }
    print(json.dumps(geom, ensure_ascii=False))
    return geom


def main() -> None:
    summary = {d["cid"]: d for d in json.loads(SUMMARY_JSON.read_text())}
    cids = sys.argv[1:] if len(sys.argv) > 1 else [c for c, d in summary.items() if d.get("aorta_median_hu", 0) >= 180]
    geoms = [reconstruct_patient(cid, summary[cid]) for cid in cids]
    out_json = OUT_DIR / "patient_geometries.json"
    out_json.write_text(json.dumps(geoms, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {len(geoms)} patient geometries to {out_json}")


if __name__ == "__main__":
    main()
