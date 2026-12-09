#!/usr/bin/env python3
"""Step 4: Dual-GPU Coupled 3D-0D Pulsatile CFD on Real Patient-Specific CTA Hepatic Arterial Trees.

Reuses the exact frozen Hermite-Regularized D3Q19 GPU-LBM kernels, blood properties,
aortic pulse waveform, and Implicit-Robin 0D Windkessel/HABR circuit from ref_cfd_3d0d/.
"""
from __future__ import annotations

import importlib.util
import json
import math
import multiprocessing as mp
import pathlib
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import cupy as cp

BASE_DIR = pathlib.Path("/home/lemonr/lft_aicu/patient_specific_cta_cfd")
REF_DIR = BASE_DIR / "ref_cfd_3d0d"

RHO_PHYS = 1060.0
MU_PHYS_REF = 3.5e-3
MMHG_TO_PA = 133.322368


def _load_mod(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _smin(a: np.ndarray, b: np.ndarray, k: float = 0.55) -> np.ndarray:
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b * (1.0 - h) + a * h - k * h * (1.0 - h)


def _ortho_basis(axis_vec: np.ndarray):
    a = np.asarray(axis_vec, dtype=np.float64)
    a = a / max(1e-9, np.linalg.norm(a))
    ref = np.array([0.0, 0.0, 1.0]) if abs(a[2]) < 0.85 else np.array([1.0, 0.0, 0.0])
    n1 = np.cross(a, ref)
    n1 /= max(1e-9, np.linalg.norm(n1))
    n2 = np.cross(a, n1)
    n2 /= max(1e-9, np.linalg.norm(n2))
    return a, n1, n2


def make_sdf_evaluator(tree_npz: pathlib.Path):
    d = np.load(tree_npz)
    p_in, r_in = d["p_in"], d["r_in"]
    p_L, r_L = d["p_L"], d["r_L_S50"]
    p_R, r_R = d["p_R"], d["r_R"]
    t_in = cKDTree(p_in)
    t_L = cKDTree(p_L)
    t_R = cKDTree(p_R)

    def eval_sdf(pts: np.ndarray) -> np.ndarray:
        di, ii = t_in.query(pts, workers=16)
        dl, il = t_L.query(pts, workers=16)
        dr, ir = t_R.query(pts, workers=16)
        return _smin(di - r_in[ii], _smin(dl - r_L[il], dr - r_R[ir], k=0.55), k=0.55)

    meta = {
        "p_in": p_in, "r_in": r_in, "n_in": d["n_in_flow"] / np.linalg.norm(d["n_in_flow"]),
        "p_L": p_L, "r_L": r_L, "n_L": d["n_L_flow"] / np.linalg.norm(d["n_L_flow"]),
        "p_R": p_R, "r_R": r_R, "n_R": d["n_R_flow"] / np.linalg.norm(d["n_R_flow"]),
        "throat_pos_mm": d["throat_pos_mm"],
        "r_throat_min": float(r_L.min()),
    }
    return eval_sdf, meta


def build_patient_mesh(cid: str, dx_mm: float = 0.115) -> tuple[dict, callable]:
    bmk = _load_mod("bmk", REF_DIR / "02_lbm_3d_gpu_benchmarks.py")
    CX, CY, CZ = bmk.CX, bmk.CY, bmk.CZ

    eval_sdf, meta = make_sdf_evaluator(BASE_DIR / f"{cid}_tree.npz")
    all_pts = np.vstack([meta["p_in"], meta["p_L"], meta["p_R"]])
    max_r = float(max(meta["r_in"].max(), meta["r_L"].max(), meta["r_R"].max()))
    pad = max_r + 4.0 * dx_mm
    bmin = all_pts.min(axis=0) - pad
    bmax = all_pts.max(axis=0) + pad

    x0, y0, z0 = float(bmin[0]), float(bmin[1]), float(bmin[2])
    nx = int(math.ceil((bmax[0] - bmin[0]) / dx_mm)) + 2
    ny = int(math.ceil((bmax[1] - bmin[1]) / dx_mm)) + 2
    nz = int(math.ceil((bmax[2] - bmin[2]) / dx_mm)) + 2

    xs = x0 + np.arange(nx, dtype=np.float64) * dx_mm
    ys = y0 + np.arange(ny, dtype=np.float64) * dx_mm
    zs = z0 + np.arange(nz, dtype=np.float64) * dx_mm

    fluid_mask = np.zeros((nx, ny, nz), dtype=bool)
    xg, yg = np.meshgrid(xs, ys, indexing="ij")
    for k in range(nz):
        pts_k = np.column_stack([xg.ravel(), yg.ravel(), np.full(xg.size, zs[k])])
        fluid_mask[:, :, k] = (eval_sdf(pts_k) < 0.0).reshape(nx, ny)

    # Clip strictly past the 3 planar open caps so collar ends are flat planes!
    c_in, n_in = meta["p_in"][0], meta["n_in"]
    c_L, n_L = meta["p_L"][-1], meta["n_L"]
    c_R, n_R = meta["p_R"][-1], meta["n_R"]

    coords_raw = np.argwhere(fluid_mask).astype(np.int32)
    xyz_raw = np.column_stack([
        x0 + coords_raw[:, 0] * dx_mm,
        y0 + coords_raw[:, 1] * dx_mm,
        z0 + coords_raw[:, 2] * dx_mm,
    ])
    # Trim collar overshoot past cap planes (within 2.2 * max_r of each cap center)
    d_in_c = np.linalg.norm(xyz_raw - c_in, axis=1)
    d_L_c = np.linalg.norm(xyz_raw - c_L, axis=1)
    d_R_c = np.linalg.norm(xyz_raw - c_R, axis=1)
    cut_in = (np.dot(xyz_raw - c_in, n_in) < 0.0) & (d_in_c < 2.2 * meta["r_in"][0])
    cut_L = (np.dot(xyz_raw - c_L, n_L) > 0.0) & (d_L_c < 2.2 * meta["r_L"][-1])
    cut_R = (np.dot(xyz_raw - c_R, n_R) > 0.0) & (d_R_c < 2.2 * meta["r_R"][-1])
    keep = ~(cut_in | cut_L | cut_R)

    coords = coords_raw[keep]
    fluid_mask[:] = False
    fluid_mask[coords[:, 0], coords[:, 1], coords[:, 2]] = True

    n_act = len(coords)
    id_grid = np.full((nx, ny, nz), -1, dtype=np.int32)
    id_grid[fluid_mask] = np.arange(n_act, dtype=np.int32)

    cx_mm = x0 + coords[:, 0] * dx_mm
    cy_mm = y0 + coords[:, 1] * dx_mm
    cz_mm = z0 + coords[:, 2] * dx_mm
    xyz_act = np.column_stack([cx_mm, cy_mm, cz_mm])

    nbr = np.full((19, n_act), -1, dtype=np.int32)
    q_wall = np.full((19, n_act), 0.5, dtype=np.float32)
    ix, iy, iz = coords[:, 0], coords[:, 1], coords[:, 2]
    is_cap1 = np.zeros(n_act, dtype=bool)
    is_cap2 = np.zeros(n_act, dtype=bool)
    is_cap3 = np.zeros(n_act, dtype=bool)

    d_in_act = np.linalg.norm(xyz_act - c_in, axis=1)
    d_L_act = np.linalg.norm(xyz_act - c_L, axis=1)
    d_R_act = np.linalg.norm(xyz_act - c_R, axis=1)

    for q in range(19):
        nx_q = ix + CX[q]; ny_q = iy + CY[q]; nz_q = iz + CZ[q]
        in_box = (nx_q >= 0) & (nx_q < nx) & (ny_q >= 0) & (ny_q < ny) & (nz_q >= 0) & (nz_q < nz)
        nbr_q = np.full(n_act, -2, dtype=np.int32)
        valid = np.where(in_box)[0]
        nbr_q[valid] = id_grid[nx_q[valid], ny_q[valid], nz_q[valid]]

        if q > 0:
            miss = np.where(nbr_q == -1)[0]
            if len(miss) > 0:
                p1 = np.column_stack([x0 + nx_q[miss] * dx_mm, y0 + ny_q[miss] * dx_mm, z0 + nz_q[miss] * dx_mm])
                p0 = xyz_act[miss]
                ex_in = (np.dot(p1 - c_in, n_in) < 0.0) & (np.dot(p0 - c_in, n_in) < 1.8 * dx_mm) & (d_in_act[miss] < 2.0 * meta["r_in"][0])
                ex_L = (np.dot(p1 - c_L, n_L) > 0.0) & (np.dot(p0 - c_L, n_L) > -1.8 * dx_mm) & (d_L_act[miss] < 2.0 * meta["r_L"][-1])
                ex_R = (np.dot(p1 - c_R, n_R) > 0.0) & (np.dot(p0 - c_R, n_R) > -1.8 * dx_mm) & (d_R_act[miss] < 2.0 * meta["r_R"][-1])
                nbr_q[miss[ex_in | ex_L | ex_R]] = -2
                is_cap1[miss[ex_in]] = True
                is_cap2[miss[ex_L]] = True
                is_cap3[miss[ex_R]] = True

        nbr[q] = nbr_q
        widx = np.where(nbr_q == -1)[0]
        if len(widx) > 0:
            p0 = xyz_act[widx]
            dvec = np.array([CX[q], CY[q], CZ[q]], dtype=np.float64) * dx_mm
            lo = np.zeros(len(widx), dtype=np.float64)
            hi = np.ones(len(widx), dtype=np.float64)
            for _ in range(10):
                mid = 0.5 * (lo + hi)
                pm = eval_sdf(p0 + mid[:, None] * dvec[None, :])
                lo = np.where(pm < 0.0, mid, lo)
                hi = np.where(pm >= 0.0, mid, hi)
            q_wall[q, widx] = np.clip(0.5 * (lo + hi), 1e-4, 1.0).astype(np.float32)

    node_type = np.zeros(n_act, dtype=np.int32)
    node_type[is_cap1] = 1
    node_type[is_cap2] = 2
    node_type[is_cap3] = 3
    q_wall[:, node_type > 0] = 0.5

    cap_inner = np.arange(n_act, dtype=np.int32)
    inward_dirs = {1: n_in, 2: -n_L, 3: -n_R}
    offsets = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1) if (dx, dy, dz) != (0, 0, 0)]
    for nt_val, u_inw in inward_dirs.items():
        # Sort 26-offsets by alignment with inward normal
        sorted_off = sorted(offsets, key=lambda o: float(np.dot(np.array(o) / np.linalg.norm(o), u_inw)), reverse=True)
        for i_node in np.where(node_type == nt_val)[0]:
            x0i, y0i, z0i = int(ix[i_node]), int(iy[i_node]), int(iz[i_node])
            chosen = i_node
            for dx_s, dy_s, dz_s in sorted_off:
                nx_s, ny_s, nz_s = x0i + dx_s, y0i + dy_s, z0i + dz_s
                if 0 <= nx_s < nx and 0 <= ny_s < ny and 0 <= nz_s < nz:
                    cand = int(id_grid[nx_s, ny_s, nz_s])
                    if cand >= 0 and node_type[cand] == 0:
                        chosen = cand
                        break
            cap_inner[i_node] = chosen

    mesh = dict(
        nx=nx, ny=ny, nz=nz, x0=x0, y0=y0, z0=z0, dx_mm=dx_mm,
        coords=coords, cx_mm=cx_mm, cy_mm=cy_mm, cz_mm=cz_mm,
        id_grid=id_grid, nbr=nbr, q_wall=q_wall,
        node_type=node_type, cap_inner=cap_inner, n_act=n_act,
        meta=meta,
    )
    return mesh, eval_sdf


def make_cross_section_sampler_pts(mesh, origin_mm, axis_vec, r_max_mm, nr=32, nth=56):
    cfd = _load_mod("cfd", REF_DIR / "03_run_3d0d_bifurcation_cfd.py")
    a, n1, n2 = _ortho_basis(axis_vec)
    return cfd.make_cross_section_sampler(mesh, origin_mm, a, n1, n2, r_max_mm, nr=nr, nth=nth)


def build_wall_probes_sdf(mesh, eval_sdf):
    # Wall fluid nodes (have >=1 solid link nbr == -1 and interior node_type == 0)
    has_wall = (mesh["node_type"] == 0) & np.any(mesh["nbr"] == -1, axis=0)
    w_idx = np.where(has_wall)[0].astype(np.int32)
    wx = mesh["cx_mm"][w_idx]; wy = mesh["cy_mm"][w_idx]; wz = mesh["cz_mm"][w_idx]
    pts = np.column_stack([wx, wy, wz])
    sdf_w = eval_sdf(pts)
    h_mm = np.clip(-sdf_w, 0.15 * mesh["dx_mm"], 1.15 * mesh["dx_mm"])
    eps = 0.25 * mesh["dx_mm"]
    gx = (eval_sdf(pts + [eps, 0, 0]) - eval_sdf(pts - [eps, 0, 0])) / (2.0 * eps)
    gy = (eval_sdf(pts + [0, eps, 0]) - eval_sdf(pts - [0, eps, 0])) / (2.0 * eps)
    gz = (eval_sdf(pts + [0, 0, eps]) - eval_sdf(pts - [0, 0, eps])) / (2.0 * eps)
    gnorm = np.sqrt(gx**2 + gy**2 + gz**2) + 1e-12
    nx_w, ny_w, nz_w = gx / gnorm, gy / gnorm, gz / gnorm
    dn = 1.0 * mesh["dx_mm"]
    p_in = np.column_stack([wx - dn * nx_w, wy - dn * ny_w, wz - dn * nz_w])

    dx_mm = mesh["dx_mm"]
    fx = (p_in[:, 0] - mesh["x0"]) / dx_mm; fy = (p_in[:, 1] - mesh["y0"]) / dx_mm; fz = (p_in[:, 2] - mesh["z0"]) / dx_mm
    ix0 = np.clip(np.floor(fx).astype(np.int32), 0, mesh["nx"] - 2)
    iy0 = np.clip(np.floor(fy).astype(np.int32), 0, mesh["ny"] - 2)
    iz0 = np.clip(np.floor(fz).astype(np.int32), 0, mesh["nz"] - 2)
    tx = np.clip(fx - ix0, 0.0, 1.0); ty = np.clip(fy - iy0, 0.0, 1.0); tz = np.clip(fz - iz0, 0.0, 1.0)
    id_grid = mesh["id_grid"]
    c_idx = np.empty((len(w_idx), 8), dtype=np.int32)
    c_wt = np.empty((len(w_idx), 8), dtype=np.float64)
    kk = 0
    for ox, wx_f in ((0, 1.0 - tx), (1, tx)):
        for oy, wy_f in ((0, 1.0 - ty), (1, ty)):
            for oz, wz_f in ((0, 1.0 - tz), (1, tz)):
                cid = id_grid[ix0 + ox, iy0 + oy, iz0 + oz]
                valid = cid >= 0
                c_idx[:, kk] = np.where(valid, cid, 0)
                c_wt[:, kk] = np.where(valid, wx_f * wy_f * wz_f, 0.0)
                kk += 1
    wsum = c_wt.sum(axis=1, keepdims=True)
    ok = wsum[:, 0] > 0.1
    c_wt = np.where(ok[:, None], c_wt / np.maximum(1e-12, wsum), 0.0)
    return dict(w_idx=w_idx, wx_mm=wx, wy_mm=wy, wz_mm=wz, nx_w=nx_w, ny_w=ny_w, nz_w=nz_w, h_mm=h_mm, c_idx=c_idx, c_wt=c_wt, dn_mm=dn, ok=ok)


def compute_wall_shear_pa_patient(probes, ux_lu, uy_lu, uz_lu, u_scale, dx_mm, mu_phys=MU_PHYS_REF):
    w_idx = probes["w_idx"]
    u1x = ux_lu[w_idx] * u_scale
    u1y = uy_lu[w_idx] * u_scale
    u1z = uz_lu[w_idx] * u_scale
    ci, cw = probes["c_idx"], probes["c_wt"]
    u2x = np.sum(ux_lu[ci] * cw, axis=1) * u_scale
    u2y = np.sum(uy_lu[ci] * cw, axis=1) * u_scale
    u2z = np.sum(uz_lu[ci] * cw, axis=1) * u_scale
    nx_w, ny_w, nz_w = probes["nx_w"], probes["ny_w"], probes["nz_w"]
    d1 = u1x * nx_w + u1y * ny_w + u1z * nz_w
    t1x, t1y, t1z = u1x - d1 * nx_w, u1y - d1 * ny_w, u1z - d1 * nz_w
    d2 = u2x * nx_w + u2y * ny_w + u2z * nz_w
    t2x, t2y, t2z = u2x - d2 * nx_w, u2y - d2 * ny_w, u2z - d2 * nz_w
    h1 = probes["h_mm"] * 1e-3
    dh = dx_mm * 1e-3
    h2 = h1 + dh
    c1 = h2 / (h1 * dh)
    c2 = h1 / (h2 * dh)
    return mu_phys * (c1 * t1x - c2 * t2x), mu_phys * (c1 * t1y - c2 * t2y), mu_phys * (c1 * t1z - c2 * t2z)


def run_patient_case(cfg: dict, gpu_id: int = 0) -> dict:
    cp.cuda.Device(gpu_id).use()
    cfd = _load_mod("cfd", REF_DIR / "03_run_3d0d_bifurcation_cfd.py")
    bmk = _load_mod("bmk", REF_DIR / "02_lbm_3d_gpu_benchmarks.py")
    K_COL, K_STR, K_MAC = bmk._K_COLLIDE, bmk._K_STREAM, bmk._K_MACRO

    cid = cfg["cid"]
    state_id = cfg["state_id"]
    dx_mm = cfg["dx_mm"]
    nu_lu = cfg["nu_lu"]

    mesh, eval_sdf = build_patient_mesh(cid, dx_mm=dx_mm)
    meta = mesh["meta"]
    probes = build_wall_probes_sdf(mesh, eval_sdf)

    dx_m = dx_mm * 1e-3
    nu_phys = MU_PHYS_REF / RHO_PHYS
    dt_s = nu_lu * (dx_m ** 2) / nu_phys
    u_scale = dx_m / dt_s
    p_scale_mmHg = (RHO_PHYS * (u_scale ** 2)) / MMHG_TO_PA

    T_beat = 60.0 / 78.0
    n_steps_beat = int(round(T_beat / dt_s))
    n_phases = 24
    sample_steps = np.linspace(0, n_steps_beat, n_phases, endpoint=False).astype(int)

    tau_p = 0.5 + 3.0 * nu_lu
    omega_p = 1.0 / tau_p
    omega_m = 1.0

    n_act = mesh["n_act"]
    threads = 256
    blocks = (n_act + threads - 1) // threads
    f_a = cp.asarray(np.broadcast_to(bmk.W[:, None], (19, n_act)).copy())
    f_b = cp.empty_like(f_a)
    f_col = cp.empty_like(f_a)
    d_nbr = cp.asarray(mesh["nbr"])
    d_qw = cp.asarray(mesh["q_wall"])
    d_nt = cp.asarray(mesh["node_type"])
    d_ci = cp.asarray(mesh["cap_inner"])
    d_rho, d_ux, d_uy, d_uz = [cp.empty(n_act, dtype=cp.float64) for _ in range(4)]

    # Cross-section flux samplers ~2.6 mm inside each collar
    n_in, n_L, n_R = meta["n_in"], meta["n_L"], meta["n_R"]
    p_in_samp = meta["p_in"][0] + 2.6 * n_in
    p_L_samp = meta["p_L"][-1] - 2.6 * n_L
    p_R_samp = meta["p_R"][-1] - 2.6 * n_R
    samp_in = make_cross_section_sampler_pts(mesh, p_in_samp, n_in, 1.25 * meta["r_in"][0])
    samp_L = make_cross_section_sampler_pts(mesh, p_L_samp, n_L, 1.25 * meta["r_L"][-1])
    samp_R = make_cross_section_sampler_pts(mesh, p_R_samp, n_R, 1.25 * meta["r_R"][-1])

    # Pre-index GPU 1-dx slab nodes aligned with each cap normal
    xyz_act = np.column_stack([mesh["cx_mm"], mesh["cy_mm"], mesh["cz_mm"]])
    nt0 = mesh["node_type"] == 0
    idx_in_sl = cp.asarray(np.where(nt0 & (np.abs(np.dot(xyz_act - p_in_samp, n_in)) <= 0.5 * dx_mm) & (np.linalg.norm(xyz_act - p_in_samp, axis=1) < 1.5 * meta["r_in"][0]))[0].astype(np.int32))
    idx_L_sl = cp.asarray(np.where(nt0 & (np.abs(np.dot(xyz_act - p_L_samp, n_L)) <= 0.5 * dx_mm) & (np.linalg.norm(xyz_act - p_L_samp, axis=1) < 1.5 * meta["r_L"][-1]))[0].astype(np.int32))
    idx_R_sl = cp.asarray(np.where(nt0 & (np.abs(np.dot(xyz_act - p_R_samp, n_R)) <= 0.5 * dx_mm) & (np.linalg.norm(xyz_act - p_R_samp, axis=1) < 1.5 * meta["r_R"][-1]))[0].astype(np.int32))
    slab_fac_mL_s = (dx_m ** 2) * 1e6 * u_scale

    MAP_mean = cfg["MAP_mean"]
    P_pha_mean = cfg["P_pha_mean"]
    P_sL_mean = cfg["P_sL_mean"]
    P_sR_mean = cfg["P_sR_mean"]
    R_aL_eff = cfg["R_aL_eff"]
    R_aR_eff = cfg["R_aR_eff"]
    R_cha = cfg["R_cha"]
    Q_L_0d_s = cfg["Q_L_0d_mL_s"]
    Q_R_0d_s = cfg["Q_R_0d_mL_s"]

    R_dL, R_dR = R_aL_eff, R_aR_eff
    C_L, C_R = 0.025 / R_dL, 0.025 / R_dR
    R3d_L_est = max(2.5, (P_pha_mean - (P_sL_mean + R_aL_eff * Q_L_0d_s)) / max(0.2, Q_L_0d_s))
    R3d_R_est = max(1.2, (P_pha_mean - (P_sR_mean + R_aR_eff * Q_R_0d_s)) / max(0.2, Q_R_0d_s))

    def p_ao_at(t_s):
        ph = (t_s / T_beat) % 1.0
        sh = 0.62 * math.sin(2*math.pi*ph - 0.35) + 0.32 * math.sin(4*math.pi*ph - 1.10) + 0.12 * math.sin(6*math.pi*ph - 1.8)
        return MAP_mean + 0.18 * MAP_mean * sh

    P_cL = P_sL_mean + R_dL * Q_L_0d_s
    P_cR = P_sR_mean + R_dR * Q_R_0d_s
    P_in_cur = P_pha_mean
    P_L_cur = P_sL_mean + R_aL_eff * Q_L_0d_s
    P_R_cur = P_sR_mean + R_aR_eff * Q_R_0d_s

    t0 = time.time()
    coup_stride = 128
    dt_c = coup_stride * dt_s

    def _upload_rc(pin, pl, pr, ramp=1.0):
        pref = 0.5 * (pin + 0.5 * (pl + pr))
        return cp.asarray(np.array([
            1.0,
            1.0 + ramp * 3.0 * (pin - pref) / p_scale_mmHg,
            1.0 + ramp * 3.0 * (pl - pref) / p_scale_mmHg,
            1.0 + ramp * 3.0 * (pr - pref) / p_scale_mmHg,
        ], dtype=np.float64))

    rc_cur = _upload_rc(P_in_cur, P_L_cur, P_R_cur, ramp=0.0)
    for stp in range(1, 3001):
        if stp <= 1500:
            rc_cur = _upload_rc(P_in_cur, P_L_cur, P_R_cur, ramp=stp / 1500.0)
        K_COL((blocks,), (threads,), (f_a, f_col, d_nt, d_ci, rc_cur, omega_p, omega_m, 0.0, 0.0, 0.0, n_act))
        K_STR((blocks,), (threads,), (f_col, f_b, d_nbr, d_qw, n_act))
        f_a, f_b = f_b, f_a

    def _gpu_slab_flux(idx_sl, n_vec):
        return float(cp.sum(n_vec[0] * d_ux[idx_sl] + n_vec[1] * d_uy[idx_sl] + n_vec[2] * d_uz[idx_sl])) * slab_fac_mL_s

    K_MAC((blocks,), (threads,), (f_a, d_rho, d_ux, d_uy, d_uz, 0.0, 0.0, 0.0, n_act))
    Q_in_raw = _gpu_slab_flux(idx_in_sl, n_in)
    Q_L_raw = _gpu_slab_flux(idx_L_sl, n_L)
    Q_R_raw = _gpu_slab_flux(idx_R_sl, n_R)
    rho_c = cp.asnumpy(d_rho); ux_c = cp.asnumpy(d_ux); uy_c = cp.asnumpy(d_uy); uz_c = cp.asnumpy(d_uz)
    mi0 = cfd.eval_plane_flux_and_pressure(mesh, samp_in, rho_c, ux_c, uy_c, uz_c, u_scale, p_scale_mmHg)
    ml0 = cfd.eval_plane_flux_and_pressure(mesh, samp_L, rho_c, ux_c, uy_c, uz_c, u_scale, p_scale_mmHg)
    mr0 = cfd.eval_plane_flux_and_pressure(mesh, samp_R, rho_c, ux_c, uy_c, uz_c, u_scale, p_scale_mmHg)
    c_in = (mi0["Q_mL_min"] / 60.0) / max(1e-6, Q_in_raw)
    c_L = (ml0["Q_mL_min"] / 60.0) / max(1e-6, Q_L_raw)
    c_R = (mr0["Q_mL_min"] / 60.0) / max(1e-6, Q_R_raw)

    den_L = (C_L / dt_c) + (1.0 / R_dL) + (1.0 / R3d_L_est)
    den_R = (C_R / dt_c) + (1.0 / R_dR) + (1.0 / R3d_R_est)
    alpha_f = dt_c / (0.008 + dt_c)
    for stp in range(3001, 14001):
        if stp % coup_stride == 0:
            K_MAC((blocks,), (threads,), (f_a, d_rho, d_ux, d_uy, d_uz, 0.0, 0.0, 0.0, n_act))
            Q_in_s = _gpu_slab_flux(idx_in_sl, n_in) * c_in
            Q_L_s = _gpu_slab_flux(idx_L_sl, n_L) * c_L
            Q_R_s = _gpu_slab_flux(idx_R_sl, n_R) * c_R
            P_in_tgt = MAP_mean - R_cha * Q_in_s
            P_cL += (Q_L_s - (P_cL - P_sL_mean) / R_dL) / den_L
            P_cR += (Q_R_s - (P_cR - P_sR_mean) / R_dR) / den_R
            P_L_tgt = min(P_in_tgt - 0.25, max(P_in_tgt - 25.0, P_cL))
            P_R_tgt = min(P_in_tgt - 0.25, max(P_in_tgt - 18.0, P_cR))
            P_in_cur += alpha_f * (P_in_tgt - P_in_cur)
            P_L_cur += alpha_f * (P_L_tgt - P_L_cur)
            P_R_cur += alpha_f * (P_R_tgt - P_R_cur)
            rc_cur = _upload_rc(P_in_cur, P_L_cur, P_R_cur)
        K_COL((blocks,), (threads,), (f_a, f_col, d_nt, d_ci, rc_cur, omega_p, omega_m, 0.0, 0.0, 0.0, n_act))
        K_STR((blocks,), (threads,), (f_col, f_b, d_nbr, d_qw, n_act))
        f_a, f_b = f_b, f_a

    n_beats = 2
    n_w = len(probes["w_idx"])
    prev_QL_w = None
    prev_QR_w = None
    for beat in range(n_beats):
        Q_in_w = np.zeros(n_phases); Q_L_w = np.zeros(n_phases); Q_R_w = np.zeros(n_phases)
        P_in_w = np.zeros(n_phases); P_L_w = np.zeros(n_phases); P_R_w = np.zeros(n_phases)
        sum_tmag = np.zeros(n_w); sum_tx = np.zeros(n_w); sum_ty = np.zeros(n_w); sum_tz = np.zeros(n_w)
        mach_peak = 0.0; drho_peak = 0.0
        s_ptr = 0

        for stp in range(n_steps_beat):
            if stp % coup_stride == 0:
                K_MAC((blocks,), (threads,), (f_a, d_rho, d_ux, d_uy, d_uz, 0.0, 0.0, 0.0, n_act))
                Q_in_s = _gpu_slab_flux(idx_in_sl, n_in) * c_in
                Q_L_s = _gpu_slab_flux(idx_L_sl, n_L) * c_L
                Q_R_s = _gpu_slab_flux(idx_R_sl, n_R) * c_R
                t_phys = (beat * n_steps_beat + stp) * dt_s
                P_in_tgt = p_ao_at(t_phys) - R_cha * Q_in_s
                P_cL += (Q_L_s - (P_cL - P_sL_mean) / R_dL) / den_L
                P_cR += (Q_R_s - (P_cR - P_sR_mean) / R_dR) / den_R
                P_L_tgt = min(P_in_tgt - 0.25, max(P_in_tgt - 28.0, P_cL))
                P_R_tgt = min(P_in_tgt - 0.25, max(P_in_tgt - 20.0, P_cR))
                P_in_cur += alpha_f * (P_in_tgt - P_in_cur)
                P_L_cur += alpha_f * (P_L_tgt - P_L_cur)
                P_R_cur += alpha_f * (P_R_tgt - P_R_cur)
                rc_cur = _upload_rc(P_in_cur, P_L_cur, P_R_cur)

            K_COL((blocks,), (threads,), (f_a, f_col, d_nt, d_ci, rc_cur, omega_p, omega_m, 0.0, 0.0, 0.0, n_act))
            K_STR((blocks,), (threads,), (f_col, f_b, d_nbr, d_qw, n_act))
            f_a, f_b = f_b, f_a

            if s_ptr < n_phases and stp == sample_steps[s_ptr]:
                K_MAC((blocks,), (threads,), (f_a, d_rho, d_ux, d_uy, d_uz, 0.0, 0.0, 0.0, n_act))
                rho_c = cp.asnumpy(d_rho); ux_c = cp.asnumpy(d_ux); uy_c = cp.asnumpy(d_uy); uz_c = cp.asnumpy(d_uz)
                m_in = cfd.eval_plane_flux_and_pressure(mesh, samp_in, rho_c, ux_c, uy_c, uz_c, u_scale, p_scale_mmHg)
                m_L = cfd.eval_plane_flux_and_pressure(mesh, samp_L, rho_c, ux_c, uy_c, uz_c, u_scale, p_scale_mmHg)
                m_R = cfd.eval_plane_flux_and_pressure(mesh, samp_R, rho_c, ux_c, uy_c, uz_c, u_scale, p_scale_mmHg)
                Q_in_w[s_ptr] = m_in["Q_mL_min"]; Q_L_w[s_ptr] = m_L["Q_mL_min"]; Q_R_w[s_ptr] = m_R["Q_mL_min"]
                P_in_w[s_ptr] = P_in_cur; P_L_w[s_ptr] = P_L_cur; P_R_w[s_ptr] = P_R_cur
                um_l = float(np.sqrt(ux_c**2 + uy_c**2 + uz_c**2).max())
                mach_peak = max(mach_peak, um_l * math.sqrt(3.0))
                drho_peak = max(drho_peak, float(100.0 * (rho_c.max() - rho_c.min())))
                if beat == n_beats - 1:
                    tx, ty, tz = compute_wall_shear_pa_patient(probes, ux_c, uy_c, uz_c, u_scale, dx_mm)
                    sum_tmag += np.sqrt(tx**2 + ty**2 + tz**2)
                    sum_tx += tx; sum_ty += ty; sum_tz += tz
                s_ptr += 1

        beat_diff_QL = 999.0 if prev_QL_w is None else 100.0 * float(np.max(np.abs(Q_L_w - prev_QL_w)) / max(1e-6, Q_L_w.mean()))
        beat_diff_QR = 999.0 if prev_QR_w is None else 100.0 * float(np.max(np.abs(Q_R_w - prev_QR_w)) / max(1e-6, Q_R_w.mean()))
        prev_QL_w = Q_L_w.copy()
        prev_QR_w = Q_R_w.copy()
        print(f"  [GPU {gpu_id} {cid} {state_id} dx={dx_mm} beat {beat}] Q_in={Q_in_w.mean():.1f}, Q_L={Q_L_w.mean():.2f}, Q_R={Q_R_w.mean():.2f}, beat_diff=({beat_diff_QL:.2f}%,{beat_diff_QR:.2f}%), mach={mach_peak:.3f}, drho={drho_peak:.2f}%", flush=True)

    cp.cuda.Device(gpu_id).synchronize()
    wall_s = time.time() - t0
    tawss = sum_tmag / n_phases
    mass_err_mean = 100.0 * abs(Q_in_w.mean() - (Q_L_w.mean() + Q_R_w.mean())) / max(1e-6, abs(Q_in_w.mean()))

    # Throat wall shear (within 3.5 mm of throat center)
    d_th = np.linalg.norm(np.column_stack([probes["wx_mm"], probes["wy_mm"], probes["wz_mm"]]) - meta["throat_pos_mm"], axis=1)
    th_mask = (d_th <= 3.5) & probes["ok"]
    tawss_throat = float(np.mean(tawss[th_mask])) if th_mask.any() else float(np.mean(tawss[probes["ok"]]))

    np.savez_compressed(
        BASE_DIR / f"field_3d_{cid}_{state_id}_dx{dx_mm:.3f}.npz",
        wx_mm=probes["wx_mm"], wy_mm=probes["wy_mm"], wz_mm=probes["wz_mm"],
        tawss_Pa=tawss, ok=probes["ok"],
        Q_in_wave=Q_in_w, Q_L_wave=Q_L_w, Q_R_wave=Q_R_w,
        P_in_wave=P_in_w, P_L_wave=P_L_w, P_R_wave=P_R_w,
    )

    return dict(
        cid=cid, state_id=state_id, label=cfg["label"], dx_mm=dx_mm, gpu_id=gpu_id,
        n_act=n_act, wall_s=round(wall_s, 1),
        mass_err_mean_pct=round(mass_err_mean, 4),
        beat_diff_QL_pct=round(beat_diff_QL, 3),
        beat_diff_QR_pct=round(beat_diff_QR, 3),
        mach_peak=round(mach_peak, 4),
        drho_peak_pct=round(drho_peak, 4),
        MAP_mmHg=round(MAP_mean, 2),
        Q_in_mL_min=round(float(Q_in_w.mean()), 2),
        Q_L_mL_min=round(float(Q_L_w.mean()), 2),
        Q_R_mL_min=round(float(Q_R_w.mean()), 2),
        LHA_share_pct=round(100.0 * float(Q_L_w.mean()) / max(1e-6, float(Q_L_w.mean() + Q_R_w.mean())), 2),
        TAWSS_throat_Pa=round(tawss_throat, 3),
    )


def _worker(args):
    cfg, gid = args
    return run_patient_case(cfg, gpu_id=gid)


def build_state_configs(sweep_df, reg_controls, bp):
    def _pick(sid, label, S_v, d_v, r_v, smode, nemode):
        row = sweep_df[
            (sweep_df["HABR"] == "on_phi0.50") & (sweep_df["S"] == S_v) & (sweep_df["d"] == d_v) &
            (sweep_df["r"] == r_v) & (sweep_df["support_mode"] == smode) & (sweep_df["ne_mode"] == nemode)
        ].iloc[0]
        return dict(
            state_id=sid, label=label,
            MAP_mean=float(row["MAP_mmHg"]), P_pha_mean=float(row["P_pha_mmHg"]),
            P_sL_mean=float(row["P_sL_mmHg"]), P_sR_mean=float(row["P_sR_mmHg"]),
            R_aL_eff=float(row["R_aL_eff"]), R_aR_eff=float(row["R_aR_eff"]),
            R_cha=float(bp["R_cha0"]),
            Q_L_0d_mL_s=float(row["Q_L_mL_min"]) / 60.0,
            Q_R_0d_mL_s=float(row["Q_R_mL_min"]) / 60.0,
        )

    return [
        _pick("S50_comp_only", "S=0.50 Compressed baseline (d=0)", 0.50, 0.00, 1.0, "CO_fixed", "no_NE"),
        _pick("S50_d20_r0_COfix", "S=0.50 + Remifentanil (d=0.20, r=0)", 0.50, 0.20, 0.0, "CO_fixed", "no_NE"),
        _pick("S50_d20_r1_NE", "S=0.50 + Remifentanil + NE (T2)", 0.50, 0.20, 1.0, "CO_fixed", "NE_T2"),
        _pick("S50_d20_r1_SYSiso", "S=0.50 + SYS-only control (MAP=NE)", 0.50, 0.20, 1.0, "CO_fixed", "SYS_iso"),
    ]


def main():
    cids = sys.argv[1:] if len(sys.argv) > 1 else [g["cid"] for g in json.loads((BASE_DIR / "patient_geometries.json").read_text())]
    habr = _load_mod("habr", REF_DIR / "01_dynamic_habr_0d.py")
    bp = habr.build_baseline_params()
    sweep_df = pd.read_csv(REF_DIR / "factorial_0d_habr_sweep.csv")
    reg_controls = pd.read_csv(REF_DIR / "regional_perturbation_controls.csv").to_dict("records")
    states = build_state_configs(sweep_df, reg_controls, bp)

    jobs = []
    for cid in cids:
        for st in states:
            j = dict(st); j["cid"] = cid; j["dx_mm"] = 0.115; j["nu_lu"] = 0.0014
            jobs.append(j)
    # Grid refinement check on Patient 1 (first cid) at dx_mm = 0.095 mm
    if cids:
        gci_j = dict(states[1]); gci_j["cid"] = cids[0]; gci_j["dx_mm"] = 0.095; gci_j["nu_lu"] = 0.0014
        gci_j["state_id"] = "S50_d20_r0_COfix_fine"
        jobs.append(gci_j)

    csv_path = BASE_DIR / "patient_specific_cfd_results.csv"
    existing = pd.read_csv(csv_path) if csv_path.exists() else pd.DataFrame()
    done_keys = set(zip(existing.get("cid", []), existing.get("state_id", []))) if len(existing) else set()
    todo = [j for j in jobs if (j["cid"], j["state_id"]) not in done_keys]
    print(f"Total jobs={len(jobs)}, already done={len(done_keys)}, running={len(todo)}", flush=True)

    results = existing.to_dict("records") if len(existing) else []
    ctx = mp.get_context("spawn")
    for b_start in range(0, len(todo), 2):
        batch = todo[b_start : b_start + 2]
        with ProcessPoolExecutor(max_workers=len(batch), mp_context=ctx) as ex:
            batch_res = list(ex.map(_worker, [(cfg, idx % 2) for idx, cfg in enumerate(batch)]))
        results.extend(batch_res)
        df = pd.DataFrame(results)
        # Compute relative flow changes vs each patient's S50_comp_only baseline
        base_map = df[df["state_id"] == "S50_comp_only"].set_index("cid")[["Q_L_mL_min", "Q_R_mL_min"]].to_dict("index")
        df["dQ_L_pct_vs_comp"] = [
            round(100.0 * (r["Q_L_mL_min"] - base_map[r["cid"]]["Q_L_mL_min"]) / base_map[r["cid"]]["Q_L_mL_min"], 2)
            if r["cid"] in base_map else np.nan
            for _, r in df.iterrows()
        ]
        df["dQ_R_pct_vs_comp"] = [
            round(100.0 * (r["Q_R_mL_min"] - base_map[r["cid"]]["Q_R_mL_min"]) / base_map[r["cid"]]["Q_R_mL_min"], 2)
            if r["cid"] in base_map else np.nan
            for _, r in df.iterrows()
        ]
        df.to_csv(csv_path, index=False)
        print(f"Saved {len(df)} rows to {csv_path}", flush=True)


if __name__ == "__main__":
    main()
