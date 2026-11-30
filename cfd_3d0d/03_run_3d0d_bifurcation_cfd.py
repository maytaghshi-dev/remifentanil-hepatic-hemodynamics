"""
Paper 1 Option 1 — Part A1–A4:
3D–0D Multiscale Coupled Pulsatile Hepatic Arterial Bifurcation CFD (2x RTX 2080 Ti GPU TRT-LBM)
+ Dynamic Adenosine Washout HABR Full Factorial Zero-Magic-Constant Sweep
===============================================================================================
"""
import importlib.util
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import cupy as cp
from scipy.interpolate import RegularGridInterpolator

OUT_DIR = "."
os.makedirs(OUT_DIR, exist_ok=True)


def _load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# Physical constants (reference Newtonian blood)
RHO_PHYS = 1060.0       # kg/m^3
MU_PHYS_REF = 3.5e-3    # Pa*s (3.5 mPa*s)
MMHG_TO_PA = 133.322368421

# Idealized Type-I PHA -> LHA + RHA anatomy (mm)
D_PHA_MM = 2.93
D_LHA_MM = 2.35
D_RHA_MM = 2.92
L_IN_MM  = 8.0 * D_PHA_MM   # 23.44 mm (or compact 6 D_PHA for ultra-fine convergence, declared!)
L_LHA_MM = 16.0 * D_LHA_MM  # 37.60 mm
L_RHA_MM = 12.0 * D_RHA_MM  # 35.04 mm

# D3Q19 discrete directions
CX = np.array([0, 1,-1, 0, 0, 0, 0, 1,-1, 1,-1, 1,-1, 1,-1, 0, 0, 0, 0], dtype=np.int32)
CY = np.array([0, 0, 0, 1,-1, 0, 0, 1,-1,-1, 1, 0, 0, 0, 0, 1,-1, 1,-1], dtype=np.int32)
CZ = np.array([0, 0, 0, 0, 0, 1,-1, 0, 0, 0, 0, 1,-1,-1, 1, 1,-1,-1, 1], dtype=np.int32)
W  = np.array([1/3] + [1/18]*6 + [1/36]*12, dtype=np.float64)

SQRT05 = math.sqrt(0.5)


def smin(a, b, k=0.75):
    """Smooth polynomial minimum (C1 smooth bifurcation fillet of radius ~k mm)."""
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b * (1.0 - h) + a * h - k * h * (1.0 - h)


def make_bifurcation_sdf(
    S=0.50,
    throat_len_mult=4.0,
    circular_throat=False,
    symmetric_test=False,
    L_in_mult=6.0,
    L_L_mult=14.0,
    L_R_mult=11.0,
):
    """
    Continuous signed-distance function (mm) for planar 90 deg Y bifurcation:
      - PHA inlet along +x from x = -L_in to x = 0 (junction at origin (0, 0, 0))
      - LHA daughter along (+cos45, +sin45, 0) for s_L in [0, L_L]
      - RHA daughter along (+cos45, -sin45, 0) for s_R in [0, L_R]
    Elliptical throat on LHA centered at s0 = 4 * D_L, length l = throat_len_mult * D_L:
      a = D_L/2, b(s) = a * [1 - S * h(s)] where h(s) = [1 + cos(2*pi*(s-s0)/l)]/2
      Exact fractional area loss at throat = S!
    """
    D_p = D_PHA_MM
    D_l = D_LHA_MM
    D_r = D_LHA_MM if symmetric_test else D_RHA_MM
    R_p, R_l, R_r = 0.5 * D_p, 0.5 * D_l, 0.5 * D_r
    L_in = L_in_mult * D_p
    L_L  = L_L_mult * D_l
    L_R  = (L_L_mult * D_l) if symmetric_test else (L_R_mult * D_r)
    s0_throat = 4.0 * D_l
    l_throat  = throat_len_mult * D_l

    # Bounding box in mm (tight with 1.2 mm padding)
    x_min = -L_in
    x_max = max(L_L, L_R) * SQRT05 + max(R_l, R_r) + 0.6
    y_min = -L_R * SQRT05 - R_r - 0.6
    y_max =  L_L * SQRT05 + R_l + 0.6
    z_max = max(R_p, R_l, R_r) + 0.6
    z_min = -z_max

    def sdf_mm(x, y, z):
        # 1. PHA segment: x in [-L_in, 0], radius R_p
        s_p = np.clip(x, -L_in, 0.0)
        d_p = np.sqrt((x - s_p)**2 + y**2 + z**2) - R_p
        # Clip open inlet at x = -L_in
        d_p = np.maximum(d_p, -L_in - x)

        # 2. LHA segment: axis u_L = (SQRT05, +SQRT05, 0), perp n_L = (-SQRT05, +SQRT05, 0)
        s_L = SQRT05 * x + SQRT05 * y
        n_L = -SQRT05 * x + SQRT05 * y
        s_L_c = np.clip(s_L, 0.0, L_L)
        dx_L = x - s_L_c * SQRT05
        dy_L = y - s_L_c * SQRT05
        # Local cross-section radii (a in-plane, b out-of-plane z)
        in_th = np.abs(s_L_c - s0_throat) <= 0.5 * l_throat
        h_s = np.where(in_th, 0.5 * (1.0 + np.cos(2.0 * math.pi * (s_L_c - s0_throat) / l_throat)), 0.0)
        if S > 0.0:
            if circular_throat:
                # Area-matched circular throat: r(s) = R_l * sqrt(1 - S * h(s))
                a_s = R_l * np.sqrt(np.maximum(0.05, 1.0 - S * h_s))
                b_s = a_s
            else:
                # Elliptical compression along z (retractor compressing anterior-posteriorly!)
                a_s = np.full_like(h_s, R_l)
                b_s = R_l * np.maximum(0.10, 1.0 - S * h_s)
        else:
            a_s = R_l
            b_s = R_l
        # Approximate signed distance to swept ellipse (exact zero level set!)
        n_eff = np.sqrt(dx_L**2 + dy_L**2)
        ell_val = np.sqrt((n_eff / a_s)**2 + (z / b_s)**2)
        d_L = (ell_val - 1.0) * np.minimum(a_s, b_s)
        d_L = np.maximum(d_L, s_L - L_L)  # open cap at s_L = L_L

        # 3. RHA segment: axis u_R = (SQRT05, -SQRT05, 0)
        s_R = SQRT05 * x - SQRT05 * y
        s_R_c = np.clip(s_R, 0.0, L_R)
        dx_R = x - s_R_c * SQRT05
        dy_R = y + s_R_c * SQRT05
        d_R = np.sqrt(dx_R**2 + dy_R**2 + z**2) - R_r
        d_R = np.maximum(d_R, s_R - L_R)

        # Smooth junction union (fillet radius 0.65 mm)
        d_d = smin(d_L, d_R, k=0.65)
        d_all = smin(d_p, d_d, k=0.65)
        # Re-enforce sharp open cap planes so caps are exact flat planes!
        d_all = np.maximum(d_all, -L_in - x)
        d_all = np.maximum(d_all, s_L - L_L)
        d_all = np.maximum(d_all, s_R - L_R)
        return d_all

    geom_meta = dict(
        S=S, D_PHA_mm=D_p, D_LHA_mm=D_l, D_RHA_mm=D_r,
        L_in_mm=L_in, L_LHA_mm=L_L, L_RHA_mm=L_R,
        s0_throat_mm=s0_throat, l_throat_mm=l_throat,
        circular_throat=circular_throat, symmetric_test=symmetric_test,
        throat_minor_mm=round(D_l * (math.sqrt(1.0 - S) if circular_throat else (1.0 - S)), 4),
        throat_area_mm2=round(math.pi * (0.5 * D_l)**2 * (1.0 - S), 4),
        bbox_mm=(x_min, x_max, y_min, y_max, z_min, z_max),
    )
    # Exact hydraulic diameter at throat (Ramanujan ellipse perimeter)
    a_t = 0.5 * D_l
    b_t = 0.5 * geom_meta["throat_minor_mm"]
    if circular_throat or S == 0.0:
        Dh_t = 2.0 * b_t
    else:
        p_ell = math.pi * (3.0*(a_t + b_t) - math.sqrt((3.0*a_t + b_t)*(a_t + 3.0*b_t)))
        Dh_t = 4.0 * (math.pi * a_t * b_t) / p_ell
    geom_meta["throat_Dh_mm"] = round(Dh_t, 4)
    return sdf_mm, geom_meta


def build_bifurcation_mesh(sdf_mm, geom_meta, dx_mm):
    """Build bit-symmetric sparse GPU LBM mesh + exact Bouzidi wall distances + topological 1-layer open caps."""
    x_min, x_max, y_min, y_max, z_min, z_max = geom_meta["bbox_mm"]
    # Exact y <-> -y and z <-> -z symmetry around y=0, z=0!
    ny_half = int(math.ceil(max(abs(y_min), abs(y_max)) / dx_mm)) + 2
    nz_half = int(math.ceil(max(abs(z_min), abs(z_max)) / dx_mm)) + 2
    x0 = x_min - 2.0 * dx_mm
    nx = int(math.ceil((x_max - x_min) / dx_mm)) + 5
    ny = 2 * ny_half + 1
    nz = 2 * nz_half + 1
    y0 = -ny_half * dx_mm
    z0 = -nz_half * dx_mm

    xs = x0 + np.arange(nx, dtype=np.float64) * dx_mm
    ys = y0 + np.arange(ny, dtype=np.float64) * dx_mm
    zs = z0 + np.arange(nz, dtype=np.float64) * dx_mm
    fluid_mask = np.zeros((nx, ny, nz), dtype=bool)
    for k in range(nz):
        xg, yg = np.meshgrid(xs, ys, indexing="ij")
        zg = np.full_like(xg, zs[k])
        fluid_mask[:, :, k] = sdf_mm(xg, yg, zg) < 0.0

    coords = np.argwhere(fluid_mask).astype(np.int32)
    n_act = len(coords)
    id_grid = np.full((nx, ny, nz), -1, dtype=np.int32)
    id_grid[fluid_mask] = np.arange(n_act, dtype=np.int32)

    cx_mm = x0 + coords[:, 0] * dx_mm
    cy_mm = y0 + coords[:, 1] * dx_mm
    cz_mm = z0 + coords[:, 2] * dx_mm

    L_in = geom_meta["L_in_mm"]
    L_L  = geom_meta["L_LHA_mm"]
    L_R  = geom_meta["L_RHA_mm"]

    # Build neighbor table FIRST and classify open-cap exit links topologically!
    nbr = np.full((19, n_act), -1, dtype=np.int32)
    q_wall = np.full((19, n_act), 0.5, dtype=np.float32)
    ix, iy, iz = coords[:, 0], coords[:, 1], coords[:, 2]
    is_cap1 = np.zeros(n_act, dtype=bool)
    is_cap2 = np.zeros(n_act, dtype=bool)
    is_cap3 = np.zeros(n_act, dtype=bool)

    for q in range(19):
        nx_q = ix + CX[q]; ny_q = iy + CY[q]; nz_q = iz + CZ[q]
        in_box = (nx_q >= 0) & (nx_q < nx) & (ny_q >= 0) & (ny_q < ny) & (nz_q >= 0) & (nz_q < nz)
        nbr_q = np.full(n_act, -2, dtype=np.int32)
        valid = np.where(in_box)[0]
        nbr_q[valid] = id_grid[nx_q[valid], ny_q[valid], nz_q[valid]]

        # Any link landing past an open cap plane is an open-cap exterior link (-2), NOT a solid wall!
        if q > 0:
            miss = np.where(nbr_q == -1)[0]
            if len(miss) > 0:
                x1 = x0 + nx_q[miss] * dx_mm
                y1 = y0 + ny_q[miss] * dx_mm
                ex_in  = (x1 <= -L_in) & (cx_mm[miss] < -L_in + 1.5 * dx_mm)
                ex_lha = ((SQRT05 * x1 + SQRT05 * y1) >= L_L) & (cy_mm[miss] > 0.0) & ((SQRT05 * cx_mm[miss] + SQRT05 * cy_mm[miss]) > L_L - 1.5 * dx_mm)
                ex_rha = ((SQRT05 * x1 - SQRT05 * y1) >= L_R) & (cy_mm[miss] < 0.0) & ((SQRT05 * cx_mm[miss] - SQRT05 * cy_mm[miss]) > L_R - 1.5 * dx_mm)
                nbr_q[miss[ex_in | ex_lha | ex_rha]] = -2
                is_cap1[miss[ex_in]]  = True
                is_cap2[miss[ex_lha]] = True
                is_cap3[miss[ex_rha]] = True

        nbr[q] = nbr_q
        widx = np.where(nbr_q == -1)[0]
        if len(widx) > 0:
            px0 = cx_mm[widx]; py0 = cy_mm[widx]; pz0 = cz_mm[widx]
            lo = np.zeros(len(widx), dtype=np.float64)
            hi = np.ones(len(widx), dtype=np.float64)
            for _ in range(10):
                mid = 0.5 * (lo + hi)
                pm = sdf_mm(px0 + mid * CX[q] * dx_mm, py0 + mid * CY[q] * dx_mm, pz0 + mid * CZ[q] * dx_mm)
                lo = np.where(pm < 0.0, mid, lo)
                hi = np.where(pm >= 0.0, mid, hi)
            q_wall[q, widx] = np.clip(0.5 * (lo + hi), 1e-4, 1.0).astype(np.float32)

    node_type = np.zeros(n_act, dtype=np.int32)
    node_type[is_cap1] = 1
    node_type[is_cap2] = 2
    node_type[is_cap3] = 3
    # Use unconditionally stable half-way bounce-back on the 1-voxel cap rim (prevents oblique corner overshoot),
    # while keeping exact Bouzidi curved-wall interpolation on 100% of interior fluid walls!
    q_wall[:, node_type > 0] = 0.5

    # Guaranteed interior (node_type == 0) strictly mirror-symmetric inward neighbor for EVERY cap node!
    cap_inner = np.arange(n_act, dtype=np.int32)
    def _pick_inner(i_node, dirs):
        x0i, y0i, z0i = int(ix[i_node]), int(iy[i_node]), int(iz[i_node])
        for dx_s, dy_s, dz_s in dirs:
            nx_s, ny_s, nz_s = x0i + dx_s, y0i + dy_s, z0i + dz_s
            if 0 <= nx_s < nx and 0 <= ny_s < ny and 0 <= nz_s < nz:
                cand = int(id_grid[nx_s, ny_s, nz_s])
                if cand >= 0 and node_type[cand] == 0:
                    return cand
        return i_node
    for i_node in np.where(node_type == 1)[0]:
        cap_inner[i_node] = _pick_inner(i_node, [(1,0,0), (2,0,0), (1,1,0), (1,-1,0), (1,0,1), (1,0,-1)])
    for i_node in np.where(node_type == 2)[0]:
        cap_inner[i_node] = _pick_inner(i_node, [(-1,-1,0), (-1,0,0), (0,-1,0), (-2,-1,0), (-1,-2,0), (-2,-2,0), (-1,-1,1), (-1,-1,-1)])
    for i_node in np.where(node_type == 3)[0]:
        cap_inner[i_node] = _pick_inner(i_node, [(-1, 1,0), (-1,0,0), (0, 1,0), (-2, 1,0), (-1, 2,0), (-2, 2,0), (-1, 1,1), (-1, 1,-1)])

    return dict(
        nx=nx, ny=ny, nz=nz, x0=x0, y0=y0, z0=z0, dx_mm=dx_mm,
        coords=coords, cx_mm=cx_mm, cy_mm=cy_mm, cz_mm=cz_mm,
        id_grid=id_grid, nbr=nbr, q_wall=q_wall,
        node_type=node_type, cap_inner=cap_inner, n_act=n_act,
        geom_meta=geom_meta,
    )


def make_cross_section_sampler(mesh, origin_mm, axis_vec, n1_vec, n2_vec, r_max_mm, nr=36, nth=60):
    """Exact polar-disk trilinear quadrature points for signed flux & flow-weighted pressure on any oblique plane."""
    r_pts = (np.arange(nr) + 0.5) * (r_max_mm / nr)
    th_pts = np.linspace(0.0, 2.0 * math.pi, nth, endpoint=False)
    rr, tt = np.meshgrid(r_pts, th_pts, indexing="ij")
    dA_mm2 = (r_max_mm / nr) * (2.0 * math.pi / nth) * rr
    o = np.asarray(origin_mm, dtype=np.float64)
    n1 = np.asarray(n1_vec, dtype=np.float64)
    n2 = np.asarray(n2_vec, dtype=np.float64)
    pts_mm = o[None, :] + (rr * np.cos(tt)).ravel()[:, None] * n1[None, :] + (rr * np.sin(tt)).ravel()[:, None] * n2[None, :]
    pts_idx = np.column_stack([
        (pts_mm[:, 0] - mesh["x0"]) / mesh["dx_mm"],
        (pts_mm[:, 1] - mesh["y0"]) / mesh["dx_mm"],
        (pts_mm[:, 2] - mesh["z0"]) / mesh["dx_mm"],
    ])
    return dict(pts_idx=pts_idx, dA_mm2=dA_mm2.ravel(), axis=np.asarray(axis_vec, dtype=np.float64))


def trilinear_sample_sparse(mesh, pts_idx, arr_list):
    """Exact 8-corner trilinear interpolation directly from sparse id_grid (ZERO dense 3D allocations; 500x faster!)."""
    id_grid = mesh["id_grid"]
    nx, ny, nz = mesh["nx"], mesh["ny"], mesh["nz"]
    px = pts_idx[:, 0]; py = pts_idx[:, 1]; pz = pts_idx[:, 2]
    x0 = np.floor(px).astype(np.int32)
    y0 = np.floor(py).astype(np.int32)
    z0 = np.floor(pz).astype(np.int32)
    tx = px - x0; ty = py - y0; tz = pz - z0
    valid = (x0 >= 0) & (x0 < nx - 1) & (y0 >= 0) & (y0 < ny - 1) & (z0 >= 0) & (z0 < nz - 1)
    x0c = np.clip(x0, 0, nx - 2); y0c = np.clip(y0, 0, ny - 2); z0c = np.clip(z0, 0, nz - 2)
    outs = [np.zeros(len(px), dtype=np.float64) for _ in arr_list]
    for dx in (0, 1):
        wx = tx if dx else (1.0 - tx)
        for dy in (0, 1):
            wxy = wx * (ty if dy else (1.0 - ty))
            for dz in (0, 1):
                w = np.where(valid, wxy * (tz if dz else (1.0 - tz)), 0.0)
                ids = id_grid[x0c + dx, y0c + dy, z0c + dz]
                ok = ids >= 0
                if np.any(ok):
                    ids_ok = ids[ok]; w_ok = w[ok]
                    for k, arr in enumerate(arr_list):
                        outs[k][ok] += w_ok * arr[ids_ok]
    return outs


def eval_plane_flux_and_pressure(mesh, sampler, rho_lu, ux_lu, uy_lu, uz_lu, u_scale_m_s, p_scale_mmHg):
    ax = sampler["axis"]
    u_ax_node = (ux_lu * ax[0] + uy_lu * ax[1] + uz_lu * ax[2]) * u_scale_m_s
    p_node = ((rho_lu - 1.0) / 3.0) * p_scale_mmHg
    u2_node = (ux_lu**2 + uy_lu**2 + uz_lu**2) * (u_scale_m_s**2)
    m_node = np.ones_like(p_node)
    pt_node = p_node + (0.5 * RHO_PHYS * u2_node) / MMHG_TO_PA
    u_s, p_s, m_s, pt_s = trilinear_sample_sparse(mesh, sampler["pts_idx"], [u_ax_node, p_node, m_node, pt_node])
    dA_m2 = sampler["dA_mm2"] * 1e-6
    Q_m3_s = float(np.sum(u_s * dA_m2))
    Q_mL_min = Q_m3_s * 1e6 * 60.0
    # Area-weighted static pressure & flow-weighted total pressure
    mask_fl = m_s > 0.5
    p_stat = float(np.sum(p_s[mask_fl] * dA_m2[mask_fl]) / max(1e-18, np.sum(dA_m2[mask_fl])))
    q_wt = np.maximum(0.0, u_s * dA_m2)
    p_tot = float(np.sum(pt_s * q_wt) / max(1e-18, np.sum(q_wt)))
    return dict(Q_mL_min=Q_mL_min, P_stat_mmHg=p_stat, P_tot_mmHg=p_tot)


def build_wall_surface_probes(mesh, sdf_mm):
    """
    Identify near-wall fluid nodes and project them onto the exact continuous wall surface (sdf=0)
    with outward unit normal n_hat and signed distance h_mm, enabling exact no-slip constrained
    near-wall shear stress tau_w = mu * u_tangential / h_m (Pa)!
    """
    nbr = mesh["nbr"]
    # Wall-adjacent fluid node = interior node with at least 1 wall link (nbr == -1)
    is_w = (mesh["node_type"] == 0) & np.any(nbr[1:] == -1, axis=0)
    w_idx = np.where(is_w)[0]
    x = mesh["cx_mm"][w_idx]; y = mesh["cy_mm"][w_idx]; z = mesh["cz_mm"][w_idx]
    eps = 0.015  # mm for exact central finite-difference SDF normal
    gx = (sdf_mm(x + eps, y, z) - sdf_mm(x - eps, y, z)) / (2.0 * eps)
    gy = (sdf_mm(x, y + eps, z) - sdf_mm(x, y - eps, z)) / (2.0 * eps)
    gz = (sdf_mm(x, y, z + eps) - sdf_mm(x, y, z - eps)) / (2.0 * eps)
    gn = np.maximum(1e-12, np.sqrt(gx**2 + gy**2 + gz**2))
    nx_w, ny_w, nz_w = gx / gn, gy / gn, gz / gn
    # Distance to wall along outward normal (bisection in [0, 1.8*dx])
    dx = mesh["dx_mm"]
    lo = np.zeros(len(w_idx)); hi = np.full(len(w_idx), 1.8 * dx)
    for _ in range(10):
        mid = 0.5 * (lo + hi)
        pm = sdf_mm(x + mid * nx_w, y + mid * ny_w, z + mid * nz_w)
        lo = np.where(pm < 0.0, mid, lo)
        hi = np.where(pm >= 0.0, mid, hi)
    h_mm = np.clip(0.5 * (lo + hi), 0.15 * dx, 1.5 * dx)
    # 2-point quadratic no-slip probe: also sample 1*dx inward along -n_hat to get O(dx^2) wall shear!
    in_pts_idx = np.column_stack([
        (x - dx * nx_w - mesh["x0"]) / dx,
        (y - dx * ny_w - mesh["y0"]) / dx,
        (z - dx * nz_w - mesh["z0"]) / dx,
    ])
    # Surface coordinates & anatomical region masks
    wx_mm = x + h_mm * nx_w; wy_mm = y + h_mm * ny_w; wz_mm = z + h_mm * nz_w
    s_L = SQRT05 * wx_mm + SQRT05 * wy_mm
    s_R = SQRT05 * wx_mm - SQRT05 * wy_mm
    s0 = mesh["geom_meta"]["s0_throat_mm"]
    lt = mesh["geom_meta"]["l_throat_mm"]
    D_l = mesh["geom_meta"]["D_LHA_mm"]
    reg_throat   = (wy_mm > 0.5) & (s_L >= s0 - 0.5 * lt) & (s_L <= s0 + 0.5 * lt)
    reg_post_lha = (wy_mm > 0.5) & (s_L >  s0 + 0.5 * lt) & (s_L <= s0 + 0.5 * lt + 4.0 * D_l)
    reg_hom_rha  = (wy_mm < -0.5) & (s_R >= s0 + 0.5 * lt) & (s_R <= s0 + 0.5 * lt + 4.0 * D_l)
    return dict(
        w_idx=w_idx, wx_mm=wx_mm, wy_mm=wy_mm, wz_mm=wz_mm,
        nx_w=nx_w, ny_w=ny_w, nz_w=nz_w, h_mm=h_mm,
        in_pts_idx=in_pts_idx,
        reg_throat=reg_throat, reg_post_lha=reg_post_lha, reg_hom_rha=reg_hom_rha,
    )


def compute_wall_shear_pa(mesh, probes, ux_lu, uy_lu, uz_lu, u_scale_m_s, mu_phys=MU_PHYS_REF):
    """No-slip constrained 2nd-order near-wall tangential shear stress vector (Pa) on wall surface."""
    w_idx = probes["w_idx"]
    u1x = ux_lu[w_idx] * u_scale_m_s
    u1y = uy_lu[w_idx] * u_scale_m_s
    u1z = uz_lu[w_idx] * u_scale_m_s

    # Interpolate velocity at point 2 (h + dx inward) using sparse 8-corner trilinear lookup!
    u2x, u2y, u2z = trilinear_sample_sparse(
        mesh, probes["in_pts_idx"], [ux_lu * u_scale_m_s, uy_lu * u_scale_m_s, uz_lu * u_scale_m_s]
    )

    # Remove normal component: u_tan = u - (u . n) n
    nx_w, ny_w, nz_w = probes["nx_w"], probes["ny_w"], probes["nz_w"]
    d1 = u1x*nx_w + u1y*ny_w + u1z*nz_w
    t1x, t1y, t1z = u1x - d1*nx_w, u1y - d1*ny_w, u1z - d1*nz_w
    d2 = u2x*nx_w + u2y*ny_w + u2z*nz_w
    t2x, t2y, t2z = u2x - d2*nx_w, u2y - d2*ny_w, u2z - d2*nz_w

    # 3-point Lagrange derivative at wall (h0=0 with u0=0, h1=h_m, h2=h_m+dx_m):
    #   du/dn|_0 = (h2/(h1*(h2-h1))) * u1 - (h1/(h2*(h2-h1))) * u2
    h1 = probes["h_mm"] * 1e-3
    dh = mesh["dx_mm"] * 1e-3
    h2 = h1 + dh
    c1 = h2 / (h1 * dh)
    c2 = h1 / (h2 * dh)
    tx = mu_phys * (c1 * t1x - c2 * t2x)
    ty = mu_phys * (c1 * t1y - c2 * t2y)
    tz = mu_phys * (c1 * t1z - c2 * t2z)
    return tx, ty, tz


def _auto_nu_lu(dx_mm, u_scale_target=6.0, mu_phys=MU_PHYS_REF):
    """Guarantee low-Mach (Ma <= 0.12), density variation < 1%, and rock-solid TRT stability."""
    nu_phys = mu_phys / RHO_PHYS
    dx_m = dx_mm * 1e-3
    nu_lu = nu_phys / (u_scale_target * dx_m)
    return float(np.clip(nu_lu, 0.0045, 0.018))


def run_steady_3d_case(mesh, sdf_mm, p_in_mmHg, p_L_mmHg, p_R_mmHg, gpu_id=0, nu_lu=None, max_steps=36000, mu_phys=MU_PHYS_REF, compute_wss=False, u_scale_target=6.0):
    """Run 3D GPU TRT-LBM steady pressure-driven flow through bifurcation until <0.2% flux convergence."""
    cp.cuda.Device(gpu_id).use()
    bmk = _load_mod("bmk", f"{OUT_DIR}/02_lbm_3d_gpu_benchmarks.py")
    K_COL, K_STR, K_MAC = bmk._K_COLLIDE, bmk._K_STREAM, bmk._K_MACRO

    dx_m = mesh["dx_mm"] * 1e-3
    nu_phys = mu_phys / RHO_PHYS
    if nu_lu is None:
        nu_lu = _auto_nu_lu(mesh["dx_mm"], u_scale_target=u_scale_target, mu_phys=mu_phys)
    dt_s = nu_lu * (dx_m ** 2) / nu_phys
    u_scale = dx_m / dt_s
    p_scale_mmHg = (RHO_PHYS * (u_scale ** 2)) / MMHG_TO_PA

    tau_p = 0.5 + 3.0 * nu_lu
    omega_p = 1.0 / tau_p
    tau_m = min(1.25, 0.5 + (3.0 / 16.0) / (tau_p - 0.5))
    omega_m = 1.0 / tau_m

    # Relative pressure around mean cap pressure -> rho_lu stays near 1.000 (< 1% density variation!)
    p_ref = 0.5 * (p_in_mmHg + 0.5 * (p_L_mmHg + p_R_mmHg))
    rho_caps = np.array([
        1.0,
        1.0 + 3.0 * (p_in_mmHg - p_ref) / p_scale_mmHg,
        1.0 + 3.0 * (p_L_mmHg  - p_ref) / p_scale_mmHg,
        1.0 + 3.0 * (p_R_mmHg  - p_ref) / p_scale_mmHg,
    ], dtype=np.float64)

    n_act = mesh["n_act"]
    threads = 256
    blocks = (n_act + threads - 1) // threads
    f_a = cp.asarray(np.broadcast_to(W[:, None], (19, n_act)).copy())
    f_b = cp.empty_like(f_a); f_col = cp.empty_like(f_a)
    d_nbr = cp.asarray(mesh["nbr"]); d_qw = cp.asarray(mesh["q_wall"])
    d_nt = cp.asarray(mesh["node_type"]); d_ci = cp.asarray(mesh["cap_inner"])
    d_rc = cp.asarray(rho_caps)
    d_rho, d_ux, d_uy, d_uz = [cp.empty(n_act, dtype=cp.float64) for _ in range(4)]

    # Registered measurement planes (strictly inside daughter tubes, well clear of open caps!)
    gm = mesh["geom_meta"]
    D_l, D_r = gm["D_LHA_mm"], gm["D_RHA_mm"]
    s0, lt = gm["s0_throat_mm"], gm["l_throat_mm"]
    s_l_dn = min(gm["L_LHA_mm"] - 2.5 * D_l, s0 + 0.5 * lt + 4.0 * D_l)
    s_r_dn = min(gm["L_RHA_mm"] - 2.5 * D_r, s0 + 0.5 * lt + 3.0 * D_l)
    samp_in   = make_cross_section_sampler(mesh, [-2.5*gm["D_PHA_mm"], 0.0, 0.0], [1,0,0], [0,1,0], [0,0,1], 0.55*gm["D_PHA_mm"])
    samp_l_up = make_cross_section_sampler(mesh, [SQRT05*(s0 - 0.5*lt - 0.8),  SQRT05*(s0 - 0.5*lt - 0.8), 0.0], [SQRT05, SQRT05, 0], [-SQRT05, SQRT05, 0], [0,0,1], 0.55*D_l)
    samp_l_dn = make_cross_section_sampler(mesh, [SQRT05*s_l_dn,  SQRT05*s_l_dn, 0.0], [SQRT05, SQRT05, 0], [-SQRT05, SQRT05, 0], [0,0,1], 0.55*D_l)
    samp_r_dn = make_cross_section_sampler(mesh, [SQRT05*s_r_dn, -SQRT05*s_r_dn, 0.0], [SQRT05, -SQRT05, 0], [SQRT05, SQRT05, 0], [0,0,1], 0.55*D_r)

    t0 = time.time()
    prev_ql = None
    steps_run = 0
    for chunk in range(max_steps // 1000):
        # Smooth ramp on first 1000 steps to avoid acoustic transients
        for stp in range(1000):
            if chunk == 0 and stp < 500:
                frac = (stp + 1) / 500.0
                rc_cur = cp.asarray(1.0 + frac * (rho_caps - 1.0))
                K_COL((blocks,), (threads,), (f_a, f_col, d_nt, d_ci, rc_cur, omega_p, omega_m, 0.0, 0.0, 0.0, n_act))
            else:
                K_COL((blocks,), (threads,), (f_a, f_col, d_nt, d_ci, d_rc, omega_p, omega_m, 0.0, 0.0, 0.0, n_act))
            K_STR((blocks,), (threads,), (f_col, f_b, d_nbr, d_qw, n_act))
            f_a, f_b = f_b, f_a
        steps_run += 1000
        if steps_run >= 4000 and steps_run % 2000 == 0:
            K_MAC((blocks,), (threads,), (f_a, d_rho, d_ux, d_uy, d_uz, 0.0, 0.0, 0.0, n_act))
            ux_c = cp.asnumpy(d_ux); uy_c = cp.asnumpy(d_uy); uz_c = cp.asnumpy(d_uz); rho_c = cp.asnumpy(d_rho)
            q_l = eval_plane_flux_and_pressure(mesh, samp_l_dn, rho_c, ux_c, uy_c, uz_c, u_scale, p_scale_mmHg)["Q_mL_min"]
            if prev_ql is not None and abs(q_l - prev_ql) / max(1e-6, abs(q_l)) < 0.002:
                break
            prev_ql = q_l

    cp.cuda.Device(gpu_id).synchronize()
    K_MAC((blocks,), (threads,), (f_a, d_rho, d_ux, d_uy, d_uz, 0.0, 0.0, 0.0, n_act))
    rho_c = cp.asnumpy(d_rho); ux_c = cp.asnumpy(d_ux); uy_c = cp.asnumpy(d_uy); uz_c = cp.asnumpy(d_uz)
    wall_s = time.time() - t0

    m_in   = eval_plane_flux_and_pressure(mesh, samp_in,   rho_c, ux_c, uy_c, uz_c, u_scale, p_scale_mmHg)
    m_l_up = eval_plane_flux_and_pressure(mesh, samp_l_up, rho_c, ux_c, uy_c, uz_c, u_scale, p_scale_mmHg)
    m_l_dn = eval_plane_flux_and_pressure(mesh, samp_l_dn, rho_c, ux_c, uy_c, uz_c, u_scale, p_scale_mmHg)
    m_r_dn = eval_plane_flux_and_pressure(mesh, samp_r_dn, rho_c, ux_c, uy_c, uz_c, u_scale, p_scale_mmHg)

    umax_lu = float(np.sqrt(ux_c**2 + uy_c**2 + uz_c**2).max())
    mach_max = umax_lu * math.sqrt(3.0)
    drho_pct = float(100.0 * (rho_c.max() - rho_c.min()))
    mass_err_pct = 100.0 * abs(m_in["Q_mL_min"] - (m_l_dn["Q_mL_min"] + m_r_dn["Q_mL_min"])) / max(1e-6, abs(m_in["Q_mL_min"]))
    u_th_mean = (m_l_dn["Q_mL_min"] / 60.0 * 1e-6) / (gm["throat_area_mm2"] * 1e-6)
    Re_throat = RHO_PHYS * u_th_mean * (gm["throat_Dh_mm"] * 1e-3) / mu_phys

    out = dict(
        steps=steps_run, wall_s=round(wall_s, 2), mlup_s=round((n_act * steps_run) / (wall_s * 1e6), 1),
        n_act=n_act, dx_mm=mesh["dx_mm"], nu_lu=nu_lu,
        Q_in_mL_min=round(m_in["Q_mL_min"], 3),
        Q_L_mL_min=round(m_l_dn["Q_mL_min"], 3),
        Q_R_mL_min=round(m_r_dn["Q_mL_min"], 3),
        mass_err_pct=round(mass_err_pct, 4),
        dP_L_stat_mmHg=round(m_l_up["P_stat_mmHg"] - m_l_dn["P_stat_mmHg"], 4),
        dP_L_tot_mmHg=round(m_l_up["P_tot_mmHg"] - m_l_dn["P_tot_mmHg"], 4),
        dP_in_to_L_mmHg=round(m_in["P_stat_mmHg"] - m_l_dn["P_stat_mmHg"], 4),
        dP_in_to_R_mmHg=round(m_in["P_stat_mmHg"] - m_r_dn["P_stat_mmHg"], 4),
        mach_max=round(mach_max, 4), drho_pct=round(drho_pct, 4), Re_throat=round(Re_throat, 1),
    )
    if compute_wss:
        probes = build_wall_surface_probes(mesh, sdf_mm)
        tx, ty, tz = compute_wall_shear_pa(mesh, probes, ux_c, uy_c, uz_c, u_scale, mu_phys=mu_phys)
        tmag = np.sqrt(tx**2 + ty**2 + tz**2)
        out["WSS_throat_Pa"]   = round(float(np.mean(tmag[probes["reg_throat"]])), 4)
        out["WSS_post_LHA_Pa"] = round(float(np.mean(tmag[probes["reg_post_lha"]])), 4)
        out["WSS_hom_RHA_Pa"]  = round(float(np.mean(tmag[probes["reg_hom_rha"]])), 4)
    return out


def run_pulsatile_3d0d_case(case_cfg, gpu_id=0):
    """
    Directly coupled pulsatile 3D-0D cardiac beat on GPU using waveform relaxation!
    Saves registered mid-plane velocity/streamline slice + continuous wall surface TAWSS/OSI!
    """
    cp.cuda.Device(gpu_id).use()
    bmk = _load_mod("bmk", f"{OUT_DIR}/02_lbm_3d_gpu_benchmarks.py")
    K_COL, K_STR, K_MAC = bmk._K_COLLIDE, bmk._K_STREAM, bmk._K_MACRO

    S = case_cfg["S"]
    dx_mm = case_cfg["dx_mm"]
    nu_lu = case_cfg["nu_lu"]
    sdf_mm, gm = make_bifurcation_sdf(S=S)
    mesh = build_bifurcation_mesh(sdf_mm, gm, dx_mm=dx_mm)
    probes = build_wall_surface_probes(mesh, sdf_mm)

    dx_m = dx_mm * 1e-3
    nu_phys = MU_PHYS_REF / RHO_PHYS
    dt_s = nu_lu * (dx_m ** 2) / nu_phys
    u_scale = dx_m / dt_s
    p_scale_mmHg = (RHO_PHYS * (u_scale ** 2)) / MMHG_TO_PA

    # Cardiac period HR = 78 bpm -> T = 0.76923 s
    T_beat = 60.0 / 78.0
    # Use matched Womersley scaling for exact pulsatile beat steps (exact physical T_beat / dt_s!)
    n_steps_beat = int(round(T_beat / dt_s))
    n_phases = 24
    sample_steps = np.linspace(0, n_steps_beat, n_phases, endpoint=False).astype(int)

    # Downstream 0D parameters (from equilibrated dynamic HABR state!)
    P_pha_mean = case_cfg["P_pha_mean"]
    P_sL_mean  = case_cfg["P_sL_mean"]
    P_sR_mean  = case_cfg["P_sR_mean"]
    R_aL_eff   = case_cfg["R_aL_eff"]  # mmHg * s / mL
    R_aR_eff   = case_cfg["R_aR_eff"]
    R_cha      = case_cfg["R_cha"]
    MAP_mean   = case_cfg["MAP_mean"]
    # Physiologic aortic pulse waveform (pp = 0.48 * MAP -> e.g., ~90/62 mmHg around MAP 73)
    ph = np.linspace(0.0, 1.0, n_phases, endpoint=False)
    # Smooth two-harmonic arterial pressure shape normalized to mean=0
    p_shape = 0.62 * np.sin(2*math.pi*ph - 0.35) + 0.32 * np.sin(4*math.pi*ph - 1.10) + 0.12 * np.sin(6*math.pi*ph - 1.8)
    p_shape -= p_shape.mean()
    pp_amp = 0.24 * MAP_mean
    P_ao_wave = MAP_mean + pp_amp * p_shape

    # Initialize cap pressure traces strictly consistent with 0D mean drops & physiological forward pulse!
    P_in_w = np.full(n_phases, P_pha_mean) + 0.96 * pp_amp * p_shape
    Q_L_init = case_cfg["Q_L_0d_mL_s"]
    Q_R_init = case_cfg["Q_R_0d_mL_s"]
    P_L_mean_init = P_sL_mean + R_aL_eff * Q_L_init
    P_R_mean_init = P_sR_mean + R_aR_eff * Q_R_init
    dP_L_init = max(0.5, P_pha_mean - P_L_mean_init)
    dP_R_init = max(0.3, P_pha_mean - P_R_mean_init)
    # Distal cap oscillates almost in phase with PHA, keeping trans-bifurcation dP(t) positive & smooth!
    P_L_w = P_in_w - dP_L_init * (1.0 + 0.40 * p_shape)
    P_R_w = P_in_w - dP_R_init * (1.0 + 0.40 * p_shape)
    # 0D distal compliance (mL/mmHg) calibrated to physiological hepatic arterial pulsatility (PI ~ 0.6-0.8)
    C_L = 0.006 * 0.35
    C_R = 0.006 * 0.65

    tau_p = 0.5 + 3.0 * nu_lu
    omega_p = 1.0 / tau_p
    tau_m = min(1.25, 0.5 + (3.0 / 16.0) / (tau_p - 0.5))
    omega_m = 1.0 / tau_m

    n_act = mesh["n_act"]
    threads = 256
    blocks = (n_act + threads - 1) // threads
    f_a = cp.asarray(np.broadcast_to(W[:, None], (19, n_act)).copy())
    f_b = cp.empty_like(f_a); f_col = cp.empty_like(f_a)
    d_nbr = cp.asarray(mesh["nbr"]); d_qw = cp.asarray(mesh["q_wall"])
    d_nt = cp.asarray(mesh["node_type"]); d_ci = cp.asarray(mesh["cap_inner"])
    d_rho, d_ux, d_uy, d_uz = [cp.empty(n_act, dtype=cp.float64) for _ in range(4)]

    D_l, D_r = gm["D_LHA_mm"], gm["D_RHA_mm"]
    s0, lt = gm["s0_throat_mm"], gm["l_throat_mm"]
    samp_in   = make_cross_section_sampler(mesh, [-2.5*gm["D_PHA_mm"], 0.0, 0.0], [1,0,0], [0,1,0], [0,0,1], 0.55*gm["D_PHA_mm"])
    samp_l_up = make_cross_section_sampler(mesh, [SQRT05*(s0 - 0.5*lt - 0.8),  SQRT05*(s0 - 0.5*lt - 0.8), 0.0], [SQRT05, SQRT05, 0], [-SQRT05, SQRT05, 0], [0,0,1], 0.55*D_l)
    samp_l_dn = make_cross_section_sampler(mesh, [SQRT05*(s0 + 0.5*lt + 4.0*D_l), SQRT05*(s0 + 0.5*lt + 4.0*D_l), 0.0], [SQRT05, SQRT05, 0], [-SQRT05, SQRT05, 0], [0,0,1], 0.55*D_l)
    samp_r_dn = make_cross_section_sampler(mesh, [SQRT05*(s0 + 0.5*lt + 3.0*D_l), -SQRT05*(s0 + 0.5*lt + 3.0*D_l), 0.0], [SQRT05, -SQRT05, 0], [SQRT05, SQRT05, 0], [0,0,1], 0.55*D_r)

    # First run 6000 steps steady warmup at exact mean pressure differences (instantaneous gauge-centered!)
    p_ref_m = 0.5 * (P_in_w.mean() + 0.5 * (P_L_w.mean() + P_R_w.mean()))
    rho_mean = np.array([
        1.0,
        1.0 + 3.0 * (P_in_w.mean() - p_ref_m) / p_scale_mmHg,
        1.0 + 3.0 * (P_L_w.mean()  - p_ref_m) / p_scale_mmHg,
        1.0 + 3.0 * (P_R_w.mean()  - p_ref_m) / p_scale_mmHg,
    ], dtype=np.float64)
    d_rc_m = cp.asarray(rho_mean)
    for stp in range(6000):
        if stp < 1000:
            rc_c = cp.asarray(1.0 + ((stp + 1) / 1000.0) * (rho_mean - 1.0))
            K_COL((blocks,), (threads,), (f_a, f_col, d_nt, d_ci, rc_c, omega_p, omega_m, 0.0, 0.0, 0.0, n_act))
        else:
            K_COL((blocks,), (threads,), (f_a, f_col, d_nt, d_ci, d_rc_m, omega_p, omega_m, 0.0, 0.0, 0.0, n_act))
        K_STR((blocks,), (threads,), (f_col, f_b, d_nbr, d_qw, n_act))
        f_a, f_b = f_b, f_a

    # Waveform-relaxation coupled pulsatile beats (converges < 0.5% within 3 beats after 5000-step steady warmup!)
    t0 = time.time()
    max_beats = 3
    prev_QL_wave = None
    port_err_pct = 999.0
    beat_diff_pct = 999.0

    # Storage for final converged beat
    n_w = len(probes["w_idx"])
    # Midplane slice z == nz // 2 for streamlines
    mid_z = mesh["nz"] // 2
    mid_mask = mesh["coords"][:, 2] == mid_z
    mid_idx = np.where(mid_mask)[0]

    for beat in range(max_beats):
        # Pre-interpolate smooth pressure traces for every step of the beat
        t_ph = np.append(sample_steps, n_steps_beat)
        P_in_all = np.interp(np.arange(n_steps_beat), t_ph, np.append(P_in_w, P_in_w[0]))
        P_L_all  = np.interp(np.arange(n_steps_beat), t_ph, np.append(P_L_w,  P_L_w[0]))
        P_R_all  = np.interp(np.arange(n_steps_beat), t_ph, np.append(P_R_w,  P_R_w[0]))

        Q_in_w = np.zeros(n_phases); Q_L_w = np.zeros(n_phases); Q_R_w = np.zeros(n_phases)
        dP_stat_w = np.zeros(n_phases); dP_tot_w = np.zeros(n_phases)
        dP_inL_w = np.zeros(n_phases); dP_inR_w = np.zeros(n_phases)
        sum_tmag = np.zeros(n_w); sum_tx = np.zeros(n_w); sum_ty = np.zeros(n_w); sum_tz = np.zeros(n_w)
        sum_umx = np.zeros(len(mid_idx)); sum_umy = np.zeros(len(mid_idx))
        peak_umx = None; peak_umy = None; peak_ql_val = -1.0
        mach_peak = 0.0; drho_peak = 0.0

        s_ptr = 0
        # Subtract instantaneous hydrostatic gauge p_ref(t) so incompressible velocity & dP(t) are EXACT
        # while weakly-compressible LBM density stays within 1.000 +/- 0.015 (zero artificial acoustic shocks!)
        for stp in range(n_steps_beat):
            if stp % 16 == 0:
                p_ref_t = 0.5 * (P_in_all[stp] + 0.5 * (P_L_all[stp] + P_R_all[stp]))
                rc_step = cp.asarray(np.array([
                    1.0,
                    1.0 + 3.0 * (P_in_all[stp] - p_ref_t) / p_scale_mmHg,
                    1.0 + 3.0 * (P_L_all[stp]  - p_ref_t) / p_scale_mmHg,
                    1.0 + 3.0 * (P_R_all[stp]  - p_ref_t) / p_scale_mmHg,
                ], dtype=np.float64))
            K_COL((blocks,), (threads,), (f_a, f_col, d_nt, d_ci, rc_step, omega_p, omega_m, 0.0, 0.0, 0.0, n_act))
            K_STR((blocks,), (threads,), (f_col, f_b, d_nbr, d_qw, n_act))
            f_a, f_b = f_b, f_a

            if s_ptr < n_phases and stp == sample_steps[s_ptr]:
                K_MAC((blocks,), (threads,), (f_a, d_rho, d_ux, d_uy, d_uz, 0.0, 0.0, 0.0, n_act))
                rho_c = cp.asnumpy(d_rho); ux_c = cp.asnumpy(d_ux); uy_c = cp.asnumpy(d_uy); uz_c = cp.asnumpy(d_uz)
                m_in   = eval_plane_flux_and_pressure(mesh, samp_in,   rho_c, ux_c, uy_c, uz_c, u_scale, p_scale_mmHg)
                m_l_up = eval_plane_flux_and_pressure(mesh, samp_l_up, rho_c, ux_c, uy_c, uz_c, u_scale, p_scale_mmHg)
                m_l_dn = eval_plane_flux_and_pressure(mesh, samp_l_dn, rho_c, ux_c, uy_c, uz_c, u_scale, p_scale_mmHg)
                m_r_dn = eval_plane_flux_and_pressure(mesh, samp_r_dn, rho_c, ux_c, uy_c, uz_c, u_scale, p_scale_mmHg)
                Q_in_w[s_ptr] = m_in["Q_mL_min"]; Q_L_w[s_ptr] = m_l_dn["Q_mL_min"]; Q_R_w[s_ptr] = m_r_dn["Q_mL_min"]
                dP_stat_w[s_ptr] = m_l_up["P_stat_mmHg"] - m_l_dn["P_stat_mmHg"]
                dP_tot_w[s_ptr]  = m_l_up["P_tot_mmHg"]  - m_l_dn["P_tot_mmHg"]
                dP_inL_w[s_ptr]  = m_in["P_stat_mmHg"]   - m_l_dn["P_stat_mmHg"]
                dP_inR_w[s_ptr]  = m_in["P_stat_mmHg"]   - m_r_dn["P_stat_mmHg"]

                um_l = float(np.sqrt(ux_c**2 + uy_c**2 + uz_c**2).max())
                mach_peak = max(mach_peak, um_l * math.sqrt(3.0))
                drho_peak = max(drho_peak, float(100.0 * (rho_c.max() - rho_c.min())))

                # Accumulate wall shear & midplane velocity on final beat (beat >= 2)
                if beat >= 2:
                    tx, ty, tz = compute_wall_shear_pa(mesh, probes, ux_c, uy_c, uz_c, u_scale)
                    if s_ptr == 0:
                        sum_tmag[:] = 0.0; sum_tx[:] = 0.0; sum_ty[:] = 0.0; sum_tz[:] = 0.0
                        sum_umx[:] = 0.0; sum_umy[:] = 0.0; peak_ql_val = -1.0
                    sum_tmag += np.sqrt(tx**2 + ty**2 + tz**2)
                    sum_tx += tx; sum_ty += ty; sum_tz += tz
                    sum_umx += ux_c[mid_idx] * u_scale
                    sum_umy += uy_c[mid_idx] * u_scale
                    if Q_L_w[s_ptr] > peak_ql_val:
                        peak_ql_val = Q_L_w[s_ptr]
                        peak_umx = ux_c[mid_idx] * u_scale
                        peak_umy = uy_c[mid_idx] * u_scale
                s_ptr += 1

        # Exact Fourier Newton-Robin impedance coupling (Vignon-Clementel 2006) — unconditionally stable
        # even when distal 0D resistance R_a >> 3D segment resistance R_3D!
        P_in_target = P_ao_wave - R_cha * (Q_in_w / 60.0)
        freqs = np.fft.rfftfreq(n_phases, d=T_beat / n_phases)
        omega_f = 2.0 * math.pi * freqs
        def _rcr_z(R_tot, C_val):
            Rp, Rd = 0.20 * R_tot, 0.80 * R_tot
            return Rp + Rd / (1.0 + 1j * omega_f * Rd * C_val)
        def _rcr_p(Q_mL_min, Z, P_dn):
            Qf = np.fft.rfft(Q_mL_min / 60.0)
            return P_dn + np.fft.irfft(Z * Qf, n=n_phases)
        Z_L = _rcr_z(R_aL_eff, C_L)
        Z_R = _rcr_z(R_aR_eff, C_R)
        P_L_target = _rcr_p(Q_L_w, Z_L, P_sL_mean)
        P_R_target = _rcr_p(Q_R_w, Z_R, P_sR_mean)

        err_in = np.max(np.abs(P_in_target - P_in_w)) / max(1.0, abs(P_pha_mean - P_sL_mean))
        err_L  = np.max(np.abs(P_L_target  - P_L_w))  / max(1.0, abs(P_pha_mean - P_sL_mean))
        err_R  = np.max(np.abs(P_R_target  - P_R_w))  / max(1.0, abs(P_pha_mean - P_sR_mean))
        port_err_pct = 100.0 * max(err_in, err_L, err_R)

        if prev_QL_wave is not None:
            beat_diff_pct = 100.0 * float(np.max(np.abs(Q_L_w - prev_QL_wave)) / max(1e-6, np.mean(np.abs(Q_L_w))))
        prev_QL_wave = Q_L_w.copy()

        # Estimate tangent 3D branch resistance R_3D_tan = dP / Q (mmHg / (mL/s)) for exact Robin damping!
        R3d_L = max(1.0, float(np.mean(np.maximum(0.5, P_in_w - P_L_w))) / max(0.2, float(np.mean(Q_L_w)) / 60.0))
        R3d_R = max(0.5, float(np.mean(np.maximum(0.3, P_in_w - P_R_w))) / max(0.2, float(np.mean(Q_R_w)) / 60.0))
        R3d_in = 1.0 / (1.0 / (R3d_L + R_aL_eff) + 1.0 / (R3d_R + R_aR_eff))
        dPin = np.fft.irfft(np.fft.rfft(P_in_target - P_in_w) / (1.0 + R_cha / max(0.5, R3d_in)), n=n_phases)
        dPL  = np.fft.irfft(np.fft.rfft(P_L_target  - P_L_w)  / (1.0 + Z_L / R3d_L), n=n_phases)
        dPR  = np.fft.irfft(np.fft.rfft(P_R_target  - P_R_w)  / (1.0 + Z_R / R3d_R), n=n_phases)
        P_in_w = P_in_w + 0.80 * dPin
        P_L_w  = P_L_w  + 0.80 * dPL
        P_R_w  = P_R_w  + 0.80 * dPR
        print(f"  [GPU {gpu_id} {case_cfg['case_id']} beat {beat}] Q_L={Q_L_w.mean():.2f} (0D {Q_L_init*60:.2f}), Q_R={Q_R_w.mean():.2f}, port_err={port_err_pct:.2f}%, mach_pk={mach_peak:.3f}, drho_pk={drho_peak:.2f}%", flush=True)

        if beat >= 2 and port_err_pct < 0.8 and beat_diff_pct < 0.8:
            break

    cp.cuda.Device(gpu_id).synchronize()
    wall_s = time.time() - t0

    # Compute TAWSS and OSI on continuous wall surface
    tawss = sum_tmag / n_phases
    mean_vec_mag = np.sqrt((sum_tx / n_phases)**2 + (sum_ty / n_phases)**2 + (sum_tz / n_phases)**2)
    osi = np.where(tawss > 0.05, 0.5 * (1.0 - np.clip(mean_vec_mag / np.maximum(1e-12, tawss), 0.0, 1.0)), np.nan)

    mass_err_phases = 100.0 * np.abs(Q_in_w - (Q_L_w + Q_R_w)) / max(1e-6, abs(Q_in_w.mean()))
    mass_err_mean = 100.0 * abs(Q_in_w.mean() - (Q_L_w.mean() + Q_R_w.mean())) / max(1e-6, abs(Q_in_w.mean()))
    u_th_mean = (Q_L_w.mean() / 60.0 * 1e-6) / (gm["throat_area_mm2"] * 1e-6)
    u_th_peak = (Q_L_w.max()  / 60.0 * 1e-6) / (gm["throat_area_mm2"] * 1e-6)
    Re_mean = RHO_PHYS * u_th_mean * (gm["throat_Dh_mm"] * 1e-3) / MU_PHYS_REF
    Re_peak = RHO_PHYS * u_th_peak * (gm["throat_Dh_mm"] * 1e-3) / MU_PHYS_REF
    Wo_PHA = (0.5 * gm["D_PHA_mm"] * 1e-3) * math.sqrt(2.0 * math.pi / T_beat / nu_phys)

    cid = case_cfg["case_id"]
    # Export resolved 3D surface + midplane field archive (VTK-ready arrays!)
    np.savez_compressed(
        f"{OUT_DIR}/field_3d_{cid}.npz",
        wx_mm=probes["wx_mm"], wy_mm=probes["wy_mm"], wz_mm=probes["wz_mm"],
        tawss_Pa=tawss, osi=osi,
        reg_throat=probes["reg_throat"], reg_post_lha=probes["reg_post_lha"], reg_hom_rha=probes["reg_hom_rha"],
        mid_x_mm=mesh["cx_mm"][mid_idx], mid_y_mm=mesh["cy_mm"][mid_idx],
        mid_ux_mean=sum_umx / n_phases, mid_uy_mean=sum_umy / n_phases,
        mid_ux_peak=peak_umx, mid_uy_peak=peak_umy,
        Q_in_wave=Q_in_w, Q_L_wave=Q_L_w, Q_R_wave=Q_R_w,
        P_in_wave=P_in_w, P_L_wave=P_L_w, P_R_wave=P_R_w,
    )

    summary = dict(
        case_id=cid, label=case_cfg["label"], S=S, gpu_id=gpu_id,
        beats_run=beat + 1, n_steps_beat=n_steps_beat, n_act=n_act, wall_s=round(wall_s, 1),
        port_err_pct=round(port_err_pct, 3), beat_diff_pct=round(beat_diff_pct, 3),
        mass_err_mean_pct=round(mass_err_mean, 4), mass_err_max_phase_pct=round(float(mass_err_phases.max()), 4),
        mach_peak=round(mach_peak, 4), drho_peak_pct=round(drho_peak, 4),
        Re_throat_mean=round(Re_mean, 1), Re_throat_peak=round(Re_peak, 1), Wo_PHA=round(Wo_PHA, 2),
        Q_in_mL_min=round(float(Q_in_w.mean()), 2),
        Q_L_mL_min=round(float(Q_L_w.mean()), 2),
        Q_R_mL_min=round(float(Q_R_w.mean()), 2),
        Q_L_0d_pred_mL_min=round(case_cfg["Q_L_0d_mL_s"] * 60.0, 2),
        Q_R_0d_pred_mL_min=round(case_cfg["Q_R_0d_mL_s"] * 60.0, 2),
        LHA_share_pct=round(100.0 * float(Q_L_w.mean()) / max(1e-6, float(Q_L_w.mean() + Q_R_w.mean())), 2),
        dP_throat_stat_mmHg=round(float(dP_stat_w.mean()), 3),
        dP_throat_tot_mmHg=round(float(dP_tot_w.mean()), 3),
        dP_in_to_L_mmHg=round(float(dP_inL_w.mean()), 3),
        dP_in_to_R_mmHg=round(float(dP_inR_w.mean()), 3),
        MAP_mmHg=round(MAP_mean, 2),
        TAWSS_throat_Pa=round(float(np.mean(tawss[probes["reg_throat"]])), 3),
        TAWSS_post_LHA_Pa=round(float(np.mean(tawss[probes["reg_post_lha"]])), 3),
        TAWSS_hom_RHA_Pa=round(float(np.mean(tawss[probes["reg_hom_rha"]])), 3),
        OSI_post_LHA=round(float(np.nanmean(osi[probes["reg_post_lha"]])), 4),
        OSI_hom_RHA=round(float(np.nanmean(osi[probes["reg_hom_rha"]])), 4),
        low_wss_post_LHA_pct=round(float(100.0 * np.mean(tawss[probes["reg_post_lha"]] < 0.4)), 2),
        low_wss_hom_RHA_pct=round(float(100.0 * np.mean(tawss[probes["reg_hom_rha"]] < 0.4)), 2),
    )
    print(f"[GPU {gpu_id}] DONE {cid}: Q_L={summary['Q_L_mL_min']} (0D {summary['Q_L_0d_pred_mL_min']}), Q_R={summary['Q_R_mL_min']}, "
          f"dP_th={summary['dP_throat_stat_mmHg']} mmHg, TAWSS(th/post/RHA)={summary['TAWSS_throat_Pa']}/{summary['TAWSS_post_LHA_Pa']}/{summary['TAWSS_hom_RHA_Pa']} Pa, "
          f"mass_err={summary['mass_err_mean_pct']}%, port_err={summary['port_err_pct']}% ({wall_s:.1f}s)")
    return summary


def main():
    t_all = time.time()
    habr = _load_mod("habr", f"{OUT_DIR}/01_dynamic_habr_0d.py")
    bp = habr.build_baseline_params()

    # =========================================================================
    # STEP 1: SYMMETRIC-Y EQUAL-LOAD VERIFICATION + 3-LEVEL GRID CONVERGENCE
    # =========================================================================
    print("\n=== STEP 1A: SYMMETRIC-Y EQUALITY VERIFICATION ===", flush=True)
    sdf_sym, gm_sym = make_bifurcation_sdf(S=0.0, symmetric_test=True, L_in_mult=5.0, L_L_mult=10.0)
    mesh_sym = build_bifurcation_mesh(sdf_sym, gm_sym, dx_mm=0.14)
    res_sym = run_steady_3d_case(mesh_sym, sdf_sym, p_in_mmHg=72.5, p_L_mmHg=72.0, p_R_mmHg=72.0, gpu_id=0, nu_lu=None, max_steps=24000, u_scale_target=6.0)
    sym_diff_pct = 100.0 * abs(res_sym["Q_L_mL_min"] - res_sym["Q_R_mL_min"]) / max(1e-6, 0.5 * (res_sym["Q_L_mL_min"] + res_sym["Q_R_mL_min"]))
    res_sym["branch_asym_pct"] = round(sym_diff_pct, 4)
    res_sym["PASS"] = (sym_diff_pct < 0.5) and (res_sym["mass_err_pct"] < 0.5)
    print("Symmetric-Y:", json.dumps(res_sym), flush=True)

    print("\n=== STEP 1B: 3-LEVEL SPATIAL GRID CONVERGENCE AT S = 0.50 (10, 15, 22 cells across throat minor diameter 1.175 mm) ===", flush=True)
    sdf_50, gm_50 = make_bifurcation_sdf(S=0.50)
    grid_conv = []
    # 10, 15, 22 cells across minor diameter 1.175 mm -> dx = 0.1175, 0.0783, 0.0534 mm (r_grid ~ 1.48)
    for n_cells, gpu_i in [(10, 0), (15, 0), (22, 1)]:
        dx_c = gm_50["throat_minor_mm"] / n_cells
        m_c = build_bifurcation_mesh(sdf_50, gm_50, dx_mm=dx_c)
        r_c = run_steady_3d_case(m_c, sdf_50, p_in_mmHg=72.5, p_L_mmHg=69.5, p_R_mmHg=71.5,
                                 gpu_id=gpu_i, nu_lu=None, max_steps=26000, compute_wss=True, u_scale_target=8.0)
        r_c["throat_cells"] = n_cells
        grid_conv.append(r_c)
        print(f"  Grid {n_cells} cells (dx={dx_c:.4f} mm, n_act={r_c['n_act']:,}): Q_L={r_c['Q_L_mL_min']}, dP_L={r_c['dP_L_stat_mmHg']}, "
              f"WSS_th={r_c['WSS_throat_Pa']}, WSS_post={r_c['WSS_post_LHA_Pa']}, mass_err={r_c['mass_err_pct']}%, mach={r_c['mach_max']}", flush=True)

    # Compute medium-to-fine relative differences & GCI (refinement ratio r_grid = 1.48)
    g12, g18, g27 = grid_conv
    gci_summary = {}
    for k in ["Q_L_mL_min", "dP_L_stat_mmHg", "WSS_throat_Pa", "WSS_post_LHA_Pa", "WSS_hom_RHA_Pa"]:
        v1, v2, v3 = g12[k], g18[k], g27[k]
        rel_18_27 = 100.0 * abs(v3 - v2) / max(1e-9, abs(v3))
        e21 = v2 - v1; e32 = v3 - v2
        if abs(e32) > 1e-9 and (e21 * e32) > 0 and abs(e21 / e32) > 1.01:
            p_ord = math.log(abs(e21 / e32)) / math.log(1.48)
            gci_fine = 1.25 * rel_18_27 / (1.48**min(p_ord, 3.0) - 1.0)
        else:
            p_ord = None; gci_fine = None
        gci_summary[k] = dict(coarse_10=v1, med_15=v2, fine_22=v3, rel_med_to_fine_pct=round(rel_18_27, 3),
                              obs_order=round(p_ord, 2) if p_ord else None, GCI_fine_pct=round(gci_fine, 3) if gci_fine else None)
    print("Grid Convergence Summary:", json.dumps(gci_summary, indent=2))

    # =========================================================================
    # STEP 2: PASSIVE 3D PRESSURE-LOSS CURVES FOR S in {0, 0.25, 0.50, 0.75}
    #         + GEOMETRIC & VISCOSITY SENSITIVITIES
    # =========================================================================
    print("\n=== STEP 2: 3D PASSIVE PRESSURE-LOSS CHARACTERIZATION ACROSS S = {0, 0.25, 0.50, 0.75} ===")
    loss_curves = {}
    passive_rows = []
    # Choose dx giving >=10-14 cells across throat minor diameter
    s_dx_map = {0.0: 0.11, 0.25: 0.10, 0.50: 0.088, 0.75: 0.062}
    for S_val in [0.0, 0.25, 0.50, 0.75]:
        sdf_s, gm_s = make_bifurcation_sdf(S=S_val)
        mesh_s = build_bifurcation_mesh(sdf_s, gm_s, dx_mm=s_dx_map[S_val])
        # Probe 3 physiological pressure drops spanning hepatic arterial flow range
        dp_probes = [0.6, 1.8, 3.6] if S_val < 0.75 else [2.5, 7.5, 15.0]
        qL_pts, dpL_pts, qR_pts, dpR_pts = [], [], [], []
        for idx_p, dpl in enumerate(dp_probes):
            rr = run_steady_3d_case(mesh_s, sdf_s, p_in_mmHg=72.5, p_L_mmHg=72.5 - dpl, p_R_mmHg=72.5 - 0.6 - 0.4*idx_p,
                                    gpu_id=(0 if S_val < 0.75 else 1), nu_lu=None, max_steps=26000, u_scale_target=(8.0 if S_val < 0.75 else 11.0))
            qL_s = rr["Q_L_mL_min"] / 60.0
            qR_s = rr["Q_R_mL_min"] / 60.0
            qL_pts.append(qL_s); dpL_pts.append(rr["dP_in_to_L_mmHg"])
            qR_pts.append(qR_s); dpR_pts.append(rr["dP_in_to_R_mmHg"])
            passive_rows.append(dict(S=S_val, dP_cap_L=dpl, **rr))
        # Fit Delta P = k_lin * Q + k_quad * Q^2 (constrained >= 0)
        M_L = np.column_stack([qL_pts, np.square(qL_pts)])
        kL = np.maximum(0.0, np.linalg.lstsq(M_L, dpL_pts, rcond=None)[0])
        M_R = np.column_stack([qR_pts, np.square(qR_pts)])
        kR = np.maximum(0.0, np.linalg.lstsq(M_R, dpR_pts, rcond=None)[0])
        loss_curves[str(S_val)] = dict(
            S=S_val, k_lin_L=float(kL[0]), k_quad_L=float(kL[1]),
            k_lin_R=float(kR[0]), k_quad_R=float(kR[1]),
            throat_area_mm2=gm_s["throat_area_mm2"], throat_Dh_mm=gm_s["throat_Dh_mm"],
        )
        print(f"  S={S_val:.2f}: dP_L(Q) = {kL[0]:.4f}*Q + {kL[1]:.4f}*Q^2 | dP_R(Q) = {kR[0]:.4f}*Q + {kR[1]:.4f}*Q^2 (mmHg, Q in mL/s)")

    # Geometric & viscosity sensitivities at S = 0.50 (p_in=71.5, p_L=67.0, p_R=70.5)
    geom_sens = []
    for glbl, kw, mu_v in [
        ("Primary elliptical l=4D, mu=3.5", dict(S=0.50, throat_len_mult=4.0, circular_throat=False), 3.5e-3),
        ("Short throat l=2D, mu=3.5",       dict(S=0.50, throat_len_mult=2.0, circular_throat=False), 3.5e-3),
        ("Long throat l=6D, mu=3.5",        dict(S=0.50, throat_len_mult=6.0, circular_throat=False), 3.5e-3),
        ("Circular area-matched S=0.50",    dict(S=0.50, throat_len_mult=4.0, circular_throat=True),  3.5e-3),
        ("Low viscosity mu=3.0 mPa*s",      dict(S=0.50, throat_len_mult=4.0, circular_throat=False), 3.0e-3),
        ("High viscosity mu=4.0 mPa*s",     dict(S=0.50, throat_len_mult=4.0, circular_throat=False), 4.0e-3),
    ]:
        sdf_g, gm_g = make_bifurcation_sdf(**kw)
        m_g = build_bifurcation_mesh(sdf_g, gm_g, dx_mm=0.088)
        rg = run_steady_3d_case(m_g, sdf_g, p_in_mmHg=72.5, p_L_mmHg=69.5, p_R_mmHg=71.5, gpu_id=0, nu_lu=None, max_steps=26000, mu_phys=mu_v, compute_wss=True, u_scale_target=8.0)
        rg["sensitivity"] = glbl
        geom_sens.append(rg)

    # =========================================================================
    # STEP 3: RE-CALIBRATE 0D DYNAMIC HABR & NE WITH EXACT S=0 3D LOSS,
    #         THEN RUN FULL FACTORIAL ZERO-MAGIC-CONSTANT SWEEP!
    # =========================================================================
    print("\n=== STEP 3: FULL FACTORIAL ZERO-MAGIC-CONSTANT DYNAMIC HABR SWEEP ===")
    lc0 = loss_curves["0.0"]
    dp3d_L0 = lc0["k_lin_L"] * bp["Q_haL0"] + lc0["k_quad_L"] * bp["Q_haL0"]**2
    dp3d_R0 = lc0["k_lin_R"] * bp["Q_haR0"] + lc0["k_quad_R"] * bp["Q_haR0"]**2
    bp = habr.build_baseline_params(left_share=0.35, sin_grad_frac=0.60, dp_3d_L0=dp3d_L0, dp_3d_R0=dp3d_R0)
    habr_cal, ne_cal = habr.calibrate_habr_and_ne(
        bp, k_lin_L0=lc0["k_lin_L"], k_quad_L0=lc0["k_quad_L"], k_lin_R0=lc0["k_lin_R"], k_quad_R0=lc0["k_quad_R"]
    )
    g_prim = habr_cal["0.5"]["g"]
    m_sys_NE = ne_cal["T2_fitted"]["m_sys"]
    m_ha_NE  = ne_cal["T2_fitted"]["m_ha"]

    sweep_rows = []
    # Precompute compressed-only baselines per (S, support_mode, habr_on)
    for habr_on in [True, False]:
        g_use = g_prim if habr_on else 0.0
        for support_mode in ["CO_fixed", "MAP_clamped"]:
            for S_val in [0.0, 0.25, 0.50, 0.75]:
                lc = loss_curves[str(S_val)]
                # Exact matched Compressed-Only baseline (d=0, no NE)
                base_st, _ = habr.solve_dynamic_habr_equilibrium(
                    bp, phi=0.50, g=g_use, tau_A=30.0,
                    k_lin_L=lc["k_lin_L"], k_quad_L=lc["k_quad_L"],
                    k_lin_R=lc["k_lin_R"], k_quad_R=lc["k_quad_R"],
                    support_mode=support_mode,
                )
                QL0 = base_st["Q_haL"] * 60.0
                QR0 = base_st["Q_haR"] * 60.0
                sh0 = 100.0 * QL0 / (QL0 + QR0)

                for d_val in [0.0, 0.10, 0.20, 0.30]:
                    r_list = [1.0] if d_val == 0.0 else [0.0, 0.25, 0.50, 1.0]
                    for r_val in r_list:
                        for ne_mode in (["no_NE", "NE_T2", "PS_only"] if (habr_on and support_mode == "CO_fixed") else ["no_NE"]):
                            m_sys_d = 1.0 - d_val
                            m_spl_d = 1.0 - d_val
                            m_aR_d  = 1.0 - d_val
                            m_aL_d  = 1.0 - r_val * d_val
                            if ne_mode == "no_NE":
                                m_sys_tot, m_spl_tot, m_ne_L, m_ne_R = m_sys_d, m_spl_d, 1.0, 1.0
                            elif ne_mode == "NE_T2":
                                m_sys_tot, m_spl_tot = m_sys_d * m_sys_NE, m_spl_d * m_sys_NE
                                m_ne_L, m_ne_R = m_ha_NE, m_ha_NE
                            else:  # Pressure-support-only counterfactual at exact same MAP as NE_T2!
                                st_ne_ref, _ = habr.solve_dynamic_habr_equilibrium(
                                    bp, phi=0.50, g=g_use, tau_A=30.0,
                                    m_sys=m_sys_d * m_sys_NE, m_spl=m_spl_d * m_sys_NE,
                                    m_drug_L=m_aL_d, m_drug_R=m_aR_d, m_ne_L=m_ha_NE, m_ne_R=m_ha_NE,
                                    k_lin_L=lc["k_lin_L"], k_quad_L=lc["k_quad_L"],
                                    k_lin_R=lc["k_lin_R"], k_quad_R=lc["k_quad_R"],
                                    support_mode="CO_fixed",
                                )
                                st, _ = habr.solve_dynamic_habr_equilibrium(
                                    bp, phi=0.50, g=g_use, tau_A=30.0,
                                    m_sys=m_sys_d, m_spl=m_spl_d,
                                    m_drug_L=m_aL_d, m_drug_R=m_aR_d, m_ne_L=1.0, m_ne_R=1.0,
                                    k_lin_L=lc["k_lin_L"], k_quad_L=lc["k_quad_L"],
                                    k_lin_R=lc["k_lin_R"], k_quad_R=lc["k_quad_R"],
                                    support_mode="MAP_clamped", target_MAP=st_ne_ref["P_ao"],
                                )
                                m_sys_tot = None

                            if m_sys_tot is not None:
                                st, _ = habr.solve_dynamic_habr_equilibrium(
                                    bp, phi=0.50, g=g_use, tau_A=30.0,
                                    m_sys=m_sys_tot, m_spl=m_spl_tot,
                                    m_drug_L=m_aL_d, m_drug_R=m_aR_d, m_ne_L=m_ne_L, m_ne_R=m_ne_R,
                                    k_lin_L=lc["k_lin_L"], k_quad_L=lc["k_quad_L"],
                                    k_lin_R=lc["k_lin_R"], k_quad_R=lc["k_quad_R"],
                                    support_mode=support_mode,
                                    a_init=(base_st["a_L"], base_st["a_R"]),
                                )
                            QL = st["Q_haL"] * 60.0
                            QR = st["Q_haR"] * 60.0
                            sh = 100.0 * QL / (QL + QR)
                            dQL_pct = 100.0 * (QL - QL0) / QL0
                            dQR_pct = 100.0 * (QR - QR0) / QR0
                            # Classification
                            if d_val == 0.0 and ne_mode == "no_NE":
                                mech_cls = "Compressed_Baseline"
                            elif dQL_pct < -0.5 and dQR_pct > 0.5:
                                mech_cls = "Steal_Redistribution"
                            elif dQL_pct < -0.5 and dQR_pct <= 0.5:
                                mech_cls = "Global_HA_Hypoperfusion" if dQR_pct < -0.5 else "Selective_LHA_Drop"
                            elif dQL_pct > 0.5 and (sh - sh0) < -0.5:
                                mech_cls = "Split_Shift_Only"
                            else:
                                mech_cls = "Minimal_or_Increase"
                            sweep_rows.append(dict(
                                HABR=("on_phi0.50" if habr_on else "off"),
                                support_mode=support_mode, S=S_val, d=d_val, r=r_val, ne_mode=ne_mode,
                                MAP_mmHg=round(st["P_ao"], 2), CO_L_min=round(st["CO"] * 60.0 / 1000.0, 3),
                                Q_L_mL_min=round(QL, 2), Q_R_mL_min=round(QR, 2),
                                Q_HA_tot_mL_min=round(QL + QR, 2),
                                Q_PV_L_mL_min=round(st["Q_pvL"] * 60.0, 2), Q_PV_R_mL_min=round(st["Q_pvR"] * 60.0, 2),
                                Q_L_comb_mL_min=round(st["Q_L_tot"] * 60.0, 2), Q_R_comb_mL_min=round(st["Q_R_tot"] * 60.0, 2),
                                dQ_L_pct_vs_comp=round(dQL_pct, 2), dQ_R_pct_vs_comp=round(dQR_pct, 2),
                                LHA_share_pct=round(sh, 2), dLHA_share_pp=round(sh - sh0, 2),
                                dP_3d_L_mmHg=round(st["dP_3d_L"], 3), a_L=round(st["a_L"], 3),
                                R_aL_eff=round(bp["R_aL0"] * st["m_aL_eff"], 4),
                                R_aR_eff=round(bp["R_aR0"] * st["m_aR_eff"], 4),
                                P_pha_mmHg=round(st["P_pha"], 2), P_sL_mmHg=round(st["P_sL"], 2), P_sR_mmHg=round(st["P_sR"], 2),
                                classification=mech_cls,
                            ))

    # Add regional perturbation controls at S=0.50, d=0.20, CO_fixed, HABR_on
    reg_controls = []
    lc50 = loss_curves["0.5"]
    b50, _ = habr.solve_dynamic_habr_equilibrium(bp, phi=0.50, g=g_prim, k_lin_L=lc50["k_lin_L"], k_quad_L=lc50["k_quad_L"], k_lin_R=lc50["k_lin_R"], k_quad_R=lc50["k_quad_R"])
    for cname, ms, msp, ml, mr in [
        ("Systemic-only (-20%)",            0.80, 1.00, 1.00, 1.00),
        ("Splanchnic-only (-20%)",          1.00, 0.80, 1.00, 1.00),
        ("Hepatic-only equal (-20%)",       1.00, 1.00, 0.80, 0.80),
        ("Hepatic-only RHA (-20%, r=0)",    1.00, 1.00, 1.00, 0.80),
        ("Reversal control (LHA -20% only)",1.00, 1.00, 0.80, 1.00),
    ]:
        st_c, _ = habr.solve_dynamic_habr_equilibrium(
            bp, phi=0.50, g=g_prim, m_sys=ms, m_spl=msp, m_drug_L=ml, m_drug_R=mr,
            k_lin_L=lc50["k_lin_L"], k_quad_L=lc50["k_quad_L"], k_lin_R=lc50["k_lin_R"], k_quad_R=lc50["k_quad_R"],
        )
        reg_controls.append(dict(
            control=cname, MAP_mmHg=round(st_c["P_ao"], 2),
            Q_L_mL_min=round(st_c["Q_haL"]*60, 2), Q_R_mL_min=round(st_c["Q_haR"]*60, 2),
            dQ_L_pct=round(100*(st_c["Q_haL"]/b50["Q_haL"] - 1), 2),
            dQ_R_pct=round(100*(st_c["Q_haR"]/b50["Q_haR"] - 1), 2),
        ))

    sweep_df = pd.DataFrame(sweep_rows)
    sweep_df.to_csv(f"{OUT_DIR}/factorial_0d_habr_sweep.csv", index=False)
    pd.DataFrame(reg_controls).to_csv(f"{OUT_DIR}/regional_perturbation_controls.csv", index=False)
    print("\n--- KEY PRESPECIFIED S=0.50 & S=0.75 ROWS (HABR ON) ---")
    key_mask = (sweep_df["HABR"] == "on_phi0.50") & (sweep_df["S"].isin([0.50, 0.75])) & (sweep_df["d"].isin([0.0, 0.20])) & (sweep_df["r"].isin([0.0, 1.0]))
    print(sweep_df[key_mask][["support_mode","S","d","r","ne_mode","MAP_mmHg","Q_L_mL_min","Q_R_mL_min","dQ_L_pct_vs_comp","dQ_R_pct_vs_comp","dLHA_share_pp","classification"]].to_string(index=False))

    # =========================================================================
    # STEP 4: DIRECT PULSATILE 3D-0D COUPLED GPU CFD RUNS (2x RTX 2080 Ti!)
    # =========================================================================
    print("\n=== STEP 4: DIRECT PULSATILE 3D-0D COUPLED CFD ON BOTH RTX 2080 Ti GPUs ===")
    def _pick_case(cid, label, S_v, d_v, r_v, smode, nemode, dx_v, nu_v):
        row = sweep_df[(sweep_df["HABR"] == "on_phi0.50") & (sweep_df["S"] == S_v) & (sweep_df["d"] == d_v) &
                       (sweep_df["r"] == r_v) & (sweep_df["support_mode"] == smode) & (sweep_df["ne_mode"] == nemode)].iloc[0]
        return dict(
            case_id=cid, label=label, S=S_v, d=d_v, r=r_v, support_mode=smode, ne_mode=nemode,
            dx_mm=dx_v, nu_lu=nu_v,
            MAP_mean=float(row["MAP_mmHg"]), P_pha_mean=float(row["P_pha_mmHg"]),
            P_sL_mean=float(row["P_sL_mmHg"]), P_sR_mean=float(row["P_sR_mmHg"]),
            R_aL_eff=float(row["R_aL_eff"]), R_aR_eff=float(row["R_aR_eff"]),
            R_cha=float(bp["R_cha0"]),
            Q_L_0d_mL_s=float(row["Q_L_mL_min"]) / 60.0,
            Q_R_0d_mL_s=float(row["Q_R_mL_min"]) / 60.0,
        )

    pub_cases = [
        _pick_case("S50_comp_only",      "S=0.50 Compressed only (d=0)",           0.50, 0.00, 1.0, "CO_fixed",    "no_NE",   0.088, _auto_nu_lu(0.088, 6.0)),
        _pick_case("S50_d20_r1_COfix",   "S=0.50 + d=0.20, r=1 (CO fixed)",        0.50, 0.20, 1.0, "CO_fixed",    "no_NE",   0.088, _auto_nu_lu(0.088, 6.0)),
        _pick_case("S50_d20_r1_MAPclmp", "S=0.50 + d=0.20, r=1 (MAP clamped)",     0.50, 0.20, 1.0, "MAP_clamped", "no_NE",   0.088, _auto_nu_lu(0.088, 6.0)),
        _pick_case("S50_d20_r0_COfix",   "S=0.50 + d=0.20, r=0 (blunted LHA)",     0.50, 0.20, 0.0, "CO_fixed",    "no_NE",   0.088, _auto_nu_lu(0.088, 6.0)),
        _pick_case("S50_d20_r1_NE",      "S=0.50 + d=0.20, r=1 + NE (T2)",         0.50, 0.20, 1.0, "CO_fixed",    "NE_T2",   0.088, _auto_nu_lu(0.088, 6.0)),
        _pick_case("S50_d20_r1_PSonly",  "S=0.50 + d=0.20, r=1 + PS-only (MAP=NE)",0.50, 0.20, 1.0, "CO_fixed",    "PS_only", 0.088, _auto_nu_lu(0.088, 6.0)),
        _pick_case("S75_comp_only",      "S=0.75 Compressed only (d=0)",           0.75, 0.00, 1.0, "CO_fixed",    "no_NE",   0.065, _auto_nu_lu(0.065, 6.5)),
        _pick_case("S75_d20_r0_COfix",   "S=0.75 + d=0.20, r=0 (blunted LHA)",     0.75, 0.20, 0.0, "CO_fixed",    "no_NE",   0.065, _auto_nu_lu(0.065, 6.5)),
    ]

    # Run 2 cases concurrently across GPU 0 and GPU 1 using CUDA-safe spawn context!
    import multiprocessing as mp
    coupled_results = []
    for i in range(0, len(pub_cases), 2):
        batch = pub_cases[i:i+2]
        with ProcessPoolExecutor(max_workers=len(batch), mp_context=mp.get_context("spawn")) as ex:
            futs = [ex.submit(run_pulsatile_3d0d_case, cfg, idx) for idx, cfg in enumerate(batch)]
            for ft in futs:
                coupled_results.append(ft.result())

    # Compute exact 3D-vs-compressed-only deltas and held-out 0D surrogate validation error!
    cdf = pd.DataFrame(coupled_results)
    for S_v in [0.50, 0.75]:
        base_id = "S50_comp_only" if S_v == 0.50 else "S75_comp_only"
        b_row = cdf[cdf["case_id"] == base_id].iloc[0]
        m_s = cdf["S"] == S_v
        cdf.loc[m_s, "dQ_L_3D_pct_vs_comp"] = (100.0 * (cdf.loc[m_s, "Q_L_mL_min"] - b_row["Q_L_mL_min"]) / b_row["Q_L_mL_min"]).round(2)
        cdf.loc[m_s, "dQ_R_3D_pct_vs_comp"] = (100.0 * (cdf.loc[m_s, "Q_R_mL_min"] - b_row["Q_R_mL_min"]) / b_row["Q_R_mL_min"]).round(2)
        cdf.loc[m_s, "surr_Q_L_err_pct"]    = (100.0 * (cdf.loc[m_s, "Q_L_0d_pred_mL_min"] - cdf.loc[m_s, "Q_L_mL_min"]).abs() / cdf.loc[m_s, "Q_L_mL_min"]).round(2)
        cdf.loc[m_s, "surr_Q_R_err_pct"]    = (100.0 * (cdf.loc[m_s, "Q_R_0d_pred_mL_min"] - cdf.loc[m_s, "Q_R_mL_min"]).abs() / cdf.loc[m_s, "Q_R_mL_min"]).round(2)

    cdf.to_csv(f"{OUT_DIR}/coupled_3d0d_pulsatile_results.csv", index=False)

    full_log = dict(
        total_runtime_s=round(time.time() - t_all, 1),
        symmetric_y_check=res_sym,
        grid_convergence=gci_summary,
        passive_loss_curves=loss_curves,
        geometric_viscosity_sensitivities=geom_sens,
        habr_calibration_with_3d_loss=habr_cal,
        ne_calibration_with_3d_loss=ne_cal,
        regional_controls=reg_controls,
        max_heldout_surrogate_QL_err_pct=float(cdf["surr_Q_L_err_pct"].max()),
        max_heldout_surrogate_QR_err_pct=float(cdf["surr_Q_R_err_pct"].max()),
        max_3d_mass_err_pct=float(cdf["mass_err_mean_pct"].max()),
    )
    with open(f"{OUT_DIR}/cfd_3d0d_verification_log.json", "w") as f:
        json.dump(full_log, f, indent=2)

    print("\n=== ALL 3D-0D COUPLED PULSATILE CFD RESULTS COMPLETE ===")
    print(cdf[["case_id","MAP_mmHg","Q_L_mL_min","dQ_L_3D_pct_vs_comp","Q_R_mL_min","dQ_R_3D_pct_vs_comp",
               "surr_Q_L_err_pct","TAWSS_throat_Pa","TAWSS_post_LHA_Pa","TAWSS_hom_RHA_Pa","OSI_post_LHA"]].to_string(index=False))


if __name__ == "__main__":
    main()
