#!/usr/bin/env python3
"""Dual-GPU Coupled 3D-0D Pulsatile CFD with Peak-Systolic 3D Velocity Export (for VTK/ParaView Streamlines).

Supports:
  - Full 2-beat run for new patients (appends to patient_specific_cfd_results.csv + saves field_3d_*.npz & vel_3d_*.npz)
  - --vel-only fast 1-beat pass for already-computed patients (exports vel_3d_*.npz without touching CSV or field_3d_*.npz)
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import multiprocessing as mp
import pathlib
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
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


def run_patient_case_with_vel(cfg: dict, gpu_id: int = 0) -> dict:
    cp.cuda.Device(gpu_id).use()
    cfd = _load_mod("cfd", REF_DIR / "03_run_3d0d_bifurcation_cfd.py")
    bmk = _load_mod("bmk", REF_DIR / "02_lbm_3d_gpu_benchmarks.py")
    p3d = _load_mod("p3d", BASE_DIR / "03_run_patient_specific_3d0d.py")
    K_COL, K_STR, K_MAC = bmk._K_COLLIDE, bmk._K_STREAM, bmk._K_MACRO

    cid = cfg["cid"]
    state_id = cfg["state_id"]
    dx_mm = cfg["dx_mm"]
    nu_lu = cfg["nu_lu"]
    vel_only = bool(cfg.get("vel_only", False))

    mesh, eval_sdf = p3d.build_patient_mesh(cid, dx_mm=dx_mm)
    meta = mesh["meta"]
    probes = p3d.build_wall_probes_sdf(mesh, eval_sdf)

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

    n_in, n_L, n_R = meta["n_in"], meta["n_L"], meta["n_R"]
    p_in_samp = meta["p_in"][0] + 2.6 * n_in
    p_L_samp = meta["p_L"][-1] - 2.6 * n_L
    p_R_samp = meta["p_R"][-1] - 2.6 * n_R
    samp_in = p3d.make_cross_section_sampler_pts(mesh, p_in_samp, n_in, 1.25 * meta["r_in"][0])
    samp_L = p3d.make_cross_section_sampler_pts(mesh, p_L_samp, n_L, 1.25 * meta["r_L"][-1])
    samp_R = p3d.make_cross_section_sampler_pts(mesh, p_R_samp, n_R, 1.25 * meta["r_R"][-1])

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

    n_beats = 1 if vel_only else 2
    n_w = len(probes["w_idx"])
    prev_QL_w = None
    prev_QR_w = None
    peak_q_in = -1.0
    peak_phase_idx = 0
    peak_vel = None

    for beat in range(n_beats):
        Q_in_w = np.zeros(n_phases); Q_L_w = np.zeros(n_phases); Q_R_w = np.zeros(n_phases)
        P_in_w = np.zeros(n_phases); P_L_w = np.zeros(n_phases); P_R_w = np.zeros(n_phases)
        sum_tmag = np.zeros(n_w)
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
                    if not vel_only:
                        tx, ty, tz = p3d.compute_wall_shear_pa_patient(probes, ux_c, uy_c, uz_c, u_scale, dx_mm)
                        sum_tmag += np.sqrt(tx**2 + ty**2 + tz**2)
                    if Q_in_w[s_ptr] > peak_q_in:
                        peak_q_in = float(Q_in_w[s_ptr])
                        peak_phase_idx = int(s_ptr)
                        peak_vel = (
                            (ux_c * u_scale).astype(np.float32),
                            (uy_c * u_scale).astype(np.float32),
                            (uz_c * u_scale).astype(np.float32),
                        )
                s_ptr += 1

        beat_diff_QL = 999.0 if prev_QL_w is None else 100.0 * float(np.max(np.abs(Q_L_w - prev_QL_w)) / max(1e-6, Q_L_w.mean()))
        beat_diff_QR = 999.0 if prev_QR_w is None else 100.0 * float(np.max(np.abs(Q_R_w - prev_QR_w)) / max(1e-6, Q_R_w.mean()))
        prev_QL_w = Q_L_w.copy()
        prev_QR_w = Q_R_w.copy()
        print(f"  [GPU {gpu_id} {cid} {state_id} dx={dx_mm} beat {beat}] Q_in={Q_in_w.mean():.1f}, Q_L={Q_L_w.mean():.2f}, Q_R={Q_R_w.mean():.2f}, mach={mach_peak:.3f}, drho={drho_peak:.2f}%", flush=True)

    cp.cuda.Device(gpu_id).synchronize()
    wall_s = time.time() - t0

    np.savez_compressed(
        BASE_DIR / f"vel_3d_{cid}_{state_id}_dx{dx_mm:.3f}.npz",
        ux_m_s=peak_vel[0], uy_m_s=peak_vel[1], uz_m_s=peak_vel[2],
        coords=mesh["coords"], nx=mesh["nx"], ny=mesh["ny"], nz=mesh["nz"],
        x0=mesh["x0"], y0=mesh["y0"], z0=mesh["z0"], dx_mm=dx_mm,
        peak_phase_idx=peak_phase_idx, Q_in_peak_mL_min=peak_q_in,
    )

    if vel_only:
        return dict(cid=cid, state_id=state_id, wall_s=round(wall_s, 1), vel_exported=True)

    tawss = sum_tmag / n_phases
    mass_err_mean = 100.0 * abs(Q_in_w.mean() - (Q_L_w.mean() + Q_R_w.mean())) / max(1e-6, abs(Q_in_w.mean()))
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
    return run_patient_case_with_vel(cfg, gpu_id=gid)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cids", nargs="+", required=True)
    parser.add_argument("--states", nargs="+", default=None)
    parser.add_argument("--vel-only", action="store_true")
    args = parser.parse_args()

    p3d = _load_mod("p3d", BASE_DIR / "03_run_patient_specific_3d0d.py")
    habr = _load_mod("habr", REF_DIR / "01_dynamic_habr_0d.py")
    bp = habr.build_baseline_params()
    sweep_df = pd.read_csv(REF_DIR / "factorial_0d_habr_sweep.csv")
    reg_controls = pd.read_csv(REF_DIR / "regional_perturbation_controls.csv").to_dict("records")
    states = p3d.build_state_configs(sweep_df, reg_controls, bp)
    if args.states:
        states = [s for s in states if s["state_id"] in set(args.states)]

    csv_path = BASE_DIR / "patient_specific_cfd_results.csv"
    existing = pd.read_csv(csv_path) if csv_path.exists() else pd.DataFrame()
    done_keys = set(zip(existing.get("cid", []), existing.get("state_id", []))) if len(existing) else set()

    todo = []
    for cid in args.cids:
        for st in states:
            if args.vel_only:
                vp = BASE_DIR / f"vel_3d_{cid}_{st['state_id']}_dx0.115.npz"
                if not vp.exists():
                    j = dict(st); j["cid"] = cid; j["dx_mm"] = 0.115; j["nu_lu"] = 0.0014; j["vel_only"] = True
                    todo.append(j)
            else:
                if (cid, st["state_id"]) not in done_keys:
                    j = dict(st); j["cid"] = cid; j["dx_mm"] = 0.115; j["nu_lu"] = 0.0014; j["vel_only"] = False
                    todo.append(j)

    print(f"03b todo={len(todo)} (vel_only={args.vel_only})", flush=True)
    results = existing.to_dict("records") if len(existing) else []
    ctx = mp.get_context("spawn")
    for b_start in range(0, len(todo), 2):
        batch = todo[b_start : b_start + 2]
        with ProcessPoolExecutor(max_workers=len(batch), mp_context=ctx) as ex:
            batch_res = list(ex.map(_worker, [(cfg, idx % 2) for idx, cfg in enumerate(batch)]))
        if not args.vel_only:
            results.extend(batch_res)
            df = pd.DataFrame(results)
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
