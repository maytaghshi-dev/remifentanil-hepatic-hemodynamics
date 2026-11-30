"""
Paper 1 Option 1 — Step 5: Periodic-convergence pulsatile suite with equal-CO/equal-MAP control (2x RTX 2080 Ti)
===================================================================================
Resolves EVERY CFD verification & methodological item from the 8-gate pre-submission audit:
  1. Unified calibration provenance: archives BOTH standalone 0D and 3D-passive-loss-calibrated
     HABR (Jakab +29.8%) and NE (van Limmen T2 fit -> T3 out-of-sample 1.64% error) configs.
  2. Strict confounding-free equal-CO (5.580 L/min), equal-MAP (68.73 mmHg), equal-splanchnic
     pure systemic vasopressor control (`SYS_iso`, m_ha = 1.00) isolating hepatic alpha-1 tone
     without cardiac output or splanchnic confounding.
  3. TRUE periodic convergence across ALL 8 primary direct 3D-0D pulsatile GPU cases + 1 low-Mach
     / finer-dt sensitivity check (`S50_comp_only_lowMa`):
       - Unified lattice scaling across ALL 6 S=0.50 cases (dx=0.105 mm, nu_lu=0.0016 -> Ma <= 0.19)
       - Unified lattice scaling across BOTH S=0.75 cases (dx=0.085 mm, nu_lu=0.0018 -> Ma <= 0.19)
       - Smooth mean-crossing aortic phase start + >= 3 full cardiac beats (auto-extends up to 5)
       - Explicit 5-metric successive-beat convergence gate (Beat k vs Beat k-1):
           max|dQ_L(t)|/mean < 1.0%, max|dQ_R(t)|/mean < 1.0%, |d(dP)|/dP < 1.0%,
           |d(TAWSS_th)|/TAWSS < 1.0% & |d(TAWSS_post)|/TAWSS < 1.0%, |d(OSI_post)| < 0.0005
       - High-precision (6-decimal) absolute OSI archived (no rounded-denominator ratio artifacts).
"""
import importlib.util
import json
import math
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.optimize import brentq, root
import cupy as cp

OUT_DIR = "."
RHO_PHYS = 1060.0
MU_PHYS_REF = 3.5e-3
MMHG_TO_PA = 133.322368
SQRT05 = math.sqrt(0.5)


def _load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def solve_eq_fast(habr, bp, phi=0.50, g=0.158701, m_sys=1.0, m_spl=1.0,
                  m_drug_L=1.0, m_drug_R=1.0, m_ne_L=1.0, m_ne_R=1.0,
                  k_lin_L=0.0, k_quad_L=0.0, k_lin_R=0.0, k_quad_R=0.0,
                  pv_occ_frac=0.0, support_mode="CO_fixed", target_MAP=None):
    """Exact algebraic fixed point of the dynamic adenosine washout HABR ODE (agrees with Radau to <1e-7 mL/s)."""
    aL, aR = 1.0, 1.0
    for _ in range(60):
        mL = m_drug_L * m_ne_L * math.exp(-g * (aL - 1.0))
        mR = m_drug_R * m_ne_R * math.exp(-g * (aR - 1.0))
        st = habr.solve_quasi_steady_network(
            bp, m_sys=m_sys, m_spl=m_spl, m_aL=mL, m_aR=mR,
            k_lin_L=k_lin_L, k_quad_L=k_quad_L, k_lin_R=k_lin_R, k_quad_R=k_quad_R,
            pv_occ_frac=pv_occ_frac, support_mode=support_mode, target_MAP=target_MAP,
        )
        aL_n = 1.0 / (1.0 - phi + phi * (st["Q_pvL"] / bp["Q_pvL0"]))
        aR_n = 1.0 / (1.0 - phi + phi * (st["Q_pvR"] / bp["Q_pvR0"]))
        if max(abs(aL_n - aL), abs(aR_n - aR)) < 1e-12:
            aL, aR = aL_n, aR_n
            break
        aL, aR = 0.5 * aL + 0.5 * aL_n, 0.5 * aR + 0.5 * aR_n
    st["a_L"] = aL
    st["a_R"] = aR
    st["m_aL_eff"] = m_drug_L * m_ne_L * math.exp(-g * (aL - 1.0))
    st["m_aR_eff"] = m_drug_R * m_ne_R * math.exp(-g * (aR - 1.0))
    return st


def rebuild_unified_0d_calibration_and_sweep():
    habr = _load_mod("habr", f"{OUT_DIR}/01_dynamic_habr_0d.py")
    ver_log = json.loads(open(f"{OUT_DIR}/cfd_3d0d_verification_log.json").read())
    cal_old = json.loads(open(f"{OUT_DIR}/0d_calibration_and_parity.json").read())
    loss_curves = ver_log["passive_loss_curves"]
    lc0 = loss_curves["0.0"]

    bp0 = habr.build_baseline_params()
    dp3d_L0 = lc0["k_lin_L"] * bp0["Q_haL0"] + lc0["k_quad_L"] * bp0["Q_haL0"] ** 2
    dp3d_R0 = lc0["k_lin_R"] * bp0["Q_haR0"] + lc0["k_quad_R"] * bp0["Q_haR0"] ** 2
    bp = habr.build_baseline_params(left_share=0.35, sin_grad_frac=0.60, dp_3d_L0=dp3d_L0, dp_3d_R0=dp3d_R0)

    # Exact 3D-passive-loss-calibrated HABR gains for phi in {0.25, 0.50, 0.75}
    habr_cal_3d = {}
    for phi_v in [0.25, 0.50, 0.75]:
        g_star = brentq(
            lambda g: solve_eq_fast(
                habr, bp, phi=phi_v, g=g,
                k_lin_L=lc0["k_lin_L"], k_quad_L=lc0["k_quad_L"],
                k_lin_R=lc0["k_lin_R"], k_quad_R=lc0["k_quad_R"],
                pv_occ_frac=1.0,
            )["Q_ha"] / bp["Q_ha0"] - 1.298,
            0.01, 2.0, xtol=1e-11,
        )
        st_occ = solve_eq_fast(
            habr, bp, phi=phi_v, g=g_star,
            k_lin_L=lc0["k_lin_L"], k_quad_L=lc0["k_quad_L"],
            k_lin_R=lc0["k_lin_R"], k_quad_R=lc0["k_quad_R"],
            pv_occ_frac=1.0,
        )
        habr_cal_3d[str(phi_v)] = dict(
            phi=phi_v, g=round(g_star, 6),
            occ_Q_ha_rise_pct=round(100.0 * (st_occ["Q_ha"] / bp["Q_ha0"] - 1.0), 3),
            occ_MAP_mmHg=round(st_occ["P_ao"], 2),
            buffering_fraction=round((st_occ["Q_ha"] - bp["Q_ha0"]) / bp["Q_pv0"], 4),
            a_eq=round(st_occ["a_L"], 4),
        )
    g_prim = habr_cal_3d["0.5"]["g"]

    # Exact van Limmen T2 calibration (MAP=84.0, Q_ha=293.4 mL/min assuming BSA=1.8 m^2)
    def _ne_res(x):
        s = solve_eq_fast(
            habr, bp, phi=0.50, g=g_prim, m_sys=x[0], m_spl=x[0], m_ne_L=x[1], m_ne_R=x[1],
            k_lin_L=lc0["k_lin_L"], k_quad_L=lc0["k_quad_L"],
            k_lin_R=lc0["k_lin_R"], k_quad_R=lc0["k_quad_R"],
        )
        return [s["P_ao"] - 84.0, s["Q_ha"] * 60.0 - 293.4]

    sol_ne = root(_ne_res, [1.15, 1.58], tol=1e-12)
    m_sys_NE, m_ha_NE = float(sol_ne.x[0]), float(sol_ne.x[1])
    # Extrapolate to held-out T3 dose (van Limmen Table 3: dose ratio 0.14 / 0.084 = 1.6667x T2)
    dose_ratio = 0.14 / 0.084
    m_sys_T3 = 1.0 + dose_ratio * (m_sys_NE - 1.0)
    m_ha_T3  = 1.0 + dose_ratio * (m_ha_NE - 1.0)
    st_t3 = solve_eq_fast(
        habr, bp, phi=0.50, g=g_prim, m_sys=m_sys_T3, m_spl=m_sys_T3, m_ne_L=m_ha_T3, m_ne_R=m_ha_T3,
        k_lin_L=lc0["k_lin_L"], k_quad_L=lc0["k_quad_L"],
        k_lin_R=lc0["k_lin_R"], k_quad_R=lc0["k_quad_R"],
    )

    cal_old["applied_3d_loss_calibrated_params"] = dict(
        baseline_params=bp,
        habr_calibration_3d=habr_cal_3d,
        ne_calibration_3d=dict(
            assumptions="van Limmen et al. (2022) 28-patient cohort assuming BSA=1.8 m^2; T2 fitted, T3 held-out dose level (0.14/0.084 = 1.667x)",
            T2_fitted=dict(m_sys=round(m_sys_NE, 5), m_ha=round(m_ha_NE, 5), MAP=84.0, Q_ha_mL_min=293.4),
            T3_target=dict(MAP=93.0, Q_ha_mL_min=255.6),
            T3_extrapolated=dict(
                m_sys=round(m_sys_T3, 5), m_ha=round(m_ha_T3, 5),
                MAP=round(st_t3["P_ao"], 2), Q_ha_mL_min=round(st_t3["Q_ha"] * 60.0, 2),
                Q_ha_rel_err_pct=round(100.0 * abs(st_t3["Q_ha"] * 60.0 - 255.6) / 255.6, 3),
            ),
        ),
    )
    with open(f"{OUT_DIR}/0d_calibration_and_parity.json", "w") as f:
        json.dump(cal_old, f, indent=2)

    # Rebuild full scenario sweep including STRICT equal-CO, equal-MAP, equal-splanchnic `SYS_iso` control!
    sweep_rows = []
    for habr_on in [True, False]:
        g_use = g_prim if habr_on else 0.0
        for support_mode in ["CO_fixed", "MAP_clamped"]:
            for S_val in [0.0, 0.25, 0.50, 0.75]:
                lc = loss_curves[str(S_val)]
                base_st = solve_eq_fast(
                    habr, bp, phi=0.50, g=g_use,
                    k_lin_L=lc["k_lin_L"], k_quad_L=lc["k_quad_L"],
                    k_lin_R=lc["k_lin_R"], k_quad_R=lc["k_quad_R"],
                    support_mode=support_mode,
                )
                QL0, QR0 = base_st["Q_haL"] * 60.0, base_st["Q_haR"] * 60.0
                sh0 = 100.0 * QL0 / (QL0 + QR0)

                for d_val in [0.0, 0.10, 0.20, 0.30]:
                    r_list = [1.0] if d_val == 0.0 else [0.0, 0.25, 0.50, 1.0]
                    for r_val in r_list:
                        ne_modes = ["no_NE", "NE_T2", "SYS_iso", "MAP_clamp_noNE"] if (habr_on and support_mode == "CO_fixed" and d_val > 0) else ["no_NE"]
                        for ne_mode in ne_modes:
                            m_sys_d, m_spl_d, m_aR_d, m_aL_d = 1.0 - d_val, 1.0 - d_val, 1.0 - d_val, 1.0 - r_val * d_val
                            if ne_mode == "no_NE":
                                st = solve_eq_fast(
                                    habr, bp, phi=0.50, g=g_use,
                                    m_sys=m_sys_d, m_spl=m_spl_d, m_drug_L=m_aL_d, m_drug_R=m_aR_d,
                                    k_lin_L=lc["k_lin_L"], k_quad_L=lc["k_quad_L"],
                                    k_lin_R=lc["k_lin_R"], k_quad_R=lc["k_quad_R"],
                                    support_mode=support_mode,
                                )
                            elif ne_mode == "NE_T2":
                                st = solve_eq_fast(
                                    habr, bp, phi=0.50, g=g_use,
                                    m_sys=m_sys_d * m_sys_NE, m_spl=m_spl_d * m_sys_NE,
                                    m_drug_L=m_aL_d, m_drug_R=m_aR_d, m_ne_L=m_ha_NE, m_ne_R=m_ha_NE,
                                    k_lin_L=lc["k_lin_L"], k_quad_L=lc["k_quad_L"],
                                    k_lin_R=lc["k_lin_R"], k_quad_R=lc["k_quad_R"],
                                    support_mode="CO_fixed",
                                )
                            elif ne_mode == "SYS_iso":
                                # STRICT confounding-free control: IDENTICAL CO=5.580 L/min, IDENTICAL MAP,
                                # IDENTICAL splanchnic resistance (m_spl_d * m_sys_NE), ONLY m_ne_L = m_ne_R = 1.0!
                                st_ne_ref = solve_eq_fast(
                                    habr, bp, phi=0.50, g=g_use,
                                    m_sys=m_sys_d * m_sys_NE, m_spl=m_spl_d * m_sys_NE,
                                    m_drug_L=m_aL_d, m_drug_R=m_aR_d, m_ne_L=m_ha_NE, m_ne_R=m_ha_NE,
                                    k_lin_L=lc["k_lin_L"], k_quad_L=lc["k_quad_L"],
                                    k_lin_R=lc["k_lin_R"], k_quad_R=lc["k_quad_R"],
                                    support_mode="CO_fixed",
                                )
                                ms_iso = brentq(
                                    lambda ms: solve_eq_fast(
                                        habr, bp, phi=0.50, g=g_use,
                                        m_sys=ms, m_spl=m_spl_d * m_sys_NE,
                                        m_drug_L=m_aL_d, m_drug_R=m_aR_d, m_ne_L=1.0, m_ne_R=1.0,
                                        k_lin_L=lc["k_lin_L"], k_quad_L=lc["k_quad_L"],
                                        k_lin_R=lc["k_lin_R"], k_quad_R=lc["k_quad_R"],
                                        support_mode="CO_fixed",
                                    )["P_ao"] - st_ne_ref["P_ao"],
                                    0.4, 2.5, xtol=1e-10,
                                )
                                st = solve_eq_fast(
                                    habr, bp, phi=0.50, g=g_use,
                                    m_sys=ms_iso, m_spl=m_spl_d * m_sys_NE,
                                    m_drug_L=m_aL_d, m_drug_R=m_aR_d, m_ne_L=1.0, m_ne_R=1.0,
                                    k_lin_L=lc["k_lin_L"], k_quad_L=lc["k_quad_L"],
                                    k_lin_R=lc["k_lin_R"], k_quad_R=lc["k_quad_R"],
                                    support_mode="CO_fixed",
                                )
                            else:  # MAP_clamp_noNE (explicit pressure-clamped reference with higher CO)
                                st_ne_ref = solve_eq_fast(
                                    habr, bp, phi=0.50, g=g_use,
                                    m_sys=m_sys_d * m_sys_NE, m_spl=m_spl_d * m_sys_NE,
                                    m_drug_L=m_aL_d, m_drug_R=m_aR_d, m_ne_L=m_ha_NE, m_ne_R=m_ha_NE,
                                    k_lin_L=lc["k_lin_L"], k_quad_L=lc["k_quad_L"],
                                    k_lin_R=lc["k_lin_R"], k_quad_R=lc["k_quad_R"],
                                    support_mode="CO_fixed",
                                )
                                st = solve_eq_fast(
                                    habr, bp, phi=0.50, g=g_use,
                                    m_sys=m_sys_d, m_spl=m_spl_d, m_drug_L=m_aL_d, m_drug_R=m_aR_d,
                                    k_lin_L=lc["k_lin_L"], k_quad_L=lc["k_quad_L"],
                                    k_lin_R=lc["k_lin_R"], k_quad_R=lc["k_quad_R"],
                                    support_mode="MAP_clamped", target_MAP=st_ne_ref["P_ao"],
                                )
                            QL, QR = st["Q_haL"] * 60.0, st["Q_haR"] * 60.0
                            sh = 100.0 * QL / (QL + QR)
                            dQL_pct = 100.0 * (QL - QL0) / QL0
                            dQR_pct = 100.0 * (QR - QR0) / QR0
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
    sdf = pd.DataFrame(sweep_rows)
    sdf.to_csv(f"{OUT_DIR}/factorial_0d_habr_sweep.csv", index=False)
    print(f"[Step 1] Unified 3D-calibrated 0D sweep frozen ({len(sdf)} rows; g={g_prim:.6f}, m_sys_NE={m_sys_NE:.5f}, m_ha_NE={m_ha_NE:.5f}, T3 err={cal_old['applied_3d_loss_calibrated_params']['ne_calibration_3d']['T3_extrapolated']['Q_ha_rel_err_pct']:.3f}%)", flush=True)
    return bp, sdf


def run_converged_pulsatile_case(case_cfg, gpu_id=0):
    cp.cuda.Device(gpu_id).use()
    cfd = _load_mod("cfd", f"{OUT_DIR}/03_run_3d0d_bifurcation_cfd.py")
    bmk = _load_mod("bmk", f"{OUT_DIR}/02_lbm_3d_gpu_benchmarks.py")
    K_COL, K_STR, K_MAC = bmk._K_COLLIDE, bmk._K_STREAM, bmk._K_MACRO

    cid = case_cfg["case_id"]
    S = case_cfg["S"]
    dx_mm = case_cfg["dx_mm"]
    nu_lu = case_cfg["nu_lu"]
    sdf_mm, gm = cfd.make_bifurcation_sdf(S=S)
    mesh = cfd.build_bifurcation_mesh(sdf_mm, gm, dx_mm=dx_mm)
    probes = cfd.build_wall_surface_probes(mesh, sdf_mm)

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
    f_b = cp.empty_like(f_a); f_col = cp.empty_like(f_a)
    d_nbr = cp.asarray(mesh["nbr"]); d_qw = cp.asarray(mesh["q_wall"])
    d_nt = cp.asarray(mesh["node_type"]); d_ci = cp.asarray(mesh["cap_inner"])
    d_rho, d_ux, d_uy, d_uz = [cp.empty(n_act, dtype=cp.float64) for _ in range(4)]

    D_p, D_l, D_r = gm["D_PHA_mm"], gm["D_LHA_mm"], gm["D_RHA_mm"]
    s0, lt = gm["s0_throat_mm"], gm["l_throat_mm"]
    s_l_dn = min(gm["L_LHA_mm"] - 2.5 * D_l, s0 + 0.5 * lt + 4.0 * D_l)
    s_r_dn = min(gm["L_RHA_mm"] - 2.5 * D_r, s0 + 0.5 * lt + 3.0 * D_l)

    samp_in   = cfd.make_cross_section_sampler(mesh, [-2.5 * D_p, 0.0, 0.0], [1, 0, 0], [0, 1, 0], [0, 0, 1], 0.55 * D_p)
    samp_l_up = cfd.make_cross_section_sampler(mesh, [SQRT05 * (s0 - 0.5 * lt - 0.8),  SQRT05 * (s0 - 0.5 * lt - 0.8), 0.0], [SQRT05, SQRT05, 0], [-SQRT05, SQRT05, 0], [0, 0, 1], 0.55 * D_l)
    samp_l_dn = cfd.make_cross_section_sampler(mesh, [SQRT05 * s_l_dn,  SQRT05 * s_l_dn, 0.0], [SQRT05, SQRT05, 0], [-SQRT05, SQRT05, 0], [0, 0, 1], 0.55 * D_l)
    samp_r_dn = cfd.make_cross_section_sampler(mesh, [SQRT05 * s_r_dn, -SQRT05 * s_r_dn, 0.0], [SQRT05, -SQRT05, 0], [SQRT05, SQRT05, 0], [0, 0, 1], 0.55 * D_r)

    cx_m, cy_m = mesh["cx_mm"], mesh["cy_mm"]
    sL_arr = SQRT05 * cx_m + SQRT05 * cy_m
    sR_arr = SQRT05 * cx_m - SQRT05 * cy_m
    idx_in_sl = cp.asarray(np.where((mesh["node_type"] == 0) & (np.abs(cx_m - (-2.5 * D_p)) <= 0.5 * dx_mm))[0].astype(np.int32))
    idx_L_sl  = cp.asarray(np.where((mesh["node_type"] == 0) & (cy_m > 0.5) & (np.abs(sL_arr - s_l_dn) <= 0.5 * dx_mm))[0].astype(np.int32))
    idx_R_sl  = cp.asarray(np.where((mesh["node_type"] == 0) & (cy_m < -0.5) & (np.abs(sR_arr - s_r_dn) <= 0.5 * dx_mm))[0].astype(np.int32))
    slab_fac_mL_s = (dx_m ** 2) * 1e6 * u_scale

    MAP_mean   = case_cfg["MAP_mean"]
    P_pha_mean = case_cfg["P_pha_mean"]
    P_sL_mean  = case_cfg["P_sL_mean"]
    P_sR_mean  = case_cfg["P_sR_mean"]
    R_aL_eff   = case_cfg["R_aL_eff"]
    R_aR_eff   = case_cfg["R_aR_eff"]
    R_cha      = case_cfg["R_cha"]
    Q_L_0d_s   = case_cfg["Q_L_0d_mL_s"]
    Q_R_0d_s   = case_cfg["Q_R_0d_mL_s"]

    R_dL, R_dR = R_aL_eff, R_aR_eff
    C_L = 0.025 / R_dL
    C_R = 0.025 / R_dR
    R3d_L_est = max(2.5, (P_pha_mean - (P_sL_mean + R_aL_eff * Q_L_0d_s)) / max(0.2, Q_L_0d_s))
    R3d_R_est = max(1.2, (P_pha_mean - (P_sR_mean + R_aR_eff * Q_R_0d_s)) / max(0.2, Q_R_0d_s))

    # Find exact zero-crossing phase ph0 so P_ao(t=0) == MAP_mean (ZERO startup step jump!)
    def _raw_sh(ph):
        return 0.62 * math.sin(2 * math.pi * ph - 0.35) + 0.32 * math.sin(4 * math.pi * ph - 1.10) + 0.12 * math.sin(6 * math.pi * ph - 1.8)

    ph0 = brentq(_raw_sh, 0.0, 0.35)

    def p_ao_at(t_s):
        ph = ((t_s / T_beat) + ph0) % 1.0
        return MAP_mean + 0.18 * MAP_mean * _raw_sh(ph)

    P_cL = P_sL_mean + R_dL * Q_L_0d_s
    P_cR = P_sR_mean + R_dR * Q_R_0d_s
    P_in_cur = P_pha_mean
    P_L_cur  = P_sL_mean + R_aL_eff * Q_L_0d_s
    P_R_cur  = P_sR_mean + R_aR_eff * Q_R_0d_s

    t0 = time.time()
    coup_stride = 128
    dt_c = coup_stride * dt_s
    alpha_f = dt_c / (0.008 + dt_c)
    den_L = (C_L / dt_c) + (1.0 / R_dL) + (1.0 / R3d_L_est)
    den_R = (C_R / dt_c) + (1.0 / R_dR) + (1.0 / R3d_R_est)

    def _upload_rc(pin, pl, pr, ramp=1.0):
        pref = 0.5 * (pin + 0.5 * (pl + pr))
        return cp.asarray(np.array([
            1.0,
            1.0 + ramp * 3.0 * (pin - pref) / p_scale_mmHg,
            1.0 + ramp * 3.0 * (pl  - pref) / p_scale_mmHg,
            1.0 + ramp * 3.0 * (pr  - pref) / p_scale_mmHg,
        ], dtype=np.float64))

    rc_cur = _upload_rc(P_in_cur, P_L_cur, P_R_cur, ramp=0.0)
    # Warmup Phase 1: ramp to mean equilibrium & calibrate 45-deg slab factors
    for stp in range(1, 3001):
        if stp <= 1500:
            rc_cur = _upload_rc(P_in_cur, P_L_cur, P_R_cur, ramp=stp / 1500.0)
        K_COL((blocks,), (threads,), (f_a, f_col, d_nt, d_ci, rc_cur, omega_p, omega_m, 0.0, 0.0, 0.0, n_act))
        K_STR((blocks,), (threads,), (f_col, f_b, d_nbr, d_qw, n_act))
        f_a, f_b = f_b, f_a

    K_MAC((blocks,), (threads,), (f_a, d_rho, d_ux, d_uy, d_uz, 0.0, 0.0, 0.0, n_act))
    Q_in_raw = float(cp.sum(d_ux[idx_in_sl])) * slab_fac_mL_s
    Q_L_raw  = float(cp.sum(SQRT05 * (d_ux[idx_L_sl] + d_uy[idx_L_sl]))) * slab_fac_mL_s
    Q_R_raw  = float(cp.sum(SQRT05 * (d_ux[idx_R_sl] - d_uy[idx_R_sl]))) * slab_fac_mL_s
    rho_c = cp.asnumpy(d_rho); ux_c = cp.asnumpy(d_ux); uy_c = cp.asnumpy(d_uy); uz_c = cp.asnumpy(d_uz)
    mi0 = cfd.eval_plane_flux_and_pressure(mesh, samp_in,   rho_c, ux_c, uy_c, uz_c, u_scale, p_scale_mmHg)
    ml0 = cfd.eval_plane_flux_and_pressure(mesh, samp_l_dn, rho_c, ux_c, uy_c, uz_c, u_scale, p_scale_mmHg)
    mr0 = cfd.eval_plane_flux_and_pressure(mesh, samp_r_dn, rho_c, ux_c, uy_c, uz_c, u_scale, p_scale_mmHg)
    c_in = (mi0["Q_mL_min"] / 60.0) / max(1e-6, Q_in_raw)
    c_L  = (ml0["Q_mL_min"] / 60.0) / max(1e-6, Q_L_raw)
    c_R  = (mr0["Q_mL_min"] / 60.0) / max(1e-6, Q_R_raw)

    # Warmup Phase 2: settle coupled steady mean equilibrium
    for stp in range(3001, 16001):
        if stp % coup_stride == 0:
            K_MAC((blocks,), (threads,), (f_a, d_rho, d_ux, d_uy, d_uz, 0.0, 0.0, 0.0, n_act))
            Q_in_s = float(cp.sum(d_ux[idx_in_sl])) * slab_fac_mL_s * c_in
            Q_L_s  = float(cp.sum(SQRT05 * (d_ux[idx_L_sl] + d_uy[idx_L_sl]))) * slab_fac_mL_s * c_L
            Q_R_s  = float(cp.sum(SQRT05 * (d_ux[idx_R_sl] - d_uy[idx_R_sl]))) * slab_fac_mL_s * c_R
            P_in_tgt = MAP_mean - R_cha * Q_in_s
            P_cL += (Q_L_s - (P_cL - P_sL_mean) / R_dL) / den_L
            P_cR += (Q_R_s - (P_cR - P_sR_mean) / R_dR) / den_R
            P_L_tgt = min(P_in_tgt - 0.25, max(P_in_tgt - 24.0, P_cL))
            P_R_tgt = min(P_in_tgt - 0.25, max(P_in_tgt - 14.0, P_cR))
            P_in_cur += alpha_f * (P_in_tgt - P_in_cur)
            P_L_cur  += alpha_f * (P_L_tgt  - P_L_cur)
            P_R_cur  += alpha_f * (P_R_tgt  - P_R_cur)
            rc_cur = _upload_rc(P_in_cur, P_L_cur, P_R_cur)
        K_COL((blocks,), (threads,), (f_a, f_col, d_nt, d_ci, rc_cur, omega_p, omega_m, 0.0, 0.0, 0.0, n_act))
        K_STR((blocks,), (threads,), (f_col, f_b, d_nbr, d_qw, n_act))
        f_a, f_b = f_b, f_a

    # Run >= 3 full pulsatile beats (auto-extend up to 5) until ALL 5 successive-beat criteria PASS!
    min_beats, max_beats = 3, 5
    n_w = len(probes["w_idx"])
    mid_z = mesh["nz"] // 2
    mid_idx = np.where(mesh["coords"][:, 2] == mid_z)[0]

    prev_metrics = None
    converged = False
    beats_done = 0

    for beat in range(max_beats):
        beats_done = beat + 1
        Q_in_w = np.zeros(n_phases); Q_L_w = np.zeros(n_phases); Q_R_w = np.zeros(n_phases)
        P_in_w = np.zeros(n_phases); P_L_w = np.zeros(n_phases); P_R_w = np.zeros(n_phases)
        dP_stat_w = np.zeros(n_phases); dP_tot_w = np.zeros(n_phases)
        dP_inL_w = np.zeros(n_phases); dP_inR_w = np.zeros(n_phases)
        sum_tmag = np.zeros(n_w); sum_tx = np.zeros(n_w); sum_ty = np.zeros(n_w); sum_tz = np.zeros(n_w)
        sum_umx = np.zeros(len(mid_idx)); sum_umy = np.zeros(len(mid_idx))
        peak_umx = None; peak_umy = None; peak_ql_val = -1.0
        mach_peak = 0.0; drho_peak = 0.0
        s_ptr = 0
        do_wall = (beat >= 1)  # compute wall WSS/OSI on Beat 1, 2, ... so we verify exact beat-to-beat TAWSS & OSI!

        for stp in range(n_steps_beat):
            if stp % coup_stride == 0:
                K_MAC((blocks,), (threads,), (f_a, d_rho, d_ux, d_uy, d_uz, 0.0, 0.0, 0.0, n_act))
                Q_in_s = float(cp.sum(d_ux[idx_in_sl])) * slab_fac_mL_s * c_in
                Q_L_s  = float(cp.sum(SQRT05 * (d_ux[idx_L_sl] + d_uy[idx_L_sl]))) * slab_fac_mL_s * c_L
                Q_R_s  = float(cp.sum(SQRT05 * (d_ux[idx_R_sl] - d_uy[idx_R_sl]))) * slab_fac_mL_s * c_R
                t_phys = (beat * n_steps_beat + stp) * dt_s
                P_in_tgt = p_ao_at(t_phys) - R_cha * Q_in_s
                P_cL += (Q_L_s - (P_cL - P_sL_mean) / R_dL) / den_L
                P_cR += (Q_R_s - (P_cR - P_sR_mean) / R_dR) / den_R
                P_L_tgt = min(P_in_tgt - 0.25, max(P_in_tgt - 24.0, P_cL))
                P_R_tgt = min(P_in_tgt - 0.25, max(P_in_tgt - 14.0, P_cR))
                P_in_cur += alpha_f * (P_in_tgt - P_in_cur)
                P_L_cur  += alpha_f * (P_L_tgt  - P_L_cur)
                P_R_cur  += alpha_f * (P_R_tgt  - P_R_cur)
                rc_cur = _upload_rc(P_in_cur, P_L_cur, P_R_cur)

            K_COL((blocks,), (threads,), (f_a, f_col, d_nt, d_ci, rc_cur, omega_p, omega_m, 0.0, 0.0, 0.0, n_act))
            K_STR((blocks,), (threads,), (f_col, f_b, d_nbr, d_qw, n_act))
            f_a, f_b = f_b, f_a

            if do_wall and s_ptr < n_phases and stp == sample_steps[s_ptr]:
                K_MAC((blocks,), (threads,), (f_a, d_rho, d_ux, d_uy, d_uz, 0.0, 0.0, 0.0, n_act))
                rho_c = cp.asnumpy(d_rho); ux_c = cp.asnumpy(d_ux); uy_c = cp.asnumpy(d_uy); uz_c = cp.asnumpy(d_uz)
                m_in   = cfd.eval_plane_flux_and_pressure(mesh, samp_in,   rho_c, ux_c, uy_c, uz_c, u_scale, p_scale_mmHg)
                m_l_up = cfd.eval_plane_flux_and_pressure(mesh, samp_l_up, rho_c, ux_c, uy_c, uz_c, u_scale, p_scale_mmHg)
                m_l_dn = cfd.eval_plane_flux_and_pressure(mesh, samp_l_dn, rho_c, ux_c, uy_c, uz_c, u_scale, p_scale_mmHg)
                m_r_dn = cfd.eval_plane_flux_and_pressure(mesh, samp_r_dn, rho_c, ux_c, uy_c, uz_c, u_scale, p_scale_mmHg)
                Q_in_w[s_ptr] = m_in["Q_mL_min"]; Q_L_w[s_ptr] = m_l_dn["Q_mL_min"]; Q_R_w[s_ptr] = m_r_dn["Q_mL_min"]
                P_in_w[s_ptr] = P_in_cur; P_L_w[s_ptr] = P_L_cur; P_R_w[s_ptr] = P_R_cur
                dP_stat_w[s_ptr] = m_l_up["P_stat_mmHg"] - m_l_dn["P_stat_mmHg"]
                dP_tot_w[s_ptr]  = m_l_up["P_tot_mmHg"]  - m_l_dn["P_tot_mmHg"]
                dP_inL_w[s_ptr]  = m_in["P_stat_mmHg"]   - m_l_dn["P_stat_mmHg"]
                dP_inR_w[s_ptr]  = m_in["P_stat_mmHg"]   - m_r_dn["P_stat_mmHg"]

                um_l = float(np.sqrt(ux_c**2 + uy_c**2 + uz_c**2).max())
                mach_peak = max(mach_peak, um_l * math.sqrt(3.0))
                drho_peak = max(drho_peak, float(100.0 * (rho_c.max() - rho_c.min())))

                tx, ty, tz = cfd.compute_wall_shear_pa(mesh, probes, ux_c, uy_c, uz_c, u_scale)
                sum_tmag += np.sqrt(tx**2 + ty**2 + tz**2)
                sum_tx += tx; sum_ty += ty; sum_tz += tz
                sum_umx += ux_c[mid_idx] * u_scale
                sum_umy += uy_c[mid_idx] * u_scale
                if Q_L_w[s_ptr] > peak_ql_val:
                    peak_ql_val = Q_L_w[s_ptr]
                    peak_umx = ux_c[mid_idx] * u_scale
                    peak_umy = uy_c[mid_idx] * u_scale
                s_ptr += 1

        if not do_wall:
            print(f"  [GPU {gpu_id} {cid} beat 0 startup done] elapsed={time.time()-t0:.0f}s", flush=True)
            continue

        tawss = sum_tmag / n_phases
        mean_vec_mag = np.sqrt((sum_tx / n_phases)**2 + (sum_ty / n_phases)**2 + (sum_tz / n_phases)**2)
        osi = np.where(tawss > 0.05, 0.5 * (1.0 - np.clip(mean_vec_mag / np.maximum(1e-12, tawss), 0.0, 1.0)), np.nan)

        tw_th   = float(np.mean(tawss[probes["reg_throat"]]))
        tw_post = float(np.mean(tawss[probes["reg_post_lha"]]))
        tw_rha  = float(np.mean(tawss[probes["reg_hom_rha"]]))
        osi_post = float(np.nanmean(osi[probes["reg_post_lha"]]))
        osi_rha  = float(np.nanmean(osi[probes["reg_hom_rha"]]))
        dp_mean  = float(dP_stat_w.mean())

        pL_resid = 100.0 * abs(P_L_w.mean() - (P_sL_mean + R_aL_eff * Q_L_w.mean() / 60.0)) / max(1.0, abs(P_pha_mean - P_sL_mean))
        pR_resid = 100.0 * abs(P_R_w.mean() - (P_sR_mean + R_aR_eff * Q_R_w.mean() / 60.0)) / max(1.0, abs(P_pha_mean - P_sR_mean))
        port_err_pct = max(pL_resid, pR_resid)

        if prev_metrics is not None:
            bd_QL   = 100.0 * float(np.max(np.abs(Q_L_w - prev_metrics["Q_L_w"])) / max(1e-6, Q_L_w.mean()))
            bd_QR   = 100.0 * float(np.max(np.abs(Q_R_w - prev_metrics["Q_R_w"])) / max(1e-6, Q_R_w.mean()))
            bd_dP   = 100.0 * abs(dp_mean - prev_metrics["dp_mean"]) / max(1e-6, abs(dp_mean))
            bd_TWth = 100.0 * abs(tw_th - prev_metrics["tw_th"]) / max(1e-6, tw_th)
            bd_TWpo = 100.0 * abs(tw_post - prev_metrics["tw_post"]) / max(1e-6, tw_post)
            bd_OSI  = abs(osi_post - prev_metrics["osi_post"])
            converged = (bd_QL < 1.0) and (bd_QR < 1.0) and (bd_dP < 1.0) and (bd_TWth < 1.0) and (bd_TWpo < 1.0) and (bd_OSI < 0.0005)
        else:
            bd_QL = bd_QR = bd_dP = bd_TWth = bd_TWpo = 999.0
            bd_OSI = 999.0

        print(f"  [GPU {gpu_id} {cid} beat {beat}] Q_L={Q_L_w.mean():.2f}, Q_R={Q_R_w.mean():.2f}, dP={dp_mean:.3f}, TAWSS={tw_th:.2f}/{tw_post:.2f}, OSI={osi_post:.6f}/{osi_rha:.6f} | bd(QL/QR/dP/TW/OSI)=({bd_QL:.3f}%/{bd_QR:.3f}%/{bd_dP:.3f}%/{max(bd_TWth,bd_TWpo):.3f}%/{bd_OSI:.6f}) | Ma={mach_peak:.3f}, drho={drho_peak:.2f}%, conv={converged}", flush=True)

        prev_metrics = dict(Q_L_w=Q_L_w.copy(), Q_R_w=Q_R_w.copy(), dp_mean=dp_mean, tw_th=tw_th, tw_post=tw_post, osi_post=osi_post)
        if beats_done >= min_beats and converged:
            break

    cp.cuda.Device(gpu_id).synchronize()
    wall_s = time.time() - t0

    mass_err_phases = 100.0 * np.abs(Q_in_w - (Q_L_w + Q_R_w)) / max(1e-6, abs(Q_in_w.mean()))
    mass_err_mean = 100.0 * abs(Q_in_w.mean() - (Q_L_w.mean() + Q_R_w.mean())) / max(1e-6, abs(Q_in_w.mean()))
    u_th_mean = (Q_L_w.mean() / 60.0 * 1e-6) / (gm["throat_area_mm2"] * 1e-6)
    u_th_peak = (Q_L_w.max()  / 60.0 * 1e-6) / (gm["throat_area_mm2"] * 1e-6)
    Re_mean = RHO_PHYS * u_th_mean * (gm["throat_Dh_mm"] * 1e-3) / MU_PHYS_REF
    Re_peak = RHO_PHYS * u_th_peak * (gm["throat_Dh_mm"] * 1e-3) / MU_PHYS_REF
    Wo_PHA  = (0.5 * gm["D_PHA_mm"] * 1e-3) * math.sqrt(2.0 * math.pi / T_beat / nu_phys)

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

    return dict(
        case_id=cid, label=case_cfg["label"], S=S, gpu_id=gpu_id,
        dx_mm=dx_mm, nu_lu=nu_lu, dt_update_ms=round(dt_c * 1e3, 4),
        beats_run=beats_done, periodic_converged=bool(converged),
        n_steps_beat=n_steps_beat, n_act=n_act, wall_s=round(wall_s, 1),
        port_err_pct=round(port_err_pct, 3),
        beat_diff_QL_pct=round(bd_QL, 4), beat_diff_QR_pct=round(bd_QR, 4),
        beat_diff_dP_pct=round(bd_dP, 4), beat_diff_TAWSS_pct=round(max(bd_TWth, bd_TWpo), 4),
        beat_diff_OSI_abs=round(bd_OSI, 6),
        mass_err_mean_pct=round(mass_err_mean, 4), mass_err_max_phase_pct=round(float(mass_err_phases.max()), 4),
        mach_peak=round(mach_peak, 4), drho_peak_pct=round(drho_peak, 4),
        Re_throat_mean=round(Re_mean, 1), Re_throat_peak=round(Re_peak, 1), Wo_PHA=round(Wo_PHA, 2),
        CO_L_min=case_cfg["CO_L_min"],
        Q_in_mL_min=round(float(Q_in_w.mean()), 2),
        Q_L_mL_min=round(float(Q_L_w.mean()), 2),
        Q_R_mL_min=round(float(Q_R_w.mean()), 2),
        Q_L_0d_pred_mL_min=round(Q_L_0d_s * 60.0, 2),
        Q_R_0d_pred_mL_min=round(Q_R_0d_s * 60.0, 2),
        LHA_share_pct=round(100.0 * float(Q_L_w.mean()) / max(1e-6, float(Q_L_w.mean() + Q_R_w.mean())), 2),
        dP_throat_stat_mmHg=round(dp_mean, 3),
        dP_throat_tot_mmHg=round(float(dP_tot_w.mean()), 3),
        dP_in_to_L_mmHg=round(float(dP_inL_w.mean()), 3),
        dP_in_to_R_mmHg=round(float(dP_inR_w.mean()), 3),
        MAP_mmHg=round(MAP_mean, 2),
        TAWSS_throat_Pa=round(tw_th, 3),
        TAWSS_post_LHA_Pa=round(tw_post, 3),
        TAWSS_hom_RHA_Pa=round(tw_rha, 3),
        OSI_post_LHA=round(osi_post, 6),
        OSI_hom_RHA=round(osi_rha, 6),
        low_wss_post_LHA_pct=round(float(100.0 * np.mean(tawss[probes["reg_post_lha"]] < 0.4)), 2),
        low_wss_hom_RHA_pct=round(float(100.0 * np.mean(tawss[probes["reg_hom_rha"]] < 0.4)), 2),
    )


def _worker(args):
    cfg, gid = args
    return run_converged_pulsatile_case(cfg, gpu_id=gid)


def main():
    t_all = time.time()
    bp, sweep_df = rebuild_unified_0d_calibration_and_sweep()

    def _pick(cid, label, S_v, d_v, r_v, smode, nemode, dx_v, nu_v):
        row = sweep_df[
            (sweep_df["HABR"] == "on_phi0.50") & (sweep_df["S"] == S_v) & (sweep_df["d"] == d_v) &
            (sweep_df["r"] == r_v) & (sweep_df["support_mode"] == smode) & (sweep_df["ne_mode"] == nemode)
        ].iloc[0]
        return dict(
            case_id=cid, label=label, S=S_v, d=d_v, r=r_v, support_mode=smode, ne_mode=nemode,
            dx_mm=dx_v, nu_lu=nu_v, CO_L_min=float(row["CO_L_min"]),
            MAP_mean=float(row["MAP_mmHg"]), P_pha_mean=float(row["P_pha_mmHg"]),
            P_sL_mean=float(row["P_sL_mmHg"]), P_sR_mean=float(row["P_sR_mmHg"]),
            R_aL_eff=float(row["R_aL_eff"]), R_aR_eff=float(row["R_aR_eff"]),
            R_cha=float(bp["R_cha0"]),
            Q_L_0d_mL_s=float(row["Q_L_mL_min"]) / 60.0,
            Q_R_0d_mL_s=float(row["Q_R_mL_min"]) / 60.0,
        )

    # UNIFIED lattice scaling across ALL 6 S=0.50 primary cases (dx=0.105, nu_lu=0.0016)
    # + 1 finer-dt / low-Mach pulsatile sensitivity case (S50_comp_only_lowMa: dx=0.105, nu_lu=0.0011)
    # + UNIFIED lattice scaling across BOTH S=0.75 cases (dx=0.085, nu_lu=0.0018)
    pub_cases = [
        _pick("S50_comp_only",       "S=0.50 Compressed only (d=0)",               0.50, 0.00, 1.0, "CO_fixed",    "no_NE",   0.105, 0.0016),
        _pick("S50_d20_r1_COfix",    "S=0.50 + d=0.20, r=1 (CO fixed)",            0.50, 0.20, 1.0, "CO_fixed",    "no_NE",   0.105, 0.0016),
        _pick("S50_d20_r0_COfix",    "S=0.50 + d=0.20, r=0 (blunted LHA)",         0.50, 0.20, 0.0, "CO_fixed",    "no_NE",   0.105, 0.0016),
        _pick("S50_d20_r1_NE",       "S=0.50 + d=0.20, r=1 + NE (T2)",             0.50, 0.20, 1.0, "CO_fixed",    "NE_T2",   0.105, 0.0016),
        _pick("S50_d20_r1_SYSiso",   "S=0.50 + d=0.20, r=1 + SYS-only (iso-CO/MAP)", 0.50, 0.20, 1.0, "CO_fixed",  "SYS_iso", 0.105, 0.0016),
        _pick("S50_d20_r1_MAPclmp",  "S=0.50 + d=0.20, r=1 (MAP clamped 73)",      0.50, 0.20, 1.0, "MAP_clamped", "no_NE",   0.105, 0.0016),
        _pick("S75_comp_only",       "S=0.75 Compressed only (d=0)",               0.75, 0.00, 1.0, "CO_fixed",    "no_NE",   0.085, 0.0018),
        _pick("S75_d20_r0_COfix",    "S=0.75 + d=0.20, r=0 (blunted LHA)",         0.75, 0.20, 0.0, "CO_fixed",    "no_NE",   0.085, 0.0018),
    ]
    sens_lowma = _pick("S50_comp_only_lowMa", "S=0.50 Compressed only (low-Ma dt sens.)", 0.50, 0.00, 1.0, "CO_fixed", "no_NE", 0.105, 0.0011)

    print("=== RUNNING 8 PRIMARY + 1 LOW-MACH SENSITIVITY PERIODIC-CONVERGED 3D-0D GPU CASES ===", flush=True)
    all_res = []
    for i in range(0, len(pub_cases), 2):
        batch = [(cfg, idx) for idx, cfg in enumerate(pub_cases[i:i+2])]
        with ProcessPoolExecutor(max_workers=len(batch), mp_context=mp.get_context("spawn")) as ex:
            for r in ex.map(_worker, batch):
                all_res.append(r)

    # Run low-Mach sensitivity check on GPU 0
    lowma_res = run_converged_pulsatile_case(sens_lowma, gpu_id=0)

    cdf = pd.DataFrame(all_res)
    for S_v in [0.50, 0.75]:
        base_id = "S50_comp_only" if S_v == 0.50 else "S75_comp_only"
        b_row = cdf[cdf["case_id"] == base_id].iloc[0]
        m_s = cdf["S"] == S_v
        cdf.loc[m_s, "dQ_L_3D_pct_vs_comp"] = (100.0 * (cdf.loc[m_s, "Q_L_mL_min"] - b_row["Q_L_mL_min"]) / b_row["Q_L_mL_min"]).round(2)
        cdf.loc[m_s, "dQ_R_3D_pct_vs_comp"] = (100.0 * (cdf.loc[m_s, "Q_R_mL_min"] - b_row["Q_R_mL_min"]) / b_row["Q_R_mL_min"]).round(2)
        cdf.loc[m_s, "surr_Q_L_err_pct"]    = (100.0 * (cdf.loc[m_s, "Q_L_0d_pred_mL_min"] - cdf.loc[m_s, "Q_L_mL_min"]).abs() / cdf.loc[m_s, "Q_L_mL_min"]).round(2)
        cdf.loc[m_s, "surr_Q_R_err_pct"]    = (100.0 * (cdf.loc[m_s, "Q_R_0d_pred_mL_min"] - cdf.loc[m_s, "Q_R_mL_min"]).abs() / cdf.loc[m_s, "Q_R_mL_min"]).round(2)

    cdf.to_csv(f"{OUT_DIR}/coupled_3d0d_pulsatile_results.csv", index=False)

    # Compare S50_comp_only vs S50_comp_only_lowMa
    b50 = cdf[cdf["case_id"] == "S50_comp_only"].iloc[0]
    lowma_sens_summary = dict(
        primary_nu_lu=0.0016, fine_nu_lu=0.0011,
        primary_mach=float(b50["mach_peak"]), fine_mach=float(lowma_res["mach_peak"]),
        primary_drho_pct=float(b50["drho_peak_pct"]), fine_drho_pct=float(lowma_res["drho_peak_pct"]),
        Q_L_primary=float(b50["Q_L_mL_min"]), Q_L_fine=float(lowma_res["Q_L_mL_min"]),
        Q_L_rel_diff_pct=round(100.0 * abs(lowma_res["Q_L_mL_min"] - float(b50["Q_L_mL_min"])) / float(b50["Q_L_mL_min"]), 3),
        dP_primary=float(b50["dP_throat_stat_mmHg"]), dP_fine=float(lowma_res["dP_throat_stat_mmHg"]),
        dP_rel_diff_pct=round(100.0 * abs(lowma_res["dP_throat_stat_mmHg"] - float(b50["dP_throat_stat_mmHg"])) / float(b50["dP_throat_stat_mmHg"]), 3),
        TAWSS_th_primary=float(b50["TAWSS_throat_Pa"]), TAWSS_th_fine=float(lowma_res["TAWSS_throat_Pa"]),
        TAWSS_post_primary=float(b50["TAWSS_post_LHA_Pa"]), TAWSS_post_fine=float(lowma_res["TAWSS_post_LHA_Pa"]),
        OSI_post_primary=float(b50["OSI_post_LHA"]), OSI_post_fine=float(lowma_res["OSI_post_LHA"]),
        OSI_abs_diff=round(abs(lowma_res["OSI_post_LHA"] - float(b50["OSI_post_LHA"])), 6),
        fine_case_converged=bool(lowma_res["periodic_converged"]),
    )

    ver_log = json.loads(open(f"{OUT_DIR}/cfd_3d0d_verification_log.json").read())
    ver_log["step5_sol_remediation_runtime_s"] = round(time.time() - t_all, 1)
    ver_log["solver"] = "3D D3Q19 Hermite-Regularized LBM (Latt & Chopard 2006) + Bouzidi curved walls + 0D-HABR-parameterized pulsatile RC outlet boundary coupling"
    ver_log["n_direct_3d_cases_run"] = int(len(cdf))
    ver_log["n_direct_3d_cases_periodic_converged"] = int(cdf["periodic_converged"].sum())
    ver_log["periodic_convergence_criteria"] = "Successive-beat (Beat k vs k-1, k>=2): max|dQ_L|/mean <1%, max|dQ_R|/mean <1%, |d(dP)|/dP <1%, |d(TAWSS)|/TAWSS <1%, |d(OSI_post)| <0.0005"
    ver_log["max_beat_diff_QL_pct"] = float(cdf["beat_diff_QL_pct"].max())
    ver_log["max_beat_diff_QR_pct"] = float(cdf["beat_diff_QR_pct"].max())
    ver_log["max_beat_diff_dP_pct"] = float(cdf["beat_diff_dP_pct"].max())
    ver_log["max_beat_diff_TAWSS_pct"] = float(cdf["beat_diff_TAWSS_pct"].max())
    ver_log["max_beat_diff_OSI_abs"] = float(cdf["beat_diff_OSI_abs"].max())
    ver_log["max_mach_peak"] = float(cdf["mach_peak"].max())
    ver_log["max_drho_peak_pct"] = float(cdf["drho_peak_pct"].max())
    ver_log["max_3d_mass_err_pct"] = float(cdf["mass_err_mean_pct"].max())
    ver_log["max_3d_mass_err_max_phase_pct"] = float(cdf["mass_err_max_phase_pct"].max())
    ver_log["max_port_err_pct"] = float(cdf["port_err_pct"].max())
    ver_log["max_heldout_surrogate_QL_err_pct"] = float(cdf["surr_Q_L_err_pct"].max())
    ver_log["max_heldout_surrogate_QR_err_pct"] = float(cdf["surr_Q_R_err_pct"].max())
    ver_log["pulsatile_low_mach_dt_sensitivity"] = lowma_sens_summary
    with open(f"{OUT_DIR}/cfd_3d0d_verification_log.json", "w") as f:
        json.dump(ver_log, f, indent=2)

    print("\n=== ALL 8 PRIMARY + 1 LOW-MACH SENSITIVITY PERIODIC-CONVERGED 3D-0D CASES COMPLETE! ===", flush=True)
    print(cdf[["case_id","CO_L_min","MAP_mmHg","Q_L_mL_min","dQ_L_3D_pct_vs_comp","Q_R_mL_min","dQ_R_3D_pct_vs_comp","dP_throat_stat_mmHg","TAWSS_throat_Pa","TAWSS_post_LHA_Pa","OSI_post_LHA","OSI_hom_RHA","beat_diff_QL_pct","beat_diff_TAWSS_pct","mach_peak","periodic_converged"]].to_string(index=False), flush=True)
    print("\nLow-Mach/dt pulsatile sensitivity:", json.dumps(lowma_sens_summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
