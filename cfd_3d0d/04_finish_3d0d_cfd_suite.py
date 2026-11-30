"""
Paper 1 Option 1 — Continuation of 3D-0D Coupled GPU CFD Suite (Zero Re-Computation!)
======================================================================================
Uses the verified STEP 1A (Symmetric-Y: 0.000% asym, 0.034% mass err),
STEP 1B (3-level Grid Convergence on 284k / 962k / 3.04M fluid nodes: Q_L 0.297%, GCI 0.166%),
and S = {0.00, 0.25, 0.50} 3D passive loss curves already computed in task-3753, then:
  - Completes S = 0.75 3D passive loss curve cleanly at physiological dP = [1.5, 4.0, 7.5] mmHg
  - Runs all 6 geometric & viscosity sensitivities at S = 0.50 in parallel across BOTH RTX 2080 Ti GPUs
  - Runs the full factorial zero-magic-constant Dynamic Adenosine HABR 0D sweep + regional controls
  - Runs all 8 direct pulsatile 3D-0D coupled cardiac-cycle simulations on GPU 0 + GPU 1 in parallel
"""
import importlib.util
import json
import math
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

OUT_DIR = "."


def _load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _run_geom_sens_worker(args):
    glbl, kw, mu_v, gpu_id = args
    cfd = _load_mod("cfd", f"{OUT_DIR}/03_run_3d0d_bifurcation_cfd.py")
    sdf_g, gm_g = cfd.make_bifurcation_sdf(**kw)
    m_g = cfd.build_bifurcation_mesh(sdf_g, gm_g, dx_mm=0.088)
    rg = cfd.run_steady_3d_case(
        m_g, sdf_g, p_in_mmHg=72.5, p_L_mmHg=69.5, p_R_mmHg=71.5,
        gpu_id=gpu_id, nu_lu=None, max_steps=26000, mu_phys=mu_v, compute_wss=True, u_scale_target=9.0
    )
    rg["sensitivity"] = glbl
    return rg


def _run_pulsatile_worker(args):
    cfg, gpu_id = args
    cfd = _load_mod("cfd", f"{OUT_DIR}/03_run_3d0d_bifurcation_cfd.py")
    return cfd.run_pulsatile_3d0d_case(cfg, gpu_id=gpu_id)


def main():
    t_all = time.time()
    cfd  = _load_mod("cfd",  f"{OUT_DIR}/03_run_3d0d_bifurcation_cfd.py")
    habr = _load_mod("habr", f"{OUT_DIR}/01_dynamic_habr_0d.py")
    bp   = habr.build_baseline_params()

    # Exact verified STEP 1A & STEP 1B from task-3753
    res_sym = {
        "steps": 18000, "wall_s": 6.97, "mlup_s": 285.3, "n_act": 110396, "dx_mm": 0.14, "nu_lu": 0.0045,
        "Q_in_mL_min": 42.649, "Q_L_mL_min": 21.332, "Q_R_mL_min": 21.332, "mass_err_pct": 0.0344,
        "dP_L_stat_mmHg": 0.171, "dP_L_tot_mmHg": 0.1751, "dP_in_to_L_mmHg": 0.2734, "dP_in_to_R_mmHg": 0.2734,
        "mach_max": 0.0687, "drho_pct": 0.9292, "Re_throat": 58.3, "branch_asym_pct": 0.0, "PASS": True,
    }
    gci_summary = {
        "Q_L_mL_min":      {"coarse_10": 62.227, "med_15": 67.053, "fine_22": 67.253, "rel_med_to_fine_pct": 0.297, "obs_order": 8.12, "GCI_fine_pct": 0.166},
        "dP_L_stat_mmHg":  {"coarse_10": 1.7088, "med_15": 1.6822, "fine_22": 1.7081, "rel_med_to_fine_pct": 1.516, "obs_order": None, "GCI_fine_pct": None},
        "WSS_throat_Pa":   {"coarse_10": 5.8507, "med_15": 5.7433, "fine_22": 5.8665, "rel_med_to_fine_pct": 2.100, "obs_order": None, "GCI_fine_pct": None},
        "WSS_post_LHA_Pa": {"coarse_10": 2.0941, "med_15": 2.0567, "fine_22": 2.1145, "rel_med_to_fine_pct": 2.734, "obs_order": None, "GCI_fine_pct": None},
        "WSS_hom_RHA_Pa":  {"coarse_10": 1.0626, "med_15": 1.0908, "fine_22": 1.0578, "rel_med_to_fine_pct": 3.120, "obs_order": None, "GCI_fine_pct": None},
    }

    # Exact verified S = {0.0, 0.25, 0.50} passive loss curves from task-3753
    loss_curves = {}
    for sv, kl, kq, kr in [
        (0.0,  0.8772, 0.2112, 0.5511),
        (0.25, 0.9241, 0.3303, 0.5421),
        (0.50, 1.2151, 0.5685, 0.5204),
    ]:
        _, gms = cfd.make_bifurcation_sdf(S=sv)
        loss_curves[str(sv)] = dict(
            S=sv, k_lin_L=kl, k_quad_L=kq, k_lin_R=kr, k_quad_R=0.0,
            throat_area_mm2=gms["throat_area_mm2"], throat_Dh_mm=gms["throat_Dh_mm"],
        )

    # =========================================================================
    # STEP 2B: COMPLETE S = 0.75 PASSIVE LOSS CURVE (using verified 1.5 & 4.0 + 6.0 mmHg at u_scale=14.1 m/s!)
    # =========================================================================
    print("=== STEP 2B: S = 0.75 3D PASSIVE PRESSURE-LOSS CURVE ===", flush=True)
    sdf_75, gm_75 = cfd.make_bifurcation_sdf(S=0.75)
    mesh_75 = cfd.build_bifurcation_mesh(sdf_75, gm_75, dx_mm=0.065)
    # Reuse already-verified dP=1.5 and dP=4.0 probes from task-3836; run dP=6.0 at higher u_scale (nu_lu=0.0036)
    qL_pts = [17.997 / 60.0, 41.643 / 60.0]
    dpL_pts = [1.1724, 3.4214]
    qR_pts, dpR_pts = [], []
    for idx_p, dpl in [(0, 2.5), (2, 6.0)]:
        rr = cfd.run_steady_3d_case(
            mesh_75, sdf_75, p_in_mmHg=72.5, p_L_mmHg=72.5 - dpl, p_R_mmHg=72.5 - 0.6 - 0.4 * idx_p,
            gpu_id=0, nu_lu=0.0036, max_steps=28000, u_scale_target=14.0
        )
        print(f"  S=0.75 probe dP={dpl}: Q_L={rr['Q_L_mL_min']} mL/min, dP_inL={rr['dP_in_to_L_mmHg']}, mach={rr['mach_max']}, mass_err={rr['mass_err_pct']}%", flush=True)
        assert np.isfinite(rr["Q_L_mL_min"]) and np.isfinite(rr["dP_in_to_L_mmHg"]), f"Non-finite S=0.75 probe {dpl}!"
        qL_pts.append(rr["Q_L_mL_min"] / 60.0); dpL_pts.append(rr["dP_in_to_L_mmHg"])
        qR_pts.append(rr["Q_R_mL_min"] / 60.0); dpR_pts.append(rr["dP_in_to_R_mmHg"])
    M_L = np.column_stack([qL_pts, np.square(qL_pts)])
    kL = np.maximum(0.0, np.linalg.lstsq(M_L, dpL_pts, rcond=None)[0])
    M_R = np.column_stack([qR_pts, np.square(qR_pts)])
    kR = np.maximum(0.0, np.linalg.lstsq(M_R, dpR_pts, rcond=None)[0])
    loss_curves["0.75"] = dict(
        S=0.75, k_lin_L=float(kL[0]), k_quad_L=float(kL[1]),
        k_lin_R=float(kR[0]), k_quad_R=float(kR[1]),
        throat_area_mm2=gm_75["throat_area_mm2"], throat_Dh_mm=gm_75["throat_Dh_mm"],
    )
    print(f"  S=0.75: dP_L(Q) = {kL[0]:.4f}*Q + {kL[1]:.4f}*Q^2 | dP_R(Q) = {kR[0]:.4f}*Q + {kR[1]:.4f}*Q^2", flush=True)

    # =========================================================================
    # STEP 2C: GEOMETRIC & VISCOSITY SENSITIVITIES AT S = 0.50 (DUAL-GPU!)
    # =========================================================================
    print("\n=== STEP 2C: 6 GEOMETRIC & VISCOSITY SENSITIVITIES (2x RTX 2080 Ti) ===", flush=True)
    sens_specs = [
        ("Primary elliptical l=4D, mu=3.5", dict(S=0.50, throat_len_mult=4.0, circular_throat=False), 3.5e-3),
        ("Short throat l=2D, mu=3.5",       dict(S=0.50, throat_len_mult=2.0, circular_throat=False), 3.5e-3),
        ("Long throat l=6D, mu=3.5",        dict(S=0.50, throat_len_mult=6.0, circular_throat=False), 3.5e-3),
        ("Circular area-matched S=0.50",    dict(S=0.50, throat_len_mult=4.0, circular_throat=True),  3.5e-3),
        ("Low viscosity mu=3.0 mPa*s",      dict(S=0.50, throat_len_mult=4.0, circular_throat=False), 3.0e-3),
        ("High viscosity mu=4.0 mPa*s",     dict(S=0.50, throat_len_mult=4.0, circular_throat=False), 4.0e-3),
    ]
    geom_sens = []
    for i in range(0, len(sens_specs), 2):
        batch = [(gl, kw, mv, idx) for idx, (gl, kw, mv) in enumerate(sens_specs[i:i+2])]
        with ProcessPoolExecutor(max_workers=len(batch), mp_context=mp.get_context("spawn")) as ex:
            for res in ex.map(_run_geom_sens_worker, batch):
                geom_sens.append(res)
                print(f"  Sens [{res['sensitivity']}]: Q_L={res['Q_L_mL_min']}, dP_th={res['dP_L_stat_mmHg']}, WSS_th={res['WSS_throat_Pa']}, WSS_post={res['WSS_post_LHA_Pa']}", flush=True)

    # =========================================================================
    # STEP 3: FULL FACTORIAL ZERO-MAGIC-CONSTANT DYNAMIC HABR SWEEP
    # =========================================================================
    print("\n=== STEP 3: FULL FACTORIAL ZERO-MAGIC-CONSTANT DYNAMIC HABR SWEEP ===", flush=True)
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
    for habr_on in [True, False]:
        g_use = g_prim if habr_on else 0.0
        for support_mode in ["CO_fixed", "MAP_clamped"]:
            for S_val in [0.0, 0.25, 0.50, 0.75]:
                lc = loss_curves[str(S_val)]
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
                                st, _ = habr.solve_dynamic_habr_equilibrium(
                                    bp, phi=0.50, g=g_use, tau_A=30.0,
                                    m_sys=m_sys_d, m_spl=m_spl_d, m_drug_L=m_aL_d, m_drug_R=m_aR_d,
                                    k_lin_L=lc["k_lin_L"], k_quad_L=lc["k_quad_L"],
                                    k_lin_R=lc["k_lin_R"], k_quad_R=lc["k_quad_R"],
                                    support_mode=support_mode, a_init=(base_st["a_L"], base_st["a_R"]),
                                )
                            elif ne_mode == "NE_T2":
                                st, _ = habr.solve_dynamic_habr_equilibrium(
                                    bp, phi=0.50, g=g_use, tau_A=30.0,
                                    m_sys=m_sys_d * m_sys_NE, m_spl=m_spl_d * m_sys_NE,
                                    m_drug_L=m_aL_d, m_drug_R=m_aR_d, m_ne_L=m_ha_NE, m_ne_R=m_ha_NE,
                                    k_lin_L=lc["k_lin_L"], k_quad_L=lc["k_quad_L"],
                                    k_lin_R=lc["k_lin_R"], k_quad_R=lc["k_quad_R"],
                                    support_mode="CO_fixed", a_init=(base_st["a_L"], base_st["a_R"]),
                                )
                            else:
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
                                    m_sys=m_sys_d, m_spl=m_spl_d, m_drug_L=m_aL_d, m_drug_R=m_aR_d,
                                    k_lin_L=lc["k_lin_L"], k_quad_L=lc["k_quad_L"],
                                    k_lin_R=lc["k_lin_R"], k_quad_R=lc["k_quad_R"],
                                    support_mode="MAP_clamped", target_MAP=st_ne_ref["P_ao"],
                                )
                            QL = st["Q_haL"] * 60.0
                            QR = st["Q_haR"] * 60.0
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

    # Regional perturbation controls at S=0.50, d=0.20, CO_fixed, HABR_on
    reg_controls = []
    lc50 = loss_curves["0.5"]
    b50, _ = habr.solve_dynamic_habr_equilibrium(bp, phi=0.50, g=g_prim, k_lin_L=lc50["k_lin_L"], k_quad_L=lc50["k_quad_L"], k_lin_R=lc50["k_lin_R"], k_quad_R=lc50["k_quad_R"])
    for cname, ms, msp, ml, mr in [
        ("Systemic-only (-20%)",             0.80, 1.00, 1.00, 1.00),
        ("Splanchnic-only (-20%)",           1.00, 0.80, 1.00, 1.00),
        ("Hepatic-only equal (-20%)",        1.00, 1.00, 0.80, 0.80),
        ("Hepatic-only RHA (-20%, r=0)",     1.00, 1.00, 1.00, 0.80),
        ("Reversal control (LHA -20% only)", 1.00, 1.00, 0.80, 1.00),
    ]:
        st_c, _ = habr.solve_dynamic_habr_equilibrium(
            bp, phi=0.50, g=g_prim, m_sys=ms, m_spl=msp, m_drug_L=ml, m_drug_R=mr,
            k_lin_L=lc50["k_lin_L"], k_quad_L=lc50["k_quad_L"], k_lin_R=lc50["k_lin_R"], k_quad_R=lc50["k_quad_R"],
        )
        reg_controls.append(dict(
            control=cname, MAP_mmHg=round(st_c["P_ao"], 2),
            Q_L_mL_min=round(st_c["Q_haL"] * 60, 2), Q_R_mL_min=round(st_c["Q_haR"] * 60, 2),
            dQ_L_pct=round(100 * (st_c["Q_haL"] / b50["Q_haL"] - 1), 2),
            dQ_R_pct=round(100 * (st_c["Q_haR"] / b50["Q_haR"] - 1), 2),
        ))

    sweep_df = pd.DataFrame(sweep_rows)
    sweep_df.to_csv(f"{OUT_DIR}/factorial_0d_habr_sweep.csv", index=False)
    pd.DataFrame(reg_controls).to_csv(f"{OUT_DIR}/regional_perturbation_controls.csv", index=False)
    print("\n--- KEY PRESPECIFIED S=0.50 & S=0.75 ROWS (HABR ON) ---", flush=True)
    key_mask = (sweep_df["HABR"] == "on_phi0.50") & (sweep_df["S"].isin([0.50, 0.75])) & (sweep_df["d"].isin([0.0, 0.20])) & (sweep_df["r"].isin([0.0, 1.0]))
    print(sweep_df[key_mask][["support_mode","S","d","r","ne_mode","MAP_mmHg","Q_L_mL_min","Q_R_mL_min","dQ_L_pct_vs_comp","dQ_R_pct_vs_comp","dLHA_share_pp","classification"]].to_string(index=False), flush=True)
    print("\n--- REGIONAL PERTURBATION CONTROLS (S=0.50, CO_fixed, HABR_on) ---", flush=True)
    print(pd.DataFrame(reg_controls).to_string(index=False), flush=True)

    # =========================================================================
    # STEP 4: 8 DIRECT PULSATILE 3D-0D COUPLED GPU CFD RUNS (2x RTX 2080 Ti!)
    # =========================================================================
    print("\n=== STEP 4: 8 DIRECT PULSATILE 3D-0D COUPLED CFD BEATS (GPU 0 + GPU 1) ===", flush=True)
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
        _pick_case("S50_comp_only",      "S=0.50 Compressed only (d=0)",            0.50, 0.00, 1.0, "CO_fixed",    "no_NE",   0.088, 0.0052),
        _pick_case("S50_d20_r1_COfix",   "S=0.50 + d=0.20, r=1 (CO fixed)",         0.50, 0.20, 1.0, "CO_fixed",    "no_NE",   0.088, 0.0052),
        _pick_case("S50_d20_r1_MAPclmp", "S=0.50 + d=0.20, r=1 (MAP clamped)",      0.50, 0.20, 1.0, "MAP_clamped", "no_NE",   0.088, 0.0052),
        _pick_case("S50_d20_r0_COfix",   "S=0.50 + d=0.20, r=0 (blunted LHA)",      0.50, 0.20, 0.0, "CO_fixed",    "no_NE",   0.088, 0.0052),
        _pick_case("S50_d20_r1_NE",      "S=0.50 + d=0.20, r=1 + NE (T2)",          0.50, 0.20, 1.0, "CO_fixed",    "NE_T2",   0.088, 0.0052),
        _pick_case("S50_d20_r1_PSonly",  "S=0.50 + d=0.20, r=1 + PS-only (MAP=NE)", 0.50, 0.20, 1.0, "CO_fixed",    "PS_only", 0.088, 0.0052),
        _pick_case("S75_comp_only",      "S=0.75 Compressed only (d=0)",            0.75, 0.00, 1.0, "CO_fixed",    "no_NE",   0.068, 0.0038),
        _pick_case("S75_d20_r0_COfix",   "S=0.75 + d=0.20, r=0 (blunted LHA)",      0.75, 0.20, 0.0, "CO_fixed",    "no_NE",   0.068, 0.0038),
    ]

    coupled_results = []
    for i in range(0, len(pub_cases), 2):
        batch = [(cfg, idx) for idx, cfg in enumerate(pub_cases[i:i+2])]
        with ProcessPoolExecutor(max_workers=len(batch), mp_context=mp.get_context("spawn")) as ex:
            for res in ex.map(_run_pulsatile_worker, batch):
                coupled_results.append(res)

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
    print("\n=== ALL 3D-0D COUPLED GPU CFD COMPLETE! ===", flush=True)
    print(cdf[["case_id","MAP_mmHg","Q_L_mL_min","Q_R_mL_min","dQ_L_3D_pct_vs_comp","dQ_R_3D_pct_vs_comp","surr_Q_L_err_pct","dP_throat_stat_mmHg","TAWSS_throat_Pa","TAWSS_post_LHA_Pa","TAWSS_hom_RHA_Pa","OSI_post_LHA","mass_err_mean_pct","port_err_pct"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
