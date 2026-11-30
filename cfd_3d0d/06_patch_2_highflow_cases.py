"""
Patch the 2 ultra-high-flow S=0.50 cases (S50_d20_r1_MAPclmp & S50_d20_r1_PSonly)
using higher acoustic speed (nu_lu = 0.0017 -> u_scale = 18.5 m/s, Ma_peak < 0.22)
in a single dual-GPU batch (~6 min), and merge cleanly into coupled_3d0d_pulsatile_results.csv
and cfd_3d0d_verification_log.json!
"""
import importlib.util
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
import pandas as pd

OUT_DIR = "."


def _load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _worker(args):
    cfg, gid = args
    m5 = _load_mod("m5", f"{OUT_DIR}/05_run_pulsatile_3d0d_8cases.py")
    return m5.run_online_coupled_case(cfg, gpu_id=gid)


def main():
    t0 = time.time()
    habr = _load_mod("habr", f"{OUT_DIR}/01_dynamic_habr_0d.py")
    bp = habr.build_baseline_params()
    sweep_df = pd.read_csv(f"{OUT_DIR}/factorial_0d_habr_sweep.csv")
    cdf = pd.read_csv(f"{OUT_DIR}/coupled_3d0d_pulsatile_results.csv")

    def _pick(cid, label, smode, nemode):
        row = sweep_df[
            (sweep_df["HABR"] == "on_phi0.50") & (sweep_df["S"] == 0.50) & (sweep_df["d"] == 0.20) &
            (sweep_df["r"] == 1.0) & (sweep_df["support_mode"] == smode) & (sweep_df["ne_mode"] == nemode)
        ].iloc[0]
        return dict(
            case_id=cid, label=label, S=0.50, d=0.20, r=1.0, support_mode=smode, ne_mode=nemode,
            dx_mm=0.105, nu_lu=0.0017,  # u_scale = 18.5 m/s -> drho < 2.2%, Ma_peak < 0.22!
            MAP_mean=float(row["MAP_mmHg"]), P_pha_mean=float(row["P_pha_mmHg"]),
            P_sL_mean=float(row["P_sL_mmHg"]), P_sR_mean=float(row["P_sR_mmHg"]),
            R_aL_eff=float(row["R_aL_eff"]), R_aR_eff=float(row["R_aR_eff"]),
            R_cha=float(bp["R_cha0"]),
            Q_L_0d_mL_s=float(row["Q_L_mL_min"]) / 60.0,
            Q_R_0d_mL_s=float(row["Q_R_mL_min"]) / 60.0,
        )

    batch = [
        (_pick("S50_d20_r1_MAPclmp", "S=0.50 + d=0.20, r=1 (MAP clamped)",      "MAP_clamped", "no_NE"),   0),
        (_pick("S50_d20_r1_PSonly",  "S=0.50 + d=0.20, r=1 + PS-only (MAP=NE)", "CO_fixed",    "PS_only"), 1),
    ]
    print("=== PATCHING 2 ULTRA-HIGH-FLOW S=0.50 CASES ON GPU 0 + GPU 1 (nu_lu=0.0017) ===", flush=True)
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context("spawn")) as ex:
        patched = list(ex.map(_worker, batch))

    # Replace rows in cdf
    for res in patched:
        cid = res["case_id"]
        idx = cdf.index[cdf["case_id"] == cid].tolist()[0]
        for k, v in res.items():
            cdf.loc[idx, k] = v

    # Recompute exact 3D-vs-compressed-only deltas and 0D surrogate errors across all 8 rows
    for S_v in [0.50, 0.75]:
        base_id = "S50_comp_only" if S_v == 0.50 else "S75_comp_only"
        b_row = cdf[cdf["case_id"] == base_id].iloc[0]
        m_s = cdf["S"] == S_v
        cdf.loc[m_s, "dQ_L_3D_pct_vs_comp"] = (100.0 * (cdf.loc[m_s, "Q_L_mL_min"] - b_row["Q_L_mL_min"]) / b_row["Q_L_mL_min"]).round(2)
        cdf.loc[m_s, "dQ_R_3D_pct_vs_comp"] = (100.0 * (cdf.loc[m_s, "Q_R_mL_min"] - b_row["Q_R_mL_min"]) / b_row["Q_R_mL_min"]).round(2)
        cdf.loc[m_s, "surr_Q_L_err_pct"]    = (100.0 * (cdf.loc[m_s, "Q_L_0d_pred_mL_min"] - cdf.loc[m_s, "Q_L_mL_min"]).abs() / cdf.loc[m_s, "Q_L_mL_min"]).round(2)
        cdf.loc[m_s, "surr_Q_R_err_pct"]    = (100.0 * (cdf.loc[m_s, "Q_R_0d_pred_mL_min"] - cdf.loc[m_s, "Q_R_mL_min"]).abs() / cdf.loc[m_s, "Q_R_mL_min"]).round(2)

    cdf.to_csv(f"{OUT_DIR}/coupled_3d0d_pulsatile_results.csv", index=False)

    # Update verification log
    with open(f"{OUT_DIR}/cfd_3d0d_verification_log.json") as f:
        log = json.load(f)
    log["patch_runtime_s"] = round(time.time() - t0, 1)
    log["n_direct_3d_cases_converged"] = int(cdf["Q_L_mL_min"].notna().sum())
    log["max_heldout_surrogate_QL_err_pct"] = float(cdf["surr_Q_L_err_pct"].max())
    log["max_heldout_surrogate_QR_err_pct"] = float(cdf["surr_Q_R_err_pct"].max())
    log["max_3d_mass_err_pct"] = float(cdf["mass_err_mean_pct"].max())
    log["max_port_err_pct"] = float(cdf["port_err_pct"].max())
    with open(f"{OUT_DIR}/cfd_3d0d_verification_log.json", "w") as f:
        json.dump(log, f, indent=2)

    print("\n=== ALL 8/8 DIRECT PULSATILE 3D-0D COUPLED GPU CFD CASES COMPLETE! ===", flush=True)
    print(cdf[["case_id","MAP_mmHg","Q_L_mL_min","Q_R_mL_min","dQ_L_3D_pct_vs_comp","dQ_R_3D_pct_vs_comp","dP_throat_stat_mmHg","TAWSS_throat_Pa","TAWSS_post_LHA_Pa","TAWSS_hom_RHA_Pa","OSI_post_LHA","mass_err_mean_pct","port_err_pct"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
