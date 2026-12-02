#!/usr/bin/env python3
"""Recompute all clinical, LBW-normalized remifentanil rate statistics, joint screen,
RCS spline, sensitivity models, postoperative outcomes, clinician-preference IV, and
Eleveld 2017 PK scenarios for the unified primary cohort: upper-abdominal surgery
with left hepatic lobe retraction (SG + LapGastrectomy + OpenGastrectomy + LapHiatal,
n = 1,506; 1,499 with valid remifentanil administration start-to-stop timestamps).

Reads strictly read-only from frozen parquets/DuckDB/CSVs; writes outputs strictly
inside ./supplementary_data/.
"""
import json
import os
import duckdb
import numpy as np
import pandas as pd
import statsmodels.api as sm
from patsy import dmatrix
from scipy import stats
from scipy.integrate import solve_ivp

MASTER_PARQ = "./data/merged/master_2021_2026.parquet"
RAW_DUCK    = "./data/merged/lft_merged_raw.duckdb"
FROZEN_DATA = "./data/frozen_aggregates"
OUT_DIR     = "./supplementary_data"
os.makedirs(OUT_DIR, exist_ok=True)


def fit_logit(df_in, y_col, cols, tgt):
    sub = df_in[[y_col] + cols].dropna().copy()
    if len(sub) < 30 or sub[y_col].nunique() < 2 or sub[y_col].sum() < 3:
        return None
    X = sm.add_constant(sub[cols].astype(float))
    m = sm.Logit(sub[y_col].astype(float), X).fit(disp=False)
    b = float(m.params[tgt])
    se = float(m.bse[tgt])
    aor = float(np.exp(b))
    lo = float(np.exp(b - 1.96 * se))
    hi = float(np.exp(b + 1.96 * se))
    p = float(m.pvalues[tgt])
    return {
        "n": int(len(sub)), "events": int(sub[y_col].sum()),
        "aOR": aor, "ci_lo": lo, "ci_hi": hi, "p": p, "aic": float(m.aic),
    }


def e_value(aor, ci_lo):
    def _ev(rr):
        rr = float(rr)
        if rr <= 1.0:
            return 1.0
        return rr + np.sqrt(rr * (rr - 1.0))
    return [round(_ev(aor), 2), round(_ev(ci_lo), 2)]


def _qstats(s):
    v = s.dropna().sort_values().values
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    p10, p90 = np.percentile(v, [10, 90])
    iqr = q3 - q1
    wlo = float(v[v >= q1 - 1.5 * iqr].min())
    whi = float(v[v <= q3 + 1.5 * iqr].max())
    return {
        "n": int(len(v)), "med": round(float(med), 4),
        "q1": round(float(q1), 4), "q3": round(float(q3), 4),
        "p10": round(float(p10), 4), "p90": round(float(p90), 4),
        "min": round(float(v.min()), 4), "max": round(float(v.max()), 4),
        "whislo": round(wlo, 6), "whishi": round(whi, 6),
    }


def _boxrow(cohort_lbl, s):
    arr = np.sort(s.dropna().values.astype(float))
    q1, med, q3 = np.percentile(arr, [25, 50, 75])
    iqr = q3 - q1
    wlo = float(arr[arr >= q1 - 1.5 * iqr].min())
    whi = float(arr[arr <= q3 + 1.5 * iqr].max())
    return {
        "Cohort": cohort_lbl, "n": int(len(arr)), "whislo": round(wlo, 6),
        "q1": round(float(q1), 6), "med": round(float(med), 6),
        "q3": round(float(q3), 6), "whishi": round(whi, 6),
    }


# ---------------------------------------------------------------------------
# 1. Load 12,504 analytic cohort & true remifentanil start/stop timestamps
# ---------------------------------------------------------------------------
master = pd.read_parquet(MASTER_PARQ)
elig_pre_base = master[
    (~master["cat"].isin(["Cardiac", "HPB"])) &
    (master["has_post"] == 1) &
    (master["ALT_pre"].notna()) &
    (master["age"].notna()) &
    (master["bmi"].notna()) &
    (master["surg_h"].notna()) &
    (master["harm_remi_mg"] > 0) &
    (master["harm_remi_mg"] <= 15)
].copy()
elig = elig_pre_base[elig_pre_base["base_norm"] == 1].copy()

con = duckdb.connect(RAW_DUCK, read_only=True)
con.register("elig_ids", elig_pre_base[["patient_sn", "operation_id"]])
span = con.execute("""
SELECT e.patient_sn, e.operation_id,
       MIN(TRY_CAST(m.administer_time AS TIMESTAMP)) AS t_r0,
       MAX(TRY_CAST(m.stop_time AS TIMESTAMP)) AS t_r1
FROM elig_ids e
LEFT JOIN bl_手术麻醉及术中用药 m
  ON e.patient_sn = m.patient_sn AND e.operation_id = m.operation_id
 AND (m.medication_name LIKE '%瑞芬%' OR m.common_name LIKE '%瑞芬%')
GROUP BY 1, 2
""").df()
con.close()

def _prep_rates(d_in):
    d = d_in.merge(span.drop_duplicates(["patient_sn", "operation_id"]), on=["patient_sn", "operation_id"], how="left")
    d["remi_inf_min"] = (d["t_r1"] - d["t_r0"]).dt.total_seconds() / 60.0
    d["remi_inf_min_clean"] = d["remi_inf_min"].where(d["remi_inf_min"].between(5.0, 960.0))
    d["remi_inf_h"] = d["remi_inf_min_clean"] / 60.0
    d["remi_lbw_inf"] = 1000.0 * d["harm_remi_mg"] / (d["lbw"] * d["remi_inf_min_clean"])
    d.loc[(d["remi_lbw_inf"] <= 0.01) | (d["remi_lbw_inf"] >= 2.0), "remi_lbw_inf"] = np.nan
    d["remi_lbw_inf_01"] = d["remi_lbw_inf"] / 0.1
    d["log2_remi_lbw_inf"] = np.log2(d["remi_lbw_inf"])
    d["ln_alt_pre"] = np.log1p(d["ALT_pre"])
    d["icu_bin"] = d["icu_in"].notna().astype(int)
    d["preop_days"] = d["hosp_days"] - d["postop_days"]
    return d

df = _prep_rates(elig)
df_paired = _prep_rates(elig_pre_base)

# Unified primary cohort: upper-abdominal surgery involving left-lobe retraction
is_ret = (df["upper_all"] == 1) & (df["cat"] != "LapChole")
ret = df[is_ret].copy()
non_ret = df[~is_ret].copy()
chole = df[df["cat"] == "LapChole"].copy()
non_up = df[df["upper_all"] == 0].copy()

cat_dum = pd.get_dummies(ret["cat"], drop_first=True, dtype=float)
dum_cols = list(cat_dum.columns)
ret_d = pd.concat([ret, cat_dum], axis=1)

base_covs = ["age", "male", "bmi", "surg_h", "ln_alt_pre"]
covs_ret = base_covs + dum_cols

# Pre-baseline surveillance & descriptives
m_ret_frame = master[
    (master["upper_all"] == 1) & (master["cat"] != "LapChole") &
    (~master["cat"].isin(["Cardiac", "HPB"])) &
    (master["harm_remi_mg"] > 0) & (master["harm_remi_mg"] <= 15)
]
b40_ret = ret[(ret["ALT_pre"] <= 40) & ((ret["AST_pre"].isna()) | (ret["AST_pre"] <= 40))]

# Also check pre-baseline LapChole and Non-upper frames for Table S1
m_chole_frame = master[(master["cat"] == "LapChole") & (master["harm_remi_mg"] > 0) & (master["harm_remi_mg"] <= 15)]
m_nonup_frame = master[(master["upper_all"] == 0) & (~master["cat"].isin(["Cardiac", "HPB"])) & (master["harm_remi_mg"] > 0) & (master["harm_remi_mg"] <= 15)]

dist_summary = {
    "Retracted_upper_rate": _qstats(ret["remi_lbw_inf"]),
    "Other_non_retracted_rate": _qstats(non_ret["remi_lbw_inf"]),
    "LapChole_rate": _qstats(chole["remi_lbw_inf"]),
    "Non_upper_rate": _qstats(non_up["remi_lbw_inf"]),
    "Retracted_upper_inf_min": _qstats(ret["remi_inf_min_clean"]),
    "Retracted_upper_weight_kg": _qstats(ret["weight"]),
    "Retracted_upper_lbw_kg": _qstats(ret["lbw"]),
    "Retracted_upper_height_cm": _qstats(ret["height"]),
    "Retracted_upper_age_yr": _qstats(ret["age"]),
    "Retracted_upper_mg": _qstats(ret["harm_remi_mg"]),
    "Retracted_upper_surgh": _qstats(ret["surg_h"]),
    "surveillance_and_counts": {
        "ret_n": int(len(ret)),
        "ret_valid_inf": int(ret["remi_lbw_inf"].notna().sum()),
        "cat_counts": {k: int(v) for k, v in ret["cat"].value_counts().to_dict().items()},
        "ret_postop_test_n": int(m_ret_frame["has_post"].sum()),
        "ret_postop_test_denom": int(len(m_ret_frame)),
        "ret_postop_test_pct": round(100.0 * m_ret_frame["has_post"].mean(), 1),
        "ret_untested_rate_med": round(float(df_paired[(df_paired["upper_all"] == 1) & (df_paired["cat"] != "LapChole")]["remi_lbw_inf"].median()), 3),
        "chole_postop_test_n": int(m_chole_frame["has_post"].sum()),
        "chole_postop_test_denom": int(len(m_chole_frame)),
        "nonup_postop_test_n": int(m_nonup_frame["has_post"].sum()),
        "nonup_postop_test_denom": int(len(m_nonup_frame)),
        "elev1_n": int(ret["elev1"].sum()),
        "elev1_pct": round(100.0 * ret["elev1"].mean(), 1),
        "base40_n": int(len(b40_ret)),
        "new_elev1_n": int(b40_ret["elev1"].sum()),
        "new_elev1_pct": round(100.0 * b40_ret["elev1"].mean(), 1),
        "elev2_n": int(ret["elev2"].sum()),
        "elev2_pct": round(100.0 * ret["elev2"].mean(), 1),
        "alt_gt80_n": int(ret["alt_gt80"].sum()),
        "elev5_n": int(ret["elev5"].sum()),
        "elev5_pct": round(100.0 * ret["elev5"].mean(), 1),
        "map_lt65_n": int((ret["map_min"] < 65).sum()),
        "map_measured_n": int(ret["map_min"].notna().sum()),
        "under_18_ret_n": int((ret["age"] < 18).sum()),
        "under_18_all_n": int((df["age"] < 18).sum()),
    },
}

# ---------------------------------------------------------------------------
# 2. Panel A boxplot stats CSV (preserving frozen VitalDB & MOVER rows)
# ---------------------------------------------------------------------------
box_frozen = pd.read_csv(f"{FROZEN_DATA}/panelA_lbw_boxstats.csv")
box_new = pd.concat([
    box_frozen.iloc[:2],
    pd.DataFrame([
        _boxrow("China Other\nSurgeries", non_ret["remi_lbw_inf"]),
        _boxrow("China Retracted\nUpper Abdomen", ret["remi_lbw_inf"]),
    ])
], ignore_index=True)
box_new.to_csv(f"{OUT_DIR}/panelA_lbw_boxstats_inf.csv", index=False)

# ---------------------------------------------------------------------------
# 3. Fig 1: Six-variable multivariable drug screen in ret (n = 1,484)
# ---------------------------------------------------------------------------
ret_d["ln_remi"] = np.log(ret_d["harm_remi_mg"])
ret_d["ln_remi_rate"] = np.log(ret_d["remi_lbw_inf"])
ret_d["ln_prop"] = np.log1p(ret_d["harm_propofol_mg"].fillna(0))
ret_d["ln_cip"] = np.log1p(ret_d["harm_ciprofol_mg"].fillna(0))
ret_d["ln_sevo"] = np.log1p(ret_d["harm_sevo_ml"].fillna(0))

exps_6 = ["ln_remi", "ln_prop", "ln_cip", "ln_sevo", "io_ne", "map_min"]
sub_6 = ret_d[["elev2"] + exps_6 + covs_ret].dropna().copy()
m_6 = sm.Logit(sub_6["elev2"].astype(float), sm.add_constant(sub_6[exps_6 + covs_ret].astype(float))).fit(disp=False)
screen_rows = []
for k in exps_6:
    b, se, p = float(m_6.params[k]), float(m_6.bse[k]), float(m_6.pvalues[k])
    screen_rows.append({
        "key": k, "n": int(len(sub_6)), "events": int(sub_6["elev2"].sum()),
        "aOR": float(np.exp(b)), "ci_lo": float(np.exp(b - 1.96 * se)),
        "ci_hi": float(np.exp(b + 1.96 * se)), "p": p,
    })
pd.DataFrame(screen_rows).to_csv(f"{OUT_DIR}/drug_screen_retracted.csv", index=False)

# Also check joint screen using ln_remi_rate
exps_6r = ["ln_remi_rate", "ln_prop", "ln_cip", "ln_sevo", "io_ne", "map_min"]
sub_6r = ret_d[["elev2"] + exps_6r + covs_ret].dropna().copy()
m_6r = sm.Logit(sub_6r["elev2"].astype(float), sm.add_constant(sub_6r[exps_6r + covs_ret].astype(float))).fit(disp=False)
screen_rate_res = {
    "n": int(len(sub_6r)), "events": int(sub_6r["elev2"].sum()),
    "ln_remi_rate_aOR": round(float(np.exp(m_6r.params["ln_remi_rate"])), 4),
    "ln_remi_rate_lo": round(float(np.exp(m_6r.params["ln_remi_rate"] - 1.96 * m_6r.bse["ln_remi_rate"])), 4),
    "ln_remi_rate_hi": round(float(np.exp(m_6r.params["ln_remi_rate"] + 1.96 * m_6r.bse["ln_remi_rate"])), 4),
    "ln_remi_rate_p": float(m_6r.pvalues["ln_remi_rate"]),
}

# ---------------------------------------------------------------------------
# 4. Fig 2b: Propofol-exposed surgical-duration strata in ret (n = 1,255)
# ---------------------------------------------------------------------------
prop_sub = ret[ret["harm_propofol_mg"] >= 200].copy()
prop_sub["q_dur"] = pd.qcut(prop_sub["surg_h"], 4, labels=["Q1", "Q2", "Q3", "Q4"])
bin_rows = []
for q_lbl, g in prop_sub.groupby("q_dur", observed=False):
    r_med = float(g["remi_lbw_inf"].median())
    rm_med = float(g["harm_remi_mg"].median())
    p_med = float(g["harm_propofol_mg"].median())
    rd_rate = 100.0 * (g.loc[g["remi_lbw_inf"] > r_med, "elev2"].mean() - g.loc[g["remi_lbw_inf"] <= r_med, "elev2"].mean())
    rd_mg = 100.0 * (g.loc[g["harm_remi_mg"] > rm_med, "elev2"].mean() - g.loc[g["harm_remi_mg"] <= rm_med, "elev2"].mean())
    rd_prop = 100.0 * (g.loc[g["harm_propofol_mg"] > p_med, "elev2"].mean() - g.loc[g["harm_propofol_mg"] <= p_med, "elev2"].mean())
    bin_rows.append({
        "Quartile": str(q_lbl), "n": int(len(g)), "events": int(g["elev2"].sum()),
        "dur_min_h": round(float(g["surg_h"].min()), 2), "dur_max_h": round(float(g["surg_h"].max()), 2),
        "Remi_Rate_Diff": round(float(rd_rate), 2),
        "Remi_Mg_Diff": round(float(rd_mg), 2),
        "Prop_Diff": round(float(rd_prop), 2),
    })
pd.DataFrame(bin_rows).to_csv(f"{OUT_DIR}/duration_bins_retracted.csv", index=False)

# Propofol-exposed SD-scaled model in ret
prop_d = pd.concat([prop_sub, pd.get_dummies(prop_sub["cat"], drop_first=True, dtype=float)], axis=1)
prop_d["ln_alt_pre"] = np.log1p(prop_d["ALT_pre"])
prop_d["remi_rate_sd"] = (prop_d["remi_lbw_inf"] - prop_d["remi_lbw_inf"].mean()) / prop_d["remi_lbw_inf"].std()
prop_d["prop_sd"] = (prop_d["harm_propofol_mg"] - prop_d["harm_propofol_mg"].mean()) / prop_d["harm_propofol_mg"].std()
c_prop_dum = [c for c in dum_cols if c in prop_d.columns]
m_sd_remi = fit_logit(prop_d, "elev2", ["remi_rate_sd"] + base_covs + c_prop_dum, "remi_rate_sd")
m_sd_prop = fit_logit(prop_d, "elev2", ["prop_sd"] + base_covs + c_prop_dum, "prop_sd")

# ---------------------------------------------------------------------------
# 5. Primary models, RCS spline, overlap weighting, & Sensitivity Table S3A/S3B
# ---------------------------------------------------------------------------
m_rate_lin = fit_logit(ret_d, "elev2", ["remi_lbw_inf_01"] + covs_ret, "remi_lbw_inf_01")
m_rate_log2 = fit_logit(ret_d, "elev2", ["log2_remi_lbw_inf"] + covs_ret, "log2_remi_lbw_inf")
m_mg_lin = fit_logit(ret_d, "elev2", ["harm_remi_mg"] + covs_ret, "harm_remi_mg")
m_mg_log2 = fit_logit(ret_d.assign(log2_mg=np.log2(ret_d["harm_remi_mg"])), "elev2", ["log2_mg"] + covs_ret, "log2_mg")
m_rate_infh = fit_logit(ret_d, "elev2", ["remi_lbw_inf_01", "remi_inf_h", "age", "male", "bmi", "ln_alt_pre"] + dum_cols, "remi_lbw_inf_01")

# Whole-vial 2 mg rounding exclusion sensitivity
ret_non2mg = ret_d[np.abs(ret_d["harm_remi_mg"] - np.round(ret_d["harm_remi_mg"] / 2.0) * 2.0) >= 1e-4].copy()
m_ret_non2mg = fit_logit(ret_non2mg, "elev2", ["remi_lbw_inf_01"] + covs_ret, "remi_lbw_inf_01")
ret_1mg_vial = ret_d[ret_d["remi2_vial"] == 0].copy() if "remi2_vial" in ret_d.columns else ret_d
m_ret_1mg_vial = fit_logit(ret_1mg_vial, "elev2", ["remi_lbw_inf_01"] + covs_ret, "remi_lbw_inf_01")

# Overlap weighting (> median 0.362 vs <= median)
ow_sub = ret_d[["elev2", "remi_lbw_inf"] + covs_ret].dropna().copy()
med_rate_ret = float(ow_sub["remi_lbw_inf"].median())
ow_sub["trt"] = (ow_sub["remi_lbw_inf"] > med_rate_ret).astype(float)
ps = sm.Logit(ow_sub["trt"], sm.add_constant(ow_sub[covs_ret].astype(float))).fit(disp=False).predict(sm.add_constant(ow_sub[covs_ret].astype(float)))
w_ow = np.where(ow_sub["trt"] == 1, 1.0 - ps, ps)
ow_p1 = float(np.average(ow_sub.loc[ow_sub["trt"] == 1, "elev2"], weights=w_ow[ow_sub["trt"] == 1])) * 100.0
ow_p0 = float(np.average(ow_sub.loc[ow_sub["trt"] == 0, "elev2"], weights=w_ow[ow_sub["trt"] == 0])) * 100.0
m_ow = sm.GLM(ow_sub["elev2"], sm.add_constant(ow_sub[["trt"]]), family=sm.families.Binomial(), freq_weights=w_ow).fit(cov_type="HC1")
# Max SMD after weighting
max_smd = 0.0
for c in covs_ret:
    x1 = ow_sub.loc[ow_sub["trt"] == 1, c].astype(float); w1 = w_ow[ow_sub["trt"] == 1]
    x0 = ow_sub.loc[ow_sub["trt"] == 0, c].astype(float); w0 = w_ow[ow_sub["trt"] == 0]
    m1 = np.average(x1, weights=w1); m0 = np.average(x0, weights=w0)
    v1 = np.average((x1 - m1) ** 2, weights=w1); v0 = np.average((x0 - m0) ** 2, weights=w0)
    smd = abs(m1 - m0) / np.sqrt(0.5 * (v1 + v0) + 1e-12)
    max_smd = max(max_smd, float(smd))
ow_summary = {
    "n": int(len(ow_sub)), "events": int(ow_sub["elev2"].sum()),
    "cutoff": round(med_rate_ret, 3),
    "prob_hi": round(ow_p1, 1), "prob_lo": round(ow_p0, 1),
    "max_smd": round(max_smd, 4),
    "aOR": float(np.exp(m_ow.params["trt"])),
    "ci_lo": float(np.exp(m_ow.params["trt"] - 1.96 * m_ow.bse["trt"])),
    "ci_hi": float(np.exp(m_ow.params["trt"] + 1.96 * m_ow.bse["trt"])),
    "p": float(m_ow.pvalues["trt"]),
}

# RCS full-rank spline on remi_lbw_inf in ret (n = 1,499)
rcs_sub = ret_d[["elev2", "remi_lbw_inf"] + covs_ret].dropna().reset_index(drop=True)
knots = np.quantile(rcs_sub["remi_lbw_inf"], [0.10, 0.50, 0.90])
sp_raw = dmatrix(f"cr(remi_lbw_inf, knots={list(knots)}) - 1", rcs_sub, return_type="dataframe")
sp_di = sp_raw.design_info
sp_raw.columns = [f"sp{i}" for i in range(sp_raw.shape[1])]
X_rcs = pd.concat([sp_raw.reset_index(drop=True), rcs_sub[covs_ret]], axis=1).astype(float)
m_rcs = sm.Logit(rcs_sub["elev2"].values.astype(float), X_rcs).fit(disp=False)
X_lin = sm.add_constant(rcs_sub[["remi_lbw_inf"] + covs_ret].astype(float))
m_lin = sm.Logit(rcs_sub["elev2"].values.astype(float), X_lin).fit(disp=False)
X_null = sm.add_constant(rcs_sub[covs_ret].astype(float))
m_null = sm.Logit(rcs_sub["elev2"].values.astype(float), X_null).fit(disp=False)
df_nonlin = int(np.linalg.matrix_rank(X_rcs.values) - np.linalg.matrix_rank(X_lin.values))
df_overall = int(np.linalg.matrix_rank(X_rcs.values) - np.linalg.matrix_rank(X_null.values))
p_nonlin = float(stats.chi2.sf(max(0.0, 2.0 * (m_rcs.llf - m_lin.llf)), df=df_nonlin))
p_overall = float(stats.chi2.sf(max(0.0, 2.0 * (m_rcs.llf - m_null.llf)), df=df_overall))

grid_x = np.linspace(0.12, 0.68, 120)
grid_df = pd.DataFrame({"remi_lbw_inf": grid_x})
for c in covs_ret:
    grid_df[c] = float(rcs_sub[c].mean())
sp_g = dmatrix(sp_di, grid_df, return_type="dataframe").reset_index(drop=True)
sp_g.columns = sp_raw.columns
Xg = pd.concat([sp_g, grid_df[covs_ret]], axis=1).astype(float)
lp = Xg.values @ m_rcs.params.values
se_lp = np.sqrt(np.einsum("ij,jk,ik->i", Xg.values, m_rcs.cov_params().values, Xg.values))
rcs_curve = pd.DataFrame({
    "remi_lbw": grid_x,
    "prob": 1.0 / (1.0 + np.exp(-lp)),
    "prob_lo": 1.0 / (1.0 + np.exp(-(lp - 1.96 * se_lp))),
    "prob_hi": 1.0 / (1.0 + np.exp(-(lp + 1.96 * se_lp))),
})
rcs_curve.to_csv(f"{OUT_DIR}/rcs_lbw_curve_inf.csv", index=False)

bins_edges = np.linspace(0.12, 0.68, 25)
in_range = rcs_sub[(rcs_sub["remi_lbw_inf"] >= 0.12) & (rcs_sub["remi_lbw_inf"] <= 0.68)]["remi_lbw_inf"].values
counts, edges = np.histogram(in_range, bins=bins_edges)
hist_df = pd.DataFrame({
    "bin_left": np.round(edges[:-1], 5), "bin_right": np.round(edges[1:], 5),
    "bin_center": np.round(0.5 * (edges[:-1] + edges[1:]), 5),
    "bin_width": np.round(edges[1:] - edges[:-1], 5), "count": counts.astype(int),
})
hist_df.to_csv(f"{OUT_DIR}/rcs_lbw_hist_bins_inf.csv", index=False)

sub_p90 = rcs_curve[rcs_curve["remi_lbw"] <= knots[2]]
mono_up_to_p90 = bool(np.all(np.diff(sub_p90["prob"].values) >= -1e-6))

# Full Sensitivity Suite for Table S3A & S3B
ret_paired = df_paired[(df_paired["upper_all"] == 1) & (df_paired["cat"] != "LapChole")].copy()
ret_paired_d = pd.concat([ret_paired, pd.get_dummies(ret_paired["cat"], drop_first=True, dtype=float)], axis=1)

ret_d["sufen_10"] = ret_d["harm_sufen_ug"] / 10.0
ret_d["rate_x_ne"] = ret_d["remi_lbw_inf_01"] * ret_d["io_ne"]
ret_d["rl_100"] = ret_d["harm_rl_ml"].fillna(0) / 100.0
ret_d["eph_10"] = ret_d["harm_ephed_mg"].fillna(0) / 10.0
ret_d["ne_mg"] = ret_d["harm_ne_mg"].fillna(0)

# Crude 2x2 strata for Fig 5 (LBW rate > median vs <= median x NE)
strata_2x2 = {}
for ne_v in [0, 1]:
    for hi_v in [0, 1]:
        g = ret[(ret["io_ne"] == ne_v) & (ret["remi_lbw_inf"].notna()) & ((ret["remi_lbw_inf"] > med_rate_ret).astype(int) == hi_v)]
        strata_2x2[f"ne{ne_v}_hi{hi_v}"] = {
            "n": int(len(g)), "events": int(g["elev2"].sum()),
            "pct": round(100.0 * g["elev2"].mean(), 1),
        }

m_suf_fit = sm.Logit(
    ret_d.dropna(subset=["elev2", "log2_remi_lbw_inf", "sufen_10"] + covs_ret)["elev2"],
    sm.add_constant(ret_d.dropna(subset=["elev2", "log2_remi_lbw_inf", "sufen_10"] + covs_ret)[["log2_remi_lbw_inf", "sufen_10"] + covs_ret].astype(float))
).fit(disp=False)

sens_s3a = {
    "no_ne_rate": fit_logit(ret_d[ret_d["io_ne"] == 0], "elev2", ["remi_lbw_inf_01"] + covs_ret, "remi_lbw_inf_01"),
    "with_ne_rate": fit_logit(ret_d[ret_d["io_ne"] == 1], "elev2", ["remi_lbw_inf_01"] + covs_ret, "remi_lbw_inf_01"),
    "ne_fluid_eph_rate": fit_logit(ret_d, "elev2", ["remi_lbw_inf_01", "io_ne", "ne_mg", "rl_100", "eph_10"] + covs_ret, "remi_lbw_inf_01"),
    "press_hr_rate": fit_logit(ret_d, "elev2", ["remi_lbw_inf_01", "map_min", "hr_max"] + covs_ret, "remi_lbw_inf_01"),
    "iabg_rate": fit_logit(ret_d, "elev2", ["remi_lbw_inf_01", "iabg_lac_max", "iabg_glu_max", "iabg_hct_min"] + covs_ret, "remi_lbw_inf_01"),
    "alt_alone_rate": fit_logit(ret_d, "alt_gt80", ["remi_lbw_inf_01"] + covs_ret, "remi_lbw_inf_01"),
    "gt200_rate": fit_logit(ret_d, "elev5", ["remi_lbw_inf_01"] + covs_ret, "remi_lbw_inf_01"),
    "map65_no_ne_rate": fit_logit(ret_d[(ret_d["io_ne"] == 0) & (ret_d["map_min"] >= 65)], "elev2", ["remi_lbw_inf_01"] + covs_ret, "remi_lbw_inf_01"),
    "all_paired_rate": fit_logit(ret_paired_d, "elev2", ["remi_lbw_inf_01"] + covs_ret, "remi_lbw_inf_01"),
    "rate_le10": fit_logit(ret_d[ret_d["remi_lbw_inf"] <= 1.0], "elev2", ["remi_lbw_inf_01"] + covs_ret, "remi_lbw_inf_01"),
    "non2mg_vial_rate": m_ret_non2mg,
    "joint_ne_map_rate": fit_logit(ret_d, "elev2", ["remi_lbw_inf_01", "io_ne", "map_min"] + covs_ret, "remi_lbw_inf_01"),
    "joint_log2_remi_sufen": {
        "n": int(m_suf_fit.nobs), "events": int(ret_d.dropna(subset=["elev2", "log2_remi_lbw_inf", "sufen_10"] + covs_ret)["elev2"].sum()),
        "log2_remi_aOR": round(float(np.exp(m_suf_fit.params["log2_remi_lbw_inf"])), 3),
        "log2_remi_ci": [round(float(np.exp(m_suf_fit.params["log2_remi_lbw_inf"] - 1.96 * m_suf_fit.bse["log2_remi_lbw_inf"])), 3),
                         round(float(np.exp(m_suf_fit.params["log2_remi_lbw_inf"] + 1.96 * m_suf_fit.bse["log2_remi_lbw_inf"])), 3)],
        "log2_remi_p": round(float(m_suf_fit.pvalues["log2_remi_lbw_inf"]), 4),
        "sufen10_aOR": round(float(np.exp(m_suf_fit.params["sufen_10"])), 3),
        "sufen10_p": round(float(m_suf_fit.pvalues["sufen_10"]), 4),
    },
    "rate_x_ne_interaction": fit_logit(ret_d, "elev2", ["remi_lbw_inf_01", "io_ne", "rate_x_ne"] + covs_ret, "rate_x_ne"),
    "propofol_sd_remi": m_sd_remi,
    "propofol_sd_prop": m_sd_prop,
    "strata_2x2": strata_2x2,
}

# Table S3B Procedure Comparisons
proc_s3b = {
    "retracted_rate": m_rate_lin,
    "retracted_mg": m_mg_lin,
    "sg_rate": fit_logit(ret[ret["cat"] == "SG"], "elev2", ["remi_lbw_inf_01"] + base_covs, "remi_lbw_inf_01"),
    "lap_gast_rate": fit_logit(ret[ret["cat"] == "LapGastrectomy"], "elev2", ["remi_lbw_inf_01"] + base_covs, "remi_lbw_inf_01"),
    "open_gast_rate": fit_logit(ret[ret["cat"] == "OpenGastrectomy"], "elev2", ["remi_lbw_inf_01"] + base_covs, "remi_lbw_inf_01"),
    "non_sg_gast_rate": fit_logit(ret[ret["cat"].isin(["LapGastrectomy", "OpenGastrectomy"])], "elev2", ["remi_lbw_inf_01"] + base_covs, "remi_lbw_inf_01"),
    "all_gast_rate": fit_logit(ret[ret["cat"].isin(["SG", "LapGastrectomy", "OpenGastrectomy"])], "elev2", ["remi_lbw_inf_01"] + base_covs, "remi_lbw_inf_01"),
    "hiatal_rate": fit_logit(ret[ret["cat"] == "LapHiatal"], "elev2", ["remi_lbw_inf_01"] + base_covs, "remi_lbw_inf_01"),
    "chole_rate": fit_logit(chole, "elev2", ["remi_lbw_inf_01"] + base_covs, "remi_lbw_inf_01"),
    "chole_mg": fit_logit(chole, "elev2", ["harm_remi_mg"] + base_covs, "harm_remi_mg"),
    "colorectal_mg": fit_logit(df[df["cat"] == "Colorectal"], "elev2", ["harm_remi_mg"] + base_covs, "harm_remi_mg"),
    "non_upper_rate": fit_logit(non_up, "elev2", ["remi_lbw_inf_01"] + base_covs, "remi_lbw_inf_01"),
    "non_upper_mg": fit_logit(non_up, "elev2", ["harm_remi_mg"] + base_covs, "harm_remi_mg"),
    "non_upper_bmi30_mg": fit_logit(non_up[non_up["bmi"] >= 30], "elev2", ["harm_remi_mg"] + base_covs, "harm_remi_mg"),
    "non_upper_bmi30_rate": fit_logit(non_up[non_up["bmi"] >= 30], "elev2", ["remi_lbw_inf_01"] + base_covs, "remi_lbw_inf_01"),
    "retracted_x_rate_interaction": fit_logit(df.assign(ret_ind=is_ret.astype(float), intx=is_ret.astype(float)*df["remi_lbw_inf_01"]), "elev2", ["remi_lbw_inf_01", "ret_ind", "intx"] + base_covs, "intx"),
    "retracted_x_mg_interaction": fit_logit(df.assign(ret_ind=is_ret.astype(float), intx=is_ret.astype(float)*df["harm_remi_mg"]), "elev2", ["harm_remi_mg", "ret_ind", "intx"] + base_covs, "intx"),
}

# ---------------------------------------------------------------------------
# 6. Postoperative Outcomes (Table 2) in ret (n = 1,506)
# ---------------------------------------------------------------------------
outcomes_tab2 = {}
for col in ["postop_days", "hosp_days", "preop_days"]:
    v1 = ret_d.loc[ret_d["elev2"] == 1, col].dropna()
    v0 = ret_d.loc[ret_d["elev2"] == 0, col].dropna()
    _, pmw = stats.mannwhitneyu(v1, v0)
    sub_o = ret_d[[col, "elev2"] + covs_ret].dropna()
    m_o = sm.OLS(sub_o[col].astype(float), sm.add_constant(sub_o[["elev2"] + covs_ret].astype(float))).fit(cov_type="HC3")
    b, se, p = float(m_o.params["elev2"]), float(m_o.bse["elev2"]), float(m_o.pvalues["elev2"])
    outcomes_tab2[col] = {
        "no_elev_med": round(float(v0.median()), 1), "no_elev_q1": round(float(v0.quantile(0.25)), 1), "no_elev_q3": round(float(v0.quantile(0.75)), 1),
        "elev_med": round(float(v1.median()), 1), "elev_q1": round(float(v1.quantile(0.25)), 1), "elev_q3": round(float(v1.quantile(0.75)), 1),
        "mw_p": float(pmw),
        "adj_diff": round(b, 2), "adj_lo": round(b - 1.96 * se, 2), "adj_hi": round(b + 1.96 * se, 2), "adj_p": round(p, 4),
    }

c1 = int(ret_d.loc[ret_d["elev2"] == 1, "icu_bin"].sum()); n1 = int((ret_d["elev2"] == 1).sum())
c0 = int(ret_d.loc[ret_d["elev2"] == 0, "icu_bin"].sum()); n0 = int((ret_d["elev2"] == 0).sum())
_, pf_icu = stats.fisher_exact([[c1, n1 - c1], [c0, n0 - c0]])
m_icu = fit_logit(ret_d, "icu_bin", ["elev2"] + covs_ret, "elev2")
ret_d["asa_num"] = pd.to_numeric(ret_d["asa"], errors="coerce")
m_icu_ext = fit_logit(ret_d, "icu_bin", ["elev2", "asa_num", "io_ne", "map_min"] + covs_ret, "elev2")
dt_h = (pd.to_datetime(ret["icu_in"], errors="coerce") - pd.to_datetime(ret["t_ae"], errors="coerce")).dt.total_seconds() / 3600.0
dt_h = dt_h.dropna()
adm = ret[ret["icu_bin"] == 1]
iv1 = adm.loc[adm["elev2"] == 1, "icu_days"].dropna(); iv0 = adm.loc[adm["elev2"] == 0, "icu_days"].dropna()
_, pmw_id = stats.mannwhitneyu(iv1, iv0)
# Postop days per +0.1 LBW rate
sub_lr = ret_d[["postop_days", "remi_lbw_inf_01"] + covs_ret].dropna()
m_lr = sm.OLS(sub_lr["postop_days"].astype(float), sm.add_constant(sub_lr[["remi_lbw_inf_01"] + covs_ret].astype(float))).fit(cov_type="HC3")
outcomes_tab2["icu_admission"] = {
    "no_elev_c": c0, "no_elev_n": n0, "no_elev_pct": round(100.0 * c0 / n0, 1),
    "elev_c": c1, "elev_n": n1, "elev_pct": round(100.0 * c1 / n1, 1),
    "fisher_p": float(pf_icu),
    "adj_or": m_icu,
    "adj_or_extended": m_icu_ext,
    "icu_in_minus_tae_med_h": round(float(dt_h.median()), 2),
    "icu_in_minus_tae_pct_le2h": round(100.0 * float((dt_h <= 2.0).mean()), 1),
}
outcomes_tab2["icu_stay_admitted"] = {
    "no_elev_n": int(len(iv0)), "no_elev_med": round(float(iv0.median()), 2), "no_elev_q1": round(float(iv0.quantile(0.25)), 2), "no_elev_q3": round(float(iv0.quantile(0.75)), 2),
    "elev_n": int(len(iv1)), "elev_med": round(float(iv1.median()), 2), "elev_q1": round(float(iv1.quantile(0.25)), 2), "elev_q3": round(float(iv1.quantile(0.75)), 2),
    "mw_p": round(float(pmw_id), 4),
}
outcomes_tab2["postop_days_per_01_lbw"] = {
    "diff": round(float(m_lr.params["remi_lbw_inf_01"]), 3),
    "p": round(float(m_lr.pvalues["remi_lbw_inf_01"]), 4),
}

# ---------------------------------------------------------------------------
# 7. Clinician-Preference IV (Retracted Upper Abd, n = 1,148, 64 clinicians)
# ---------------------------------------------------------------------------
ch_iv = df[df["provider_id"].notna()].copy()
nonret_iv = ch_iv[(~((ch_iv["upper_all"] == 1) & (ch_iv["cat"] != "LapChole"))) & ch_iv["remi_lbw_inf"].notna()].copy()
X_nr = sm.add_constant(nonret_iv[["surg_h", "weight", "bmi", "age", "male"]])
nonret_iv["remi_resid_nr"] = sm.OLS(nonret_iv["harm_remi_mg"], X_nr).fit().resid
pref_nr = nonret_iv.groupby("provider_id").agg(
    nr_n=("harm_remi_mg", "size"),
    pref_lbw=("remi_lbw_inf", "mean"),
    pref_resid=("remi_resid_nr", "mean"),
)
pref_nr = pref_nr[pref_nr["nr_n"] >= 15]

ret_iv = ret_d[ret_d["provider_id"].notna() & ret_d["remi_lbw_inf"].notna()].merge(pref_nr, left_on="provider_id", right_index=True, how="inner").copy()
for c in ["harm_sevo_ml", "harm_cipro_inf", "harm_propo_inf", "harm_rl_ml", "harm_ne_mg"]:
    ret_iv[c] = ret_iv[c].fillna(0)

covs_iv_base = base_covs + dum_cols
covs_iv_full = covs_iv_base + ["harm_propo_inf", "harm_cipro_inf", "harm_sevo_ml", "harm_rl_ml", "harm_ne_mg"]


def run_pref_iv(df_iv, iv_col, endo_col, covs):
    sub = df_iv[["elev2", endo_col, iv_col, "provider_id"] + covs].dropna().copy()
    g_kw = {"groups": sub["provider_id"]}
    W = sm.add_constant(sub[covs].astype(float)).values
    Z = sub[iv_col].astype(float).values[:, None]
    D = sub[endo_col].astype(float).values[:, None]
    y = sub["elev2"].astype(float).values
    Z_full = np.hstack([W, Z])
    X_str = np.hstack([W, D])
    fs = sm.OLS(sub[endo_col].astype(float), pd.DataFrame(Z_full, index=sub.index)).fit(cov_type="cluster", cov_kwds=g_kw)
    F_clu = float(fs.tvalues.iloc[-1] ** 2)
    rf_lpm = sm.OLS(sub["elev2"].astype(float), pd.DataFrame(Z_full, index=sub.index)).fit(cov_type="cluster", cov_kwds=g_kw)
    rf_log = sm.Logit(sub["elev2"].astype(float), pd.DataFrame(Z_full, index=sub.index)).fit(disp=False, cov_type="cluster", cov_kwds=g_kw)
    PzX = Z_full @ np.linalg.lstsq(Z_full, X_str, rcond=None)[0]
    beta_2sls = np.linalg.lstsq(PzX, y, rcond=None)[0]
    u_2sls = y - X_str @ beta_2sls
    N_n, K_n = X_str.shape
    G_n = int(sub["provider_id"].nunique())
    B_inv = np.linalg.inv(PzX.T @ PzX)
    meat = np.zeros((K_n, K_n))
    cl_ids = sub["provider_id"].values
    for gid in np.unique(cl_ids):
        mask = (cl_ids == gid)
        sg_vec = PzX[mask].T @ u_2sls[mask]
        meat += np.outer(sg_vec, sg_vec)
    dfc = (G_n / max(1, G_n - 1)) * ((N_n - 1) / max(1, N_n - K_n))
    V_2sls = dfc * (B_inv @ meat @ B_inv)
    b_iv = float(beta_2sls[-1])
    se_iv = float(np.sqrt(V_2sls[-1, -1]))
    t_crit = float(stats.t.ppf(0.975, df=max(1, G_n - 1)))
    return {
        "n": int(N_n), "providers": int(G_n), "F_clu": round(F_clu, 2), "fs_b": round(float(fs.params.iloc[-1]), 4),
        "rf_lpm_p": round(float(rf_lpm.pvalues.iloc[-1]), 4),
        "rf_log_p": round(float(rf_log.pvalues.iloc[-1]), 4),
        "iv_b": b_iv, "iv_pp": round(10.0 * b_iv, 2),
        "ci_lo_pp": round(10.0 * (b_iv - t_crit * se_iv), 2),
        "ci_hi_pp": round(10.0 * (b_iv + t_crit * se_iv), 2),
        "iv_p": round(float(2.0 * stats.t.sf(abs(b_iv / se_iv), df=max(1, G_n - 1))), 4),
    }


def compute_ar_ci(df_iv, iv_col, endo_col, covs, scale_mult=10.0, lo_s=-0.4, hi_s=1.4):
    sub = df_iv[["elev2", endo_col, iv_col, "provider_id"] + covs].dropna().copy()
    X_ar = np.column_stack([sm.add_constant(sub[covs].astype(float)).values, sub[iv_col].astype(float).values])
    D, Y, G = sub[endo_col].astype(float).values, sub["elev2"].astype(float).values, sub["provider_id"].values
    def _pval(b0):
        return float(sm.OLS(Y - b0 * D, X_ar).fit(cov_type="cluster", cov_kwds={"groups": G, "use_correction": True}).pvalues[-1])
    grid = np.linspace(lo_s, hi_s, 1801)
    pvals = np.array([_pval(b0) for b0 in grid])
    idx = np.where(pvals >= 0.05)[0]
    i_lo, i_hi = int(idx[0]), int(idx[-1])
    lo_b = float(grid[i_lo])
    if i_lo > 0:
        a, b = float(grid[i_lo - 1]), float(grid[i_lo])
        for _ in range(25):
            mid = 0.5 * (a + b)
            if _pval(mid) >= 0.05: b = mid
            else: a = mid
        lo_b = b
    hi_b = float(grid[i_hi])
    if i_hi < len(grid) - 1:
        a, b = float(grid[i_hi]), float(grid[i_hi + 1])
        for _ in range(25):
            mid = 0.5 * (a + b)
            if _pval(mid) >= 0.05: a = mid
            else: b = mid
        hi_b = a
    return {"lo": round(float(scale_mult * lo_b), 2), "hi": round(float(scale_mult * hi_b), 2)}


iv_1 = run_pref_iv(ret_iv, "pref_lbw", "remi_lbw_inf", covs_iv_base)
iv_3 = run_pref_iv(ret_iv, "pref_lbw", "remi_lbw_inf", covs_iv_full)
iv_res = run_pref_iv(ret_iv, "pref_resid", "harm_remi_mg", covs_iv_full)
iv_res["iv_pp"] = round(float(iv_res["iv_b"] * 100.0), 1)
iv_res["ci_lo_pp"] = round(float((iv_res["ci_lo_pp"] / 10.0) * 100.0), 1)
iv_res["ci_hi_pp"] = round(float((iv_res["ci_hi_pp"] / 10.0) * 100.0), 1)
ar_1 = compute_ar_ci(ret_iv, "pref_lbw", "remi_lbw_inf", covs_iv_base, 10.0)
ar_3 = compute_ar_ci(ret_iv, "pref_lbw", "remi_lbw_inf", covs_iv_full, 10.0)
ar_res = compute_ar_ci(ret_iv, "pref_resid", "harm_remi_mg", covs_iv_full, 100.0)

bal_p_cluster = {}
for k in ["bmi", "ln_alt_pre", "surg_h"]:
    m_bc = sm.OLS(ret_iv[k].astype(float), sm.add_constant(ret_iv["pref_lbw"].astype(float))).fit(cov_type="cluster", cov_kwds={"groups": ret_iv["provider_id"]})
    bal_p_cluster[k] = round(float(m_bc.pvalues.iloc[1]), 4)

# Falsification IV: Non-upper-abd LOO
nonup_iv = ch_iv[(ch_iv["upper_all"] == 0) & ch_iv["remi_lbw_inf"].notna()].copy()
gsum = nonup_iv.groupby("provider_id")["remi_lbw_inf"].transform("sum")
gcnt = nonup_iv.groupby("provider_id")["remi_lbw_inf"].transform("count")
nonup_iv["pref_loo_lbw"] = np.where(gcnt >= 20, (gsum - nonup_iv["remi_lbw_inf"]) / (gcnt - 1), np.nan)
iv_fal = run_pref_iv(nonup_iv, "pref_loo_lbw", "remi_lbw_inf", base_covs)

# Quarterly probabilities for Fig S1b
ret_iv["q_pref"] = pd.qcut(ret_iv["pref_lbw"], 4, labels=["Q1 (Lowest)", "Q2", "Q3", "Q4 (Highest)"])
q_dum = pd.get_dummies(ret_iv["q_pref"], drop_first=False, dtype=float)
m_q_ret = sm.Logit(ret_iv["elev2"], pd.concat([q_dum, ret_iv[covs_iv_full]], axis=1)).fit(disp=False, cov_type="cluster", cov_kwds={"groups": ret_iv["provider_id"]})
med_ret = ret_iv[covs_iv_full].median()
q_rows = []
for qlbl in ["Q1 (Lowest)", "Q2", "Q3", "Q4 (Highest)"]:
    rx = pd.Series(0.0, index=m_q_ret.params.index)
    rx[qlbl] = 1.0
    for c in covs_iv_full: rx[c] = med_ret[c]
    lp_q = float(rx @ m_q_ret.params)
    se_q = float(np.sqrt(rx @ m_q_ret.cov_params() @ rx))
    q_rows.append({"Cohort": "Retracted", "Quartile": qlbl, "prob": 100.0/(1.0+np.exp(-lp_q)), "lo": 100.0/(1.0+np.exp(-(lp_q-1.96*se_q))), "hi": 100.0/(1.0+np.exp(-(lp_q+1.96*se_q)))})

q_dum_ref = pd.get_dummies(ret_iv["q_pref"], drop_first=True, dtype=float)
m_q_ret_ref = sm.Logit(ret_iv["elev2"], sm.add_constant(pd.concat([q_dum_ref, ret_iv[covs_iv_full]], axis=1))).fit(disp=False, cov_type="cluster", cov_kwds={"groups": ret_iv["provider_id"]})
q_contrast_p = {k: round(float(m_q_ret_ref.pvalues[k]), 4) for k in ["Q2", "Q3", "Q4 (Highest)"]}

sub_nu = nonup_iv[["elev2", "pref_loo_lbw", "provider_id"] + base_covs].dropna().copy()
sub_nu["q_pref"] = pd.qcut(sub_nu["pref_loo_lbw"], 4, labels=["Q1 (Lowest)", "Q2", "Q3", "Q4 (Highest)"])
q_dum_nu = pd.get_dummies(sub_nu["q_pref"], drop_first=False, dtype=float)
m_q_nu = sm.Logit(sub_nu["elev2"], pd.concat([q_dum_nu, sub_nu[base_covs]], axis=1)).fit(disp=False, cov_type="cluster", cov_kwds={"groups": sub_nu["provider_id"]})
med_nu = sub_nu[base_covs].median()
for qlbl in ["Q1 (Lowest)", "Q2", "Q3", "Q4 (Highest)"]:
    rx = pd.Series(0.0, index=m_q_nu.params.index)
    rx[qlbl] = 1.0
    for c in base_covs: rx[c] = med_nu[c]
    lp_q = float(rx @ m_q_nu.params)
    se_q = float(np.sqrt(rx @ m_q_nu.cov_params() @ rx))
    q_rows.append({"Cohort": "NonUpper_Ctrl", "Quartile": qlbl, "prob": 100.0/(1.0+np.exp(-lp_q)), "lo": 100.0/(1.0+np.exp(-(lp_q-1.96*se_q))), "hi": 100.0/(1.0+np.exp(-(lp_q+1.96*se_q)))})
pd.DataFrame(q_rows).to_csv(f"{OUT_DIR}/provider_iv_quartiles_inf.csv", index=False)

prov_agg = ret_iv.groupby("provider_id").agg(
    ret_n=("elev2", "size"),
    pref_lbw=("pref_lbw", "first"),
    ret_remi_lbw=("remi_lbw_inf", "mean"),
).reset_index()
_wls_slope, _wls_intercept = np.polyfit(prov_agg["pref_lbw"], prov_agg["ret_remi_lbw"], 1, w=np.sqrt(prov_agg["ret_n"]))
prov_sorted = prov_agg.sort_values("pref_lbw").reset_index(drop=True)
prov_sorted["bin8"] = pd.qcut(prov_sorted.index, 8, labels=False)
bin8_rows = []
for b_id, gb in prov_sorted.groupby("bin8"):
    sub_b = ret_iv[ret_iv["provider_id"].isin(gb["provider_id"])]
    w_x = float(np.average(gb["pref_lbw"], weights=gb["ret_n"]))
    m_clu_bin = sm.OLS(sub_b["remi_lbw_inf"].astype(float).values, np.ones((len(sub_b), 1))).fit(
        cov_type="cluster", cov_kwds={"groups": sub_b["provider_id"].values, "use_correction": True}
    )
    y_mean = float(m_clu_bin.params[0])
    y_se_clu = float(m_clu_bin.bse[0])
    t_b = float(stats.t.ppf(0.975, df=max(1, len(gb) - 1)))
    bin8_rows.append({
        "bin": int(b_id + 1), "n_providers": int(len(gb)), "n_ret": int(len(sub_b)),
        "pref_lbw_wmean": round(w_x, 4), "ret_remi_lbw_mean": round(y_mean, 4),
        "ret_remi_lbw_lo": round(y_mean - t_b * y_se_clu, 4), "ret_remi_lbw_hi": round(y_mean + t_b * y_se_clu, 4),
        "cluster_se": round(y_se_clu, 4),
    })
pd.DataFrame(bin8_rows).to_csv(f"{OUT_DIR}/provider_iv_decile_bins_inf.csv", index=False)

# ---------------------------------------------------------------------------
# 8. Eleveld 2017 & Kim 2017 FFM-Approx PK Scenarios for Retracted Upper Abd
# ---------------------------------------------------------------------------
def ffm_janmahasatian(wt_kg, ht_cm, female):
    bmi = wt_kg / ((ht_cm / 100.0) ** 2)
    return (9270.0 * wt_kg) / ((8780.0 + 244.0 * bmi) if female else (6680.0 + 216.0 * bmi))

def _fsig(x, e50, gam):
    return (x ** gam) / (x ** gam + e50 ** gam)

def ffm_alsallami(age, wt_kg, ht_cm, female):
    base = ffm_janmahasatian(wt_kg, ht_cm, female)
    if female:
        return base * (1.11 + (1.0 - 1.11) / (1.0 + (age / 7.1) ** -1.1))
    return base * (0.88 + (1.0 - 0.88) / (1.0 + (age / 13.4) ** -12.7))

def eleveld2017_params(age, wt_kg, ht_cm, female):
    ffm = ffm_alsallami(age, wt_kg, ht_cm, female)
    ffm_ref = ffm_alsallami(35.0, 70.0, 170.0, False)
    f_size = ffm / ffm_ref
    f_mat = _fsig(wt_kg, 2.88, 2.0) / _fsig(70.0, 2.88, 2.0)
    f_sex = (1.0 + 0.47 * _fsig(age, 12.0, 6.0) * (1.0 - _fsig(age, 45.0, 6.0))) if female else 1.0
    age_diff = age - 35.0
    V1 = 5.81 * f_size * np.exp(-0.00554 * age_diff)
    V2 = 8.82 * f_size * np.exp(-0.00327 * age_diff) * f_sex
    V3 = 5.03 * f_size * np.exp(-0.03150 * age_diff) * np.exp(-0.0260 * (wt_kg - 70.0))
    CL = 2.58 * (f_size ** 0.75) * f_mat * f_sex * np.exp(-0.00327 * age_diff)
    Q2 = 1.72 * ((V2 / 8.82) ** 0.75) * np.exp(-0.00554 * age_diff) * f_sex
    Q3 = 0.124 * ((V3 / 5.03) ** 0.75) * np.exp(-0.00554 * age_diff)
    return dict(V1=V1, V2=V2, V3=V3, CL=CL, Q2=Q2, Q3=Q3, ffm=ffm)

def kim_ffm_approx_params(age, wt_kg, ht_cm, female):
    ffm = ffm_janmahasatian(wt_kg, ht_cm, female)
    size = ffm / 55.0
    age_diff = age - 40.0
    V1 = 4.76 * size * np.exp(-0.007 * age_diff)
    V2 = 8.40 * size
    V3 = 4.13 * size
    CL = 2.49 * (size ** 0.75) * np.exp(-0.006 * age_diff)
    Q2 = 1.93 * (size ** 0.75)
    Q3 = 0.068 * (size ** 0.75)
    return dict(V1=V1, V2=V2, V3=V3, CL=CL, Q2=Q2, Q3=Q3, ffm=ffm)

def sim_3comp(params, bolus_ug, inf_rate_ug_min, dur_min, bolus_dur_min=1.0):
    V1, V2, V3 = params["V1"], params["V2"], params["V3"]
    k10, k12, k21, k13, k31 = params["CL"]/V1, params["Q2"]/V1, params["Q2"]/V2, params["Q3"]/V1, params["Q3"]/V3
    def rhs(t, y):
        A1, A2, A3 = y
        inp = (bolus_ug / bolus_dur_min if t < bolus_dur_min else 0.0) + inf_rate_ug_min
        return [inp - (k10 + k12 + k13)*A1 + k21*A2 + k31*A3, k12*A1 - k21*A2, k13*A1 - k31*A3]
    t_eval = np.linspace(0, dur_min, 601)
    sol = solve_ivp(rhs, [0, dur_min], [0.0, 0.0, 0.0], t_eval=t_eval, method="Radau", rtol=1e-7, atol=1e-9)
    return sol.y[0] / V1

MW_REMI = 376.45
FU_REMI = 0.30
ret_med_rate = dist_summary["Retracted_upper_rate"]["med"]
ret_p90_rate = dist_summary["Retracted_upper_rate"]["p90"]
ret_med_dur = round(float(ret["remi_inf_min_clean"].median()), 1)
ret_p75_dur = round(float(ret["remi_inf_min_clean"].quantile(0.75)), 1)
med_age = round(float(ret["age"].median()), 0)
med_wt = round(float(ret["weight"].median()), 1)
med_ht = round(float(ret["height"].median()), 0)
p90_wt = round(float(ret["weight"].quantile(0.90)), 1)
p90_ht = round(float(ret["height"].quantile(0.90)), 0)

ffm_med = ffm_alsallami(med_age, med_wt, med_ht, True)
ffm_p90 = ffm_alsallami(med_age, p90_wt, p90_ht, True)
rate_med_ug_min = round(ret_med_rate * ffm_med, 1)
rate_p90_ug_min = round(ret_p90_rate * ffm_p90, 1)
bol_med = round(2.0 * ffm_med / 5.0) * 5.0   # ~2 ug/kg LBW induction bolus (nearest 5 ug)
bol_p90 = round(2.7 * ffm_p90 / 5.0) * 5.0   # high-percentile induction bolus

pk_frozen = pd.read_csv(f"{FROZEN_DATA}/pk_scenario_inputs_outputs.csv")
new_pk_rows = []
for sc_lbl, age, wt, ht, bol, rate, dur in [
    (f"China Retracted Upper (Median, {ret_med_rate:.2f} ug/kg LBW/min)", med_age, med_wt, med_ht, bol_med, rate_med_ug_min, ret_med_dur),
    (f"China Retracted Upper (P90, {ret_p90_rate:.2f} ug/kg LBW/min)",    med_age, p90_wt, p90_ht, bol_p90, rate_p90_ug_min, ret_p75_dur),
]:
    for mname, fn in [("Eleveld2017_Published", eleveld2017_params), ("Kim2017_FFM_Approx", kim_ffm_approx_params)]:
        p = fn(age, wt, ht, True)
        cp = sim_3comp(p, bol, rate, dur)
        cu = cp * (1000.0 / MW_REMI) * FU_REMI
        cu_lo = cp * (1000.0 / MW_REMI) * 0.20
        cu_hi = cp * (1000.0 / MW_REMI) * 0.40
        lbm_j = 1.07 * wt - 148.0 * (wt / ht) ** 2
        new_pk_rows.append({
            "Scenario": sc_lbl, "Drug": "Remifentanil", "Model": mname,
            "BMI": round(wt / ((ht / 100.0) ** 2), 1),
            "FFM_Model_kg": round(p["ffm"], 2), "LBM_James_Minto_kg": round(lbm_j, 2),
            "CL_L_min": round(p["CL"], 3), "Rate_ug_min": rate, "Bolus_ug": bol,
            "Cp_end_ng_mL": round(float(cp[-1]), 2), "Cp_peak_ng_mL": round(float(np.max(cp)), 2),
            "Fu_base": FU_REMI,
            "Cu_end_nM_base": round(float(cu[-1]), 2), "Cu_end_nM_fu_lo": round(float(cu_lo[-1]), 2),
            "Cu_end_nM_fu_hi": round(float(cu_hi[-1]), 2), "Cu_peak_nM_base": round(float(np.max(cu)), 2),
            "CaV12_Inhib_end_pct": np.nan, "CaV12_Inhib_peak_pct": np.nan,
            "Age_yr": age, "Weight_kg": wt, "Height_cm": ht, "Sex": "F",
            "Infusion_dur_min": dur, "Bolus_dur_min": 1.0,
        })

pk_new = pd.concat([pd.DataFrame(new_pk_rows), pk_frozen.iloc[4:]], ignore_index=True)
pk_new.to_csv(f"{OUT_DIR}/pk_scenario_inputs_outputs_inf.csv", index=False)

summary = {
    "distributions": dist_summary,
    "drug_screen": {"rows": screen_rows, "rate_variant": screen_rate_res},
    "duration_bins": bin_rows,
    "primary_models": {
        "retracted_lbw_rate_01": {**m_rate_lin, "E_val": e_value(m_rate_lin["aOR"], m_rate_lin["ci_lo"])},
        "retracted_lbw_rate_01_adj_infh": {**m_rate_infh, "E_val": e_value(m_rate_infh["aOR"], m_rate_infh["ci_lo"])},
        "retracted_log2_lbw_rate": {**m_rate_log2, "E_val": e_value(m_rate_log2["aOR"], m_rate_log2["ci_lo"])},
        "retracted_mg": {**m_mg_lin, "E_val": e_value(m_mg_lin["aOR"], m_mg_lin["ci_lo"])},
        "retracted_log2_mg": {**m_mg_log2, "E_val": e_value(m_mg_log2["aOR"], m_mg_log2["ci_lo"])},
        "delta_aic_mg_log2_minus_lin": round(m_mg_log2["aic"] - m_mg_lin["aic"], 3),
        "delta_aic_lbw_log2_minus_lin": round(m_rate_log2["aic"] - m_rate_lin["aic"], 3),
        "overlap_weighting": ow_summary,
    },
    "rcs": {
        "n": int(len(rcs_sub)), "events": int(rcs_sub["elev2"].sum()),
        "hist_shown_012_068": int(hist_df["count"].sum()),
        "knots_p10_p50_p90": [round(float(k), 4) for k in knots],
        "p_overall": round(p_overall, 4), "p_nonlin": round(p_nonlin, 4),
        "monotonic_up_to_p90": mono_up_to_p90,
        "peak_prob_x": round(float(rcs_curve.loc[rcs_curve["prob"].idxmax(), "remi_lbw"]), 4),
    },
    "sensitivity_s3a": {k: ({**v, "E_val": e_value(v["aOR"], v["ci_lo"])} if isinstance(v, dict) and "aOR" in v else v) for k, v in sens_s3a.items()},
    "procedure_s3b": proc_s3b,
    "outcomes_tab2": outcomes_tab2,
    "provider_iv": {
        "base": iv_1, "ar_base": ar_1,
        "expanded": iv_3, "ar_expanded": ar_3,
        "resid_mg": iv_res, "ar_resid_mg": ar_res,
        "wls_slope": round(float(_wls_slope), 4),
        "wls_intercept": round(float(_wls_intercept), 4),
        "mean_pref_lbw": round(float(ret_iv["pref_lbw"].mean()), 5),
        "mean_ret_remi_lbw": round(float(ret_iv["remi_lbw_inf"].mean()), 5),
        "bal_p_cluster": bal_p_cluster,
        "q_contrast_p": q_contrast_p,
        "falsification": iv_fal,
        "quartiles": q_rows,
    },
    "pk_retracted_rows": new_pk_rows,
}

with open(f"{OUT_DIR}/infusion_rate_recompute_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print(json.dumps(summary, indent=2))
