#!/usr/bin/env python3
"""Reproducible MOVER EPIC cohort assembly and patient-clustered logistic regression
for intraoperative remifentanil exposure and postoperative aminotransferase > 80 U/L.

Implements UCI MOVER Data Use Agreement open-code sharing without redistributing any
MOVER raw patient data. Point MOVER_EPIC_DIR to your authorized local EPIC_EMR/EMR folder.
"""
import os
import re
import duckdb
import numpy as np
import pandas as pd
import statsmodels.api as sm

EMR_DIR = os.environ.get("MOVER_EPIC_DIR", "./data/mover/epic/EPIC_EMR/EMR")
MED_FILE = os.environ.get("MOVER_ANESTHESIA_MEDS", f"{EMR_DIR}/anesthesia_meds.csv.gz")


def parse_height_cm(val):
    if pd.isna(val):
        return np.nan
    m = re.match(r"^\s*(\d+)\s*'\s*(\d+(?:\.\d+)?)", str(val))
    return (int(m.group(1)) * 12 + float(m.group(2))) * 2.54 if m else np.nan


def classify_proc(name):
    s = str(name).upper()
    if any(k in s for k in ["HEPAT", "LIVER", "PANCREA", "WHIPPLE", "BILIARY", "BILE DUCT", "TRANSPLANT"]) and "CHOLECYST" not in s:
        return "HPB_Excl"
    if any(k in s for k in ["CARDIAC", "CABG", "CORONARY", "VALVE", "AORTIC", "HEART", "CPB", "STERNOTOMY"]):
        return "Cardiac_Excl"
    if any(k in s for k in ["SLEEVE", "GASTRIC BYPASS", "BARIATRIC", "DUODENAL SWITCH"]):
        return "Bariatric"
    if any(k in s for k in ["HIATAL", "NISSEN", "FUNDOPLICATION"]):
        return "LapHiatal"
    if "CHOLECYSTECTOMY" in s:
        return "LapChole"
    if "GASTRECTOMY" in s:
        return "Gastrectomy"
    return "Other"


def build_and_run_mover():
    pi = pd.read_csv(f"{EMR_DIR}/patient_information.csv", low_memory=False).drop_duplicates("LOG_ID").copy()
    pi["ht_cm"] = pi["HEIGHT"].map(parse_height_cm)
    pi["wt_kg"] = pd.to_numeric(pi["WEIGHT"], errors="coerce") / 35.27396195
    pi.loc[(pi["wt_kg"] < 25) | (pi["wt_kg"] > 350), "wt_kg"] = np.nan
    pi.loc[(pi["ht_cm"] < 120) | (pi["ht_cm"] > 230), "ht_cm"] = np.nan
    pi["bmi"] = pi["wt_kg"] / ((pi["ht_cm"] / 100.0) ** 2)
    pi.loc[(pi["bmi"] < 12) | (pi["bmi"] > 90), "bmi"] = np.nan

    for c in ["IN_OR_DTTM", "OUT_OR_DTTM", "AN_START_DATETIME", "AN_STOP_DATETIME", "SURGERY_DATE"]:
        pi[c + "_ts"] = pd.to_datetime(pi[c], format="mixed", errors="coerce")
    pi["t0"] = pi["IN_OR_DTTM_ts"].fillna(pi["AN_START_DATETIME_ts"]).fillna(pi["SURGERY_DATE_ts"])
    pi["t1"] = pi["OUT_OR_DTTM_ts"].fillna(pi["AN_STOP_DATETIME_ts"])
    pi["surg_h"] = (pi["t1"] - pi["t0"]).dt.total_seconds() / 3600.0
    pi.loc[(pi["surg_h"] <= 0.05) | (pi["surg_h"] > 24), "surg_h"] = np.nan
    pi["age"] = pd.to_numeric(pi["BIRTH_DATE"], errors="coerce")
    pi["male"] = (pi["SEX"].astype(str).str.lower() == "male").astype(int)
    pi["asa"] = pd.to_numeric(pi["ASA_RATING_C"], errors="coerce")
    pi["surg_grp"] = pi["PRIMARY_PROCEDURE_NM"].map(classify_proc)
    pi["is_ga"] = (pi["PRIMARY_ANES_TYPE_NM"].astype(str) == "General").astype(int)
    pi = pi[["LOG_ID", "MRN", "t0", "t1", "surg_h", "age", "male", "wt_kg", "bmi", "asa", "surg_grp", "is_ga"]].dropna(subset=["t0"])

    con = duckdb.connect()
    con.register("pi_tbl", pi)
    labs = con.execute(f"""
        WITH raw_l AS (
            SELECT l.LOG_ID,
                   CASE WHEN l."Lab Code"='1742-6' THEN 'alt' WHEN l."Lab Code"='1920-8' THEN 'ast' END AS analyte,
                   TRY_CAST(l."Observation Value" AS DOUBLE) AS val,
                   TRY_CAST(l."Collection Datetime" AS TIMESTAMP) AS col_ts, p.t0, p.t1
            FROM read_csv_auto('{EMR_DIR}/patient_labs.csv', all_varchar=true) l
            JOIN pi_tbl p ON l.LOG_ID = p.LOG_ID
            WHERE l."Lab Code" IN ('1742-6','1920-8')
        ), valid_l AS (
            SELECT *, EPOCH(col_ts - t0)/3600.0 AS hs, EPOCH(col_ts - COALESCE(t1,t0))/3600.0 AS he
            FROM raw_l WHERE val > 0 AND val < 50000 AND col_ts IS NOT NULL
        )
        SELECT LOG_ID,
               ARG_MAX(val, hs) FILTER (WHERE analyte='alt' AND hs BETWEEN -720 AND 1) AS alt_pre,
               ARG_MAX(val, hs) FILTER (WHERE analyte='ast' AND hs BETWEEN -720 AND 1) AS ast_pre,
               MAX(val) FILTER (WHERE analyte='alt' AND he BETWEEN 0 AND 72) AS alt_post72,
               MAX(val) FILTER (WHERE analyte='ast' AND he BETWEEN 0 AND 72) AS ast_post72
        FROM valid_l GROUP BY LOG_ID
    """).df()

    meds = con.execute(f"""
        SELECT m.LOG_ID,
               MAX(CASE WHEN LOWER(COALESCE(MEDICATION_NM,'')||' '||COALESCE(DISPLAY_NAME,'')) LIKE '%remifentanil%'
                        AND (ENC_TYPE_NM='Anesthesia' OR EPOCH(TRY_CAST(MED_ACTION_TIME AS TIMESTAMP)-p.t0)/3600.0 BETWEEN -1 AND 12) THEN 1 ELSE 0 END) AS any_remi,
               AVG(TRY_CAST(ADMIN_SIG AS DOUBLE)) FILTER (
                   WHERE LOWER(COALESCE(MEDICATION_NM,'')||' '||COALESCE(DISPLAY_NAME,'')) LIKE '%remifentanil%'
                     AND LOWER(COALESCE(DOSE_UNIT_NM,'')) LIKE '%mcg/kg/min%'
                     AND TRY_CAST(ADMIN_SIG AS DOUBLE) BETWEEN 0.005 AND 2.0
               ) AS remi_mean_rate_tbw
        FROM read_csv_auto('{MED_FILE}', all_varchar=true, ignore_errors=true) m
        JOIN pi_tbl p ON m.LOG_ID = p.LOG_ID
        GROUP BY m.LOG_ID
    """).df()

    df = pi.merge(labs, on="LOG_ID", how="left").merge(meds, on="LOG_ID", how="left")
    df["lbw"] = np.where(df["male"] == 1, (9270.0 * df["wt_kg"]) / (6680.0 + 216.0 * df["bmi"]),
                         (9270.0 * df["wt_kg"]) / (8780.0 + 244.0 * df["bmi"]))
    df["remi_rate_lbw"] = df["remi_mean_rate_tbw"] * (df["wt_kg"] / df["lbw"])
    df["lft_gt80"] = (df[["alt_post72", "ast_post72"]].max(axis=1) > 80).astype(float)

    sub = df[(df["is_ga"] == 1) & (~df["surg_grp"].isin(["HPB_Excl", "Cardiac_Excl"]))
             & df["alt_pre"].notna() & df["alt_post72"].notna()
             & (df["any_remi"] == 1) & df["remi_rate_lbw"].notna() & (df["remi_rate_lbw"] < 2.0)].copy()
    sub["remi_lbw_01"] = sub["remi_rate_lbw"] / 0.1
    sub["ln_alt_pre"] = np.log1p(sub["alt_pre"])
    sub = sub.dropna(subset=["lft_gt80", "remi_lbw_01", "ln_alt_pre", "surg_h", "bmi", "age", "male", "asa", "MRN"])

    X = sm.add_constant(sub[["remi_lbw_01", "ln_alt_pre", "surg_h", "bmi", "age", "male", "asa"]])
    fit = sm.Logit(sub["lft_gt80"], X).fit(disp=False, cov_type="cluster", cov_kwds={"groups": sub["MRN"]})
    b, se = fit.params["remi_lbw_01"], fit.bse["remi_lbw_01"]
    print(f"MOVER EPIC (+0.1 mcg/kg_LBW/min, n={len(sub)}, patients={sub['MRN'].nunique()}): "
          f"aOR={np.exp(b):.3f} ({np.exp(b - 1.96 * se):.3f}-{np.exp(b + 1.96 * se):.3f}), P={fit.pvalues['remi_lbw_01']:.4f}")


if __name__ == "__main__":
    build_and_run_mover()
