#!/usr/bin/env python3
"""Frozen physiological anchors for the Option 1 hepatic-artery CFD scenarios.

Every literature value below was transcribed by hand from the full text (or, where
stated, the PubMed abstract) of the cited paper. Nothing is fitted. The script only
(1) tabulates the transcribed values, (2) converts a fractional resistance drop d to
the arteriolar diameter change implied by Poiseuille's law (R ~ D^-4), and
(3) converts a published retraction force to a contact pressure P = F / A.

Outputs are written next to this script (or to --out).
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

MMHG_PA = 133.322  # 1 mmHg in Pa


def md(df):
    cols = list(df.columns)
    out = ['| ' + ' | '.join(cols) + ' |', '|' + '|'.join(['---'] * len(cols)) + '|']
    for _, r in df.iterrows():
        out.append('| ' + ' | '.join('' if (isinstance(v, float) and v != v) else str(v) for v in r.values) + ' |')
    return '\n'.join(out)


def blank_a_table():
    rows = []

    def add(src, pmid, system, condition, metric, value, spread, note):
        rows.append(dict(source=src, pmid=pmid, system=system, condition=condition,
                         metric=metric, value=value, spread=spread, note=note))

    # Hu 2008 - human mesenteric arteriolar smooth muscle, whole-cell patch clamp
    for conc_nm, ng, mean, sd, p in [(1.21, 0.5, -19.87, 4.20, 0.04),
                                     (4.84, 2.0, -30.81, 4.86, 0.002),
                                     (19.4, 8.0, -47.37, 6.10, 0.001)]:
        add("Hu 2008 Can J Anaesth 55:238", 18378969,
            "human mesenteric arteriole smooth muscle cell (outer diameter <1 mm)",
            f"remifentanil {conc_nm} nM (~{ng} ng/mL whole blood)",
            "peak L-type Ba2+ current change, %", mean, sd, f"p={p}; n=5-6; full text")
    add("Hu 2008 Can J Anaesth 55:238", 18378969, "human mesenteric arteriole smooth muscle cell",
        "concentration-response fit", "IC50, nM", 38.90, 3.96, "full text; maximal block plateau at 77.4 nM")

    # Unlugenc 2007 - human umbilical artery rings; values read from Fig. 1A (PE-contracted)
    # Figure-read values are approximate (+-3 percentage points). Stored as ranges.
    for conc, den_lo, den_hi, int_lo, int_hi in [("1 nM", 25, 30, 44, 51), ("10 nM", 33, 38, 49, 57)]:
        add("Unlugenc 2007 Acta Anaesthesiol Scand 51:244", 17181535,
            "isolated human umbilical artery rings (no sympathetic tone)",
            f"remifentanil {conc}, endothelium-denuded", "relaxation, % (read from Fig. 1)",
            (den_lo + den_hi) / 2, (den_hi - den_lo) / 2, f"range {den_lo}-{den_hi}%; figure-read, approximate")
        add("Unlugenc 2007 Acta Anaesthesiol Scand 51:244", 17181535,
            "isolated human umbilical artery rings (no sympathetic tone)",
            f"remifentanil {conc}, endothelium-intact", "relaxation, % (read from Fig. 1)",
            (int_lo + int_hi) / 2, (int_hi - int_lo) / 2,
            f"range {int_lo}-{int_hi}%; intact > denuded, p<0.001; figure-read, approximate")

    # Noseir 2003 - human forearm blood flow
    add("Noseir 2003 Anesth Analg 96:1645", 12760989, "human forearm, brachial artery infusion (n=11)",
        "remifentanil 1-100 ug/h, MAP unchanged", "forearm blood flow, mL/min/100 mL",
        4.3, np.nan, "from 3.5 at baseline; p=0.006 vs control arm; full text")
    add("Noseir 2003 Anesth Analg 96:1645", 12760989, "human forearm, brachial artery infusion",
        "derived resistance drop at constant MAP", "d = 1 - Q0/Q1, %",
        round((1 - 3.5 / 4.3) * 100, 2), np.nan, "R = dP/Q with dP unchanged")

    # Ouattara 2004 Table 3 - human total artificial heart, cardiac output locked
    ouat = [  # dose, SVR %, SD, MAP %, SD
        (0.10, 96, 9, 95, 7), (0.25, 89, 8, 88, 6), (0.50, 80, 7, 82, 7),
        (0.75, 77, 8, 79, 7), (1.00, 74, 10, 77, 9)]
    for dose, svr, sd, mapv, msd in ouat:
        add("Ouattara 2004 Anesthesiology 100:602 (Table 3)", 15108975,
            "human total artificial heart (n=9), left CI 99-100% of baseline",
            f"remifentanil {dose:.2f} ug/kg/min", "SVR, % of baseline", svr, sd,
            f"d = {100 - svr}%; MAP {mapv}+-{msd}% of baseline; significant from 0.25")
    add("Ouattara 2004 Anesthesiology 100:602", 15108975,
        "human total artificial heart, subgroup without norepinephrine (n=7)",
        "remifentanil 1.00 ug/kg/min", "SVR, % of baseline", 71, 9, "d = 29%; P<0.05; text")
    add("Ouattara 2004 Anesthesiology 100:602 (Table 4)", 15108975,
        "human total artificial heart (n=6), pulmonary circulation",
        "remifentanil 0.10-1.00 ug/kg/min", "PVR, % of baseline", np.nan, np.nan,
        "94-105% at all doses, not significant (selective systemic arterial effect)")
    return pd.DataFrame(rows)


def poiseuille_table():
    ds = [0.04, 0.10, 0.11, 1 - 3.5 / 4.3, 0.20, 0.23, 0.26, 0.29, 0.30]
    labels = ["Ouattara 0.10 ug/kg/min", "sweep lower bound", "Ouattara 0.25 ug/kg/min",
              "Noseir forearm (derived)", "Ouattara 0.50 / primary scenario",
              "Ouattara 0.75", "Ouattara 1.00", "Ouattara 1.00 no-NE subgroup", "sweep upper bound"]
    rows = []
    for d, lab in zip(ds, labels):
        ratio = (1 - d) ** (-0.25)  # R ~ D^-4  ->  D/D0 = (R/R0)^(-1/4)
        rows.append(dict(label=lab, resistance_drop_d_pct=round(100 * d, 2),
                         resistance_ratio=round(1 - d, 4),
                         diameter_ratio=round(ratio, 5),
                         diameter_increase_pct=round(100 * (ratio - 1), 2)))
    return pd.DataFrame(rows)


def blank_b_table():
    rows = []

    def add(src, pmid, species, pressure, metric, value, spread, note):
        rows.append(dict(source=src, pmid=pmid, species_setting=species, pressure_mmHg=pressure,
                         metric=metric, value_pct_of_baseline=value, spread=spread, note=note))

    # Diebel 1992 Table 2 (healthy swine; MAP held at baseline with crystalloid)
    diebel = {10: [(60.9, 16.7), (72.6, 23.9), (80.8, 12.6)],
              20: [(45.4, 22.7), (65.5, 19.5), (71.1, 15.8)],
              30: [(33.3, 19.0), (54.9, 21.8), (60.3, 15.9)],
              40: [(30.1, 17.0), (47.8, 20.8), (48.4, 8.4)]}
    for p, vals in diebel.items():
        for name, (v, sd) in zip(["HABF", "PVBF", "HMCBF"], vals):
            add("Diebel 1992 J Trauma 33:279 (Table 2)", 1507294,
                "anesthetized swine, n=5, no steatosis, MAP maintained",
                p, name, v, sd, "mean+-SD; intra-abdominal pressure raised with intraperitoneal fluid")
    # Jakimowicz 1998 (abstract numbers, human duplex Doppler)
    add("Jakimowicz 1998 Surg Endosc", 9479726, "human laparoscopic cholecystectomy, duplex Doppler", 7,
        "portal venous flow", round(568 / 990 * 100, 1), 81, "990+-100 -> 568+-81 mL/min (-37%); abstract")
    add("Jakimowicz 1998 Surg Endosc", 9479726, "human laparoscopic cholecystectomy, duplex Doppler", 14,
        "portal venous flow", round(440 / 990 * 100, 1), 56, "990+-100 -> 440+-56 mL/min (-53%); abstract")
    # Schilling 1997 (abstract numbers, human laser Doppler)
    add("Schilling 1997 J Am Coll Surg", 9100683, "human laparoscopy, laser Doppler, n=18", 15,
        "liver microcirculatory flow change 10->15 mmHg", 61.0, np.nan,
        "-39% relative to 10 mmHg; flow falls with operative time r=0.88; abstract only (full text not yet received)")
    return pd.DataFrame(rows)


def retractor_pressure_table(force_n=4.85, force_sd=0.63):
    scenarios = [("rigid Nathanson narrow blade", 8), ("rigid Nathanson narrow blade", 10),
                 ("rigid Nathanson narrow blade", 12), ("silicone disk added", 25),
                 ("silicone disk added", 30), ("silicone disk added", 35)]
    rows = []
    for label, area_cm2 in scenarios:
        a_m2 = area_cm2 * 1e-4
        p_mm = force_n / a_m2 / MMHG_PA
        lo = (force_n - force_sd) / a_m2 / MMHG_PA
        hi = (force_n + force_sd) / a_m2 / MMHG_PA
        if p_mm >= 40:
            regime = "Diebel 40 mmHg row"
        elif p_mm >= 25:
            regime = "between Diebel 30 and 40 mmHg rows"
        elif p_mm >= 15:
            regime = "between Diebel 20 and 30 mmHg rows"
        else:
            regime = "near Diebel 10 mmHg row"
        rows.append(dict(device=label, contact_area_cm2=area_cm2, force_N=force_n,
                         pressure_pa=round(force_n / a_m2, 1),
                         pressure_mmHg=round(p_mm, 1),
                         pressure_mmHg_force_minus_1sd=round(lo, 1),
                         pressure_mmHg_force_plus_1sd=round(hi, 1),
                         nearest_diebel_regime=regime))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.dirname(os.path.abspath(__file__)))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    A = blank_a_table()
    P = poiseuille_table()
    B = blank_b_table()
    R = retractor_pressure_table()

    A.to_csv(os.path.join(a.out, "anchor_blankA_human_vascular.csv"), index=False)
    P.to_csv(os.path.join(a.out, "anchor_poiseuille_caliber.csv"), index=False)
    B.to_csv(os.path.join(a.out, "anchor_blankB_surgical_compression.csv"), index=False)
    R.to_csv(os.path.join(a.out, "anchor_retractor_contact_pressure.csv"), index=False)

    # internal consistency checks against hand-computed values
    chk = P.set_index("resistance_drop_d_pct")["diameter_increase_pct"]
    assert abs(chk[20.0] - 5.74) < 0.01, chk[20.0]
    assert abs(chk[30.0] - 9.33) < 0.01, chk[30.0]  # 0.7**-0.25 = 1.0933
    r12 = R[(R.contact_area_cm2 == 12) & (R.device.str.startswith("rigid"))].iloc[0]
    assert abs(r12.pressure_mmHg - 30.3) < 0.1, r12.pressure_mmHg
    assert abs((1 - 3.5 / 4.3) * 100 - 18.60) < 0.01

    summary = dict(
        n_blankA_rows=len(A), n_blankB_rows=len(B),
        poiseuille_d20_diameter_increase_pct=float(chk[20.0]),
        poiseuille_d10_to_d30_diameter_increase_pct=[float(chk[10.0]), float(chk[30.0])],
        noseir_forearm_resistance_drop_pct=round((1 - 3.5 / 4.3) * 100, 2),
        ouattara_svr_drop_pct={"0.25": 11, "0.50": 20, "0.75": 23, "1.00": 26, "1.00_noNE_subgroup": 29},
        retractor_force_N=[4.85, 0.63],
        rigid_blade_pressure_mmHg_8_10_12cm2=[float(x) for x in
                                              R[R.device.str.startswith("rigid")].pressure_mmHg],
        silicone_disk_pressure_mmHg_25_30_35cm2=[float(x) for x in
                                                 R[R.device.str.startswith("silicone")].pressure_mmHg],
        caveats=[
            "contact areas are illustrative assumptions, not measured; only the force is published",
            "the 4.85 N force is from an ex vivo porcine gallbladder-exposure test of polymer films (Aldeghaither 2016), used here only as an order-of-magnitude load",
            "Diebel 1992 is porcine with intra-abdominal (not point) pressure",
            "Unlugenc 2007 relaxation values are read from a figure and approximate",
            "Schilling 1997 values are from the abstract; full text pending",
            "no ex vivo human hepatic-artery myography exists for remifentanil",
        ],
    )
    with open(os.path.join(a.out, "anchor_physiology_summary.json"), "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    with open(os.path.join(a.out, "TABLE_S_PHYSIOLOGY_ANCHORS.md"), "w") as f:
        f.write("# Table S. Published physiological anchors for the Option 1 scenario parameters\n\n")
        f.write("## A. Remifentanil and resistance-vessel tone (human data)\n\n")
        f.write(md(A) + "\n\n")
        f.write("## A2. Poiseuille conversion (R ~ D^-4)\n\n")
        f.write(md(P) + "\n\n")
        f.write("## B. Intra-abdominal pressure and hepatic flow\n\n")
        f.write(md(B) + "\n\n")
        f.write("## B2. Retractor contact pressure, P = F / A (F = 4.85 +- 0.63 N)\n\n")
        f.write(md(R) + "\n\n")
        f.write("Caveats: " + "; ".join(summary["caveats"]) + ".\n")

    print(P.to_string(index=False))
    print()
    print(R.to_string(index=False))
    print("\nchecks passed; wrote outputs to", a.out)


if __name__ == "__main__":
    main()
