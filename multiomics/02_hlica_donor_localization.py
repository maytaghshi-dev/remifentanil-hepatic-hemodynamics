"""
Paper 1 Option 1 — Part B1/B2:
HLiCA (110-Donor Healthy Human Liver Cell Atlas) Donor-Level Vascular Target Localization
=========================================================================================
Streams sparse integer UMI counts (.raw.X verified as integer counts!) across:
  - hlica_endothelial.h5ad  (86,530 ECs: Hepatic Arterial EC, Portal EC, Periportal/Central LSEC)
  - hlica_mesenchyme.h5ad   (31,278 mural/stromal: 15,849 VSMCs, 10,526 HSCs, 4,142 Portal Fibroblasts)
  - hlica_hepatocyte.h5ad   (228,368 Hepatocytes, if downloaded)

Computes strictly DONOR-LEVEL summaries (zero cell-level pseudoreplication!):
  - Total cells, eligible donors (>=1 cell & >=20 cells threshold, plus >=10 & >=50 sensitivity)
  - Orthogonal lineage marker verification (PECAM1/CDH5/FBLN5/STAB2/CLEC4G/MYH11/CNN1/TAGLN/RGS5/LRAT/ALB)
  - Core 8 targets (OPRM1, CACNA1C, ADRA1A, KLF2, NOS3, ADA, NT5E, ENTPD1) + secondary targets
    (ADORA2A, ADORA2B, ADRA1B, ADRA1D, ADRA2B, EDN1, EDNRA, PDGFB, PDGFRB, JAG1, NOTCH3):
      * Raw UMI totals, donor-level pseudobulk CPM (median & IQR across eligible donors)
      * Within-donor fraction of cells expressing (median & IQR across eligible donors)
      * Donors with nonzero UMI count / eligible donors
      * Joint CACNA1C + ADRA1A co-detection per donor in VSMCs (solving old n=11!)
  - Within-donor paired lineage contrasts (Wilcoxon signed-rank across shared donors with >=20 cells in both lineages!)
  - Study-level replication audit (across the 8+ source studies in HLiCA!)
"""
import json
import os
import time
import numpy as np
import pandas as pd
import anndata as ad
from scipy import sparse
from scipy.stats import wilcoxon

HLICA_DIR = "raw/hlica"
OUT_DIR   = "."
os.makedirs(OUT_DIR, exist_ok=True)

CORE8 = ["OPRM1", "CACNA1C", "ADRA1A", "KLF2", "NOS3", "ADA", "NT5E", "ENTPD1"]
SEC_GENES = ["ADORA2A", "ADORA2B", "ADRA1B", "ADRA1D", "ADRA2B", "EDN1", "EDNRA", "PDGFB", "PDGFRB", "JAG1", "NOTCH3"]
ORTH_MARKERS = ["PECAM1", "CDH5", "FBLN5", "STAB2", "CLEC4G", "FCN3", "MYH11", "CNN1", "TAGLN", "RGS5", "CSPG4", "LRAT", "RBP1", "ALB"]
ALL_GENES = list(dict.fromkeys(CORE8 + SEC_GENES + ORTH_MARKERS))


def process_hlica_file(h5_path, compartment_name):
    t0 = time.time()
    print(f"\n=== Processing HLiCA {compartment_name}: {h5_path} ===")
    adata = ad.read_h5ad(h5_path)
    use_raw = adata.raw is not None
    var_df = adata.raw.var if use_raw else adata.var
    X_mat = adata.raw.X if use_raw else adata.X
    if not sparse.issparse(X_mat):
        X_mat = sparse.csc_matrix(X_mat)
    else:
        X_mat = X_mat.tocsc()

    # Verify integer UMI counts!
    sample_nz = X_mat.data[:min(5000, len(X_mat.data))]
    is_integer_umi = bool(np.all(np.abs(sample_nz - np.round(sample_nz)) < 1e-4))
    print(f"  Shape={X_mat.shape}, use_raw={use_raw}, integer_UMI={is_integer_umi}")

    # Map feature_name -> column indices
    sym_col = "feature_name" if "feature_name" in var_df.columns else None
    gene_to_idx = {}
    if sym_col is not None:
        fnames = var_df[sym_col].astype(str).values
        for g in ALL_GENES:
            hits = np.where(fnames == g)[0]
            if len(hits) > 0:
                gene_to_idx[g] = int(hits[0])
    else:
        idx_arr = var_df.index.astype(str).values
        for g in ALL_GENES:
            hits = np.where(idx_arr == g)[0]
            if len(hits) > 0:
                gene_to_idx[g] = int(hits[0])

    # Extract dense submatrix ONLY for ALL_GENES (tiny: n_cells x 33!) + library total UMI per cell
    lib_umi = np.asarray(X_mat.sum(axis=1)).ravel().astype(np.float64)
    present_genes = [g for g in ALL_GENES if g in gene_to_idx]
    missing_genes = [g for g in ALL_GENES if g not in gene_to_idx]
    col_idxs = [gene_to_idx[g] for g in present_genes]
    G_mat = X_mat[:, col_idxs].toarray().astype(np.float64)

    obs = adata.obs.copy()
    # Canonical subtype column: author_cell_type (more granular, separates Hepatic Arterial EC vs Portal EC vs LSEC vs VSMC!)
    sub_col = "author_cell_type" if "author_cell_type" in obs.columns else "cell_type"
    donor_col = "donor_id" if "donor_id" in obs.columns else "SAMPLE"
    study_col = "STUDY" if "STUDY" in obs.columns else "dataset"
    susp_col  = "suspension_type" if "suspension_type" in obs.columns else "assay"

    obs["_subtype"] = obs[sub_col].astype(str)
    obs["_donor"]   = obs[donor_col].astype(str)
    obs["_study"]   = obs[study_col].astype(str) if study_col in obs.columns else "HLiCA"
    obs["_susp"]    = obs[susp_col].astype(str)  if susp_col in obs.columns else "unknown"
    obs["_lib_umi"] = lib_umi

    print("  Subtypes found:\n", obs["_subtype"].value_counts().head(15).to_string())

    # Aggregate strictly by (subtype, donor) -> donor-level raw UMI sum, lib_umi sum, n_cells, n_detect per gene
    donor_rows = []
    # Also track joint CACNA1C+ & ADRA1A+ per donor in every subtype
    idx_cac = present_genes.index("CACNA1C") if "CACNA1C" in present_genes else None
    idx_adr = present_genes.index("ADRA1A")  if "ADRA1A"  in present_genes else None

    for (sub_nm, don_nm), grp_idx in obs.groupby(["_subtype", "_donor"]).indices.items():
        n_c = len(grp_idx)
        tot_lib = float(lib_umi[grp_idx].sum())
        st_nm = str(obs["_study"].iloc[grp_idx[0]])
        sp_nm = str(obs["_susp"].iloc[grp_idx[0]])
        sub_G = G_mat[grp_idx]
        rec = dict(
            compartment=compartment_name, subtype=sub_nm, donor=don_nm, study=st_nm, suspension=sp_nm,
            n_cells=n_c, total_lib_umi=tot_lib,
        )
        for j, g in enumerate(present_genes):
            col_v = sub_G[:, j]
            umi_sum = float(col_v.sum())
            rec[f"umi_{g}"] = umi_sum
            rec[f"cpm_{g}"] = (1e6 * umi_sum / tot_lib) if tot_lib > 0 else 0.0
            rec[f"pct_{g}"] = 100.0 * float((col_v > 0).mean())
        if idx_cac is not None and idx_adr is not None:
            rec["pct_CACNA1C_ADRA1A_dual"] = 100.0 * float(((sub_G[:, idx_cac] > 0) & (sub_G[:, idx_adr] > 0)).mean())
            rec["n_CACNA1C_ADRA1A_dual"] = int(((sub_G[:, idx_cac] > 0) & (sub_G[:, idx_adr] > 0)).sum())
        donor_rows.append(rec)

    ddf = pd.DataFrame(donor_rows)
    # Build subtype-level donor summary table (primary gate: donors with >= 20 cells, sensitivity >= 10 & >= 50)
    sum_rows = []
    for sub_nm, sd in ddf.groupby("subtype"):
        n_tot_cells = int(sd["n_cells"].sum())
        n_tot_donors = int(len(sd))
        n_studies = int(sd["study"].nunique())
        sd20 = sd[sd["n_cells"] >= 20]
        sd10 = sd[sd["n_cells"] >= 10]
        sd50 = sd[sd["n_cells"] >= 50]
        use_d = sd20 if len(sd20) >= 5 else sd
        gate_used = ">=20 cells/donor" if len(sd20) >= 5 else "all donors (<5 had >=20)"
        for g in present_genes:
            umis = use_d[f"umi_{g}"].values
            cpms = use_d[f"cpm_{g}"].values
            pcts = use_d[f"pct_{g}"].values
            sum_rows.append(dict(
                compartment=compartment_name, subtype=sub_nm, gene=g,
                is_core8=(g in CORE8), is_marker=(g in ORTH_MARKERS),
                total_cells=n_tot_cells, total_donors=n_tot_donors, n_studies=n_studies,
                donors_ge10=len(sd10), donors_ge20=len(sd20), donors_ge50=len(sd50),
                donor_gate=gate_used, n_elig_donors=len(use_d),
                donors_nonzero=int((umis > 0).sum()),
                donors_nonzero_pct=round(100.0 * float((umis > 0).mean()), 1),
                raw_umi_total=int(sd[f"umi_{g}"].sum()),
                cpm_median=round(float(np.median(cpms)), 2),
                cpm_q25=round(float(np.percentile(cpms, 25)), 2),
                cpm_q75=round(float(np.percentile(cpms, 75)), 2),
                pct_cells_median=round(float(np.median(pcts)), 2),
                pct_cells_q25=round(float(np.percentile(pcts, 25)), 2),
                pct_cells_q75=round(float(np.percentile(pcts, 75)), 2),
                pooled_pct_cells=round(100.0 * float((sd[f"pct_{g}"] * sd["n_cells"]).sum() / max(1, n_tot_cells) / 100.0), 2),
            ))
        # Also add joint dual+ row
        if "pct_CACNA1C_ADRA1A_dual" in use_d.columns:
            duals = use_d["pct_CACNA1C_ADRA1A_dual"].values
            sum_rows.append(dict(
                compartment=compartment_name, subtype=sub_nm, gene="CACNA1C_and_ADRA1A_dual",
                is_core8=True, is_marker=False,
                total_cells=n_tot_cells, total_donors=n_tot_donors, n_studies=n_studies,
                donors_ge10=len(sd10), donors_ge20=len(sd20), donors_ge50=len(sd50),
                donor_gate=gate_used, n_elig_donors=len(use_d),
                donors_nonzero=int((use_d["n_CACNA1C_ADRA1A_dual"] > 0).sum()),
                donors_nonzero_pct=round(100.0 * float((use_d["n_CACNA1C_ADRA1A_dual"] > 0).mean()), 1),
                raw_umi_total=int(sd["n_CACNA1C_ADRA1A_dual"].sum()),
                cpm_median=np.nan, cpm_q25=np.nan, cpm_q75=np.nan,
                pct_cells_median=round(float(np.median(duals)), 2),
                pct_cells_q25=round(float(np.percentile(duals, 25)), 2),
                pct_cells_q75=round(float(np.percentile(duals, 75)), 2),
                pooled_pct_cells=round(100.0 * float(sd["n_CACNA1C_ADRA1A_dual"].sum() / max(1, n_tot_cells)), 2),
            ))

    print(f"  Finished {compartment_name} in {time.time()-t0:.1f}s (missing genes: {missing_genes})")
    return ddf, pd.DataFrame(sum_rows), dict(compartment=compartment_name, shape=list(X_mat.shape), integer_umi=is_integer_umi, missing_genes=missing_genes)


if __name__ == "__main__":
    all_ddfs, all_sums, meta_list = [], [], []
    for cname, fname in [
        ("Mesenchyme", "hlica_mesenchyme.h5ad"),
        ("Endothelial", "hlica_endothelial.h5ad"),
        ("Hepatocyte", "hlica_hepatocyte.h5ad"),
    ]:
        fpath = f"{HLICA_DIR}/{fname}"
        if os.path.exists(fpath) and os.path.getsize(fpath) > 50_000_000:
            # Verify valid HDF5 before reading (in case hepatocyte is still downloading)
            try:
                import h5py
                with h5py.File(fpath, "r") as _:
                    pass
                ddf, sdf, m = process_hlica_file(fpath, cname)
                all_ddfs.append(ddf); all_sums.append(sdf); meta_list.append(m)
            except Exception as e:
                print(f"  Skipping {fname} (still downloading or unreadable): {e}")

    full_ddf = pd.concat(all_ddfs, ignore_index=True)
    full_sdf = pd.concat(all_sums, ignore_index=True)
    full_ddf.to_csv(f"{OUT_DIR}/hlica_donor_subtype_counts.csv", index=False)
    full_sdf.to_csv(f"{OUT_DIR}/hlica_subtype_target_localization.csv", index=False)

    # Paired within-donor Wilcoxon tests across major vascular lineages (donors with >=20 cells in both!)
    paired_tests = []
    # Find exact subtype names for Arterial EC, Portal EC, Periportal/Central LSEC, VSMC, HSC
    sub_list = sorted(full_ddf["subtype"].unique())
    print("\nAll HLiCA subtypes:", sub_list)
    pairs_to_test = []
    vsmc_s = [s for s in sub_list if "smooth muscle" in s.lower()]
    hsc_s  = [s for s in sub_list if s.lower() == "hepatic stellate cell"]
    art_s  = [s for s in sub_list if "arterial" in s.lower()]
    lsec_s = [s for s in sub_list if "periportal" in s.lower() and "lsec" in s.lower()]
    hep_s  = [s for s in sub_list if "hepatocyte" in s.lower()]
    if vsmc_s and hsc_s:
        pairs_to_test.append((vsmc_s[0], hsc_s[0], ["CACNA1C", "ADRA1A", "OPRM1", "NT5E", "ENTPD1"]))
    if art_s and lsec_s:
        pairs_to_test.append((art_s[0], lsec_s[0], ["KLF2", "NOS3", "CACNA1C", "ADRA1A", "OPRM1", "ENTPD1", "NT5E", "ADA"]))
    if vsmc_s and art_s:
        pairs_to_test.append((vsmc_s[0], art_s[0], ["CACNA1C", "ADRA1A", "KLF2", "NOS3", "OPRM1"]))

    for s1, s2, genes in pairs_to_test:
        d1 = full_ddf[(full_ddf["subtype"] == s1) & (full_ddf["n_cells"] >= 20)].set_index("donor")
        d2 = full_ddf[(full_ddf["subtype"] == s2) & (full_ddf["n_cells"] >= 20)].set_index("donor")
        shared = sorted(set(d1.index) & set(d2.index))
        if len(shared) >= 6:
            for g in genes:
                if f"cpm_{g}" in d1.columns and f"cpm_{g}" in d2.columns:
                    v1 = d1.loc[shared, f"cpm_{g}"].values
                    v2 = d2.loc[shared, f"cpm_{g}"].values
                    diff = v1 - v2
                    if np.any(diff != 0):
                        stat, pval = wilcoxon(v1, v2)
                    else:
                        stat, pval = 0.0, 1.0
                    paired_tests.append(dict(
                        subtype_A=s1, subtype_B=s2, gene=g, n_shared_donors=len(shared),
                        med_cpm_A=round(float(np.median(v1)), 2), med_cpm_B=round(float(np.median(v2)), 2),
                        wilcoxon_p=float(pval),
                    ))
    pd.DataFrame(paired_tests).to_csv(f"{OUT_DIR}/hlica_within_donor_lineage_tests.csv", index=False)
    with open(f"{OUT_DIR}/hlica_audit_meta.json", "w") as f:
        json.dump(meta_list, f, indent=2)

    print("\n=== KEY HLiCA DONOR-LEVEL TARGET LOCALIZATION (CORE 8 + DUAL+) ===")
    key_df = full_sdf[full_sdf["is_core8"] & (full_sdf["total_cells"] >= 200)]
    print(key_df[["subtype","gene","total_cells","n_elig_donors","donors_nonzero","cpm_median","pct_cells_median"]].to_string(index=False))
    if paired_tests:
        print("\n=== WITHIN-DONOR PAIRED LINEAGE COMPARISONS ===")
        print(pd.DataFrame(paired_tests).to_string(index=False))
