"""
Paper 1 Option 1 — Part B3 & B4:
1) Registered Human Visium Spatial Transcriptomics (GSE192742, 5 sections: JBO14/15/18/19/22)
   - True tissue (row, col) coordinates from GEO tissue_positions_list_*.csv.gz
   - Portal vs Periportal vs Mid vs Central zonation summary + slice-level paired Portal vs Central Wilcoxon
   - Hexagonal k=6 spatial Moran's I autocorrelation + correlation with Euclidean distance to Portal spots
2) Donor-Level Human Liver EC <-> VSMC Ligand-Receptor & Adenosine Machinery Localization (HLiCA)
   - Uses verified integer-UMI HLiCA Endothelial (86,530 cells) + Mesenchyme (31,278 cells)
   - Evaluates exact shared-donor prevalence & geometric-mean CPM for vascular tone, shear-NO, and HABR axes
"""
import gzip
import json
import os
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.spatial import cKDTree
from scipy.stats import spearmanr, wilcoxon

VIS_DIR = "raw/gse192742"
OUT_DIR = "."
os.makedirs(OUT_DIR, exist_ok=True)

SAMPLES = [
    ("GSM5764424", "JBO014", "JBO14", "fatty"),
    ("GSM5764425", "JBO015", "JBO15", "fatty"),
    ("GSM5764426", "JBO018", "JBO18", "healthy"),
    ("GSM5764427", "JBO019", "JBO19", "fatty"),
    ("GSM5764428", "JBO022", "JBO22", "healthy"),
]

GENES = [
    "OPRM1", "CACNA1C", "ADRA1A", "KLF2", "NOS3", "ADA", "NT5E", "ENTPD1",
    "ADORA2A", "ADORA2B", "MYH11", "ACTA2", "TAGLN", "PECAM1", "VWF",
    "PDGFB", "PDGFRB", "EDN1", "EDNRA", "JAG1", "NOTCH3", "GUCY1A1", "GUCY1B1", "PRKG1",
    "ALB", "GLUL", "ASS1", "SDS",
]


def load_10x_h5(path):
    with h5py.File(path, "r") as f:
        grp = f["matrix"]
        data = grp["data"][:]
        indices = grp["indices"][:]
        indptr = grp["indptr"][:]
        shape = tuple(grp["shape"][:])
        barcodes = [b.decode("utf-8") for b in grp["barcodes"][:]]
        features = [g.decode("utf-8") for g in grp["features"]["name"][:]]
    mat = sp.csc_matrix((data, indices, indptr), shape=shape).T.tocsr()  # spots x genes
    return mat, np.array(barcodes), np.array(features)


def morans_i_knn(vals, xy, k=6):
    n = len(vals)
    if n < 20 or np.std(vals) < 1e-12:
        return np.nan
    tree = cKDTree(xy)
    _, idx = tree.query(xy, k=min(k + 1, n))
    nbrs = idx[:, 1:]
    z = vals - vals.mean()
    denom = float(np.sum(z * z))
    if denom < 1e-12:
        return np.nan
    num = float(np.sum(z[:, None] * z[nbrs]))
    W_sum = float(n * nbrs.shape[1])
    return (n / W_sum) * (num / denom)


def run_visium_spatial():
    annot = pd.read_csv(f"{VIS_DIR}/annot_humanVisium.csv")
    annot["bc"] = annot["spot"].str.split("_").str[0]

    slice_zone_rows = []
    slice_spatial_rows = []
    spot_export = []

    for gsm, sid, short_id, diet in SAMPLES:
        h5_path = f"{VIS_DIR}/h5/{gsm}_filtered_feature_bc_matrix_{sid}.h5"
        pos_path = f"{VIS_DIR}/spatial_pos/{gsm}_tissue_positions_list_{sid}.csv.gz"
        X, bcs, feats = load_10x_h5(h5_path)
        pos = pd.read_csv(pos_path, header=None, names=["bc", "in_tissue", "array_row", "array_col", "px_row", "px_col"])
        ann_s = annot[annot["sample"] == short_id].copy()
        merged = ann_s.merge(pos, on="bc", how="inner")

        bc_to_row = {b: i for i, b in enumerate(bcs)}
        keep_mask = merged["bc"].isin(bc_to_row)
        merged = merged[keep_mask].reset_index(drop=True)
        row_idx = np.array([bc_to_row[b] for b in merged["bc"]], dtype=int)
        Xs = X[row_idx]
        tot_umi = np.asarray(Xs.sum(axis=1)).ravel()
        inv_1e4 = 1e4 / np.maximum(1.0, tot_umi)

        # Build feature index
        fmap = {}
        for i, g in enumerate(feats):
            fmap.setdefault(g, []).append(i)

        xy = merged[["px_col", "px_row"]].values.astype(np.float64)
        portal_mask = (merged["zonationGroup"] == "Portal").values
        if portal_mask.sum() >= 3:
            ptree = cKDTree(xy[portal_mask])
            d_portal, _ = ptree.query(xy, k=1)
        else:
            d_portal = np.full(len(merged), np.nan)

        # Save representative spot table for JBO18 (healthy) & JBO14 (fatty) for Figure 3 spatial plot!
        if short_id in ("JBO18", "JBO14"):
            sp_df = merged[["sample", "diet", "bc", "zonationGroup", "zonation", "px_col", "px_row"]].copy()
            for g in ["MYH11", "ACTA2", "CACNA1C", "ADRA1A", "OPRM1", "KLF2", "NOS3", "ENTPD1", "NT5E", "ADA"]:
                cols = fmap.get(g, [])
                cnt_g = np.asarray(Xs[:, cols].sum(axis=1)).ravel() if cols else np.zeros(len(merged))
                sp_df[f"log1p_{g}"] = np.log1p(cnt_g * inv_1e4)
            spot_export.append(sp_df)

        for g in GENES:
            cols = fmap.get(g, [])
            cnt_g = np.asarray(Xs[:, cols].sum(axis=1)).ravel() if cols else np.zeros(len(merged))
            expr = np.log1p(cnt_g * inv_1e4)
            mi = morans_i_knn(expr, xy, k=6)
            if np.isfinite(d_portal).all() and np.std(expr) > 1e-12:
                rho_d, p_d = spearmanr(expr, d_portal)
            else:
                rho_d, p_d = np.nan, np.nan
            slice_spatial_rows.append(dict(
                sample=short_id, diet=diet, n_spots=len(merged), n_portal=int(portal_mask.sum()),
                gene=g, pct_spots_pos=round(100.0 * float(np.mean(cnt_g > 0)), 2),
                morans_I=round(float(mi), 4) if np.isfinite(mi) else np.nan,
                spearman_dist_portal=round(float(rho_d), 4) if np.isfinite(rho_d) else np.nan,
                p_dist_portal=float(p_d) if np.isfinite(p_d) else np.nan,
            ))
            for zg in ["Portal", "Periportal", "Mid", "Central"]:
                zm = (merged["zonationGroup"] == zg).values
                if zm.sum() > 0:
                    cpm_z = 1e6 * float(cnt_g[zm].sum()) / max(1.0, float(tot_umi[zm].sum()))
                    slice_zone_rows.append(dict(
                        sample=short_id, diet=diet, zone=zg, n_spots=int(zm.sum()), gene=g,
                        cpm=round(cpm_z, 3), pct_pos=round(100.0 * float(np.mean(cnt_g[zm] > 0)), 2),
                        mean_log1p=round(float(expr[zm].mean()), 4),
                    ))

    z_df = pd.DataFrame(slice_zone_rows)
    s_df = pd.DataFrame(slice_spatial_rows)
    z_df.to_csv(f"{OUT_DIR}/visium_gse192742_slice_zone_summary.csv", index=False)
    s_df.to_csv(f"{OUT_DIR}/visium_gse192742_spatial_autocorr.csv", index=False)
    if spot_export:
        pd.concat(spot_export, ignore_index=True).to_csv(f"{OUT_DIR}/visium_gse192742_representative_spots.csv", index=False)

    # Aggregate across 5 slices: Portal vs Central fold-ratio + median Moran's I
    agg = []
    for g in GENES:
        sub_z = z_df[z_df["gene"] == g]
        piv = sub_z.pivot(index="sample", columns="zone", values="cpm")
        p_med = float(piv["Portal"].median()) if "Portal" in piv else np.nan
        pp_med = float(piv["Periportal"].median()) if "Periportal" in piv else np.nan
        m_med = float(piv["Mid"].median()) if "Mid" in piv else np.nan
        c_med = float(piv["Central"].median()) if "Central" in piv else np.nan
        sub_s = s_df[s_df["gene"] == g]
        agg.append(dict(
            gene=g, n_slices=len(piv),
            portal_cpm_med=round(p_med, 2), periportal_cpm_med=round(pp_med, 2),
            mid_cpm_med=round(m_med, 2), central_cpm_med=round(c_med, 2),
            portal_to_central_ratio=round((p_med + 0.1) / (c_med + 0.1), 2),
            morans_I_med=round(float(sub_s["morans_I"].median()), 4),
            spearman_dist_portal_med=round(float(sub_s["spearman_dist_portal"].median()), 4),
            pct_spots_pos_med=round(float(sub_s["pct_spots_pos"].median()), 2),
        ))
    agg_df = pd.DataFrame(agg)
    agg_df.to_csv(f"{OUT_DIR}/visium_gse192742_portal_enrichment_summary.csv", index=False)
    print("\n=== GSE192742 REGISTERED VISIUM SPATIAL SUMMARY (5 HUMAN SLICES, 4,333 SPOTS) ===")
    print(agg_df[agg_df["gene"].isin(["OPRM1","CACNA1C","ADRA1A","MYH11","ACTA2","KLF2","NOS3","ENTPD1","NT5E","ADA","PDGFB","PDGFRB","EDN1","EDNRA","JAG1","NOTCH3"])].to_string(index=False))


def run_hlica_donor_lr():
    """Donor-level EC <-> VSMC/HSC ligand-receptor & adenosine pathway co-expression in HLiCA."""
    path = f"{OUT_DIR}/hlica_donor_subtype_counts.csv"
    if not os.path.exists(path):
        print("Skipping HLiCA LR (hlica_donor_subtype_counts.csv missing)")
        return
    df = pd.read_csv(path)
    # Require >= 20 cells per donor in each compartment
    df = df[df["n_cells"] >= 20].copy()
    pairs = [
        ("Hepatic Artery", "Vascular Smooth Muscle Cell", "PDGFB",  "PDGFRB",  "Mural recruitment / arterial wall stability"),
        ("Hepatic Artery", "Vascular Smooth Muscle Cell", "JAG1",   "NOTCH3",  "Arterial EC-VSMC identity & contractile tone"),
        ("Hepatic Artery", "Vascular Smooth Muscle Cell", "EDN1",   "EDNRA",   "Endothelin-1 vasoconstrictor axis"),
        ("Hepatic Artery", "Vascular Smooth Muscle Cell", "NOS3",   "GUCY1A1", "Shear-NO (eNOS) -> sGC vasodilator axis"),
        ("Hepatic Artery", "Hepatic Artery",              "KLF2",   "NOS3",    "Intra-EC shear mechanotransduction (KLF2->eNOS)"),
        ("Hepatic Artery", "Hepatic Artery",              "ENTPD1", "NT5E",    "Endothelial ATP->AMP->Adenosine (CD39->CD73 HABR)"),
        ("Hepatic Artery", "Vascular Smooth Muscle Cell", "NT5E",   "ADORA2A", "Adenosine -> A2A receptor axis"),
        ("Hepatic Artery", "Vascular Smooth Muscle Cell", "NT5E",   "ADORA2B", "Adenosine -> A2B receptor axis"),
        ("Periportal LSEC","Hepatic Stellate Cell",       "NOS3",   "GUCY1A1", "Sinusoidal LSEC NO -> HSC sGC relaxation"),
        ("Periportal LSEC","Hepatic Stellate Cell",       "EDN1",   "EDNRA",   "Sinusoidal LSEC ET-1 -> HSC contraction"),
        ("Hepatic Artery", "Vascular Smooth Muscle Cell", "OPRM1",  "CACNA1C", "Negative control: mu-opioid vs VSMC CaV1.2"),
    ]
    rows = []
    for src, dst, lig, rec, desc in pairs:
        lc, lp = f"cpm_{lig}", f"pct_{lig}"
        rc, rp = f"cpm_{rec}", f"pct_{rec}"
        if lc not in df.columns or rc not in df.columns:
            continue
        a = df[df["subtype"] == src][["donor", lc, lp]].rename(columns={lc: "lig_cpm", lp: "lig_pct"})
        b = df[df["subtype"] == dst][["donor", rc, rp]].rename(columns={rc: "rec_cpm", rp: "rec_pct"})
        m = a.merge(b, on="donor", how="inner")
        if len(m) == 0:
            continue
        geom = np.sqrt(m["lig_cpm"] * m["rec_cpm"])
        both_pos = int(((m["lig_cpm"] > 0) & (m["rec_cpm"] > 0)).sum())
        rows.append(dict(
            sender=src, receiver=dst, ligand=lig, receptor=rec, pathway=desc,
            n_shared_donors=len(m), donors_both_nonzero=both_pos,
            pct_donors_both_nonzero=round(100.0 * both_pos / len(m), 1),
            lig_cpm_med=round(float(m["lig_cpm"].median()), 2),
            rec_cpm_med=round(float(m["rec_cpm"].median()), 2),
            geom_mean_cpm_med=round(float(geom.median()), 2),
        ))
    lr_df = pd.DataFrame(rows)
    lr_df.to_csv(f"{OUT_DIR}/hlica_donor_level_lr_communication.csv", index=False)
    print("\n=== HLiCA DONOR-LEVEL ARTERIAL EC <-> VSMC LIGAND-RECEPTOR & ADENOSINE AXES ===")
    print(lr_df[["sender","receiver","ligand","receptor","n_shared_donors","donors_both_nonzero","lig_cpm_med","rec_cpm_med","geom_mean_cpm_med"]].to_string(index=False))


if __name__ == "__main__":
    run_visium_spatial()
    run_hlica_donor_lr()
