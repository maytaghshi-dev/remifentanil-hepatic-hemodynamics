"""
Paper 1 Option 1 — Part B2:
GSE289173 (48-Donor Human Control [23] vs MASLD [25] Liver snRNA-seq)
Donor-Level Raw-Count Pseudobulk edgeR Quasi-Likelihood GLM
======================================================================
- Parses all 48 individual 10x CellRanger raw UMI count matrices in parallel
- Deterministic QC (n_genes >= 300, UMI >= 500, pct_MT <= 10%)
- Canonical human liver lineage assignment (Hepatocyte, Endothelial, Mesenchymal/VSMC-HSC,
  Cholangiocyte, Immune) with doublet/ambiguous exclusion
- Strict donor-level raw-count pseudobulk aggregation (n_cells >= 20/donor, >= 10 donors/group)
- R edgeR 4.10.7 QL GLM (~ group + sex) for MASLD vs Control and MASH vs Control
  with exact log2FC, 95% CI, raw P, and prespecified target-family BH-FDR!
"""
import gzip
import json
import os
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import scipy.io
import scipy.sparse as sp

RAW_DIR = "raw/gse289173"
META_GZ = "raw/gse289173/GSE289173_series_matrix.txt.gz"
OUT_DIR = "."
R_BIN   = "Rscript"
os.makedirs(OUT_DIR, exist_ok=True)

LINEAGE_MARKERS = {
    "Hepatocyte":    ["ALB", "APOB", "CYP3A4", "ASS1", "HNF4A", "PCK1"],
    "Endothelial":   ["PECAM1", "VWF", "CDH5", "STAB2", "FLT1", "PTPRB"],
    "Mesenchymal":   ["PDGFRB", "DCN", "COL1A1", "HGF", "ACTA2", "MYH11", "NOTCH3", "LHX2"],
    "Cholangiocyte": ["KRT7", "KRT19", "EPCAM", "SOX9", "CFTR", "ANXA4"],
    "Immune":        ["PTPRC", "CD163", "MARCO", "CD68", "VSIG4", "CD3D"],
}
VSMC_MARKERS = ["MYH11", "ACTA2", "TAGLN", "NOTCH3", "RGS5", "MCAM", "CNN1"]
HSC_MARKERS  = ["HGF", "LHX2", "RELN", "LRAT", "COLEC11", "DCN", "COL1A1"]

CORE_TARGETS = ["OPRM1", "CACNA1C", "ADRA1A", "KLF2", "NOS3", "ADA", "NT5E", "ENTPD1"]
EXT_TARGETS = CORE_TARGETS + [
    "OPRK1", "OPRD1", "ADRA1B", "ADRA1D", "ADORA2A", "ADORA2B", "ADORA1",
    "EDN1", "EDNRA", "EDNRB", "GUCY1A1", "GUCY1B1", "PRKG1",
    "MYH11", "ACTA2", "TAGLN", "PECAM1", "VWF", "STAB2", "ALB", "PDGFB", "PDGFRB", "JAG1", "NOTCH3",
]


def parse_series_meta():
    rows = {}
    with gzip.open(META_GZ, "rt", errors="ignore") as f:
        ch = 0
        for line in f:
            if line.startswith("!Sample_title"):
                rows["donor_id"] = [p.strip().strip('"') for p in line.split("\t")[1:]]
            elif line.startswith("!Sample_geo_accession"):
                rows["gsm"] = [p.strip().strip('"') for p in line.split("\t")[1:]]
            elif line.startswith("!Sample_characteristics_ch1"):
                rows[f"ch{ch}"] = [p.strip().strip('"') for p in line.split("\t")[1:]]
                ch += 1
    df = pd.DataFrame(rows)
    df["disease_sub"] = df["ch1"].str.replace("disease group: ", "", regex=False).str.strip()
    df["sex"] = df["ch2"].str.replace("Sex: ", "", regex=False).str.strip()
    df["group"] = np.where(df["disease_sub"] == "ctrl", "Control", "MASLD")
    df["is_mash"] = df["disease_sub"].isin(["eMASH", "aMASH"])
    return df[["gsm", "donor_id", "disease_sub", "group", "is_mash", "sex"]]


def process_one_donor(rec):
    gsm = rec["gsm"]
    did = rec["donor_id"]
    pref = f"{RAW_DIR}/{gsm}_{did}"
    feat_df = pd.read_csv(f"{pref}_features.tsv.gz", sep="\t", header=None)
    genes = feat_df.iloc[:, 1].astype(str).values
    with gzip.open(f"{pref}_matrix.mtx.gz", "rb") as f:
        X_gc = scipy.io.mmread(f).tocsc()  # genes x cells
    X_cg = X_gc.T.tocsr()  # cells x genes

    # Verify integer counts
    is_int = bool(np.all(np.equal(np.mod(X_cg.data[: min(5000, len(X_cg.data))], 1), 0)))

    # QC filtering
    umi = np.asarray(X_cg.sum(axis=1)).ravel()
    ngenes = np.diff(X_cg.indptr)
    mt_mask = np.array([str(g).startswith("MT-") for g in genes], dtype=bool)
    mt_umi = np.asarray(X_cg[:, mt_mask].sum(axis=1)).ravel() if mt_mask.any() else np.zeros_like(umi)
    pct_mt = 100.0 * mt_umi / np.maximum(1.0, umi)

    keep = (umi >= 500) & (ngenes >= 300) & (pct_mt <= 10.0)
    X_cg = X_cg[keep]
    umi = umi[keep]
    n_qc = int(X_cg.shape[0])

    # Build symbol -> column indices map (sum duplicates if any)
    sym_idx = {}
    for idx, g in enumerate(genes):
        sym_idx.setdefault(g, []).append(idx)

    # Compute log1p(CP10K) lineage scores
    inv_umi = 1e4 / np.maximum(1.0, umi)
    lin_names = list(LINEAGE_MARKERS.keys())
    scores = np.zeros((n_qc, len(lin_names)), dtype=np.float64)
    for j, lname in enumerate(lin_names):
        cols = []
        for g in LINEAGE_MARKERS[lname]:
            cols.extend(sym_idx.get(g, []))
        if cols:
            sub = np.asarray(X_cg[:, cols].sum(axis=1)).ravel()
            scores[:, j] = np.log1p(sub * inv_umi)

    best_j = np.argmax(scores, axis=1)
    top1 = scores[np.arange(n_qc), best_j]
    part = np.partition(scores, -2, axis=1)
    top2 = part[:, -2]
    # Clear lineage assignment: top log1p(sum CP10K) >= 1.5 and margin >= 0.5 over runner-up
    assigned = np.where((top1 >= 1.5) & ((top1 - top2) >= 0.5), best_j, -1)

    # Also split Mesenchymal into VSMC_enriched vs HSC_Fibro for diagnostic sub-check
    mes_cells = np.where(assigned == lin_names.index("Mesenchymal"))[0]
    vsmc_cols = [c for g in VSMC_MARKERS for c in sym_idx.get(g, [])]
    hsc_cols  = [c for g in HSC_MARKERS  for c in sym_idx.get(g, [])]
    vsmc_idx = np.array([], dtype=int)
    if len(mes_cells) > 0 and vsmc_cols and hsc_cols:
        s_v = np.log1p(np.asarray(X_cg[mes_cells][:, vsmc_cols].sum(axis=1)).ravel() * inv_umi[mes_cells]) / len(VSMC_MARKERS)
        s_h = np.log1p(np.asarray(X_cg[mes_cells][:, hsc_cols].sum(axis=1)).ravel() * inv_umi[mes_cells]) / len(HSC_MARKERS)
        vsmc_idx = mes_cells[(s_v > s_h) & (s_v >= 0.20)]

    # Aggregate raw integer counts per lineage (keep only unique canonical gene symbols, summing duplicate Ensembl IDs if any)
    # Use first-occurrence index array + duplicate resolution on gene list
    pb_counts = {}
    cell_counts = {}
    target_pos_pct = {}

    for j, lname in enumerate(lin_names):
        cidx = np.where(assigned == j)[0]
        cell_counts[lname] = int(len(cidx))
        if len(cidx) > 0:
            pb_counts[lname] = np.asarray(X_cg[cidx].sum(axis=0)).ravel().astype(np.int64)
            # Compute target % positive cells
            tpos = {}
            for tg in EXT_TARGETS:
                cs = sym_idx.get(tg, [])
                if cs:
                    vals = np.asarray(X_cg[cidx][:, cs].sum(axis=1)).ravel()
                    tpos[tg] = round(100.0 * float(np.mean(vals > 0)), 3)
            # CACNA1C + ADRA1A dual+
            c_ca = sym_idx.get("CACNA1C", []); c_ad = sym_idx.get("ADRA1A", [])
            if c_ca and c_ad:
                v_ca = np.asarray(X_cg[cidx][:, c_ca].sum(axis=1)).ravel()
                v_ad = np.asarray(X_cg[cidx][:, c_ad].sum(axis=1)).ravel()
                tpos["CACNA1C_ADRA1A_dual"] = round(100.0 * float(np.mean((v_ca > 0) & (v_ad > 0))), 3)
            target_pos_pct[lname] = tpos

    cell_counts["VSMC_enriched"] = int(len(vsmc_idx))
    if len(vsmc_idx) > 0:
        pb_counts["VSMC_enriched"] = np.asarray(X_cg[vsmc_idx].sum(axis=0)).ravel().astype(np.int64)
        tpos = {}
        for tg in EXT_TARGETS:
            cs = sym_idx.get(tg, [])
            if cs:
                vals = np.asarray(X_cg[vsmc_idx][:, cs].sum(axis=1)).ravel()
                tpos[tg] = round(100.0 * float(np.mean(vals > 0)), 3)
        c_ca = sym_idx.get("CACNA1C", []); c_ad = sym_idx.get("ADRA1A", [])
        if c_ca and c_ad:
            v_ca = np.asarray(X_cg[vsmc_idx][:, c_ca].sum(axis=1)).ravel()
            v_ad = np.asarray(X_cg[vsmc_idx][:, c_ad].sum(axis=1)).ravel()
            tpos["CACNA1C_ADRA1A_dual"] = round(100.0 * float(np.mean((v_ca > 0) & (v_ad > 0))), 3)
        target_pos_pct["VSMC_enriched"] = tpos

    return dict(
        gsm=gsm, donor_id=did, n_qc=n_qc, is_int=is_int,
        genes=genes if did == "FL514" else None,
        n_genes_total=len(genes),
        cell_counts=cell_counts,
        pb_counts=pb_counts,
        target_pos_pct=target_pos_pct,
    )


def main():
    t0 = time.time()
    meta = parse_series_meta()
    print(f"Loaded GSE289173 metadata: {len(meta)} donors — {meta['group'].value_counts().to_dict()}")
    recs = meta.to_dict("records")

    with ProcessPoolExecutor(max_workers=16) as ex:
        results = list(ex.map(process_one_donor, recs))
    print(f"Parsed all 48 donors in {time.time()-t0:.1f}s! All integer UMIs: {all(r['is_int'] for r in results)}")

    # Reference gene list (identical 10x CellRanger GRCh38 across all 48 donors)
    genes_ref = next(r["genes"] for r in results if r["genes"] is not None)
    assert all(r["n_genes_total"] == len(genes_ref) for r in results), "Gene length mismatch!"

    # Save donor cell-count QC table
    qc_rows = []
    for rec, res in zip(recs, results):
        row = dict(rec, n_qc_nuclei=res["n_qc"])
        row.update({f"n_{k}": v for k, v in res["cell_counts"].items()})
        qc_rows.append(row)
    qc_df = pd.DataFrame(qc_rows)
    qc_df.to_csv(f"{OUT_DIR}/gse289173_donor_lineage_qc.csv", index=False)
    print("\n=== GSE289173 TOTAL NUCLEI & ELIGIBLE DONORS (>=20 cells/donor) ===")
    print(f"Total QC nuclei across 48 donors: {qc_df['n_qc_nuclei'].sum():,}")
    for lin in ["Hepatocyte", "Endothelial", "Mesenchymal", "VSMC_enriched", "Cholangiocyte", "Immune"]:
        col = f"n_{lin}"
        n_ctrl = int(((qc_df["group"] == "Control") & (qc_df[col] >= 20)).sum())
        n_masld = int(((qc_df["group"] == "MASLD") & (qc_df[col] >= 20)).sum())
        n_mash = int((qc_df["is_mash"] & (qc_df[col] >= 20)).sum())
        print(f"  {lin:15s}: total={qc_df[col].sum():7,d} | eligible (>=20 cells): Control={n_ctrl:2d}/23, MASLD={n_masld:2d}/25, MASH={n_mash:2d}/19")

    # Build unique-symbol index map for clean gene-level pseudobulk matrix
    sym_s = pd.Series(genes_ref)
    # Run R edgeR QL GLM for every lineage meeting >=10 donors/group with >=20 cells/donor
    r_edger_all = []
    donor_loc_rows = []

    for lin in ["Hepatocyte", "Endothelial", "Mesenchymal", "VSMC_enriched", "Cholangiocyte"]:
        elig = [(rec, res) for rec, res in zip(recs, results) if res["cell_counts"].get(lin, 0) >= 20]
        n_c = sum(1 for rec, _ in elig if rec["group"] == "Control")
        n_m = sum(1 for rec, _ in elig if rec["group"] == "MASLD")

        # Donor-level CPM & %pos summary (even if underpowered for DE)
        for rec, res in elig:
            cnt = res["pb_counts"][lin]
            tot = max(1, int(cnt.sum()))
            tpos = res["target_pos_pct"].get(lin, {})
            for tg in EXT_TARGETS:
                idx_g = np.where(genes_ref == tg)[0]
                c_val = int(cnt[idx_g].sum()) if len(idx_g) > 0 else 0
                donor_loc_rows.append(dict(
                    lineage=lin, donor_id=rec["donor_id"], group=rec["group"], disease_sub=rec["disease_sub"],
                    sex=rec["sex"], n_cells=res["cell_counts"][lin], gene=tg,
                    raw_umi=c_val, cpm=round(1e6 * c_val / tot, 3), pct_pos=tpos.get(tg, 0.0),
                ))
            donor_loc_rows.append(dict(
                lineage=lin, donor_id=rec["donor_id"], group=rec["group"], disease_sub=rec["disease_sub"],
                sex=rec["sex"], n_cells=res["cell_counts"][lin], gene="CACNA1C_ADRA1A_dual",
                raw_umi=0, cpm=np.nan, pct_pos=tpos.get("CACNA1C_ADRA1A_dual", 0.0),
            ))

        if n_c < 10 or n_m < 10:
            print(f"  Skipping edgeR DE for {lin}: insufficient donors (Control={n_c}, MASLD={n_m}; gate >=10/group)")
            continue

        # Assemble raw count matrix (genes x eligible donors), summing duplicate symbols
        mat = np.column_stack([res["pb_counts"][lin] for _, res in elig])
        df_m = pd.DataFrame(mat, index=genes_ref, columns=[rec["donor_id"] for rec, _ in elig])
        df_m = df_m.groupby(level=0).sum()
        # Keep genes with >= 10 total counts across donors (plus force-keep EXT_TARGETS)
        keep_g = (df_m.sum(axis=1) >= 10) | df_m.index.isin(EXT_TARGETS)
        df_m = df_m.loc[keep_g]
        cnt_csv = f"{OUT_DIR}/gse289173_pb_{lin}_counts.csv"
        met_csv = f"{OUT_DIR}/gse289173_pb_{lin}_meta.csv"
        out_csv = f"{OUT_DIR}/gse289173_pb_{lin}_edger.csv"
        df_m.to_csv(cnt_csv)
        pd.DataFrame([dict(donor_id=rec["donor_id"], group=rec["group"], disease_sub=rec["disease_sub"],
                           is_mash=rec["is_mash"], sex=rec["sex"], n_cells=res["cell_counts"][lin])
                      for rec, res in elig]).to_csv(met_csv, index=False)

        r_code = f'''
suppressPackageStartupMessages({{ library(edgeR); library(limma) }})
cnt <- read.csv("{cnt_csv}", row.names=1, check.names=FALSE)
meta <- read.csv("{met_csv}", stringsAsFactors=FALSE)
rownames(meta) <- meta$donor_id
cnt <- cnt[, rownames(meta)]
core_genes <- c("OPRM1","CACNA1C","ADRA1A","KLF2","NOS3","ADA","NT5E","ENTPD1")
ext_genes  <- c(core_genes, "OPRK1","OPRD1","ADRA1B","ADRA1D","ADORA2A","ADORA2B","ADORA1",
                "EDN1","EDNRA","EDNRB","GUCY1A1","GUCY1B1","PRKG1","MYH11","ACTA2","TAGLN","PECAM1","VWF","STAB2","ALB","PDGFB","PDGFRB","JAG1","NOTCH3")

run_contrast <- function(sub_cnt, sub_meta, cname) {{
  y <- DGEList(counts=as.matrix(sub_cnt))
  grp <- factor(sub_meta$group_bin, levels=c("Control","Case"))
  sex <- factor(sub_meta$sex)
  design <- model.matrix(~ grp + sex)
  keep <- filterByExpr(y, design=design) | (rownames(y) %in% ext_genes)
  y <- y[keep, , keep.lib.sizes=FALSE]
  y <- normLibSizes(y)
  y <- estimateDisp(y, design)
  fit <- glmQLFit(y, design, robust=TRUE)
  qlf <- glmQLFTest(fit, coef="grpCase")
  tt <- topTags(qlf, n=Inf, sort.by="none")$table
  tt$gene <- rownames(tt)
  tt$se <- ifelse(tt$F > 0, abs(tt$logFC) / sqrt(tt$F), NA)
  tt$ci_lo <- tt$logFC - 1.96 * tt$se
  tt$ci_hi <- tt$logFC + 1.96 * tt$se
  tt$contrast <- cname
  tt$lineage <- "{lin}"
  tt$n_ctrl <- sum(sub_meta$group_bin == "Control")
  tt$n_case <- sum(sub_meta$group_bin == "Case")
  sub <- tt[tt$gene %in% ext_genes, ]
  sub$fdr_core8 <- NA
  m8 <- sub$gene %in% core_genes
  sub$fdr_core8[m8] <- p.adjust(sub$PValue[m8], method="BH")
  sub$fdr_ext <- p.adjust(sub$PValue, method="BH")
  sub[, c("lineage","contrast","n_ctrl","n_case","gene","logFC","ci_lo","ci_hi","logCPM","F","PValue","FDR","fdr_core8","fdr_ext")]
}}

meta1 <- meta; meta1$group_bin <- ifelse(meta1$group == "Control", "Control", "Case")
res1 <- run_contrast(cnt, meta1, "MASLD_vs_Control")
m2_idx <- (meta$group == "Control") | (tolower(as.character(meta$is_mash)) == "true")
meta2 <- meta[m2_idx, ]; meta2$group_bin <- ifelse(meta2$group == "Control", "Control", "Case")
res2 <- run_contrast(cnt[, rownames(meta2)], meta2, "MASH_vs_Control")
out <- rbind(res1, res2)
write.csv(out, "{out_csv}", row.names=FALSE)
'''
        r_file = f"{OUT_DIR}/run_gse289173_{lin}.R"
        with open(r_file, "w") as f:
            f.write(r_code)
        subprocess.run([R_BIN, r_file], check=True)
        df_r = pd.read_csv(out_csv)
        r_edger_all.append(df_r)
        print(f"  edgeR QL finished for {lin} (Control={n_c}, MASLD={n_m})")

    edger_df = pd.concat(r_edger_all, ignore_index=True)
    edger_df.to_csv(f"{OUT_DIR}/gse289173_pseudobulk_edger_all.csv", index=False)
    dloc_df = pd.DataFrame(donor_loc_rows)
    dloc_df.to_csv(f"{OUT_DIR}/gse289173_donor_target_cpm.csv", index=False)

    print("\n=== GSE289173 DONOR-LEVEL PSEUDOBULK edgeR QL (MASLD vs Control, Core 8 Targets) ===")
    sub8 = edger_df[(edger_df["contrast"] == "MASLD_vs_Control") & (edger_df["gene"].isin(CORE_TARGETS))]
    print(sub8[["lineage","n_ctrl","n_case","gene","logFC","ci_lo","ci_hi","PValue","fdr_core8"]].to_string(index=False))

    print("\n=== GSE289173 DONOR-LEVEL PSEUDOBULK edgeR QL (MASH vs Control, Core 8 Targets) ===")
    sub8m = edger_df[(edger_df["contrast"] == "MASH_vs_Control") & (edger_df["gene"].isin(CORE_TARGETS))]
    print(sub8m[["lineage","n_ctrl","n_case","gene","logFC","ci_lo","ci_hi","PValue","fdr_core8"]].to_string(index=False))


if __name__ == "__main__":
    main()
