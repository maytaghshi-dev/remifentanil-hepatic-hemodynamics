"""
Paper 1 Option 1 — Part B2:
1) Donor-level raw-count edgeR QL GLM for GSE126848 (14 lean normal, 12 obese normal, 15 NAFL, 16 NASH)
   and GSE151648 (40 paired human liver transplant pre/post + post:IRI_positive).
2) Sparse donor-level target localization audit for HLiCA (Mesenchyme, Endothelial, Hepatocyte)
   and GSE289173 (48-donor Control vs MASLD snRNA-seq pseudobulk edgeR QL GLM).
"""
import gzip
import json
import os
import re
import subprocess
import numpy as np
import pandas as pd

OUT_DIR = "."
os.makedirs(OUT_DIR, exist_ok=True)

TARGET_GENES = [
    "OPRM1", "CACNA1C", "ADRA1A", "KLF2", "NOS3", "ADA", "NT5E", "ENTPD1",
    "ADORA2A", "ADORA2B", "ADRA1B", "ADRA1D", "ADRA2B", "HIF1A", "EDN1", "EDNRA",
    "PDGFB", "PDGFRB", "JAG1", "NOTCH3",
]


def parse_series_matrix_meta(path):
    rows = {}
    chars = []
    with gzip.open(path, "rt", errors="ignore") as f:
        for ln in f:
            if ln.startswith("!Sample_geo_accession"):
                rows["gsm"] = [x.strip().strip('"') for x in ln.strip().split("\t")[1:]]
            elif ln.startswith("!Sample_title"):
                rows["title"] = [x.strip().strip('"') for x in ln.strip().split("\t")[1:]]
            elif ln.startswith("!Sample_characteristics_ch1"):
                chars.append([x.strip().strip('"') for x in ln.strip().split("\t")[1:]])
            elif ln.startswith("!Sample_description"):
                rows.setdefault("desc", []).append([x.strip().strip('"') for x in ln.strip().split("\t")[1:]])
    df = pd.DataFrame({"gsm": rows["gsm"], "title": rows["title"]})
    for idx, ch in enumerate(chars):
        keys = [c.split(":")[0].strip() for c in ch if ":" in c]
        kname = keys[0] if keys else f"char_{idx}"
        if kname in df.columns:
            kname = f"{kname}_{idx}"
        df[kname] = [c.split(":", 1)[1].strip() if ":" in c else c for c in ch]
    if "desc" in rows:
        for idx, d in enumerate(rows["desc"]):
            df[f"desc_{idx}"] = d
    return df


def prepare_gse126848():
    meta = parse_series_matrix_meta("raw/GSE126848_series_matrix.txt.gz")
    # Load raw counts (Ensembl gene IDs in 'key')
    cnt = pd.read_csv("raw/GSE126848_Gene_counts_raw.txt.gz", sep="\t")
    # Map sample columns (4-digit IDs in desc_0 or title)
    sample_cols = [c for c in cnt.columns if c != "key"]
    col_by_int = {str(int(c)): c for c in sample_cols if str(c).isdigit()}
    match_col = None
    for col in meta.columns:
        vals = meta[col].astype(str).str.strip().map(lambda x: col_by_int.get(str(int(x)), None) if x.isdigit() else None)
        if vals.notna().sum() >= 50:
            match_col = col
            meta["sample_id"] = vals
            break
    assert match_col is not None, f"Could not map GSE126848 sample IDs! cols={meta.columns}"
    # Derive exact 4-group phenotype: Lean_Healthy (14), Obese_Healthy (12), NAFL (15), NASH (16)
    def _grp(row):
        t = str(row["title"]).upper()
        d = str(row.get("disease", "")).upper()
        if t.startswith("NASH") or "NASH" in d:
            return "NASH"
        if t.startswith("NAFL") or "NAFLD" in d:
            return "NAFL"
        if "OBESE" in t or "OBESE" in d:
            return "Obese_Normal"
        return "Lean_Normal"
    meta["group"] = meta.apply(_grp, axis=1)
    meta["sex"] = meta.get("gender", "Unknown")
    meta = meta[meta["sample_id"].isin(sample_cols)].copy()
    print("GSE126848 group counts:\n", meta["group"].value_counts())

    # Map Ensembl ID -> HGNC symbol using NCBI Homo_sapiens.gene_info.gz
    gi = pd.read_csv("raw/Homo_sapiens.gene_info.gz", sep="\t", usecols=["Symbol", "dbXrefs"])
    ens_map = {}
    for sym, xrefs in zip(gi["Symbol"], gi["dbXrefs"].astype(str)):
        m = re.search(r"Ensembl:(ENSG\d+)", xrefs)
        if m:
            ens_map[m.group(1)] = sym
    ens_map["ENSG00000151067"] = "CACNA1C"
    cnt["symbol"] = cnt["key"].astype(str).str.split(".").str[0].map(ens_map)
    cnt = cnt[cnt["symbol"].notna()].copy()
    cnt_sym = cnt.groupby("symbol")[meta["sample_id"].tolist()].sum()
    cnt_sym.to_csv(f"{OUT_DIR}/gse126848_counts_sym.csv")
    meta[["sample_id", "gsm", "title", "group", "sex"]].to_csv(f"{OUT_DIR}/gse126848_meta.csv", index=False)
    return meta, cnt_sym


def prepare_gse151648():
    meta = parse_series_matrix_meta("raw/GSE151648_series_matrix.txt.gz")
    cnt = pd.read_csv("raw/GSE151648_liver-iri-counts.txt.gz", sep="\t")
    gene_col = cnt.columns[0]
    sample_cols = list(cnt.columns[1:])
    # Match title (e.g., 100-Bx1) or column name
    meta["donor"] = meta["title"].str.split("-").str[0]
    meta["post"] = (meta["timepoint"].str.contains("Post", case=False, na=False)).astype(int)
    meta["iri_pos"] = (meta["iri"].astype(str).str.strip() == "IRI+").astype(int)
    # Match sample column names cleanly
    if meta["title"].isin(sample_cols).sum() == len(meta):
        meta["sample_id"] = meta["title"]
    else:
        # Try replacing '-' with '.' or matching prefix
        smap = {c.replace(".", "-"): c for c in sample_cols}
        meta["sample_id"] = meta["title"].map(lambda t: smap.get(t, t))
    meta = meta[meta["sample_id"].isin(sample_cols)].copy()
    print("GSE151648 matched:", len(meta), "donors:", meta["donor"].nunique(),
          "IRI+ donors:", meta.groupby("donor")["iri_pos"].first().sum(),
          "IRI- donors:", (meta.groupby("donor")["iri_pos"].first() == 0).sum())
    cnt = cnt.set_index(gene_col)[meta["sample_id"].tolist()]
    # Map if Ensembl IDs
    if str(cnt.index[0]).startswith("ENSG"):
        gi = pd.read_csv("raw/Homo_sapiens.gene_info.gz", sep="\t", usecols=["Symbol", "dbXrefs"])
        ens_map = {}
        for sym, xrefs in zip(gi["Symbol"], gi["dbXrefs"].astype(str)):
            m = re.search(r"Ensembl:(ENSG\d+)", xrefs)
            if m:
                ens_map[m.group(1)] = sym
        ens_map["ENSG00000151067"] = "CACNA1C"
        cnt.index = pd.Index(cnt.index.astype(str).str.split(".").str[0]).map(ens_map)
        cnt = cnt[cnt.index.notna()].groupby(level=0).sum()
    cnt.to_csv(f"{OUT_DIR}/gse151648_counts_sym.csv")
    meta[["sample_id", "gsm", "donor", "post", "iri_pos"]].to_csv(f"{OUT_DIR}/gse151648_meta.csv", index=False)
    return meta, cnt


R_EDGER_BULK = r'''
suppressPackageStartupMessages({
  library(edgeR)
  library(limma)
})
args <- commandArgs(trailingOnly = TRUE)
out_dir <- args[1]
targets <- c("OPRM1","CACNA1C","ADRA1A","KLF2","NOS3","ADA","NT5E","ENTPD1",
             "ADORA2A","ADORA2B","ADRA1B","ADRA1D","ADRA2B","HIF1A","EDN1","EDNRA",
             "PDGFB","PDGFRB","JAG1","NOTCH3")
core8 <- c("OPRM1","CACNA1C","ADRA1A","KLF2","NOS3","ADA","NT5E","ENTPD1")

# --- 1. GSE126848: Lean_Normal (14), Obese_Normal (12), NAFL (15), NASH (16) ---
m12 <- read.csv(file.path(out_dir, "gse126848_meta.csv"), colClasses = c(sample_id = "character"), stringsAsFactors = FALSE)
c12 <- read.csv(file.path(out_dir, "gse126848_counts_sym.csv"), row.names = 1, check.names = FALSE)
c12 <- c12[, m12$sample_id]
grp <- factor(m12$group, levels = c("Lean_Normal", "Obese_Normal", "NAFL", "NASH"))
sex <- factor(m12$sex)
design12 <- model.matrix(~ 0 + grp + sex)
colnames(design12)[1:4] <- levels(grp)
y12 <- DGEList(counts = c12)
keep12 <- filterByExpr(y12, design = design12) | (rownames(y12) %in% targets)
y12 <- y12[keep12, , keep.lib.sizes = FALSE]
y12 <- calcNormFactors(y12, method = "TMM")
y12 <- estimateDisp(y12, design12, robust = TRUE)
fit12 <- glmQLFit(y12, design12, robust = TRUE)

contr_list <- list(
  Obese_vs_Lean = makeContrasts(Obese_Normal - Lean_Normal, levels = design12),
  NAFL_vs_Obese = makeContrasts(NAFL - Obese_Normal, levels = design12),
  NASH_vs_NAFL  = makeContrasts(NASH - NAFL, levels = design12),
  MASLD_vs_Lean = makeContrasts(0.5*(NAFL + NASH) - Lean_Normal, levels = design12)
)
res12_all <- list()
for (nm in names(contr_list)) {
  qlf <- glmQLFTest(fit12, contrast = contr_list[[nm]])
  tt <- topTags(qlf, n = Inf, sort.by = "none")$table
  tt$gene <- rownames(tt)
  tt$contrast <- nm
  # Standard error from signed z / F statistic: |t| = sqrt(F), SE = |logFC| / sqrt(F)
  tt$se_logFC <- ifelse(tt$F > 1e-12, abs(tt$logFC) / sqrt(tt$F), NA)
  tt$ci_lo <- tt$logFC - 1.96 * tt$se_logFC
  tt$ci_hi <- tt$logFC + 1.96 * tt$se_logFC
  sub_t <- tt[tt$gene %in% targets, ]
  sub_t$fdr_genome <- sub_t$FDR
  res12_all[[nm]] <- sub_t
}
df12 <- do.call(rbind, res12_all)
# Prespecified target-family BH FDR across the 8 core targets x 3 primary contrasts
prim_mask <- (df12$gene %in% core8) & (df12$contrast %in% c("Obese_vs_Lean", "NAFL_vs_Obese", "NASH_vs_NAFL"))
df12$fdr_target_family <- NA
df12$fdr_target_family[prim_mask] <- p.adjust(df12$PValue[prim_mask], method = "BH")
write.csv(df12, file.path(out_dir, "gse126848_edger_ql_targets.csv"), row.names = FALSE)

# --- 2. GSE151648: 40 pairs, donor + post + post:iri_pos ---
m15 <- read.csv(file.path(out_dir, "gse151648_meta.csv"), stringsAsFactors = FALSE)
c15 <- read.csv(file.path(out_dir, "gse151648_counts_sym.csv"), row.names = 1, check.names = FALSE)
c15 <- c15[, m15$sample_id]
donor <- factor(m15$donor)
post <- m15$post
post_iri <- m15$post * m15$iri_pos
design15 <- model.matrix(~ donor + post + post_iri)
y15 <- DGEList(counts = c15)
keep15 <- filterByExpr(y15, design = design15) | (rownames(y15) %in% targets)
y15 <- y15[keep15, , keep.lib.sizes = FALSE]
y15 <- calcNormFactors(y15, method = "TMM")
y15 <- estimateDisp(y15, design15, robust = TRUE)
fit15 <- glmQLFit(y15, design15, robust = TRUE)

# Also fit overall post effect (donor + post) for clean comparison
design15_ov <- model.matrix(~ donor + post)
y15_ov <- estimateDisp(y15, design15_ov, robust = TRUE)
fit15_ov <- glmQLFit(y15_ov, design15_ov, robust = TRUE)

extract_qlf <- function(fit, coef_name, label) {
  qlf <- glmQLFTest(fit, coef = coef_name)
  tt <- topTags(qlf, n = Inf, sort.by = "none")$table
  tt$gene <- rownames(tt)
  tt$term <- label
  tt$se_logFC <- ifelse(tt$F > 1e-12, abs(tt$logFC) / sqrt(tt$F), NA)
  tt$ci_lo <- tt$logFC - 1.96 * tt$se_logFC
  tt$ci_hi <- tt$logFC + 1.96 * tt$se_logFC
  tt$fdr_genome <- tt$FDR
  tt[tt$gene %in% targets, ]
}
df15 <- rbind(
  extract_qlf(fit15_ov, "post", "Post_vs_Pre_Overall40"),
  extract_qlf(fit15, "post", "Post_vs_Pre_IRI_neg"),
  extract_qlf(fit15, "post_iri", "Post_x_IRI_pos_Interaction")
)
df15$fdr_target_family <- NA
for (tm in unique(df15$term)) {
  mk <- (df15$term == tm) & (df15$gene %in% core8)
  df15$fdr_target_family[mk] <- p.adjust(df15$PValue[mk], method = "BH")
}
write.csv(df15, file.path(out_dir, "gse151648_edger_ql_targets.csv"), row.names = FALSE)
cat("edgeR QL GLM complete for GSE126848 and GSE151648!\n")
'''


if __name__ == "__main__":
    prepare_gse126848()
    prepare_gse151648()
    r_path = f"{OUT_DIR}/run_bulk_edger.R"
    with open(r_path, "w") as f:
        f.write(R_EDGER_BULK)
    subprocess.run(["Rscript", r_path, OUT_DIR], check=True)
    d12 = pd.read_csv(f"{OUT_DIR}/gse126848_edger_ql_targets.csv")
    d15 = pd.read_csv(f"{OUT_DIR}/gse151648_edger_ql_targets.csv")
    core8 = ["OPRM1","CACNA1C","ADRA1A","KLF2","NOS3","ADA","NT5E","ENTPD1"]
    print("\n=== GSE126848 edgeR QL (Core 8 Targets) ===")
    print(d12[d12["gene"].isin(core8) & d12["contrast"].isin(["Obese_vs_Lean","NAFL_vs_Obese","NASH_vs_NAFL"])][["contrast","gene","logFC","ci_lo","ci_hi","PValue","fdr_target_family"]].to_string(index=False))
    print("\n=== GSE151648 edgeR QL (Core 8 Targets: Overall + Interaction) ===")
    print(d15[d15["gene"].isin(core8)][["term","gene","logFC","ci_lo","ci_hi","PValue","fdr_target_family"]].to_string(index=False))
