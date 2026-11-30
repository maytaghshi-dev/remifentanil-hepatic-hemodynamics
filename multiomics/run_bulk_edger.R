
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
