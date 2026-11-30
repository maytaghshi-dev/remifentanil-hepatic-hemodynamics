
suppressPackageStartupMessages({ library(edgeR); library(limma) })
cnt <- read.csv("./gse289173_pb_Endothelial_counts.csv", row.names=1, check.names=FALSE)
meta <- read.csv("./gse289173_pb_Endothelial_meta.csv", stringsAsFactors=FALSE)
rownames(meta) <- meta$donor_id
cnt <- cnt[, rownames(meta)]
core_genes <- c("OPRM1","CACNA1C","ADRA1A","KLF2","NOS3","ADA","NT5E","ENTPD1")
ext_genes  <- c(core_genes, "OPRK1","OPRD1","ADRA1B","ADRA1D","ADORA2A","ADORA2B","ADORA1",
                "EDN1","EDNRA","EDNRB","GUCY1A1","GUCY1B1","PRKG1","MYH11","ACTA2","TAGLN","PECAM1","VWF","STAB2","ALB","PDGFB","PDGFRB","JAG1","NOTCH3")

run_contrast <- function(sub_cnt, sub_meta, cname) {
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
  tt$lineage <- "Endothelial"
  tt$n_ctrl <- sum(sub_meta$group_bin == "Control")
  tt$n_case <- sum(sub_meta$group_bin == "Case")
  sub <- tt[tt$gene %in% ext_genes, ]
  sub$fdr_core8 <- NA
  m8 <- sub$gene %in% core_genes
  sub$fdr_core8[m8] <- p.adjust(sub$PValue[m8], method="BH")
  sub$fdr_ext <- p.adjust(sub$PValue, method="BH")
  sub[, c("lineage","contrast","n_ctrl","n_case","gene","logFC","ci_lo","ci_hi","logCPM","F","PValue","FDR","fdr_core8","fdr_ext")]
}

meta1 <- meta; meta1$group_bin <- ifelse(meta1$group == "Control", "Control", "Case")
res1 <- run_contrast(cnt, meta1, "MASLD_vs_Control")
m2_idx <- (meta$group == "Control") | (tolower(as.character(meta$is_mash)) == "true")
meta2 <- meta[m2_idx, ]; meta2$group_bin <- ifelse(meta2$group == "Control", "Control", "Case")
res2 <- run_contrast(cnt[, rownames(meta2)], meta2, "MASH_vs_Control")
out <- rbind(res1, res2)
write.csv(out, "./gse289173_pb_Endothelial_edger.csv", row.names=FALSE)
