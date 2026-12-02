#!/usr/bin/env Rscript
# Publication-grade JCA figures (Figs. 1-4 + S1) in R ggplot2 + Cairo.
# Editorial Lancet/NEJM muted color palette + Liberation Serif typography:
#   - Zero zebra stripes, zero neon/AI rainbow clutter, clean bottom/left axes only
#   - Strictly flush edge-to-edge histograms (Fig. 2c) and grouped bar clusters (Figs. 2b, 4c, 4d)
#   - Fig. 4a embeds the 600 dpi 3D Phong-shaded anatomical hepatic artery colored by CFD velocity
# Outputs 600 dpi PNG + vector PDF + SVG + EPS with 100% number fidelity.

suppressPackageStartupMessages({
  library(ggplot2)
  library(dplyr)
  library(readr)
  library(scales)
  library(grid)
})

DATA_DIR <- "./data/frozen_aggregates"
INF_DIR  <- "./supplementary_data"
HIST_CSV <- "./supplementary_data/rcs_lbw_hist_bins_inf.csv"
BIO_DIR  <- "./multiomics"
CFD_DIR  <- "./cfd_3d0d"
OUT_DIR  <- "./figures"
VESSEL3D_RGB <- "./supplementary_data/fig4a_3d_vessel.rgb"
VESSEL3D_DIM <- "./supplementary_data/fig4a_3d_vessel.dim"

read_rgb_raster <- function(rgb_path, dim_path) {
  hw <- scan(dim_path, quiet = TRUE)
  h <- hw[1]; w <- hw[2]
  raw_v <- readBin(rgb_path, what = "integer", n = h * w * 3L, size = 1L, signed = FALSE) / 255
  arr <- aperm(array(raw_v, dim = c(3L, w, h)), c(3L, 2L, 1L))
  as.raster(arr)
}

dir.create(OUT_DIR, showWarnings = FALSE, recursive = TRUE)

# Refined Lancet / NEJM muted academic journal palette
C_RED  <- "#B83A2D"  # authoritative brick crimson (primary highlight)
C_NAVY <- "#1E3A5F"  # deep editorial navy
C_BLUE <- "#2E608C"  # muted steel blue
C_TEAL <- "#2E7D6F"  # muted clinical sage-teal
C_PLUM <- "#6D597A"  # muted plum
C_GOLD <- "#C28B2B"  # warm ochre
C_GRAY <- "#5C6773"  # cool slate gray
C_INK  <- "#141414"  # crisp black ink
FONT   <- "Liberation Serif"

theme_jca <- function(base_size = 7.3) {
  theme_classic(base_size = base_size, base_family = FONT) +
    theme(
      text = element_text(family = FONT, colour = C_INK),
      axis.line = element_line(colour = C_INK, linewidth = 0.45),
      axis.ticks = element_line(colour = C_INK, linewidth = 0.40),
      axis.ticks.length = unit(2.2, "pt"),
      axis.text = element_text(size = rel(0.94), colour = C_INK),
      axis.title = element_text(size = rel(1.0), colour = C_INK, face = "plain"),
      axis.title.x = element_text(margin = margin(t = 4)),
      axis.title.y = element_text(margin = margin(r = 4)),
      plot.title = element_text(size = rel(1.0), face = "plain", hjust = 0.5, margin = margin(b = 3)),
      plot.subtitle = element_text(size = rel(0.86), colour = "#333F4D", hjust = 0, margin = margin(b = 3)),
      legend.background = element_blank(),
      legend.key = element_blank(),
      legend.title = element_text(size = rel(0.90), colour = C_INK, face = "plain"),
      legend.text = element_text(size = rel(0.88), colour = C_INK),
      legend.key.size = unit(8, "pt"),
      plot.background = element_rect(fill = "white", colour = NA),
      panel.background = element_rect(fill = "white", colour = NA),
      plot.margin = margin(4, 4, 4, 4, "pt")
    )
}

panel_label <- function(letter, x = 0.012, y = 0.985) {
  grid.text(
    letter, x = unit(x, "npc"), y = unit(y, "npc"),
    just = c("left", "top"),
    gp = gpar(fontfamily = FONT, fontface = "bold", fontsize = 10.5, col = C_INK)
  )
}

save_all_formats <- function(draw_fn, stem, width_mm, height_mm) {
  w_in <- width_mm / 25.4
  h_in <- height_mm / 25.4
  pdf_path <- file.path(OUT_DIR, paste0(stem, ".pdf"))
  svg_path <- file.path(OUT_DIR, paste0(stem, ".svg"))
  png_path <- file.path(OUT_DIR, paste0(stem, ".png"))
  eps_path <- file.path(OUT_DIR, paste0(stem, ".eps"))

  cairo_pdf(pdf_path, width = w_in, height = h_in, family = FONT, bg = "white")
  draw_fn()
  dev.off()

  svg(svg_path, width = w_in, height = h_in, family = FONT, bg = "white")
  draw_fn()
  dev.off()

  png(png_path, width = width_mm, height = height_mm, units = "mm", res = 600,
      type = "cairo", family = FONT, bg = "white")
  draw_fn()
  dev.off()

  gs_stat <- system2("gs", c("-q", "-dNOPAUSE", "-dBATCH", "-sDEVICE=eps2write",
                             "-dEPSCrop", paste0("-sOutputFile=", eps_path), pdf_path))
  if (gs_stat != 0) warning("Ghostscript EPS export returned non-zero for ", stem)
  cat(sprintf("Saved journal-color serif figure: %s (.png/.pdf/.svg/.eps)\n", stem))
}

# =============================================================================
# FIGURE 1: SIX-VARIABLE LOG-SCALE DRUG SCREENING FOREST PLOT
# =============================================================================
draw_fig1 <- function() {
  raw <- read_csv(file.path(INF_DIR, "drug_screen_retracted.csv"), show_col_types = FALSE)
  lbl_map <- c(
    ln_remi = "ln(remifentanil, mg)",
    ln_prop = "ln(1 + propofol, mg)",
    ln_cip  = "ln(1 + ciprofol, mg)",
    ln_sevo = "ln(1 + sevoflurane)",
    io_ne   = "Intraoperative norepinephrine (yes vs no)",
    map_min = "Minimum MAP (per +1 mmHg)"
  )
  df <- raw %>%
    mutate(
      label = factor(unname(lbl_map[key]), levels = rev(unname(lbl_map))),
      yi = as.numeric(label),
      is_remi = key == "ln_remi",
      col = case_when(key == "ln_remi" ~ C_RED, key == "map_min" ~ C_BLUE, TRUE ~ C_GRAY),
      or_txt = ifelse(key == "map_min",
                      sprintf("%.3f (%.3f\u2013%.3f)", aOR, ci_lo, ci_hi),
                      sprintf("%.2f (%.2f\u2013%.2f)", aOR, ci_lo, ci_hi)),
      p_txt  = ifelse(p < 0.01, sprintf("%.4f", p), sprintf("%.3f", p)),
      face_txt = ifelse(is_remi, "bold", "plain")
    )

  p_for <- ggplot(df, aes(x = aOR, y = yi)) +
    geom_vline(xintercept = 1.0, linetype = "dashed", colour = "#64748B", linewidth = 0.45) +
    geom_errorbar(aes(xmin = ci_lo, xmax = ci_hi, colour = col), orientation = "y", width = 0.16, linewidth = 0.62) +
    geom_point(aes(colour = col, shape = is_remi, size = is_remi, fill = col), stroke = 0.45) +
    scale_colour_identity() +
    scale_fill_identity() +
    scale_shape_manual(values = c(`FALSE` = 21, `TRUE` = 23), guide = "none") +
    scale_size_manual(values = c(`FALSE` = 2.0, `TRUE` = 2.65), guide = "none") +
    scale_x_log10(breaks = c(0.5, 1, 2, 4), labels = c("0.5", "1", "2", "4")) +
    scale_y_continuous(breaks = df$yi, labels = as.character(df$label), limits = c(0.45, 6.75), expand = c(0, 0)) +
    coord_cartesian(xlim = c(0.52, 4.4)) +
    labs(x = "Adjusted odds ratio of new-onset ALT or AST > 80 U/L (95% CI, log scale)", y = NULL) +
    theme_jca(7.5) +
    theme(
      axis.line.y = element_blank(),
      axis.ticks.y = element_blank(),
      axis.text.y = element_text(size = 7.4, colour = C_INK, hjust = 1, margin = margin(r = 4)),
      plot.margin = margin(14, 2, 5, 4, "pt")
    )

  p_tbl <- ggplot(df, aes(y = yi)) +
    geom_text(aes(x = 0.04, label = or_txt, fontface = face_txt, colour = ifelse(is_remi, C_RED, C_INK)),
              hjust = 0, size = 2.45, family = FONT) +
    geom_text(aes(x = 1.40, label = p_txt, fontface = face_txt, colour = ifelse(is_remi, C_RED, C_INK)),
              hjust = 0, size = 2.45, family = FONT) +
    annotate("text", x = 0.04, y = 6.72, label = "aOR (95% CI)", hjust = 0, vjust = 0,
             fontface = "bold", size = 2.4, family = FONT, colour = C_INK) +
    annotate("text", x = 1.40, y = 6.72, label = "P value", hjust = 0, vjust = 0,
             fontface = "bold", size = 2.4, family = FONT, colour = C_INK) +
    scale_colour_identity() +
    scale_x_continuous(limits = c(0, 2.08), expand = c(0, 0)) +
    scale_y_continuous(limits = c(0.45, 6.75), expand = c(0, 0)) +
    coord_cartesian(clip = "off") +
    theme_void(base_family = FONT) +
    theme(plot.margin = margin(14, 6, 20, 0, "pt"))

  grid.newpage()
  pushViewport(viewport(x = 0.0, y = 0, width = 0.72, height = 1, just = c("left", "bottom")))
  print(p_for, newpage = FALSE)
  popViewport()
  pushViewport(viewport(x = 0.72, y = 0, width = 0.28, height = 1, just = c("left", "bottom")))
  print(p_tbl, newpage = FALSE)
  popViewport()
}

# =============================================================================
# FIGURE 2: EXPOSURE GAP, FLUSH DURATION BARS, FLUSH HISTOGRAM + RCS, FOREST
# =============================================================================
draw_fig2 <- function() {
  box_df  <- read_csv(file.path(INF_DIR, "panelA_lbw_boxstats_inf.csv"), show_col_types = FALSE)
  bins_df <- read_csv(file.path(INF_DIR, "duration_bins_retracted.csv"), show_col_types = FALSE)
  rcs_df  <- read_csv(file.path(INF_DIR, "rcs_lbw_curve_inf.csv"), show_col_types = FALSE)
  hist_df <- read_csv(HIST_CSV, show_col_types = FALSE)

  # a) Boxplot summary (refined Lancet muted tints)
  box_df <- box_df %>%
    mutate(
      x = 1:4,
      lbl = c("Korea VitalDB\n(per surg. min)", "US MOVER\n(n=484)", "China other\n(n=10,971)", "China retracted\nupper (n=1,499)"),
      col = c(C_TEAL, C_BLUE, C_GRAY, C_RED),
      fill_col = c("#DDECE8", "#DDE7F0", "#E6E9ED", "#F4DCD9"),
      med_lbl = sprintf("%.3f", med)
    )

  pa <- ggplot(box_df, aes(x = x)) +
    geom_hline(yintercept = 0.20, linetype = "dashed", colour = C_TEAL, linewidth = 0.45) +
    geom_segment(aes(x = x, xend = x, y = whislo, yend = whishi), colour = "#333F4D", linewidth = 0.45) +
    geom_segment(aes(x = x - 0.11, xend = x + 0.11, y = whislo, yend = whislo), colour = "#333F4D", linewidth = 0.45) +
    geom_segment(aes(x = x - 0.11, xend = x + 0.11, y = whishi, yend = whishi), colour = "#333F4D", linewidth = 0.45) +
    geom_rect(aes(xmin = x - 0.22, xmax = x + 0.22, ymin = q1, ymax = q3, fill = fill_col, colour = col),
              linewidth = 0.55) +
    geom_segment(aes(x = x - 0.22, xend = x + 0.22, y = med, yend = med), colour = C_INK, linewidth = 0.95) +
    geom_text(aes(y = whishi + 0.024, label = med_lbl, colour = col), vjust = 0,
              fontface = "bold", size = 2.35, family = FONT) +
    annotate("text", x = 1.48, y = 0.218, label = "0.20 ref.", colour = C_TEAL,
             size = 2.1, vjust = 0, hjust = 0.5, family = FONT) +
    scale_fill_identity() +
    scale_colour_identity() +
    scale_x_continuous(breaks = 1:4, labels = box_df$lbl, limits = c(0.48, 4.52), expand = c(0, 0)) +
    scale_y_continuous(limits = c(0, 0.90), breaks = seq(0, 0.9, 0.15), expand = expansion(mult = c(0, 0.02))) +
    labs(x = NULL, y = expression("Remifentanil rate (" * mu * "g kg"^-1 * " LBW min"^-1 * ")")) +
    theme_jca(7.2) +
    theme(plot.margin = margin(12, 8, 4, 6, "pt"))

  # b) Duration-stratified grouped bars: STRICTLY FLUSH edge-to-edge within each quartile (width = 0.34, offset ±0.17)
  bins_df <- bins_df %>% mutate(bin_id = 1:n())
  bin_lbls <- sprintf("%.2f\u2013%.2f h\n(n=%d)", bins_df$dur_min_h, bins_df$dur_max_h, bins_df$n)
  bin_lbls[1] <- sprintf("\u2264%.2f h\n(n=%d)", bins_df$dur_max_h[1], bins_df$n[1])
  bin_lbls[4] <- sprintf("\u2265%.2f h\n(n=%d)", bins_df$dur_min_h[4], bins_df$n[4])
  round_h1 <- function(v) sign(v) * floor(abs(v) * 10 + 0.5000001) / 10
  bars_b <- bind_rows(
    transmute(bins_df, bin_id, Drug = "Remifentanil LBW rate (> vs \u2264 median)", diff = Remi_Rate_Diff,
              x = bin_id - 0.17,
              lbl = ifelse(Remi_Rate_Diff >= 0, sprintf("+%.1f", round_h1(Remi_Rate_Diff)), sprintf("\u2212%.1f", abs(round_h1(Remi_Rate_Diff)))),
              y_txt = ifelse(diff >= 0, diff + 0.95, diff - 0.95)),
    transmute(bins_df, bin_id, Drug = "Propofol (> vs \u2264 median)", diff = Prop_Diff,
              x = bin_id + 0.17,
              lbl = ifelse(Prop_Diff >= 0, sprintf("+%.1f", round_h1(Prop_Diff)), sprintf("\u2212%.1f", abs(round_h1(Prop_Diff)))),
              y_txt = ifelse(diff >= 0, diff + 0.95, diff - 0.95))
  ) %>% mutate(Drug = factor(Drug, levels = c("Remifentanil LBW rate (> vs \u2264 median)",
                                              "Propofol (> vs \u2264 median)")))

  pb <- ggplot(bars_b, aes(x = x, y = diff, fill = Drug)) +
    geom_hline(yintercept = 0, colour = C_INK, linewidth = 0.45) +
    geom_col(width = 0.34, colour = C_INK, linewidth = 0.32) +
    geom_text(aes(y = y_txt, label = lbl, colour = Drug), size = 2.15, family = FONT, vjust = 0.5) +
    scale_fill_manual(values = c(C_RED, "#5C8AB0")) +
    scale_colour_manual(values = c(C_RED, C_BLUE), guide = "none") +
    scale_x_continuous(breaks = 1:4, labels = bin_lbls, limits = c(0.45, 4.55), expand = c(0, 0)) +
    scale_y_continuous(limits = c(-14, 24), breaks = seq(-10, 20, 5), expand = c(0, 0)) +
    labs(x = NULL, y = expression("Crude >80 U L"^-1 * " risk diff. (pp)"), fill = NULL) +
    theme_jca(7.2) +
    theme(
      legend.position = c(0.03, 0.98),
      legend.justification = c(0, 1),
      legend.key.height = unit(8, "pt"),
      legend.key.width = unit(10, "pt"),
      legend.text = element_text(size = 6.4),
      plot.margin = margin(12, 6, 4, 8, "pt")
    )

  # c) Adjusted RCS + STRICTLY FLUSH histogram (zero gap between adjacent bins!)
  bin_w <- median(diff(sort(hist_df$bin_center)))
  hist_scaled <- hist_df %>% mutate(y_bar = count / max(count) * 19.5)
  pc <- ggplot() +
    geom_col(data = hist_scaled, aes(x = bin_center, y = y_bar),
             width = bin_w, fill = "#DCE3EC", colour = "#9FB0C4", linewidth = 0.20) +
    geom_vline(xintercept = 0.20, linetype = "dashed", colour = C_TEAL, linewidth = 0.48) +
    geom_vline(xintercept = 0.3623, linetype = "dotted", colour = C_RED, linewidth = 0.62) +
    geom_vline(xintercept = 0.5359, linetype = "dotted", colour = C_GRAY, linewidth = 0.52) +
    geom_ribbon(data = rcs_df, aes(x = remi_lbw, ymin = 100 * prob_lo, ymax = 100 * prob_hi),
                fill = C_BLUE, alpha = 0.16) +
    geom_line(data = rcs_df, aes(x = remi_lbw, y = 100 * prob), colour = C_NAVY, linewidth = 0.92) +
    annotate("text", x = 0.208, y = 61.5,
             label = "n=1,499 retracted upper abd.\nOverall P=0.0012, Nonlin. P=0.015\nMonotonic rise across P10\u2013P90",
             hjust = 0, vjust = 1, size = 2.02, family = FONT, colour = C_INK) +
    annotate("text", x = 0.371, y = 41.0, label = "Median\n0.362",
             hjust = 0, vjust = 0.5, size = 2.05, family = FONT, colour = C_RED, fontface = "bold") +
    annotate("text", x = 0.544, y = 51.5, label = "P90\n0.536",
             hjust = 0, vjust = 0.5, size = 2.05, family = FONT, colour = C_GRAY) +
    scale_x_continuous(limits = c(0.11, 0.69), breaks = seq(0.2, 0.6, 0.1), expand = c(0, 0)) +
    scale_y_continuous(limits = c(0, 64), breaks = seq(0, 60, 10), expand = c(0, 0)) +
    labs(x = expression("Remifentanil rate (" * mu * "g kg"^-1 * " LBW min"^-1 * ")"),
         y = expression("Predicted >80 U L"^-1 * " risk (%)")) +
    theme_jca(7.2) +
    theme(plot.margin = margin(10, 8, 6, 6, "pt"))

  # d) 8-cohort forest (refined muted Lancet color, zero zebra stripes)
  keep <- tribble(
    ~label, ~or, ~lo, ~hi, ~col, ~shp,
    "China retracted upper (+0.1 LBW)", 1.145, 1.040, 1.262, C_RED,  18,
    "China retracted upper (+1 mg)",    1.210, 1.101, 1.330, C_RED,  18,
    "China cholecystectomy (+0.1 LBW)", 0.929, 0.865, 0.997, C_GOLD, 16,
    "China non-upper abd. (+1 mg)",     1.036, 0.960, 1.118, C_GRAY, 16,
    "Austria SICdb ICU (+1 ln[1+mg])",  1.400, 1.197, 1.638, C_PLUM, 15,
    "US MOVER (+0.1 LBW)",              0.772, 0.508, 1.171, C_BLUE, 16,
    "Korea VitalDB (+1 mg)",            1.000, 0.887, 1.129, C_TEAL, 16,
    "Korea INSPIRE (+1 ng/mL TCI)",     0.806, 0.550, 1.182, C_TEAL, 16
  ) %>%
    mutate(yi = rev(1:n()),
           txt = ifelse(grepl("cholecystectomy", label),
                        sprintf("%.3f (%.3f\u2013%.3f)", or, lo, hi),
                        sprintf("%.2f (%.2f\u2013%.2f)", or, lo, hi)))

  pd_for <- ggplot(keep, aes(x = or, y = yi)) +
    geom_vline(xintercept = 1.0, linetype = "dashed", colour = "#64748B", linewidth = 0.45) +
    geom_errorbar(aes(xmin = lo, xmax = hi, colour = col), orientation = "y", width = 0.20, linewidth = 0.62) +
    geom_point(aes(colour = col, shape = shp), size = 2.15) +
    scale_colour_identity() +
    scale_shape_identity() +
    scale_x_log10(breaks = c(0.5, 1.0, 1.5, 2.0), labels = c("0.5", "1.0", "1.5", "2.0")) +
    scale_y_continuous(breaks = keep$yi, labels = keep$label, limits = c(0.45, 8.75), expand = c(0, 0)) +
    coord_cartesian(xlim = c(0.46, 2.02)) +
    labs(x = "Adjusted odds ratio (95% CI)", y = NULL) +
    theme_jca(7.2) +
    theme(
      axis.line.y = element_blank(),
      axis.ticks.y = element_blank(),
      axis.text.y = element_text(size = 6.4, hjust = 1, margin = margin(r = 3)),
      plot.margin = margin(10, 2, 6, 2, "pt")
    )

  pd_tbl <- ggplot(keep, aes(y = yi)) +
    geom_text(aes(x = 0.04, label = txt), hjust = 0, size = 2.15, family = FONT, colour = C_INK) +
    annotate("text", x = 0.04, y = 8.68, label = "aOR (95% CI)", hjust = 0, vjust = 0,
             fontface = "bold", size = 2.1, family = FONT, colour = C_INK) +
    scale_x_continuous(limits = c(0, 1), expand = c(0, 0)) +
    scale_y_continuous(limits = c(0.45, 8.75), expand = c(0, 0)) +
    coord_cartesian(clip = "off") +
    theme_void(base_family = FONT) +
    theme(plot.margin = margin(10, 4, 21, 0, "pt"))

  grid.newpage()
  pushViewport(viewport(x = 0.00, y = 0.51, width = 0.49, height = 0.48, just = c("left", "bottom")))
  print(pa, newpage = FALSE); panel_label("a", 0.015, 0.99); popViewport()

  pushViewport(viewport(x = 0.50, y = 0.51, width = 0.495, height = 0.48, just = c("left", "bottom")))
  print(pb, newpage = FALSE); panel_label("b", 0.01, 0.99); popViewport()

  pushViewport(viewport(x = 0.00, y = 0.00, width = 0.43, height = 0.49, just = c("left", "bottom")))
  print(pc, newpage = FALSE); panel_label("c", 0.015, 0.99); popViewport()

  pushViewport(viewport(x = 0.445, y = 0.00, width = 0.415, height = 0.49, just = c("left", "bottom")))
  print(pd_for, newpage = FALSE); panel_label("d", 0.01, 0.99); popViewport()

  pushViewport(viewport(x = 0.86, y = 0.00, width = 0.135, height = 0.49, just = c("left", "bottom")))
  print(pd_tbl, newpage = FALSE); popViewport()
}

# =============================================================================
# FIGURE 3: HLICA DOTPLOT, EDGER FOREST, VISIUM SPATIAL + BARS, GTEX MR
# =============================================================================
draw_fig3 <- function() {
  hl        <- read_csv(file.path(BIO_DIR, "hlica_subtype_target_localization.csv"), show_col_types = FALSE)
  e1        <- read_csv(file.path(BIO_DIR, "gse126848_edger_ql_targets.csv"), show_col_types = FALSE)
  e2        <- read_csv(file.path(BIO_DIR, "gse289173_pseudobulk_edger_all.csv"), show_col_types = FALSE)
  e3        <- read_csv(file.path(BIO_DIR, "gse151648_edger_ql_targets.csv"), show_col_types = FALSE)
  vis_spots <- read_csv(file.path(BIO_DIR, "visium_gse192742_representative_spots.csv"), show_col_types = FALSE)
  vis_agg   <- read_csv(file.path(BIO_DIR, "visium_gse192742_portal_enrichment_summary.csv"), show_col_types = FALSE)
  mr_df     <- read_csv(file.path(BIO_DIR, "mr_gtex_onek1k_frozen.csv"), show_col_types = FALSE)

  # a) HLiCA dotplot (refined single-hue navy-teal luminance ramp + crimson Dual+ diamond)
  lin_keys <- c("Vascular Smooth Muscle Cell", "Hepatic Artery", "Periportal LSEC",
                "Hepatic Stellate Cell", "Periportal Hepatocyte")
  lin_lbls <- c("VSMC (15,565 / 25)", "Hepatic Artery EC (23,338 / 53)",
                "Periportal LSEC (28,272 / 79)", "HSC (10,392 / 54)",
                "Periportal Hep. (86,208 / 55)")
  genes <- c("OPRM1", "CACNA1C", "ADRA1A", "CACNA1C_and_ADRA1A_dual",
             "KLF2", "NOS3", "ENTPD1", "NT5E", "ADA")
  gene_expr <- expression(
    italic("OPRM1") * " (Ctrl)", italic("CACNA1C"), italic("ADRA1A"),
    "Dual+", italic("KLF2"), italic("NOS3"), italic("ENTPD1"), italic("NT5E"), italic("ADA")
  )

  hl_sub <- hl %>%
    filter(subtype %in% lin_keys, gene %in% genes) %>%
    mutate(
      xi = match(gene, genes),
      yi = match(subtype, rev(lin_keys)),
      is_dual = gene == "CACNA1C_and_ADRA1A_dual",
      logcpm = log10(1.0 + pmax(0, ifelse(is.na(cpm_median), 0, cpm_median))),
      pct = pct_cells_median
    )
  hl_dots <- hl_sub %>% filter(!is_dual)
  hl_dual <- hl_sub %>% filter(is_dual)

  pa <- ggplot() +
    geom_point(data = hl_dots, aes(x = xi, y = yi, size = pct, fill = logcpm),
               shape = 21, colour = C_INK, stroke = 0.40) +
    geom_point(data = hl_dual, aes(x = xi, y = yi, size = pct),
               shape = 23, fill = C_RED, colour = C_INK, stroke = 0.45, show.legend = FALSE) +
    scale_fill_gradientn(colours = c("#F7F9FB", "#C9DBE6", "#6D9BB8", "#2B5B84", "#152C47"),
                         limits = c(0, 3.0), oob = squish, name = expression("log"[10] * "(1 + CPM)")) +
    scale_size_area(max_size = 6.0, breaks = c(10, 40, 80), limits = c(0, 95),
                    name = "Detected (%)") +
    guides(size = guide_legend(override.aes = list(shape = 21, fill = "#CBD5E1", colour = C_INK))) +
    scale_x_continuous(breaks = 1:9, labels = gene_expr, limits = c(0.4, 9.6), expand = c(0, 0)) +
    scale_y_continuous(breaks = 1:5, labels = rev(lin_lbls), limits = c(0.4, 5.6), expand = c(0, 0)) +
    labs(x = NULL, y = NULL,
         subtitle = "VSMC vs HSC paired Wilcoxon: CACNA1C P=1.2e-6, ADRA1A P=2.4e-7") +
    theme_jca(7.0) +
    theme(
      axis.text.x = element_text(angle = 36, hjust = 1, vjust = 1, size = 6.2),
      axis.text.y = element_text(size = 6.3),
      legend.box = "vertical",
      legend.position = "right",
      legend.spacing.y = unit(3, "pt"),
      legend.key.height = unit(7.5, "pt"),
      legend.key.width = unit(7.5, "pt"),
      legend.text = element_text(size = 5.8),
      legend.title = element_text(size = 6.0),
      plot.subtitle = element_text(size = 5.9, colour = "#333F4D", margin = margin(b = 2)),
      plot.margin = margin(10, 2, 2, 4, "pt")
    )

  # b) Donor-level edgeR log2FC forest (muted Lancet hues, zero zebra bands)
  rows_b <- bind_rows(
    e1 %>% filter(contrast == "NAFL_vs_Obese", gene == "NOS3") %>% mutate(lbl = "Bulk NAFL NOS3 (GSE126848)", col = C_BLUE),
    e1 %>% filter(contrast == "NAFL_vs_Obese", gene == "KLF2") %>% mutate(lbl = "Bulk NAFL KLF2 (GSE126848)", col = C_BLUE),
    e1 %>% filter(contrast == "NASH_vs_NAFL",  gene == "NT5E") %>% mutate(lbl = "Bulk NASH NT5E (GSE126848)", col = C_BLUE),
    e2 %>% filter(lineage == "Hepatocyte", contrast == "MASLD_vs_Control", gene == "NT5E") %>% mutate(lbl = "snRNA Hep NT5E (GSE289173)", col = C_RED),
    e2 %>% filter(lineage == "Hepatocyte", contrast == "MASLD_vs_Control", gene == "ADA")  %>% mutate(lbl = "snRNA Hep ADA (GSE289173)",  col = C_RED),
    e2 %>% filter(lineage == "Endothelial", contrast == "MASLD_vs_Control", gene == "KLF2") %>% mutate(lbl = "snRNA EC KLF2 (GSE289173)", col = C_TEAL),
    e2 %>% filter(lineage == "Endothelial", contrast == "MASLD_vs_Control", gene == "NOS3") %>% mutate(lbl = "snRNA EC NOS3 (GSE289173)", col = C_TEAL),
    e3 %>% filter(term == "Post_vs_Pre_Overall40", gene == "KLF2") %>% mutate(lbl = "IRI Reperf. KLF2 (GSE151648)", col = C_PLUM),
    e3 %>% filter(term == "Post_vs_Pre_Overall40", gene == "NOS3") %>% mutate(lbl = "IRI Reperf. NOS3 (GSE151648)", col = C_PLUM),
    e3 %>% filter(term == "Post_vs_Pre_Overall40", gene == "NT5E") %>% mutate(lbl = "IRI Reperf. NT5E (GSE151648)", col = C_PLUM)
  ) %>%
    mutate(yi = rev(1:n()))

  pb <- ggplot(rows_b, aes(x = logFC, y = yi)) +
    geom_hline(yintercept = c(3.5, 5.5, 7.5), colour = "#DCE2EA", linewidth = 0.35, linetype = "dotted") +
    geom_vline(xintercept = 0, linetype = "dashed", colour = "#64748B", linewidth = 0.45) +
    geom_errorbar(aes(xmin = ci_lo, xmax = ci_hi, colour = col), orientation = "y", width = 0.22, linewidth = 0.60) +
    geom_point(aes(colour = col), size = 1.95) +
    scale_colour_identity() +
    scale_y_continuous(breaks = rows_b$yi, labels = rows_b$lbl, limits = c(0.4, 10.6), expand = c(0, 0)) +
    scale_x_continuous(limits = c(-2.15, 2.15), breaks = seq(-2, 2, 1), expand = c(0, 0)) +
    labs(x = expression("Donor-level edgeR log"[2] * "FC (approx. 95% CI)"), y = NULL) +
    theme_jca(7.0) +
    theme(
      axis.line.y = element_blank(),
      axis.ticks.y = element_blank(),
      axis.text.y = element_text(size = 6.2, hjust = 1),
      plot.margin = margin(10, 6, 4, 2, "pt")
    )

  # c1) Visium spatial map (muted scientific zonal colors + crisp black CACNA1C+ rings)
  j18 <- vis_spots %>%
    filter(sample == "JBO18") %>%
    mutate(zonationGroup = factor(zonationGroup, levels = c("Central", "Mid", "Periportal", "Portal")))
  cac_pos <- j18 %>% filter(log1p_CACNA1C > 0)

  pc1 <- ggplot(j18, aes(x = px_col, y = px_row)) +
    geom_point(aes(colour = zonationGroup), size = 0.88, alpha = 0.88, shape = 16) +
    geom_point(data = cac_pos, aes(shape = "CACNA1C+"), size = 2.2,
               colour = C_INK, fill = NA, stroke = 0.60) +
    scale_colour_manual(values = c(Central = "#48749E", Mid = "#D6DCE4",
                                   Periportal = "#D4A44C", Portal = C_RED),
                        name = NULL) +
    scale_shape_manual(values = c(`CACNA1C+` = 21), name = NULL) +
    scale_y_reverse() +
    coord_fixed(clip = "off") +
    labs(title = "Visium JBO18 (0 OPRM1 spots)", x = NULL, y = NULL) +
    guides(
      colour = guide_legend(order = 1, nrow = 2, override.aes = list(size = 1.9)),
      shape  = guide_legend(order = 2, override.aes = list(size = 2.1))
    ) +
    theme_jca(6.8) +
    theme(
      axis.text = element_blank(),
      axis.ticks = element_blank(),
      axis.line = element_line(linewidth = 0.42, colour = C_INK),
      plot.title = element_text(size = 6.8, margin = margin(b = 2)),
      legend.position = "bottom",
      legend.box = "horizontal",
      legend.margin = margin(t = -2, b = 0),
      legend.text = element_text(size = 5.6),
      legend.key.size = unit(6, "pt"),
      plot.margin = margin(10, 2, 2, 4, "pt")
    )

  # c2) Visium portal/central bars
  vg <- c("MYH11", "NOTCH3", "CACNA1C", "ACTA2", "KLF2", "ENTPD1", "NOS3", "OPRM1")
  vsub <- vis_agg %>%
    filter(gene %in% vg) %>%
    mutate(
      gene_f = factor(gene, levels = rev(vg)),
      yi = as.numeric(gene_f),
      fil = case_when(
        gene %in% c("CACNA1C", "MYH11", "NOTCH3") ~ C_RED,
        gene == "OPRM1" ~ C_GRAY,
        TRUE ~ C_BLUE
      ),
      lbl = sprintf("%.1f\u00d7", portal_to_central_ratio)
    )
  v_expr <- lapply(rev(vg), function(g) bquote(italic(.(g))))

  pc2 <- ggplot(vsub, aes(x = portal_to_central_ratio, y = yi, fill = fil)) +
    geom_vline(xintercept = 1.0, linetype = "dashed", colour = "#64748B", linewidth = 0.45) +
    geom_col(aes(width = 0.62), orientation = "y", colour = C_INK, linewidth = 0.28) +
    geom_text(aes(x = portal_to_central_ratio * 1.15, label = lbl), hjust = 0,
              size = 2.05, family = FONT, colour = C_INK) +
    scale_fill_identity() +
    scale_x_log10(limits = c(0.5, 420), breaks = c(1, 10, 100),
                  labels = c(expression(10^0), expression(10^1), expression(10^2)),
                  expand = c(0, 0)) +
    scale_y_continuous(breaks = 1:8, labels = do.call(expression, v_expr),
                       limits = c(0.4, 8.6), expand = c(0, 0)) +
    labs(x = "Portal / central ratio", y = NULL) +
    theme_jca(7.0) +
    theme(
      axis.text.y = element_text(size = 6.2),
      plot.margin = margin(14, 6, 8, 2, "pt")
    )

  # d) GTEx cis-MR forest (zero zebra stripes)
  gtex <- mr_df %>%
    filter(grepl("GTEx", source)) %>%
    mutate(
      yi = rev(1:n()),
      col = ifelse(gene == "CACNA1C", C_BLUE, C_TEAL),
      tissue = gsub("_", " ", gsub("Artery_", "", cell_or_tissue)),
      lbl = sprintf("%s %s \u2192 %s", gene, tissue, outcome),
      lo = beta_mr - 1.96 * se_mr,
      hi = beta_mr + 1.96 * se_mr
    )

  pd <- ggplot(gtex, aes(x = beta_mr, y = yi)) +
    geom_vline(xintercept = 0, linetype = "dashed", colour = "#64748B", linewidth = 0.45) +
    geom_errorbar(aes(xmin = lo, xmax = hi, colour = col), orientation = "y", width = 0.22, linewidth = 0.60) +
    geom_point(aes(colour = col), shape = 21, fill = "white", size = 1.95, stroke = 0.70) +
    scale_colour_identity() +
    scale_y_continuous(breaks = gtex$yi, labels = gtex$lbl, limits = c(0.4, nrow(gtex) + 0.6), expand = c(0, 0)) +
    scale_x_continuous(limits = c(-1.05, 1.05), breaks = seq(-1.0, 1.0, 0.5), expand = c(0, 0)) +
    labs(x = expression("GTEx cis-MR " * beta * " (95% CI, all P > 0.22)"), y = NULL) +
    theme_jca(7.0) +
    theme(
      axis.line.y = element_blank(),
      axis.ticks.y = element_blank(),
      axis.text.y = element_text(size = 6.0, hjust = 1),
      plot.margin = margin(10, 6, 4, 2, "pt")
    )

  grid.newpage()
  pushViewport(viewport(x = 0.00, y = 0.51, width = 0.55, height = 0.48, just = c("left", "bottom")))
  print(pa, newpage = FALSE); panel_label("a", 0.015, 0.99); popViewport()

  pushViewport(viewport(x = 0.55, y = 0.51, width = 0.45, height = 0.48, just = c("left", "bottom")))
  print(pb, newpage = FALSE); panel_label("b", 0.01, 0.99); popViewport()

  pushViewport(viewport(x = 0.00, y = 0.00, width = 0.30, height = 0.49, just = c("left", "bottom")))
  print(pc1, newpage = FALSE); panel_label("c", 0.02, 0.99); popViewport()

  pushViewport(viewport(x = 0.30, y = 0.00, width = 0.25, height = 0.49, just = c("left", "bottom")))
  print(pc2, newpage = FALSE); popViewport()

  pushViewport(viewport(x = 0.55, y = 0.00, width = 0.45, height = 0.49, just = c("left", "bottom")))
  print(pd, newpage = FALSE); panel_label("d", 0.01, 0.99); popViewport()
}

# =============================================================================
# FIGURE 4: 3D ANATOMICAL CFD VESSEL, PK WINDOWS, FLUSH 3D BARS, FLUSH TAWSS, 0D
# =============================================================================
draw_fig4 <- function() {
  pk  <- read_csv(file.path(INF_DIR, "pk_scenario_inputs_outputs_inf.csv"), show_col_types = FALSE)
  c3d <- read_csv(file.path(CFD_DIR, "coupled_3d0d_pulsatile_results.csv"), show_col_types = FALSE)
  sw  <- read_csv(file.path(CFD_DIR, "factorial_0d_habr_sweep.csv"), show_col_types = FALSE)
  v3d <- read_rgb_raster(VESSEL3D_RGB, VESSEL3D_DIM)
  g_v3d <- rasterGrob(v3d, interpolate = TRUE)

  # a) Embedded 4-state (2x2) 3D Couinaud hepatic arterial tree colored by CFD peak velocity + shared colorbar
  vmin <- 0.65
  vmax <- 1.85
  cb_df <- tibble(y = seq(vmin, vmax, length.out = 256))
  pa <- ggplot() +
    annotation_custom(g_v3d, xmin = 0.028, xmax = 0.995, ymin = 0.010, ymax = 0.972) +
    scale_x_continuous(limits = c(0, 1), expand = c(0, 0)) +
    scale_y_continuous(limits = c(0, 1), expand = c(0, 0)) +
    theme_void(base_family = FONT) +
    theme(plot.margin = margin(2, 0, 2, 2, "pt"))

  # Matching vertical CFD velocity colorbar right next to 4-state 3D grid (exact V_MIN=0.65..V_MAX=1.85 LUT)
  pa_cb <- ggplot(cb_df, aes(x = 1, y = y, fill = y)) +
    geom_tile(width = 1) +
    scale_fill_gradientn(
      colours = c("#173673", "#2B70B8", "#57ABAB", "#E8BD4F", "#D96E30", "#A81421"),
      values  = c(0.00, 0.24, 0.36, 0.46, 0.68, 1.00),
      limits  = c(vmin, vmax), guide = "none"
    ) +
    scale_x_continuous(expand = c(0, 0)) +
    scale_y_continuous(position = "right", breaks = c(0.7, 1.0, 1.3, 1.6, 1.8),
                       labels = sprintf("%.1f", c(0.7, 1.0, 1.3, 1.6, 1.8)), expand = c(0, 0)) +
    labs(x = NULL, y = expression("Centerline |u|"[peak] * " (m s"^-1 * ")")) +
    theme_jca(6.5) +
    theme(
      axis.line.x = element_blank(),
      axis.ticks.x = element_blank(),
      axis.text.x = element_blank(),
      axis.line.y = element_line(colour = C_INK, linewidth = 0.35),
      axis.ticks.y = element_line(colour = C_INK, linewidth = 0.35),
      axis.text.y = element_text(size = 5.7),
      axis.title.y.right = element_text(size = 5.9, margin = margin(l = 2)),
      panel.border = element_rect(fill = NA, colour = C_INK, linewidth = 0.35),
      plot.margin = margin(20, 4, 10, 0, "pt")
    )

  # b) Hu et al. measured CaV1.2 inhibition (±SEM) + Eleveld 2017 windows
  ic50 <- 38.90
  hu <- tibble(x = c(1.21, 4.84, 19.4), y = c(19.87, 30.81, 47.37), err = c(4.20, 4.86, 6.10))
  e_med <- pk %>% filter(grepl("Median", Scenario), Model == "Eleveld2017_Published") %>% slice(1)
  e_p90 <- pk %>% filter(grepl("P90", Scenario), Model == "Eleveld2017_Published") %>% slice(1)
  win <- tibble(
    grp = factor(c("Eleveld Median (4.95\u201311.37 nM)", "Eleveld PK P90 (7.77\u201314.69 nM)"),
                 levels = c("Eleveld Median (4.95\u201311.37 nM)", "Eleveld PK P90 (7.77\u201314.69 nM)")),
    xe = c(e_med$Cu_end_nM_base, e_p90$Cu_end_nM_base),
    xp = c(e_med$Cu_peak_nM_base, e_p90$Cu_peak_nM_base),
    ybar = c(6.5, 12.5)
  )

  pb <- ggplot() +
    geom_rect(data = win, aes(xmin = xe, xmax = xp, ymin = 0, ymax = 62, fill = grp), alpha = 0.13, show.legend = FALSE) +
    geom_vline(xintercept = ic50, linetype = "dashed", colour = "#64748B", linewidth = 0.45) +
    annotate("text", x = ic50 * 0.88, y = 26.5, label = "Reported\nIC\u2085\u2080\n38.9 nM",
             hjust = 1, vjust = 0.5, size = 1.95, family = FONT, colour = C_GRAY) +
    geom_line(data = hu, aes(x = x, y = y), linetype = "dotted", colour = C_GRAY, linewidth = 0.50) +
    geom_errorbar(data = hu, aes(x = x, ymin = y - err, ymax = y + err), width = 0.08, colour = C_INK, linewidth = 0.52) +
    geom_point(data = hu, aes(x = x, y = y, shape = "Hu et al. human VSMC (\u00b1SEM)"),
               colour = C_INK, fill = C_INK, size = 2.05) +
    geom_segment(data = win, aes(x = xe, xend = xp, y = ybar, yend = ybar, colour = grp), linewidth = 1.05) +
    geom_point(data = win, aes(x = xe, y = ybar, colour = grp), shape = 21, fill = "white", size = 1.8, stroke = 0.80, show.legend = FALSE) +
    geom_point(data = win, aes(x = xp, y = ybar, colour = grp), shape = 16, size = 2.0, show.legend = FALSE) +
    scale_fill_manual(values = c(C_BLUE, C_RED)) +
    scale_colour_manual(values = c(C_BLUE, C_RED), name = NULL) +
    scale_shape_manual(values = c(18), name = NULL) +
    scale_x_log10(limits = c(0.5, 80), breaks = c(1, 10), labels = c(expression(10^0), expression(10^1)), expand = c(0, 0)) +
    annotation_logticks(sides = "b", linewidth = 0.32, short = unit(1.1, "pt"), mid = unit(1.8, "pt"), long = unit(0, "pt"), colour = C_INK) +
    scale_y_continuous(limits = c(0, 62), breaks = seq(0, 60, 10), expand = c(0, 0)) +
    labs(x = "Unbound remifentanil (nM)", y = "CaV1.2 peak current inhibition (%)") +
    theme_jca(6.9) +
    theme(
      legend.position = c(0.03, 0.98),
      legend.justification = c(0, 1),
      legend.spacing.y = unit(-2, "pt"),
      legend.key.height = unit(7.5, "pt"),
      legend.text = element_text(size = 5.7),
      plot.margin = margin(10, 6, 2, 4, "pt")
    )

  # c) 6 direct 3D S=0.50 scenarios horizontal grouped bars: STRICTLY FLUSH (width = 0.34, offset ±0.17)
  s50 <- c3d %>% filter(S == 0.50)
  lbls_c <- c(
    "Compressed only (d=0)",
    "d=0.20, r=1 (MAP 60.0)",
    "d=0.20, r=0 (stiff LHA)",
    "d=0.20, r=1 + NE (MAP 68.7)",
    "SYS_iso (CO- & MAP-matched)",
    "MAP clamped 73 (CO 6.94)"
  )
  s50$lbl <- factor(lbls_c, levels = rev(lbls_c))
  bars_c <- bind_rows(
    transmute(s50, lbl, yi = as.numeric(lbl) + 0.17, Branch = "LHA flow \u0394%", val = dQ_L_3D_pct_vs_comp,
              v_lbl = sprintf("%+.1f%%", dQ_L_3D_pct_vs_comp),
              x_txt = val + ifelse(val >= 0, 1.0, -1.0),
              hjust = ifelse(val >= 0, 0, 1)),
    transmute(s50, lbl, yi = as.numeric(lbl) - 0.17, Branch = "RHA flow \u0394%", val = dQ_R_3D_pct_vs_comp,
              v_lbl = NA_character_, x_txt = NA_real_, hjust = 0)
  ) %>% mutate(Branch = factor(Branch, levels = c("LHA flow \u0394%", "RHA flow \u0394%")))

  pc <- ggplot(bars_c, aes(x = val, y = yi, fill = Branch)) +
    geom_vline(xintercept = 0, linetype = "dashed", colour = "#64748B", linewidth = 0.45) +
    geom_col(aes(width = 0.34), orientation = "y", colour = C_INK, linewidth = 0.28) +
    geom_text(data = filter(bars_c, !is.na(v_lbl)),
              aes(x = x_txt, y = yi, label = v_lbl, hjust = hjust),
              colour = C_RED, fontface = "bold", size = 2.0, family = FONT) +
    scale_fill_manual(values = c(C_RED, "#5C8AB0"), name = NULL) +
    scale_x_continuous(limits = c(-34, 30), breaks = seq(-30, 30, 10), expand = c(0, 0)) +
    scale_y_continuous(breaks = 1:6, labels = levels(s50$lbl), limits = c(0.4, 6.6), expand = c(0, 0)) +
    labs(x = "3D mean flow change vs compressed baseline (%)", y = NULL) +
    theme_jca(6.9) +
    theme(
      axis.text.y = element_text(size = 6.1),
      legend.position = c(0.98, 0.98),
      legend.justification = c(1, 1),
      legend.key.size = unit(7, "pt"),
      legend.text = element_text(size = 5.8),
      plot.margin = margin(8, 6, 4, 2, "pt")
    )

  # d) TAWSS + OSI: STRICTLY FLUSH 3-bar clusters (width = 0.24, offsets -0.24 / 0 / +0.24)
  d_sub <- s50 %>% slice(1:5) %>% mutate(case = factor(c("Base", "r=1", "r=0", "NE", "SYS_iso"),
                                                        levels = c("Base", "r=1", "r=0", "NE", "SYS_iso")),
                                         xi = as.numeric(case))
  bars_d <- bind_rows(
    transmute(d_sub, xi = xi - 0.24, Loc = "LHA throat", val = TAWSS_throat_Pa),
    transmute(d_sub, xi = xi,        Loc = "Post-LHA (4D)", val = TAWSS_post_LHA_Pa),
    transmute(d_sub, xi = xi + 0.24, Loc = "RHA control", val = TAWSS_hom_RHA_Pa)
  ) %>% mutate(Loc = factor(Loc, levels = c("LHA throat", "Post-LHA (4D)", "RHA control")))
  osi_lbl <- d_sub %>%
    mutate(ytop = pmax(TAWSS_throat_Pa, TAWSS_post_LHA_Pa, TAWSS_hom_RHA_Pa) + 0.45,
           txt = sprintf("OSI\n%.4f", OSI_post_LHA))

  pd <- ggplot() +
    geom_col(data = bars_d, aes(x = xi, y = val, fill = Loc), width = 0.24, colour = C_INK, linewidth = 0.28) +
    geom_text(data = osi_lbl, aes(x = xi, y = ytop, label = txt), vjust = 0, size = 1.85, family = FONT, colour = C_INK) +
    annotate("text", x = 5.38, y = 18.2, label = "RHA OSI \u2248 0.00004 (exploratory)",
             hjust = 1, vjust = 1, size = 1.85, family = FONT, colour = C_BLUE) +
    scale_fill_manual(values = c(C_NAVY, C_RED, "#6E99BD"), name = NULL) +
    scale_x_continuous(breaks = 1:5, labels = c("Base", "r=1", "r=0", "NE", "SYS_iso"),
                       limits = c(0.45, 5.55), expand = c(0, 0)) +
    scale_y_continuous(limits = c(0, 22.5), breaks = seq(0, 20, 5), expand = c(0, 0)) +
    labs(x = NULL, y = "TAWSS (Pa)") +
    theme_jca(6.9) +
    theme(
      legend.position = c(0.02, 0.99),
      legend.justification = c(0, 1),
      legend.direction = "horizontal",
      legend.key.size = unit(6.5, "pt"),
      legend.text = element_text(size = 5.6),
      plot.margin = margin(8, 4, 4, 6, "pt")
    )

  # e) 3 0D sweep heatmaps (refined Lancet muted navy-ivory-brick diverging palette)
  modes_e <- list(
    list(sm = "CO_fixed",    nm = "no_NE", title = "CO fixed, no NE"),
    list(sm = "CO_fixed",    nm = "NE_T2", title = "CO fixed + NE (T2)"),
    list(sm = "MAP_clamped", nm = "no_NE", title = "MAP clamped 73 mmHg")
  )
  d_vals <- c(0.1, 0.2, 0.3)
  r_vals <- c(0.0, 0.25, 0.5, 1.0)
  pe_list <- vector("list", 3)

  for (idx in 1:3) {
    me <- modes_e[[idx]]
    sub <- sw %>%
      filter(HABR == "on_phi0.50", S == 0.50, support_mode == me$sm, ne_mode == me$nm,
             d %in% d_vals, r %in% r_vals) %>%
      mutate(
        di = factor(sprintf("%d%%", round(d * 100)), levels = c("10%", "20%", "30%")),
        ri = factor(ifelse(r %in% c(0, 1), sprintf("%.1f", r), sprintf("%.2f", r)),
                    levels = c("0.0", "0.25", "0.50", "1.0")),
        star = (d == 0.2) & ((me$sm == "CO_fixed" & me$nm == "no_NE" & r %in% c(0.0, 1.0)) | (r == 1.0)),
        lbl = paste0(sprintf("%+.1f%%", dQ_L_pct_vs_comp), ifelse(star, "*", "")),
        txt_col = ifelse(dQ_L_pct_vs_comp <= -26 | dQ_L_pct_vs_comp >= 24, "#FFFFFF", C_INK)
      )
    p_hm <- ggplot(sub, aes(x = di, y = ri, fill = dQ_L_pct_vs_comp)) +
      geom_tile(colour = "white", linewidth = 0.55) +
      geom_text(aes(label = lbl, colour = txt_col), fontface = "bold", size = 2.05, family = FONT) +
      scale_colour_identity() +
      scale_fill_gradientn(
        colours = c("#183A61", "#356696", "#78A4C7", "#CBDCEB", "#F9F9F9", "#E9C5B9", "#C56B5B", "#8F2224"),
        values = rescale(c(-50, -35, -20, -8, 0, 10, 20, 30), from = c(-50, 30)),
        limits = c(-50, 30), oob = squish, guide = "none"
      ) +
      scale_x_discrete(expand = c(0, 0)) +
      scale_y_discrete(expand = c(0, 0)) +
      labs(
        title = me$title,
        x = if (idx == 2) "Nominal resistance reduction d (%)" else NULL,
        y = if (idx == 1) "Left-lobe reserve r" else NULL
      ) +
      theme_jca(6.8) +
      theme(
        plot.title = element_text(size = 6.7, margin = margin(b = 2)),
        axis.text = element_text(size = 6.1),
        plot.margin = margin(6, 4, 2, ifelse(idx == 1, 6, 2), "pt")
      )
    pe_list[[idx]] <- p_hm
  }

  grid.newpage()
  pushViewport(viewport(x = 0.00, y = 0.515, width = 0.628, height = 0.485, just = c("left", "bottom")))
  print(pa, newpage = FALSE); panel_label("a", 0.006, 0.992); popViewport()

  pushViewport(viewport(x = 0.625, y = 0.515, width = 0.064, height = 0.485, just = c("left", "bottom")))
  print(pa_cb, newpage = FALSE); popViewport()

  pushViewport(viewport(x = 0.692, y = 0.515, width = 0.308, height = 0.485, just = c("left", "bottom")))
  print(pb, newpage = FALSE); panel_label("b", 0.01, 0.992); popViewport()

  pushViewport(viewport(x = 0.00, y = 0.245, width = 0.54, height = 0.265, just = c("left", "bottom")))
  print(pc, newpage = FALSE); panel_label("c", 0.012, 0.99); popViewport()

  pushViewport(viewport(x = 0.55, y = 0.245, width = 0.45, height = 0.265, just = c("left", "bottom")))
  print(pd, newpage = FALSE); panel_label("d", 0.01, 0.99); popViewport()

  pushViewport(viewport(x = 0.00, y = 0.00, width = 0.36, height = 0.24, just = c("left", "bottom")))
  print(pe_list[[1]], newpage = FALSE); panel_label("e", 0.012, 0.99); popViewport()

  pushViewport(viewport(x = 0.36, y = 0.00, width = 0.32, height = 0.24, just = c("left", "bottom")))
  print(pe_list[[2]], newpage = FALSE); popViewport()

  pushViewport(viewport(x = 0.68, y = 0.00, width = 0.32, height = 0.24, just = c("left", "bottom")))
  print(pe_list[[3]], newpage = FALSE); popViewport()
}

# =============================================================================
# FIGURE S1: CLINICIAN PREFERENCE INSTRUMENTAL VARIABLE
# =============================================================================
draw_figS1 <- function() {
  bins <- read_csv(file.path(INF_DIR, "provider_iv_decile_bins_inf.csv"), show_col_types = FALSE)
  qdf  <- read_csv(file.path(INF_DIR, "provider_iv_quartiles_inf.csv"), show_col_types = FALSE)

  xg <- seq(0.305, 0.515, length.out = 50)
  line_df <- tibble(x = xg, y = 0.38132 + 1.0958 * (xg - 0.38159),
                    Series = "Bin-weighted slope = 1.10 (case-level F=13.91)")

  pa <- ggplot() +
    geom_errorbar(data = bins, aes(x = pref_lbw_wmean, ymin = pmax(0, ret_remi_lbw_lo), ymax = ret_remi_lbw_hi),
                  width = 0.005, colour = C_BLUE, linewidth = 0.55) +
    geom_point(data = bins, aes(x = pref_lbw_wmean, y = ret_remi_lbw_mean, shape = "Clinician bins (n=8 each)"),
               colour = C_BLUE, fill = C_BLUE, size = 2.15) +
    geom_line(data = line_df, aes(x = x, y = y, colour = Series), linewidth = 0.90) +
    annotate("text", x = 0.308, y = 0.68,
             label = "64 clinicians, n=1,148 retracted cases\nBase 2SLS: +4.0 pp (95% CI \u22120.6 to +8.7)",
             hjust = 0, vjust = 1, size = 2.05, family = FONT, colour = "#333F4D") +
    scale_colour_manual(values = C_RED, name = NULL) +
    scale_shape_manual(values = 16, name = NULL) +
    scale_x_continuous(limits = c(0.295, 0.53), breaks = seq(0.30, 0.50, 0.05), expand = c(0, 0)) +
    scale_y_continuous(limits = c(0.24, 0.84), breaks = seq(0.3, 0.8, 0.1), expand = c(0, 0)) +
    labs(x = expression("Clinician non-retracted LBW preference (" * mu * "g kg"^-1 * " LBW min"^-1 * ")"),
         y = expression("Observed retracted upper-abd. rate (" * mu * "g kg"^-1 * " LBW min"^-1 * ")")) +
    theme_jca(7.2) +
    theme(
      legend.position = c(0.03, 0.98),
      legend.justification = c(0, 1),
      legend.spacing.y = unit(-3, "pt"),
      legend.key.height = unit(8, "pt"),
      legend.text = element_text(size = 6.1),
      plot.margin = margin(10, 8, 4, 6, "pt")
    )

  ret_q <- qdf %>% filter(Cohort == "Retracted") %>% mutate(xq = 1:4 - 0.055, Series = "Retracted upper abd. (expanded, n=1,148)")
  nu    <- qdf %>% filter(Cohort == "NonUpper_Ctrl") %>% mutate(xq = 1:4 + 0.055, Series = "Non-upper falsification (n=7,301)")
  qall  <- bind_rows(ret_q, nu) %>%
    mutate(Series = factor(Series, levels = c("Retracted upper abd. (expanded, n=1,148)",
                                              "Non-upper falsification (n=7,301)")),
           lbl = sprintf("%.1f%%", prob))

  pb <- ggplot(qall, aes(x = xq, y = prob, colour = Series, linetype = Series, shape = Series)) +
    geom_errorbar(aes(ymin = lo, ymax = hi), width = 0.12, linewidth = 0.58, linetype = "solid") +
    geom_line(linewidth = 0.85) +
    geom_point(size = 2.2) +
    geom_text(aes(y = hi + 1.5, label = lbl), vjust = 0, size = 2.1, family = FONT, show.legend = FALSE) +
    scale_colour_manual(values = c(C_RED, C_GRAY), name = NULL) +
    scale_linetype_manual(values = c("solid", "dashed"), name = NULL) +
    scale_shape_manual(values = c(15, 16), name = NULL) +
    scale_x_continuous(breaks = 1:4, labels = c("Q1\n(Lowest)", "Q2", "Q3", "Q4\n(Highest)"),
                       limits = c(0.50, 4.50), expand = c(0, 0)) +
    scale_y_continuous(limits = c(0, 44), breaks = seq(0, 40, 10), expand = c(0, 0)) +
    labs(x = "Quartile of clinician non-retracted preference",
         y = expression("Predicted >80 U L"^-1 * " risk (%)")) +
    theme_jca(7.2) +
    theme(
      legend.position = c(0.03, 0.98),
      legend.justification = c(0, 1),
      legend.key.height = unit(8, "pt"),
      legend.text = element_text(size = 6.1),
      plot.margin = margin(10, 8, 4, 6, "pt")
    )

  grid.newpage()
  pushViewport(viewport(x = 0.00, y = 0, width = 0.50, height = 1, just = c("left", "bottom")))
  print(pa, newpage = FALSE); panel_label("a", 0.015, 0.99); popViewport()

  pushViewport(viewport(x = 0.50, y = 0, width = 0.50, height = 1, just = c("left", "bottom")))
  print(pb, newpage = FALSE); panel_label("b", 0.015, 0.99); popViewport()
}

save_all_formats(draw_fig1,  "fig1_jca_drug_screen",          160,  68)
save_all_formats(draw_fig2,  "fig2_jca_clinical",             196, 154)
save_all_formats(draw_fig3,  "fig3_jca_multiomics",           204, 168)
save_all_formats(draw_fig4,  "fig4_jca_cfd_3d0d",             202, 214)
save_all_formats(draw_figS1, "figS1_jca_clinician_preference",174,  76)
cat("All 5 journal-color serif figures built cleanly.\n")
