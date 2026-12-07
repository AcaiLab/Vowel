#!/usr/bin/env Rscript

args <- commandArgs(trailingOnly = TRUE)
results_dir <- if (length(args)) args[[1]] else
  file.path(Sys.getenv("CVMULTI_ROOT", "work"), "analysis", "results", "age_contrasts")
output_dir <- if (length(args) >= 2) args[[2]] else results_dir

effects <- read.csv(file.path(results_dir, "vowel_duration_effects_by_language.csv"),
                    stringsAsFactors = FALSE)
meta <- read.csv(file.path(results_dir, "cross_language_random_effects.csv"),
                 stringsAsFactors = FALSE)
langs <- c(ja="Japanese", en="English", de="German", fr="French", es="Spanish")
contrasts <- c("Teens vs 20s", "30s vs 20s", "40s vs 20s", "50s vs 20s")
cols <- c(ja="#2878B5", en="#D95319", de="#3B8C5A", fr="#8A60A8", es="#C28E00")

draw_forest <- function(file, device) {
  device(file, width=12, height=8, res=160)
  oldpar <- par(mfrow=c(2,2), mar=c(4.0, 7.5, 3.2, 1.0), oma=c(0,0,2,0),
                cex.axis=0.9, cex.lab=0.95)
  for (contrast in contrasts) {
    d <- effects[effects$contrast == contrast & effects$status == "ok", ]
    m <- meta[meta$contrast == contrast, ]
    d <- d[match(c("ja","en","de","fr","es"), d$language), ]
    d <- d[!is.na(d$language), ]
    n <- nrow(d)
    ys <- seq(n + 1, 2, length.out=n)
    pooled_y <- 1
    xlim <- c(-20,20)
    plot(NA, xlim=xlim, ylim=c(0.35,n+1.65), yaxt="n", xlab="Change in monophthong duration vs 20s (%)",
         ylab="", main=contrast, bty="n", xaxs="i")
    abline(v=0, lty=2, col="grey55")
    axis(2, at=ys, labels=unname(langs[d$language]), las=1, tick=FALSE, cex.axis=0.82)
    for (i in seq_len(n)) {
      x <- d$change_pct[i]
      lo <- d$ci95_low_pct[i]
      hi <- d$ci95_high_pct[i]
      segments(lo, ys[i], hi, ys[i], col=cols[d$language[i]], lwd=1.8)
      segments(lo, ys[i]-0.07, lo, ys[i]+0.07, col=cols[d$language[i]], lwd=1.2)
      segments(hi, ys[i]-0.07, hi, ys[i]+0.07, col=cols[d$language[i]], lwd=1.2)
      points(x, ys[i], pch=19, col=cols[d$language[i]], cex=1.0)
    }
    if (nrow(m)) {
      segments(m$hk_ci95_low_pct, pooled_y, m$hk_ci95_high_pct, pooled_y,
               col="#202020", lwd=2.5)
      segments(m$hk_ci95_low_pct, pooled_y-0.11, m$hk_ci95_low_pct, pooled_y+0.11,
               col="#202020", lwd=1.4)
      segments(m$hk_ci95_high_pct, pooled_y-0.11, m$hk_ci95_high_pct, pooled_y+0.11,
               col="#202020", lwd=1.4)
      points(m$hk_change_pct, pooled_y, pch=23, bg="#202020", col="#202020", cex=1.25)
      axis(2, at=pooled_y, labels="Pooled (H-K)", las=1, tick=FALSE, cex.axis=0.82)
    }
    abline(h=1.5, col="grey85", lwd=0.8)
    box(col="grey70")
  }
  mtext("Age group contrasts in aligned monophthong duration", outer=TRUE,
        cex=1.25, font=2)
  par(oldpar)
  dev.off()
}

png_device <- function(path, width, height, res) png(path, width=width*res, height=height*res, res=res)
pdf_device <- function(path, width, height, res) pdf(path, width=width, height=height, onefile=TRUE)
dir.create(output_dir, recursive=TRUE, showWarnings=FALSE)
draw_forest(file.path(output_dir, "age_contrasts.png"), png_device)
draw_forest(file.path(output_dir, "age_contrasts.pdf"), pdf_device)
