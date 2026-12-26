#!/usr/bin/env Rscript
# Independent R 4.5.3 Cross-Verification for Article 18 (v3.0 high-standard CII Upgrade)
# Writes full double-precision JSON via jsonlite::write_json(..., digits = NA)
# and asserts strict parity against Python v3_recompute_results.json.

suppressPackageStartupMessages({
  library(jsonlite)
  library(survival)
})

args <- commandArgs(trailingOnly = FALSE)
script_path <- gsub("~\\+~", " ", sub("^--file=", "", args[grep("^--file=", args)]))
article_dir <- normalizePath(file.path(dirname(script_path), "..", ".."))
res_dir <- file.path(article_dir, "_WORK", "03_results")

df <- read.csv(gzfile(file.path(res_dir, "v3_cohort_enriched.csv.gz")), stringsAsFactors = FALSE)
py <- fromJSON(file.path(res_dir, "v3_recompute_results.json"), simplifyVector = FALSE)

cat(sprintf("R 4.5.3 loaded %d rows x %d cols\n", nrow(df), ncol(df)))

# Helper: crude ROR + IC025 + E-value
calc_crude_r <- function(d, m1, m2, ycol) {
  y1 <- d[[ycol]][m1]
  y0 <- d[[ycol]][m2]
  a <- sum(y1 == 1)
  n1 <- length(y1)
  b <- n1 - a
  cc <- sum(y0 == 1)
  n0 <- length(y0)
  dd <- n0 - cc
  if (min(a, b, cc, dd) == 0) {
    ac <- a + 0.5; bc <- b + 0.5; ccc <- cc + 0.5; ddc <- dd + 0.5
  } else {
    ac <- a; bc <- b; ccc <- cc; ddc <- dd
  }
  ror <- (ac * ddc) / (bc * ccc)
  lror <- log(ror)
  se <- sqrt(1/ac + 1/bc + 1/ccc + 1/ddc)
  ci_lo <- exp(lror - 1.96 * se)
  ci_hi <- exp(lror + 1.96 * se)
  p_raw <- 2 * pnorm(-abs(lror / se))
  ntot <- a + b + cc + dd
  exp_cnt <- (n1 * (a + cc)) / ntot
  ic <- log2((a + 0.5) / (exp_cnt + 0.5))
  ic_var <- (1 / (a + 0.5) + 1 / (exp_cnt + 0.5)) / (log(2)^2)
  ic025 <- ic - 1.96 * sqrt(ic_var)
  list(a = a, n_exp = n1, c = cc, n_comp = n0,
       ror = ror, ci_lo = ci_lo, ci_hi = ci_hi, log_ror = lror, se = se,
       p_raw = p_raw, ic = ic, ic025 = ic025)
}

# Helper: exact Mantel-Haenszel OR + Robins-Breslow-Greenland SE
calc_mh_r <- function(d, m1, m2, ycol, extra = NULL, allowed_keys = NULL) {
  use <- m1 | m2
  if (!is.null(extra)) use <- use & extra
  sub <- d[use, c("ctry", "year", "is_hcp", ycol), drop = FALSE]
  sub$exp <- as.integer(m1[use])
  sub$ctry[is.na(sub$ctry) | sub$ctry == ""] <- "UNK"
  sub$year[is.na(sub$year)] <- -1L
  sub$is_hcp[is.na(sub$is_hcp)] <- 0L
  sub$key <- paste(sub$ctry, as.integer(sub$year), as.integer(sub$is_hcp), sep = "|")
  if (!is.null(allowed_keys)) sub <- sub[sub$key %in% allowed_keys, , drop = FALSE]

  R <- 0; S <- 0; sum_pr <- 0; sum_ps_qr <- 0; sum_qs <- 0
  n_st <- 0L; n_e <- 0L; n_c <- 0L; ev_e <- 0L; ev_c <- 0L
  for (g in split(sub, sub$key)) {
    e <- g[g$exp == 1L, , drop = FALSE]
    c_ <- g[g$exp == 0L, , drop = FALSE]
    if (nrow(e) == 0L || nrow(c_) == 0L) next
    a <- sum(e[[ycol]] == 1)
    b <- nrow(e) - a
    cc <- sum(c_[[ycol]] == 1)
    dd <- nrow(c_) - cc
    n <- a + b + cc + dd
    if (n <= 0) next
    n_st <- n_st + 1L
    n_e <- n_e + nrow(e); n_c <- n_c + nrow(c_)
    ev_e <- ev_e + a; ev_c <- ev_c + cc
    ri <- a * dd / n; si <- b * cc / n
    R <- R + ri; S <- S + si
    pi_ <- (a + dd) / n; qi_ <- (b + cc) / n
    sum_pr <- sum_pr + pi_ * ri
    sum_ps_qr <- sum_ps_qr + pi_ * si + qi_ * ri
    sum_qs <- sum_qs + qi_ * si
  }
  lor <- log(R / S)
  v <- 0.5 * sum_pr / (R^2) + 0.5 * sum_ps_qr / (R * S) + 0.5 * sum_qs / (S^2)
  se <- sqrt(v)
  or_v <- exp(lor)
  lo <- exp(lor - 1.96 * se)
  hi <- exp(lor + 1.96 * se)
  pv <- 2 * pnorm(-abs(lor / se))
  prev <- (ev_e + ev_c) / (n_e + n_c)
  # E-value
  est <- if (or_v < 1) 1 / or_v else or_v
  bnd <- if (or_v < 1) (if (hi < 1) 1 / hi else 1) else (if (lo > 1) lo else 1)
  rre <- if (prev < 0.15) est else sqrt(est)
  rrb <- if (prev < 0.15) bnd else sqrt(bnd)
  ev_fn <- function(r) if (r <= 1) 1 else r + sqrt(r * (r - 1))
  list(n_shared_strata = n_st, n_exp = n_e, n_comp = n_c,
       events_exp = ev_e, events_comp = ev_c,
       mh_or = or_v, ci_lo = lo, ci_hi = hi, se = se, p_value = pv,
       e_point = ev_fn(rre), e_ci = ev_fn(rrb))
}

# Helper: baseline logistic regression using exact same covariate list as Python
calc_logit_r <- function(d, m1, m2, ycol, covs, extra = NULL) {
  use <- m1 | m2
  if (!is.null(extra)) use <- use & extra
  sub <- d[use, , drop = FALSE]
  sub$exp <- as.integer(m1[use])
  sub$y <- as.integer(sub[[ycol]])
  sub$yr_z <- (ifelse(is.na(sub$year), 2022.0, sub$year) - 2022.0) / 2.5
  fml <- as.formula(paste("y ~ exp +", paste(covs, collapse = " + ")))
  fit <- glm(fml, data = sub, family = binomial())
  sm <- summary(fit)$coefficients
  b <- unname(sm["exp", "Estimate"])
  se <- unname(sm["exp", "Std. Error"])
  pv <- unname(sm["exp", "Pr(>|z|)"])
  list(aOR = exp(b), ci_lo = exp(b - 1.96 * se), ci_hi = exp(b + 1.96 * se), p_value = pv)
}

# Helper: Golub-Welsch 41-point physicists' Gauss-Hermite nodes/weights in pure base R
gh41 <- function() {
  n <- 41L
  i <- seq_len(n - 1L)
  off <- sqrt(i / 2)
  J <- matrix(0, n, n)
  for (k in seq_len(n - 1L)) {
    J[k, k + 1L] <- off[k]
    J[k + 1L, k] <- off[k]
  }
  eg <- eigen(J, symmetric = TRUE)
  ord <- order(eg$values)
  x <- eg$values[ord]
  w <- sqrt(pi) * (eg$vectors[1L, ord]^2)
  list(x = x, w = w)
}

logsumexp_vec <- function(v) {
  m <- max(v)
  m + log(sum(exp(v - m)))
}

# Independent R Bayesian 101x101 uniform-(mu, sigma) trapezoidal quadrature
bayes_cal_r <- function(neg_list, log_ror, se) {
  nz <- Filter(function(x) (x$a + x$c) >= 1, neg_list)
  a_arr <- vapply(nz, function(x) as.numeric(x$a), numeric(1))
  m_arr <- vapply(nz, function(x) as.numeric(x$a + x$c), numeric(1))
  n1 <- as.numeric(nz[[1]]$n_exp)
  n0 <- as.numeric(nz[[1]]$n_comp)
  offset <- log(n1 / n0)

  gh <- gh41()
  log_gh_w <- log(gh$w) - 0.5 * log(pi)
  sqrt2_x <- sqrt(2) * gh$x
  log_comb <- lgamma(m_arr + 1) - lgamma(a_arr + 1) - lgamma(m_arr - a_arr + 1)

  mus <- seq(-2.5, 2.5, length.out = 101)
  sigs <- seq(0.0, 2.0, length.out = 101)
  w_mu <- rep(1, 101); w_mu[c(1, 101)] <- 0.5
  w_sig <- rep(1, 101); w_sig[c(1, 101)] <- 0.5

  lp_mat <- matrix(0, 101, 101)
  for (i in seq_len(101)) {
    mu <- mus[i]
    pr_mu <- -0.5 * (mu / 1.0)^2
    for (j in seq_len(101)) {
      sig <- sigs[j]
      pr_sig <- -0.5 * (sig / 0.35)^2
      if (sig == 0) {
        eta <- pmin(pmax(offset + mu, -30), 30)
        lp <- -log1p(exp(-eta))
        l1mp <- -log1p(exp(eta))
        ll <- sum(log_comb + a_arr * lp + (m_arr - a_arr) * l1mp)
      } else {
        theta <- mu + sig * sqrt2_x
        eta <- pmin(pmax(offset + theta, -30), 30)
        lp <- -log1p(exp(-eta))
        l1mp <- -log1p(exp(eta))
        ll <- 0
        for (k in seq_along(a_arr)) {
          v <- log_comb[k] + a_arr[k] * lp + (m_arr[k] - a_arr[k]) * l1mp + log_gh_w
          ll <- ll + logsumexp_vec(v)
        }
      }
      lp_mat[i, j] <- ll + pr_mu + pr_sig + log(w_mu[i]) + log(w_sig[j])
    }
  }
  lp_mat <- lp_mat - max(lp_mat)
  W <- exp(lp_mat)
  W <- W / sum(W)

  mu_grid <- matrix(mus, 101, 101)
  sig_grid <- matrix(sigs, 101, 101, byrow = TRUE)
  mu_mean <- sum(W * mu_grid)
  sig_mean <- sum(W * sig_grid)
  mu_var <- sum(W * (mu_grid - mu_mean)^2)
  e_sig2 <- sum(W * (sig_grid^2))
  se_cal <- sqrt(se^2 + sig_grid^2)
  p_grid <- 2 * pnorm(-abs((log_ror - mu_grid) / se_cal))
  post_p <- sum(W * p_grid)
  plug_p <- 2 * pnorm(-abs((log_ror - mu_mean) / se))
  se_total <- sqrt(se^2 + e_sig2 + mu_var)
  cal_log_ror <- log_ror - mu_mean
  list(posterior_mean_mu = mu_mean, posterior_mean_sigma = sig_mean,
       plug_in_p_sigma0 = plug_p, posterior_predictive_p = post_p,
       calibrated_ror = exp(cal_log_ror),
       calibrated_ci_lo = exp(cal_log_ror - 1.96 * se_total),
       calibrated_ci_hi = exp(cal_log_ror + 1.96 * se_total))
}

# Helper: exact Weibull MLE via survival::survreg
weibull_r <- function(x) {
  x <- x[is.finite(x) & x >= 0 & x <= 3650]
  fit <- survreg(Surv(x + 0.5, rep(1, length(x))) ~ 1, dist = "weibull")
  beta <- 1 / fit$scale
  eta <- exp(coef(fit)[[1]])
  # survreg var matrix is for (intercept, log(scale)); log(beta) = -log(scale)
  se_lscale <- sqrt(fit$var[2, 2])
  se_leta <- sqrt(fit$var[1, 1])
  list(n = length(x), median = median(x), beta = beta,
       beta_lo = exp(-log(fit$scale) - 1.96 * se_lscale),
       beta_hi = exp(-log(fit$scale) + 1.96 * se_lscale),
       eta_days = eta,
       eta_lo = exp(coef(fit)[[1]] - 1.96 * se_leta),
       eta_hi = exp(coef(fit)[[1]] + 1.96 * se_leta))
}

# Masks
bcma_tce <- df$target_axis == "MM_BCMA_CD3"
gprc <- df$target_axis == "MM_GPRC5D_CD3"
bcma_cart <- df$target_axis == "MM_BCMA_CART"
cilta <- df$drug == "ciltacabtagene autoleucel"
ide <- df$drug == "idecabtagene vicleucel"
cd20 <- df$target_axis == "BNHL_CD20_CD3"
cd19_bnhl <- df$modality == "CAR_T" & df$ind_group == "BNHL"
solid_tce <- df$target_axis %in% c("SOLID_DLL3_CD3", "SOLID_GP100_CD3")
amiv <- df$target_axis == "SOLID_AMIV_MONO"
tce <- df$modality == "CD3_TCE"
cart <- df$modality == "CAR_T"
no_hyper <- df$CRS_HYPERINFLAM == 0 & df$ICANS_ACUTE_NEURO == 0
no_muco <- df$GPRC5D_ON_TARGET == 0

# Common-support 29 strata
key_all <- paste(ifelse(is.na(df$ctry) | df$ctry == "", "UNK", df$ctry),
                 as.integer(ifelse(is.na(df$year), -1L, df$year)),
                 as.integer(ifelse(is.na(df$is_hcp), 0L, df$is_hcp)), sep = "|")
common29 <- Reduce(intersect, list(unique(key_all[bcma_tce]), unique(key_all[cilta]), unique(key_all[ide])))
stopifnot(length(common29) == py$common_support_29strata$n_common_strata)

checks <- list()
max_rel_diff <- 0
record_check <- function(name, r_val, py_val, tol = 1e-4) {
  denom <- max(abs(py_val), 1e-12)
  rd <- abs(r_val - py_val) / denom
  if (abs(r_val - py_val) < 1e-9) rd <- 0
  max_rel_diff <<- max(max_rel_diff, rd)
  ok <- rd <= tol
  checks[[name]] <<- list(r = r_val, py = py_val, rel_diff = rd, pass = ok)
  if (!ok) {
    cat(sprintf("MISMATCH %s: R=%.8g vs Py=%.8g (rel=%.3e)\n", name, r_val, py_val, rd))
  }
}

# 1. Verify primary contrasts (crude ROR, IC025, baseline logit aOR, MH OR, E-value)
c_specs <- list(
  MM_BCMA_vs_GPRC5D__RX_FATAL_INF = list(bcma_tce, gprc, "rx_fatal_inf"),
  MM_BCMA_vs_GPRC5D__RX_FATAL_INF_NO_MUCO = list(bcma_tce & no_muco, gprc & no_muco, "rx_fatal_inf"),
  MM_BCMA_vs_GPRC5D__EXCL_FATAL_INF = list(bcma_tce, gprc, "rx_excl_fatal_inf"),
  MM_BCMA_vs_CART_POOLED__RX_FATAL_INF = list(bcma_tce, bcma_cart, "rx_fatal_inf"),
  MM_BCMA_vs_CART_POOLED__FATAL_INF = list(bcma_tce, bcma_cart, "FATAL_SEVERE_INFECTION"),
  MM_BCMA_vs_CART_POOLED__RX_FATAL_INF_NO_HYPER = list(bcma_tce & no_hyper, bcma_cart & no_hyper, "rx_fatal_inf"),
  MM_BCMA_vs_CILTA__RX_FATAL_INF = list(bcma_tce, cilta, "rx_fatal_inf"),
  MM_BCMA_vs_IDE__RX_FATAL_INF = list(bcma_tce, ide, "rx_fatal_inf"),
  MM_CILTA_vs_IDE__RX_FATAL_INF = list(cilta, ide, "rx_fatal_inf"),
  MM_CILTA_vs_IDE__DELAYED_NEURO = list(cilta, ide, "DELAYED_NEURO_MNT"),
  BNHL_CD20_vs_CD19_CART__RX_FATAL_INF = list(cd20, cd19_bnhl, "rx_fatal_inf"),
  SOLID_CD3_vs_AMIV__CRS = list(solid_tce, amiv, "CRS_HYPERINFLAM"),
  SOLID_CD3_vs_AMIV__EXACT_CRS_PT = list(solid_tce, amiv, "exact_crs_pt"),
  SOLID_CD3_vs_AMIV__FATAL_INF = list(solid_tce, amiv, "FATAL_SEVERE_INFECTION"),
  PAN_CART_vs_TCE__SPM_HEM = list(cart, tce, "SPM_HEM_TCELL"),
  PAN_CART_vs_TCE__SPM_EXPLICIT_SEC = list(cart, tce, "spm_explicit_sec_only"),
  PAN_CART_vs_TCE__SPM_TCELL_ONLY = list(cart, tce, "spm_tcell_only"),
  PAN_CART_vs_TCE__SPM_EXPLICIT_SEC_OR_TCELL = list(cart, tce, "spm_explicit_sec_or_tcell")
)

r_contrasts <- list()
for (nm in names(c_specs)) {
  sp <- c_specs[[nm]]
  cr <- calc_crude_r(df, sp[[1]], sp[[2]], sp[[3]])
  mh <- calc_mh_r(df, sp[[1]], sp[[2]], sp[[3]])
  covs <- unlist(py$contrasts[[nm]]$baseline_logit$covariates)
  lg <- calc_logit_r(df, sp[[1]], sp[[2]], sp[[3]], covs)
  r_contrasts[[nm]] <- list(crude = cr, mh = mh, baseline_logit = lg)

  p_c <- py$contrasts[[nm]]
  record_check(paste0(nm, ".crude_ror"), cr$ror, p_c$crude$ror, 1e-6)
  record_check(paste0(nm, ".ic025"), cr$ic025, p_c$crude$ic025, 1e-6)
  record_check(paste0(nm, ".mh_or"), mh$mh_or, p_c$mh$mh_or, 1e-6)
  record_check(paste0(nm, ".mh_ci_lo"), mh$ci_lo, p_c$mh$ci_lo, 1e-6)
  record_check(paste0(nm, ".mh_ci_hi"), mh$ci_hi, p_c$mh$ci_hi, 1e-6)
  record_check(paste0(nm, ".mh_e_point"), mh$e_point, p_c$mh$e_point, 1e-6)
  record_check(paste0(nm, ".base_aOR"), lg$aOR, p_c$baseline_logit$aOR, 1e-4)
}

# 2. Verify 29-stratum common support
cs_c_r <- calc_mh_r(df, bcma_tce, cilta, "rx_fatal_inf", allowed_keys = common29)
cs_i_r <- calc_mh_r(df, bcma_tce, ide, "rx_fatal_inf", allowed_keys = common29)
record_check("common29.BCMA_vs_CILTA.mh_or", cs_c_r$mh_or, py$common_support_29strata$BCMA_vs_CILTA_rx_fatal$mh_or, 1e-6)
record_check("common29.BCMA_vs_IDE.mh_or", cs_i_r$mh_or, py$common_support_29strata$BCMA_vs_IDE_rx_fatal$mh_or, 1e-6)

# 3. Verify corrected Bayesian empirical-null quadrature
r_bayes <- list()
for (pair in list(
  c("MM_BCMA_vs_GPRC5D__RX_FATAL_INF", "MM_BCMA_vs_GPRC5D"),
  c("MM_BCMA_vs_GPRC5D__FATAL_INF", "MM_BCMA_vs_GPRC5D"),
  c("MM_BCMA_vs_CART_POOLED__RX_FATAL_INF", "MM_BCMA_vs_CART_POOLED"),
  c("MM_BCMA_vs_CART_POOLED__FATAL_INF", "MM_BCMA_vs_CART_POOLED"),
  c("MM_BCMA_vs_CILTA__RX_FATAL_INF", "MM_BCMA_vs_CILTA"),
  c("MM_BCMA_vs_IDE__RX_FATAL_INF", "MM_BCMA_vs_IDE")
)) {
  nm <- pair[1]; pk <- pair[2]
  cr <- py$contrasts[[nm]]$crude
  rb <- bayes_cal_r(py$neg_ctrl_counts[[pk]], cr$log_ror, cr$se)
  r_bayes[[nm]] <- rb
  pb <- py$bayesian_calibration_corrected[[nm]]
  record_check(paste0("bayes.", nm, ".mu"), rb$posterior_mean_mu, pb$posterior_mean_mu, 1e-6)
  record_check(paste0("bayes.", nm, ".sigma"), rb$posterior_mean_sigma, pb$posterior_mean_sigma, 1e-6)
  record_check(paste0("bayes.", nm, ".post_p"), rb$posterior_predictive_p, pb$posterior_predictive_p, 1e-6)
  record_check(paste0("bayes.", nm, ".cal_ror"), rb$calibrated_ror, pb$calibrated_ror, 1e-6)
  record_check(paste0("bayes.", nm, ".cal_ci_lo"), rb$calibrated_ci_lo, pb$calibrated_ci_lo, 1e-6)
  record_check(paste0("bayes.", nm, ".cal_ci_hi"), rb$calibrated_ci_hi, pb$calibrated_ci_hi, 1e-6)
}

# 4. Verify Weibull MLE + Mann-Whitney U
r_weib <- list()
for (ws in list(
  list("MM_BCMA_TCE__CRS", bcma_tce, "CRS_HYPERINFLAM"),
  list("MM_BCMA_CART__CRS", bcma_cart, "CRS_HYPERINFLAM"),
  list("MM_BCMA_TCE__RX_FATAL_INF", bcma_tce, "rx_fatal_inf"),
  list("MM_BCMA_CART__RX_FATAL_INF", bcma_cart, "rx_fatal_inf"),
  list("MM_BCMA_TCE__RX_FATAL_INF_NO_HYPER", bcma_tce & no_hyper, "rx_fatal_inf"),
  list("MM_BCMA_CART__RX_FATAL_INF_NO_HYPER", bcma_cart & no_hyper, "rx_fatal_inf")
)) {
  nm <- ws[[1]]; m <- ws[[2]]; yc <- ws[[3]]
  arr <- df$tto_days[m & df[[yc]] == 1 & df$has_tto == 1]
  rw <- weibull_r(arr)
  r_weib[[nm]] <- rw
  pw <- py$weibull_profiles[[nm]]
  record_check(paste0("weibull.", nm, ".beta"), rw$beta, pw$beta, 1e-4)
  record_check(paste0("weibull.", nm, ".beta_lo"), rw$beta_lo, pw$beta_lo, 5e-4)
  record_check(paste0("weibull.", nm, ".eta"), rw$eta_days, pw$eta_days, 1e-4)
}

# Mann-Whitney U on reaction-coded restricted timing
x1 <- df$tto_days[bcma_tce & no_hyper & df$rx_fatal_inf == 1 & df$has_tto == 1]
x2 <- df$tto_days[bcma_cart & no_hyper & df$rx_fatal_inf == 1 & df$has_tto == 1]
wt <- wilcox.test(x1, x2, exact = FALSE, correct = TRUE)
record_check("mwu.BCMA_rx_no_hyper.p", as.numeric(wt$p.value), py$timing$MM_BCMA_vs_CART__RX_FATAL_INF_NO_HYPER$mwu_p, 1e-4)

# 5. Verify USPI & CT.gov correlations
uspi_crs <- Filter(function(r) !is.null(r$uspi_crs_any_pct), py$uspi_corrected_benchmark$rows)
rc_u <- suppressWarnings(cor.test(vapply(uspi_crs, `[[`, numeric(1), "uspi_crs_any_pct"),
                                  vapply(uspi_crs, `[[`, numeric(1), "faers_crs_pct"), method = "spearman"))
record_check("uspi.crs_rho", as.numeric(rc_u$estimate), py$uspi_corrected_benchmark$spearman_crs_composite$rho, 1e-6)

uspi_inf <- Filter(function(r) !is.null(r$uspi_g34_or_ser_inf_pct), py$uspi_corrected_benchmark$rows)
ri_u <- suppressWarnings(cor.test(vapply(uspi_inf, `[[`, numeric(1), "uspi_g34_or_ser_inf_pct"),
                                  vapply(uspi_inf, `[[`, numeric(1), "faers_inf_pct"), method = "spearman"))
record_check("uspi.inf_rho", as.numeric(ri_u$estimate), py$uspi_corrected_benchmark$spearman_inf_severe$rho, 1e-6)
ri_u_ser <- suppressWarnings(cor.test(vapply(uspi_inf, `[[`, numeric(1), "uspi_g34_or_ser_inf_pct"),
                                      vapply(uspi_inf, `[[`, numeric(1), "faers_inf_serious_pct"), method = "spearman"))
record_check("uspi.inf_serious_rho", as.numeric(ri_u_ser$estimate), py$uspi_corrected_benchmark$spearman_inf_serious_only$rho, 1e-6)

ct_rows <- py$ctgov_audited_benchmark$rows
ct_p <- cor.test(vapply(ct_rows, `[[`, numeric(1), "max_single_infection_term_per_100"),
                 vapply(ct_rows, `[[`, numeric(1), "faers_inf_pct_exact"), method = "pearson")
record_check("ctgov.pearson_r", as.numeric(ct_p$estimate), py$ctgov_audited_benchmark$max_single_pt_vs_faers_inf$pearson_r, 1e-6)
record_check("ctgov.pearson_p", as.numeric(ct_p$p.value), py$ctgov_audited_benchmark$max_single_pt_vs_faers_inf$pearson_p, 1e-6)
ct_p_ser <- cor.test(vapply(ct_rows, `[[`, numeric(1), "max_single_infection_term_per_100"),
                     vapply(ct_rows, `[[`, numeric(1), "faers_inf_serious_pct_exact"), method = "pearson")
record_check("ctgov.inf_serious_r", as.numeric(ct_p_ser$estimate), py$ctgov_audited_benchmark$max_single_pt_vs_faers_inf_serious$pearson_r, 1e-6)

n_pass <- sum(vapply(checks, function(x) isTRUE(x$pass), logical(1)))
n_tot <- length(checks)
all_pass <- (n_pass == n_tot)

out <- list(
  r_version = R.version.string,
  n_checks = n_tot,
  n_pass = n_pass,
  all_pass = all_pass,
  max_relative_diff = max_rel_diff,
  checks = checks,
  r_contrasts = r_contrasts,
  r_common29 = list(BCMA_vs_CILTA = cs_c_r, BCMA_vs_IDE = cs_i_r),
  r_bayesian = r_bayes,
  r_weibull = r_weib
)

out_path <- file.path(res_dir, "v3_r_verification.json")
write_json(out, out_path, digits = NA, auto_unbox = TRUE, pretty = TRUE)
cat(sprintf("R 4.5.3 VERIFICATION COMPLETE: %d/%d PASS | max_rel_diff = %.3e | saved %s\n",
            n_pass, n_tot, max_rel_diff, out_path))
if (!all_pass) quit(status = 1)
