###############################################################################
## STAGED BMI-RESIDUAL TRAINING
## STAGE 1: AGE + SEX + PRIOR BMI HISTORY
## STAGE 2: CONTEMPORANEOUS/HISTORICAL SES/SA INTERACTING WITH STAGE 1
##
## INPUT
##   - age_embedded_model_input.csv
##
## CORE LOGIC
##   - Stage 1 learns body-conditioned residual surface:
##       body history -> target_residual
##   - Stage 2 does NOT relearn the whole residual from scratch.
##       frozen Stage 1 prediction + learned social/SES/SA delta -> target_residual
##   - Stage 2 trains a learned social/SES/SA delta WITHOUT accept/reject gating:
##       1) frozen Stage 1 base prediction
##       2) zero-initialized delta heads
##       3) ordinary minibatch optimization
##       4) validation-selected best Stage 2 epoch
##       5) balanced Stage 2 minibatches by target_wave or wave x age_layer
##       6) explicit cumulative-BMI x SDoH/SES/SA x wave diagnostic branch
##       7) alignment diagnostics comparing NN delta to linear diagnostic delta
##   - Occupational measures are represented by six nested binaries:
##       *_ft   = ever worked full-time (original category 1 or 2)
##       *_high = ever worked above the criterion's 75th percentile
##                 (original category 2)
##     These binaries are not standardized.
##
## TARGET
##   - target_residual: one scalar residual per person-age-bin row
##   - The LGCM target and baseline are precomputed inputs. OOF fits the neural
##     networks by fold conditional on those inputs; it does not refit the LGCM.
##   - reporting age bins are reconstructed in this script and do not alter training rows
##
## SAVES
##   - split rows
##   - age layer lookup
##   - metrics by seed
##   - val/test2 metrics by reporting age bin, target wave, age layer, wave x age layer
##   - per-split predictions by seed and means across seeds
##   - one combined out-of-fold prediction file for every eligible input row in OOF mode
##   - Stage1 vs Stage2 delta contrasts
###############################################################################


if (!requireNamespace("torch", quietly = TRUE)) install.packages("torch")
if (!requireNamespace("dplyr", quietly = TRUE)) install.packages("dplyr")

## install_torch(reinstall =                TRUE)

suppressPackageStartupMessages({
  library(torch)
  library(dplyr)
})
torch_manual_seed(142)

## ================================================================
## 0) CONFIG
## ================================================================
setwd("")

file_tag  <- "residual_staged_bodyhistory_then_SA_SES_interaction"

## file input after running data_builder
data_file <- "age_embedded_model_input.csv"

## Age-layer construction for the age-specific prediction heads.
age_layer_mode <- "equal_width"      ## "quantile" or "equal_width"
n_age_layers   <- 7

## Equal-width age bins used only for grouped metric reporting.
## Ages below report_age_lower_bound are combined into the first reporting bin.
## Ages from report_age_lower_bound up to, but not including,
## report_age_upper_open are reported in equal-width bins.
## Ages at or above report_age_upper_open are combined into the final reporting bin.
report_age_lower_bound <- 14
report_age_upper_open  <- 40
report_age_bin_width   <- 1

## Stage 1 controls.
epochs_stage1       <- 120
lr_stage1           <- 5e-4
weight_decay_stage1 <- 5e-4
patience_stage1     <- 15

## Stage 2 controls: ordinary no-gate delta training.
## Stage 2 is still frozen Stage 1 + learned delta. The difference from the
## accept/reject version is that Stage 2 is allowed to train normally and the
## retained model is simply the best validation epoch from the Stage 2 run.
epochs_stage2       <- 120
lr_stage2           <- 2e-4
weight_decay_stage2 <- 1e-4
patience_stage2     <- 20

## Delta penalty for graphing/fair-comparison runs.
## Set to 0 so SES/SA/SDoH inputs are not mechanically forced back to Stage 1.
## Validation early stopping still controls overfitting.
lambda_delta_stage2 <- 0.000
min_delta_stage2_mse <- 1e-7

## Metric printing.
stage2_group_metrics_every_steps <- 5

## Batch controls.
batch_size <- 256
verbose_every <- 5

## Stage 2 balanced minibatches.
## "none", "target_wave", or "wave_age_layer".
## target_wave is the safer default. wave_age_layer is stronger but can oversample tiny cells.
stage2_balance_by <- "target_wave"

## Optional wave weights for Stage 2 loss.
## Use names matching target_wave values in the data. Missing waves receive weight 1.
## Later waves usually carry more learnable residual structure.
wave_weight_map <- c("2" = 0.50, "3" = 1.00, "4" = 1.25, "5" = 1.50)
use_wave_weights_stage2 <- TRUE

## Explicit diagnostic-interaction branch.
## This branch is built to mirror the full-sample linear diagnostic:
##   cumulative/prior BMI x SDoH/SES/SA
##   cumulative/prior BMI x SDoH/SES/SA x target_wave
## The branch is not a replacement for the gated architecture; it gives Stage 2
## direct access to the interaction structure implied by the diagnostic screen.
use_explicit_diag_interaction_branch <- TRUE
include_diag_pairwise_body_x_added   <- TRUE
include_diag_threeway_with_wave      <- TRUE
standardize_diag_interactions        <- TRUE

## Linear diagnostic alignment.
## full_sample: reproduces the diagnostic screen logic.
## train_only:  fits the linear diagnostic using train rows only, then predicts val/test2.
linear_diag_fit_scope <- "train_only"  ## "full_sample" or "train_only"

## Delta penalty.
## loss = weighted MSE(y, stage1_pred + delta) + lambda_delta * weighted mean(delta^2)
## lambda changes by phase through stage2_phase_lambda.

## Regression accuracy tolerance.
acc_tol <- 2.0

## Seeds.
## Use 1:2 for fast testing; use 1:10 or 1:20 for final runs.
seeds <- 1:10

## Respondent split. OOF rotates the holdout; test2 reproduces the original split.
prediction_mode <- "oof"  ## "oof" or "test2"
oof_folds <- 5L
split_seed <- 123
prediction_mode <- match.arg(prediction_mode, c("oof", "test2"))
report_tag <- if (prediction_mode == "oof") paste0(file_tag, "_oof") else file_tag

## Device.
device <- torch_device(if (torch::cuda_is_available()) "cuda" else "cpu")
cat("Using device:", device$type, "\n")

## ================================================================
## 1) LOAD SAVED AGE-EMBEDDED DATA
## ================================================================
dat <- read.csv(data_file, header = TRUE, check.names = FALSE)

if (!("id" %in% names(dat))) stop("Missing id in saved data.")
dat$id <- as.character(dat$id)

required_core <- c("target_residual", "lgcm_pred", "target_wave", "target_age")
missing_core <- setdiff(required_core, names(dat))
if (length(missing_core) > 0) {
  stop("Missing required core columns: ", paste(missing_core, collapse = ", "))
}

if (!("row_id" %in% names(dat))) {
  dat$row_id <- seq_len(nrow(dat))
}

dat$target_residual <- suppressWarnings(as.numeric(dat$target_residual))
dat$lgcm_pred       <- suppressWarnings(as.numeric(dat$lgcm_pred))
dat$target_wave     <- suppressWarnings(as.numeric(dat$target_wave))
dat$target_age      <- suppressWarnings(as.numeric(dat$target_age))

dat <- dat %>%
  filter(
    !is.na(id),
    !is.na(target_residual),
    !is.na(lgcm_pred),
    !is.na(target_wave),
    !is.na(target_age)
  )

if (nrow(dat) < 50) stop("Too few usable rows after filtering.")

if (any(!is.finite(dat$target_residual) | !is.finite(dat$lgcm_pred) |
        !is.finite(dat$target_wave) | !is.finite(dat$target_age))) {
  stop("Nonfinite residual, LGCM prediction, target wave, or target age in usable rows.")
}
all_target_waves <- sort(unique(dat$target_wave))
cat("Rows:", nrow(dat), "\n")
cat("Unique ids:", length(unique(dat$id)), "\n")
cat("Target waves present:", paste(all_target_waves, collapse = ", "), "\n")

## ================================================================
## 2) AGE LAYER CONSTRUCTION
## ================================================================
make_age_layers <- function(x, n_layers = 5, mode = "quantile") {
  x <- as.numeric(x)
  if (mode == "quantile") {
    out <- dplyr::ntile(x, n_layers)
  } else if (mode == "equal_width") {
    br <- seq(min(x, na.rm = TRUE), max(x, na.rm = TRUE), length.out = n_layers + 1)
    br[length(br)] <- br[length(br)] + 1e-8
    out <- as.integer(cut(x, breaks = br, include.lowest = TRUE, right = FALSE, labels = FALSE))
  } else {
    stop("age_layer_mode must be 'quantile' or 'equal_width'")
  }
  as.integer(out)
}

## Construct age bins used only to report grouped metrics.
## This does not change the rows used for training or the age-specific output heads.
## The original builder age-bin fields are retained for auditing.
if (!is.numeric(report_age_lower_bound) ||
    !is.numeric(report_age_upper_open) ||
    !is.numeric(report_age_bin_width) ||
    length(report_age_lower_bound) != 1L ||
    length(report_age_upper_open) != 1L ||
    length(report_age_bin_width) != 1L ||
    !is.finite(report_age_lower_bound) ||
    !is.finite(report_age_upper_open) ||
    !is.finite(report_age_bin_width) ||
    report_age_bin_width <= 0 ||
    report_age_upper_open <= report_age_lower_bound) {
  stop("Invalid reporting-age-bin configuration.")
}

dat <- dat %>%
  rename(
    builder_age_bin = age_bin,
    builder_age_bin_lower = age_bin_lower,
    builder_age_bin_upper = age_bin_upper,
    builder_age_bin_mid = age_bin_mid
  ) %>%
  mutate(
    age_bin = case_when(
      target_age < report_age_lower_bound ~ report_age_lower_bound,
      target_age >= report_age_upper_open ~ report_age_upper_open,
      TRUE ~ report_age_lower_bound +
        floor((target_age - report_age_lower_bound) / report_age_bin_width) *
        report_age_bin_width
    )
  )

age_bin_lookup <- dat %>%
  group_by(age_bin) %>%
  summarise(
    age_bin_lower = if_else(
      first(age_bin) == report_age_lower_bound,
      min(target_age, na.rm = TRUE),
      first(age_bin)
    ),
    age_bin_upper = if_else(
      first(age_bin) == report_age_upper_open,
      max(target_age, na.rm = TRUE),
      first(age_bin) + report_age_bin_width
    ),
    age_bin_mid = mean(target_age, na.rm = TRUE),
    age_bin_label = case_when(
      first(age_bin) == report_age_upper_open ~
        paste0(format(report_age_upper_open, trim = TRUE), "+"),
      first(age_bin) == report_age_lower_bound ~
        paste0("<", format(report_age_lower_bound + report_age_bin_width, trim = TRUE)),
      TRUE ~ paste0(
        "[", format(first(age_bin), trim = TRUE), ", ",
        format(first(age_bin) + report_age_bin_width, trim = TRUE), ")"
      )
    ),
    n_rows = n(),
    .groups = "drop"
  ) %>%
  arrange(age_bin)

dat <- dat %>%
  left_join(
    age_bin_lookup %>%
      select(age_bin, age_bin_lower, age_bin_upper, age_bin_mid),
    by = "age_bin"
  )

cat("\nReporting age-bin lookup:\n")
print(age_bin_lookup)
write.csv(
  age_bin_lookup,
  paste0(report_tag, "_reporting_age_bin_lookup.csv"),
  row.names = FALSE
)

## ================================================================
## 3) FEATURE BLOCKS: CONTEMPORANEOUS/HISTORICAL SES / SA VERSION
## ================================================================
## These scripts are designed to run after:
##   age_builder_occ_binary.R
##
## For income, education, t, and socio-affective measures, the builder uses the
## target-wave value when observed and otherwise the most recent earlier value.
## It also adds lag/cumulative/count history variables:
##   *_lag2, *_lag3, *_cum_mean, *_n_obs, *_highest for education.
## Occupational 0/1/2 measures are instead represented by two nested binary
## indicators each and do not enter as continuous history summaries.

keep_existing <- function(vars, block_name, required = FALSE) {
  vars <- unique(vars)
  present <- vars[vars %in% names(dat)]
  missing <- setdiff(vars, names(dat))

  if (length(missing) > 0) {
    msg <- paste0("Optional columns absent from ", block_name, ": ", paste(missing, collapse = ", "))
    if (required) stop(msg) else message(msg)
  }

  if (length(present) == 0 && required) {
    stop("No usable variables found for required block: ", block_name)
  }

  present
}

make_hist_names <- function(prefix, include_highest = FALSE, include_source = FALSE) {
  out <- c(
    prefix,
    paste0(prefix, "_lag2"),
    paste0(prefix, "_lag3"),
    paste0(prefix, "_cum_mean"),
    paste0(prefix, "_n_obs"),
    paste0(prefix, "_years_since")
  )

  ## Source wave/age are optional timing diagnostics. They are useful only if
  ## present in the prepared file, and are omitted automatically if absent.
  if (include_source) {
    out <- c(out, paste0(prefix, "_source_wave"), paste0(prefix, "_source_age"))
  }

  if (include_highest) {
    out <- c(out, paste0(prefix, "_highest"))
  }

  out
}

body_vars <- keep_existing(c(
  "female",
  "target_age",
  "body_last_bmi",
  "body_bmi_lag2",
  "body_bmi_lag3",
  "body_cum_mean_bmi",
  "body_n_bmi_obs",
  "body_years_since_last_bmi"
), "body_vars", required = TRUE)

## Age and sex are already Stage 1 inputs. They are repeated as the Stage 2
## context branch so SES/SA adjustments can interact explicitly with them.
## Race/ethnicity and childhood SES are deliberately excluded from learning.
sdoh_vars <- keep_existing(c(
  "female", "target_age"
), "stage2_age_sex_context", required = TRUE)

ses_core_vars <- c(
  make_hist_names("ses_inc", include_source = FALSE),
  make_hist_names("ses_ed", include_highest = TRUE, include_source = FALSE),
  "ses_cog_ft",
  "ses_cog_high",
  "ses_dem_ft",
  "ses_dem_high",
  "ses_ctl_ft",
  "ses_ctl_high",
  make_hist_names("ses_t", include_source = FALSE)
)

sa_core_vars <- c(
  make_hist_names("sa_sad", include_source = FALSE),
  make_hist_names("sa_dep", include_source = FALSE),
  make_hist_names("sa_happy", include_source = FALSE),
  make_hist_names("sa_opt", include_source = FALSE),
  make_hist_names("sa_respect", include_source = FALSE),
  make_hist_names("sa_hlth", include_source = FALSE)
)

ses_vars <- keep_existing(ses_core_vars, "ses_vars_contemporary_history", required = TRUE)
sa_vars  <- keep_existing(sa_core_vars,  "sa_vars_contemporary_history",  required = TRUE)

## Same-wave SES/SA flags may equal one under the contemporaneous design. They
## are not used as substantive features; they are retained only for auditing.
leak_flag_vars <- keep_existing(c(
  "body_last_bmi_from_target_wave",
  grep("^ses_.*_from_target_wave$", names(dat), value = TRUE),
  grep("^sa_.*_from_target_wave$", names(dat), value = TRUE)
), "temporal_leakage_flags", required = FALSE)

if (length(leak_flag_vars) > 0) {
  leakage_summary <- data.frame(
    variable = leak_flag_vars,
    n_same_wave = sapply(leak_flag_vars, function(v) sum(dat[[v]] == 1, na.rm = TRUE)),
    stringsAsFactors = FALSE
  )
  write.csv(leakage_summary, paste0(report_tag, "_temporal_leakage_summary.csv"), row.names = FALSE)
  cat("\nTemporal leakage summary written to:", paste0(report_tag, "_temporal_leakage_summary.csv"), "\n")
  print(leakage_summary)
}

cat("Body vars used:", paste(body_vars, collapse = ", "), "\n")
cat("Stage 2 age/sex context vars used:", paste(sdoh_vars, collapse = ", "), "\n")
cat("SES contemporaneous/history vars used:", paste(ses_vars, collapse = ", "), "\n")
cat("SA contemporaneous/history vars used:", paste(sa_vars, collapse = ", "), "\n")

## ================================================================
## 3B) EXPLICIT DIAGNOSTIC-INTERACTION VARIABLE BLOCKS
## ================================================================
## These use contemporaneous/historical SES/SA variables where available:
##   cumulative/prior BMI x SDoH/SES/SA
##   cumulative/prior BMI x SDoH/SES/SA x target_wave

diag_cum_bmi_vars <- keep_existing(c(
  "body_cum_mean_bmi", "body_last_bmi", "body_bmi_lag2", "body_bmi_lag3"
), "diag_cum_bmi_vars", required = TRUE)

diag_sdoh_basic_vars <- character(0)

## Exclude target_age from diagnostic added variables because age is already in
## controls in the linear diagnostic and target_age is present in multiple blocks.
diag_ses_vars <- setdiff(ses_vars, "target_age")
diag_sa_vars  <- setdiff(sa_vars,  "target_age")

diag_added_all_vars <- unique(c(diag_ses_vars, diag_sa_vars))

if (length(diag_cum_bmi_vars) == 0) stop("No diagnostic cumulative/prior BMI variables found.")
if (length(diag_added_all_vars) == 0) stop("No diagnostic SDoH/SES/SA variables found.")

cat("Diagnostic cumulative/prior BMI vars:", paste(diag_cum_bmi_vars, collapse = ", "), "\n")
cat("Diagnostic added vars:", paste(diag_added_all_vars, collapse = ", "), "\n")

model_vars <- unique(c(
  body_vars, sdoh_vars, ses_vars, sa_vars,
  diag_cum_bmi_vars, diag_added_all_vars
))

group_pattern <- paste0(
  "race|ethnic|black|hispanic|others|child.*ses|ses.*child|",
  "parent.*income|parent.*educ|(^|_)pinc($|_)|(^|_)fed($|_)|child.*class"
)
forbidden_group_vars <- grep(
  group_pattern, model_vars, value = TRUE, ignore.case = TRUE
)
if (length(forbidden_group_vars) > 0L) {
  stop(
    "Race/ethnicity or childhood-SES variables entered learning: ",
    paste(forbidden_group_vars, collapse = ", ")
  )
}

## Retain these fields only for post-estimation description of predictions.
post_group_vars <- grep(
  group_pattern, names(dat), value = TRUE, ignore.case = TRUE
)
post_group_vars <- setdiff(post_group_vars, model_vars)
cat(
  "Post-estimation group fields retained:",
  ifelse(length(post_group_vars) == 0L, "none detected", paste(post_group_vars, collapse = ", ")),
  "\n"
)

feature_block_lookup <- bind_rows(
  data.frame(block = "body", variable = body_vars, stringsAsFactors = FALSE),
  data.frame(block = "stage2_age_sex_context", variable = sdoh_vars, stringsAsFactors = FALSE),
  data.frame(block = "ses_contemporary_history", variable = ses_vars, stringsAsFactors = FALSE),
  data.frame(block = "sa_contemporary_history", variable = sa_vars, stringsAsFactors = FALSE),
  data.frame(block = "diag_cum_bmi", variable = diag_cum_bmi_vars, stringsAsFactors = FALSE),
  data.frame(block = "diag_added", variable = diag_added_all_vars, stringsAsFactors = FALSE),
  if (length(post_group_vars) > 0L) {
    data.frame(
      block = rep("post_estimation_only", length(post_group_vars)),
      variable = post_group_vars,
      stringsAsFactors = FALSE
    )
  } else {
    data.frame(block = character(), variable = character())
  }
)
write.csv(feature_block_lookup, paste0(report_tag, "_feature_block_lookup.csv"), row.names = FALSE)

required_cols <- unique(c(
  "id", "row_id",
  "target_wave", "target_age",
  "age_bin", "age_bin_lower", "age_bin_upper", "age_bin_mid",
  "target_residual", "lgcm_pred",
  body_vars, sdoh_vars, ses_vars, sa_vars,
  diag_cum_bmi_vars, diag_added_all_vars
))

missing_cols <- setdiff(required_cols, names(dat))
if (length(missing_cols) > 0) {
  stop("Missing required columns in saved age-embedded data: ",
       paste(missing_cols, collapse = ", "))
}

## ================================================================
## 4) NUMERIC COERCION
## ================================================================
to_num_df <- function(d) {
  data.frame(
    lapply(d, function(v) {
      if (is.factor(v)) suppressWarnings(as.numeric(as.character(v)))
      else if (is.character(v)) suppressWarnings(as.numeric(v))
      else v
    }),
    check.names = FALSE
  )
}

dat_num_base <- data.frame(
  id = dat$id,
  to_num_df(dat[, setdiff(required_cols, "id"), drop = FALSE]),
  check.names = FALSE
)

## ================================================================
## 5) PREP HELPERS
## ================================================================
is_binary_col <- function(v) {
  u <- unique(v)
  u <- u[!is.na(u)]
  length(u) > 0 && all(u %in% c(0, 1))
}

prep_scaled_matrix <- function(df_in, vars, tr_idx, binary_idx) {
  X <- as.matrix(df_in[, vars, drop = FALSE])
  bin_mask <- vapply(df_in[binary_idx, vars, drop = FALSE], is_binary_col, logical(1))
  scale_cols <- which(!bin_mask)

  mu  <- rep(0, length(vars))
  sdv <- rep(1, length(vars))

  if (length(scale_cols) > 0) {
    for (j in scale_cols) {
      xj_tr <- X[tr_idx, j]
      mu_j <- mean(xj_tr, na.rm = TRUE)
      sd_j <- sd(xj_tr, na.rm = TRUE)
      if (!is.finite(mu_j)) mu_j <- 0
      if (!is.finite(sd_j) || sd_j == 0) sd_j <- 1
      mu[j]  <- mu_j
      sdv[j] <- sd_j
      X[is.na(X[, j]), j] <- mu_j
      X[, j] <- (X[, j] - mu_j) / sd_j
    }
  }

  nonscale_cols <- setdiff(seq_along(vars), scale_cols)
  if (length(nonscale_cols) > 0) {
    for (j in nonscale_cols) {
      xj_tr <- X[tr_idx, j]
      fill_j <- mean(xj_tr, na.rm = TRUE)
      if (!is.finite(fill_j)) fill_j <- 0
      X[is.na(X[, j]), j] <- fill_j
    }
  }

  X[!is.finite(X)] <- 0
  list(X = X, vars = vars, mu = mu, sd = sdv)
}


scale_matrix_using_train <- function(X, tr_idx, standardize = TRUE) {
  X <- as.matrix(X)
  mu <- rep(0, ncol(X))
  sdv <- rep(1, ncol(X))

  for (j in seq_len(ncol(X))) {
    xj_tr <- X[tr_idx, j]
    fill_j <- mean(xj_tr, na.rm = TRUE)
    if (!is.finite(fill_j)) fill_j <- 0
    X[is.na(X[, j]) | !is.finite(X[, j]), j] <- fill_j

    if (standardize) {
      mu_j <- mean(X[tr_idx, j], na.rm = TRUE)
      sd_j <- sd(X[tr_idx, j], na.rm = TRUE)
      if (!is.finite(mu_j)) mu_j <- 0
      if (!is.finite(sd_j) || sd_j <= 1e-12) sd_j <- 1
      mu[j] <- mu_j
      sdv[j] <- sd_j
      X[, j] <- (X[, j] - mu_j) / sd_j
    }
  }

  X[!is.finite(X)] <- 0
  list(X = X, mu = mu, sd = sdv)
}

sanitize_names <- function(x) {
  x <- gsub("[^A-Za-z0-9_]+", "_", x)
  x <- gsub("_+", "_", x)
  x <- gsub("^_|_$", "", x)
  make.unique(x)
}

make_diag_interaction_matrix <- function(Cmat, Amat, wave_vec, waves,
                                         include_pairwise = TRUE,
                                         include_wave = TRUE) {
  Cmat <- as.matrix(Cmat)
  Amat <- as.matrix(Amat)
  wave_vec <- as.character(wave_vec)
  waves <- as.character(waves)

  blocks <- list()
  names_out <- character(0)

  ## Pairwise Cumulative-BMI x added-block products.
  if (include_pairwise) {
    for (cj in seq_len(ncol(Cmat))) {
      block <- Amat * as.numeric(Cmat[, cj])
      colnames(block) <- paste0(colnames(Cmat)[cj], "_X_", colnames(Amat))
      blocks[[length(blocks) + 1L]] <- block
      names_out <- c(names_out, colnames(block))
    }
  }

  ## Three-way Cumulative-BMI x added-block x target-wave products.
  ## This mirrors the diagnostic formula with target_wave_f.
  if (include_wave) {
    for (w in waves) {
      w_dummy <- as.numeric(wave_vec == w)
      for (cj in seq_len(ncol(Cmat))) {
        block <- Amat * as.numeric(Cmat[, cj]) * w_dummy
        colnames(block) <- paste0(colnames(Cmat)[cj], "_X_", colnames(Amat), "_X_wave", w)
        blocks[[length(blocks) + 1L]] <- block
        names_out <- c(names_out, colnames(block))
      }
    }
  }

  if (length(blocks) == 0) {
    out <- matrix(0, nrow = nrow(Cmat), ncol = 1)
    colnames(out) <- "diag_intercept_zero"
    return(out)
  }

  out <- do.call(cbind, blocks)
  colnames(out) <- sanitize_names(names_out)
  out[!is.finite(out)] <- 0
  out
}

make_alignment_df <- function(nn_delta, linear_delta, split, group_vec = NULL, group_type = "overall",
                              all_groups = NULL, seed = NA_integer_) {
  nn_delta <- as.numeric(nn_delta)
  linear_delta <- as.numeric(linear_delta)

  one_row <- function(idx, group_label) {
    ok <- idx[is.finite(nn_delta[idx]) & is.finite(linear_delta[idx])]
    if (length(ok) < 3 || sd(nn_delta[ok]) <= 1e-12 || sd(linear_delta[ok]) <= 1e-12) {
      return(data.frame(
        seed = seed, split = split, group_type = group_type, group = as.character(group_label),
        n = length(ok), cor_nn_linear_delta = NA_real_,
        r2_nn_delta_on_linear_delta = NA_real_,
        mean_abs_nn_delta = mean(abs(nn_delta[ok]), na.rm = TRUE),
        mean_abs_linear_delta = mean(abs(linear_delta[ok]), na.rm = TRUE),
        sd_nn_delta = sd(nn_delta[ok], na.rm = TRUE),
        sd_linear_delta = sd(linear_delta[ok], na.rm = TRUE),
        stringsAsFactors = FALSE
      ))
    }

    fit <- lm(nn_delta[ok] ~ linear_delta[ok])
    data.frame(
      seed = seed,
      split = split,
      group_type = group_type,
      group = as.character(group_label),
      n = length(ok),
      cor_nn_linear_delta = suppressWarnings(cor(nn_delta[ok], linear_delta[ok])),
      r2_nn_delta_on_linear_delta = summary(fit)$r.squared,
      mean_abs_nn_delta = mean(abs(nn_delta[ok]), na.rm = TRUE),
      mean_abs_linear_delta = mean(abs(linear_delta[ok]), na.rm = TRUE),
      sd_nn_delta = sd(nn_delta[ok], na.rm = TRUE),
      sd_linear_delta = sd(linear_delta[ok], na.rm = TRUE),
      stringsAsFactors = FALSE
    )
  }

  if (is.null(group_vec)) {
    return(one_row(seq_along(nn_delta), "overall"))
  }

  group_vec <- as.character(group_vec)
  if (is.null(all_groups)) all_groups <- sort(unique(group_vec[!is.na(group_vec)]))
  bind_rows(lapply(as.character(all_groups), function(g) one_row(which(group_vec == g), g)))
}

make_onehot_matrix <- function(idx, n_classes) {
  idx <- as.integer(idx)
  out <- matrix(0, nrow = length(idx), ncol = n_classes)
  out[cbind(seq_along(idx), idx)] <- 1
  out
}

select_head_predictions_torch <- function(pred_heads, age_onehot_t) {
  torch_sum(pred_heads * age_onehot_t, dim = 2, keepdim = TRUE)
}

weighted_mse <- function(pred, y, w) {
  num <- torch_sum(w * (pred - y)^2)
  den <- torch_sum(w)$clamp_min(1e-8)
  num / den
}

weighted_mean_square <- function(x, w) {
  num <- torch_sum(w * x^2)
  den <- torch_sum(w)$clamp_min(1e-8)
  num / den
}

calc_mse <- function(pred, y) mean((pred - y)^2)
calc_rmse <- function(pred, y) sqrt(mean((pred - y)^2))
calc_mae <- function(pred, y) mean(abs(pred - y))

calc_r2 <- function(pred, y) {
  ss_res <- sum((y - pred)^2)
  ss_tot <- sum((y - mean(y))^2)
  if (!is.finite(ss_tot) || ss_tot <= 1e-12) return(NA_real_)
  1 - ss_res / ss_tot
}

calc_target_var <- function(y) {
  ok <- is.finite(y)
  if (sum(ok) < 2) return(NA_real_)
  var(y[ok])
}

calc_resid_var <- function(pred, y) {
  ok <- is.finite(pred) & is.finite(y)
  if (sum(ok) < 2) return(NA_real_)
  var(y[ok] - pred[ok])
}

calc_prop_var_accounted <- function(pred, y) {
  vy <- calc_target_var(y)
  vr <- calc_resid_var(pred, y)
  if (!is.finite(vy) || vy <= 1e-12 || !is.finite(vr)) return(NA_real_)
  1 - vr / vy
}

calc_mse_by_group <- function(pred, y, group_vec, all_groups) {
  out <- sapply(all_groups, function(g) {
    idx <- which(group_vec == g)
    if (length(idx) == 0) return(NA_real_)
    calc_mse(pred[idx], y[idx])
  })
  names(out) <- all_groups
  out
}

calc_rmse_by_group <- function(pred, y, group_vec, all_groups) {
  out <- sapply(all_groups, function(g) {
    idx <- which(group_vec == g)
    if (length(idx) == 0) return(NA_real_)
    calc_rmse(pred[idx], y[idx])
  })
  names(out) <- all_groups
  out
}

calc_r2_by_group <- function(pred, y, group_vec, all_groups) {
  out <- sapply(all_groups, function(g) {
    idx <- which(group_vec == g)
    if (length(idx) < 2) return(NA_real_)
    calc_r2(pred[idx], y[idx])
  })
  names(out) <- all_groups
  out
}

make_group_metrics_df <- function(pred, y, group_vec, all_groups, stage, epoch, split, group_type, seed) {
  ## Force group to character so target_wave/age_bin numeric groups can be
  ## combined with wave_x_age_layer labels in bind_rows().
  group_vec_chr <- as.character(group_vec)
  all_groups_chr <- as.character(all_groups)

  bind_rows(lapply(all_groups_chr, function(g) {
    idx <- which(group_vec_chr == g)
    if (length(idx) == 0) {
      return(data.frame(
        group = as.character(g),
        n = 0L,
        target_var = NA_real_,
        resid_var = NA_real_,
        prop_var_accounted = NA_real_,
        mse = NA_real_,
        rmse = NA_real_,
        mae = NA_real_,
        r2 = NA_real_,
        acc_within_tol = NA_real_,
        seed = seed,
        stage = stage,
        epoch = epoch,
        split = split,
        group_type = group_type,
        stringsAsFactors = FALSE
      ))
    }

    data.frame(
      group = as.character(g),
      n = length(idx),
      target_var = calc_target_var(y[idx]),
      resid_var = calc_resid_var(pred[idx], y[idx]),
      prop_var_accounted = calc_prop_var_accounted(pred[idx], y[idx]),
      mse = calc_mse(pred[idx], y[idx]),
      rmse = calc_rmse(pred[idx], y[idx]),
      mae = calc_mae(pred[idx], y[idx]),
      r2 = calc_r2(pred[idx], y[idx]),
      acc_within_tol = mean(abs(pred[idx] - y[idx]) <= acc_tol),
      seed = seed,
      stage = stage,
      epoch = epoch,
      split = split,
      group_type = group_type,
      stringsAsFactors = FALSE
    )
  }))
}

print_group_metrics <- function(df, title, digits = 4) {
  cat("\n", title, "\n", sep = "")
  tmp <- df
  num_cols <- sapply(tmp, is.numeric)
  tmp[num_cols] <- lapply(tmp[num_cols], function(x) round(x, digits))
  print(tmp)
}

clone_state_dict <- function(model) {
  sd <- model$state_dict()
  lapply(sd, function(x) x$clone())
}

make_balanced_batches <- function(n_train, batch_size, group_vec = NULL, balance = FALSE) {
  n_batches <- ceiling(n_train / batch_size)
  if (!balance || is.null(group_vec)) {
    idx_all <- sample.int(n_train)
    return(lapply(seq_len(n_batches), function(b) {
      i1 <- (b - 1) * batch_size + 1
      i2 <- min(b * batch_size, n_train)
      idx_all[i1:i2]
    }))
  }

  group_vec <- as.character(group_vec)
  groups <- sort(unique(group_vec[!is.na(group_vec)]))
  per_group <- max(1, floor(batch_size / length(groups)))

  lapply(seq_len(n_batches), function(b) {
    idx <- integer(0)
    for (g in groups) {
      g_idx <- which(group_vec == g)
      if (length(g_idx) > 0) {
        idx <- c(idx, sample(g_idx, size = per_group, replace = length(g_idx) < per_group))
      }
    }
    if (length(idx) < batch_size) {
      idx <- c(idx, sample.int(n_train, size = batch_size - length(idx), replace = TRUE))
    }
    if (length(idx) > batch_size) {
      idx <- sample(idx, size = batch_size, replace = FALSE)
    }
    idx
  })
}

# Use training ages to define heads in each outer fold. If a head has
# no training rows, use the nearest populated head for predictions.
make_fold_age_layers <- function(age, train_idx, n_layers, mode) {
  train_age <- age[train_idx]
  probs <- seq(0, 1, length.out = n_layers + 1L)
  breaks <- switch(
    mode,
    equal_width = seq(min(train_age), max(train_age), length.out = n_layers + 1L),
    quantile = quantile(train_age, probs = probs, names = FALSE),
    stop("age_layer_mode must be 'quantile' or 'equal_width'")
  )
  internal_breaks <- head(tail(breaks, -1L), -1L)
  head_id <- findInterval(age, internal_breaks) + 1L
  trained_heads <- sort(unique(head_id[train_idx]))
  head_lookup <- vapply(seq_len(n_layers), function(head) {
    trained_heads[which.min(abs(trained_heads - head))]
  }, integer(1))
  head_lookup[head_id]
}

## ================================================================
## 6B) LINEAR DIAGNOSTIC DELTA: M4 - M1
## ================================================================
## This mirrors the full-sample diagnostic script. The resulting delta is not
## treated as a causal estimate or an out-of-sample benchmark. It is an alignment
## target: does the NN Stage 2 correction move in the same direction as the
## interaction structure implied by cumulative-BMI x SDoH/SES/SA x wave terms?

build_linear_diagnostic_delta <- function(df_all, fit_idx, cum_vars, added_vars, waves) {
  dd <- df_all[, unique(c("target_residual", "target_age", "target_wave", cum_vars, added_vars)), drop = FALSE]

  for (v in names(dd)) {
    if (is.factor(dd[[v]])) dd[[v]] <- suppressWarnings(as.numeric(as.character(dd[[v]])))
    else if (is.character(dd[[v]])) dd[[v]] <- suppressWarnings(as.numeric(dd[[v]]))
  }

  ## Impute from fitting rows, then standardize continuous variables from fitting rows.
  pred_vars <- setdiff(names(dd), "target_residual")
  binary_vars_lm <- intersect(c("black", "hispanic", "others", "female"), names(dd))
  continuous_vars_lm <- setdiff(pred_vars, c(binary_vars_lm, "target_wave"))

  for (v in pred_vars) {
    fill <- mean(dd[[v]][fit_idx], na.rm = TRUE)
    if (!is.finite(fill)) fill <- 0
    dd[[v]][!is.finite(dd[[v]]) | is.na(dd[[v]])] <- fill
  }

  for (v in continuous_vars_lm) {
    mu <- mean(dd[[v]][fit_idx], na.rm = TRUE)
    sdv <- sd(dd[[v]][fit_idx], na.rm = TRUE)
    if (!is.finite(mu)) mu <- 0
    if (!is.finite(sdv) || sdv <= 1e-12) sdv <- 1
    dd[[paste0(v, "_z")]] <- (dd[[v]] - mu) / sdv
  }

  dd$target_wave_f <- factor(dd$target_wave, levels = waves)

  term_name <- function(v) ifelse(v %in% binary_vars_lm, v, paste0(v, "_z"))
  cum_terms <- paste0(cum_vars, "_z")
  added_terms <- unique(term_name(added_vars))
  added_terms <- added_terms[added_terms %in% names(dd)]
  cum_terms <- cum_terms[cum_terms %in% names(dd)]

  controls_rhs <- "target_age_z + target_wave_f"
  body_rhs <- paste(c(controls_rhs, cum_terms), collapse = " + ")
  interaction_rhs <- paste0(
    "target_age_z + (",
    paste(cum_terms, collapse = " + "),
    ") * (",
    paste(added_terms, collapse = " + "),
    ") * target_wave_f"
  )

  f_body <- as.formula(paste("target_residual ~", body_rhs))
  f_int  <- as.formula(paste("target_residual ~", interaction_rhs))

  fit_body <- lm(f_body, data = dd[fit_idx, , drop = FALSE])
  fit_int  <- lm(f_int,  data = dd[fit_idx, , drop = FALSE])

  pred_body <- as.numeric(predict(fit_body, newdata = dd))
  pred_int  <- as.numeric(predict(fit_int,  newdata = dd))
  delta <- pred_int - pred_body

  fit_table <- data.frame(
    linear_diag_fit_scope = if (length(fit_idx) == nrow(df_all)) "full_sample" else "train_only",
    n_fit = length(fit_idx),
    body_r2 = summary(fit_body)$r.squared,
    body_adj_r2 = summary(fit_body)$adj.r.squared,
    interaction_r2 = summary(fit_int)$r.squared,
    interaction_adj_r2 = summary(fit_int)$adj.r.squared,
    delta_r2 = summary(fit_int)$r.squared - summary(fit_body)$r.squared,
    delta_adj_r2 = summary(fit_int)$adj.r.squared - summary(fit_body)$adj.r.squared,
    body_AIC = AIC(fit_body),
    interaction_AIC = AIC(fit_int),
    delta_AIC = AIC(fit_int) - AIC(fit_body),
    body_BIC = BIC(fit_body),
    interaction_BIC = BIC(fit_int),
    delta_BIC = BIC(fit_int) - BIC(fit_body)
  )

  list(delta = delta, pred_body = pred_body, pred_interaction = pred_int, fit_table = fit_table)
}

## ================================================================
## 8) STAGE 1 NETWORK: BODY-CONDITIONING ONLY + AGE-LAYER HEADS
## ================================================================
body_conditioning_agehead_net <- nn_module(
  "body_conditioning_agehead_net",

  initialize = function(b_dim, n_age_layers, h1 = 24, h2 = 16, drop_p = 0.20) {
    self$n_age_layers <- n_age_layers
    self$b1 <- nn_linear(b_dim, h1)
    self$b2 <- nn_linear(h1, h2)
    self$drop <- nn_dropout(p = drop_p)
    self$heads <- nn_module_list(lapply(1:n_age_layers, function(i) nn_linear(h2, 1L)))
  },

  forward = function(b) {
    h <- b %>%
      self$b1() %>% nnf_relu() %>% self$drop() %>%
      self$b2() %>% nnf_relu()

    outs <- lapply(seq_len(self$n_age_layers), function(i) {
      self$heads[[i]](h)
    })

    pred_heads <- torch_cat(outs, dim = 2)
    list(h_shared = h, pred_heads = pred_heads)
  }
)

## ================================================================
## 9) STAGE 2 NETWORK: MULTIGATE DELTA CORRECTION + AGE-LAYER HEADS
## ================================================================
stage2_delta_multigate_net <- nn_module(
  "stage2_delta_multigate_net",

  initialize = function(
    b_dim, d_dim, s_dim, a_dim, x_dim, n_age_layers,
    h_branch = 16,
    h_diag = 16,
    h_mix = 72,
    latent_dim = 12,
    drop_p = 0.20,
    zero_delta_heads = TRUE
  ) {
    self$n_age_layers <- n_age_layers

    ## body context branch. This does NOT replace frozen Stage 1; it only helps the delta know where it is.
    self$b1 <- nn_linear(b_dim, h_branch)
    self$b2 <- nn_linear(h_branch, h_branch)

    ## SDoH branch.
    self$d1 <- nn_linear(d_dim, h_branch)
    self$d2 <- nn_linear(h_branch, h_branch)

    ## SES branch.
    self$s1 <- nn_linear(s_dim, h_branch)
    self$s2 <- nn_linear(h_branch, h_branch)

    ## socioaffective branch.
    self$a1 <- nn_linear(a_dim, h_branch)
    self$a2 <- nn_linear(h_branch, h_branch)

    ## explicit diagnostic-interaction branch.
    ## Input already contains cumulative-BMI x SDoH/SES/SA and x wave products.
    self$x1 <- nn_linear(x_dim, h_diag)
    self$x2 <- nn_linear(h_diag, h_branch)

    ## first-round cross-gating among substantive branches.
    self$g1_b <- nn_linear(4L * h_branch, h_branch)
    self$g1_s <- nn_linear(4L * h_branch, h_branch)
    self$g1_a <- nn_linear(4L * h_branch, h_branch)
    self$g1_d <- nn_linear(4L * h_branch, h_branch)
    self$g1_x <- nn_linear(4L * h_branch, h_branch)

    ## second-round cross-gating.
    self$g2_b <- nn_linear(4L * h_branch, h_branch)
    self$g2_s <- nn_linear(4L * h_branch, h_branch)
    self$g2_a <- nn_linear(4L * h_branch, h_branch)
    self$g2_d <- nn_linear(4L * h_branch, h_branch)
    self$g2_x <- nn_linear(4L * h_branch, h_branch)

    ## Explicit higher-order mixer over 5 branches:
    ## D, B, S, A, Xdiag.
    ## Terms: 5 main + 10 pairwise + 10 three-way + 5 four-way + 1 five-way = 31 blocks.
    self$joint_mix1 <- nn_linear(31L * h_branch, h_mix)
    self$joint_mix2 <- nn_linear(h_mix, latent_dim)
    self$drop <- nn_dropout(p = drop_p)

    ## Delta heads, one per age layer.
    self$heads <- nn_module_list(lapply(1:n_age_layers, function(i) nn_linear(latent_dim, 1L)))

    ## Force Stage 2 to start as Stage 1: delta = 0.
    if (zero_delta_heads) {
      with_no_grad({
        for (i in seq_len(n_age_layers)) {
          self$heads[[i]]$weight$zero_()
          self$heads[[i]]$bias$zero_()
        }
      })
    }
  },

  forward = function(b, d, s, a, xdiag) {
    hb <- b %>%
      self$b1() %>% nnf_relu() %>% self$drop() %>%
      self$b2() %>% nnf_relu()

    hd <- d %>%
      self$d1() %>% nnf_relu() %>% self$drop() %>%
      self$d2() %>% nnf_relu()

    hs <- s %>%
      self$s1() %>% nnf_relu() %>% self$drop() %>%
      self$s2() %>% nnf_relu()

    ha <- a %>%
      self$a1() %>% nnf_relu() %>% self$drop() %>%
      self$a2() %>% nnf_relu()

    hx <- xdiag %>%
      self$x1() %>% nnf_relu() %>% self$drop() %>%
      self$x2() %>% nnf_relu()

    ## First-round gates. The diagnostic branch participates directly.
    g1d <- torch_sigmoid(self$g1_d(torch_cat(list(hb, hs, ha, hx), dim = 2)))
    g1b <- torch_sigmoid(self$g1_b(torch_cat(list(hd, hs, ha, hx), dim = 2)))
    g1s <- torch_sigmoid(self$g1_s(torch_cat(list(hd, hb, ha, hx), dim = 2)))
    g1a <- torch_sigmoid(self$g1_a(torch_cat(list(hd, hb, hs, hx), dim = 2)))
    g1x <- torch_sigmoid(self$g1_x(torch_cat(list(hd, hb, hs, ha), dim = 2)))

    td <- hd * g1d
    tb <- hb * g1b
    ts <- hs * g1s
    ta <- ha * g1a
    tx <- hx * g1x

    ## Second-round gates.
    g2d <- torch_sigmoid(self$g2_d(torch_cat(list(tb, ts, ta, tx), dim = 2)))
    g2b <- torch_sigmoid(self$g2_b(torch_cat(list(td, ts, ta, tx), dim = 2)))
    g2s <- torch_sigmoid(self$g2_s(torch_cat(list(td, tb, ta, tx), dim = 2)))
    g2a <- torch_sigmoid(self$g2_a(torch_cat(list(td, tb, ts, tx), dim = 2)))
    g2x <- torch_sigmoid(self$g2_x(torch_cat(list(td, tb, ts, ta), dim = 2)))

    rd <- td * g2d
    rb <- tb * g2b
    rs <- ts * g2s
    ra <- ta * g2a
    rx <- tx * g2x

    h_joint <- torch_cat(list(
      ## main branch representations
      rd, rb, rs, ra, rx,

      ## pairwise products
      rd * rb, rd * rs, rd * ra, rd * rx,
      rb * rs, rb * ra, rb * rx,
      rs * ra, rs * rx,
      ra * rx,

      ## three-way products
      rd * rb * rs, rd * rb * ra, rd * rb * rx,
      rd * rs * ra, rd * rs * rx, rd * ra * rx,
      rb * rs * ra, rb * rs * rx, rb * ra * rx,
      rs * ra * rx,

      ## four-way products
      rd * rb * rs * ra,
      rd * rb * rs * rx,
      rd * rb * ra * rx,
      rd * rs * ra * rx,
      rb * rs * ra * rx,

      ## five-way product
      rd * rb * rs * ra * rx
    ), dim = 2)

    z <- h_joint %>%
      self$joint_mix1() %>% nnf_relu() %>% self$drop() %>%
      self$joint_mix2() %>% nnf_relu()

    outs <- lapply(seq_len(self$n_age_layers), function(i) {
      self$heads[[i]](z)
    })

    delta_heads <- torch_cat(outs, dim = 2)
    list(z_shared = z, delta_heads = delta_heads)
  }
)

## ================================================================
## RUN ONE TRAIN / VALIDATION / HOLDOUT SPLIT
## ================================================================
run_training_split <- function(holdout_ids, val_ids, file_tag, fold = NULL) {
  is_oof <- !is.null(fold)
  holdout_split <- if (is_oof) "holdout" else "test2"
  all_ids <- unique(dat_num_base$id)
  train_ids <- setdiff(all_ids, c(holdout_ids, val_ids))

  if (length(intersect(holdout_ids, val_ids))) {
    stop("Holdout and validation respondents overlap.")
  }

  dat_num <- dat_num_base %>%
    mutate(
      split = case_when(
        id %in% train_ids ~ "train",
        id %in% val_ids ~ "val",
        id %in% holdout_ids ~ .env$holdout_split
      )
    )

  tr  <- which(dat_num$split == "train")
  va  <- which(dat_num$split == "val")
  te2 <- which(dat_num$split == holdout_split)

  if (!length(tr) || !length(va) || !length(te2)) {
    stop("Training, validation, and holdout must each have at least one row.")
  }
  dat_num$age_layer <- if (is_oof) {
    make_fold_age_layers(dat_num$target_age, tr, n_age_layers, age_layer_mode)
  } else {
    make_age_layers(dat_num$target_age, n_layers = n_age_layers, mode = age_layer_mode)
  }

  cat("Train rows:", length(tr), " | Val rows:", length(va), " | Held-out rows:", length(te2), "\n")
  cat("Train ids:", length(unique(dat_num$id[tr])),
      " | Val ids:", length(unique(dat_num$id[va])),
      " | Held-out ids:", length(unique(dat_num$id[te2])), "\n")

  split_rows_df <- dat_num %>%
    select(
      row_id, id, target_wave, target_age,
      age_bin, age_bin_lower, age_bin_upper, age_bin_mid,
      age_layer, split
    )
  write.csv(split_rows_df, paste0(file_tag, "_split_rows.csv"), row.names = FALSE)

  cat("\nRows by split and target_wave:\n")
  print(table(dat_num$split, dat_num$target_wave))
  cat("\nRows by split and age_layer:\n")
  print(table(dat_num$split, dat_num$age_layer))

  age_layer_lookup <- dat_num %>%
    group_by(age_layer) %>%
    summarise(
      n_rows   = n(),
      min_age  = min(target_age, na.rm = TRUE),
      max_age  = max(target_age, na.rm = TRUE),
      mean_age = mean(target_age, na.rm = TRUE),
      .groups  = "drop"
    ) %>%
    arrange(age_layer)

  cat("\nAge-layer lookup:\n")
  print(age_layer_lookup)
  write.csv(age_layer_lookup, paste0(file_tag, "_age_layer_lookup.csv"), row.names = FALSE)

  ## ================================================================
  ## 6) BUILD MATRICES
  ## ================================================================
  binary_idx <- if (is_oof) tr else seq_len(nrow(dat_num))
  b_obj <- prep_scaled_matrix(dat_num, body_vars, tr, binary_idx)
  d_obj <- prep_scaled_matrix(dat_num, sdoh_vars, tr, binary_idx)
  s_obj <- prep_scaled_matrix(dat_num, ses_vars, tr, binary_idx)
  a_obj <- prep_scaled_matrix(dat_num, sa_vars, tr, binary_idx)

  B <- b_obj$X
  D <- d_obj$X
  S <- s_obj$X
  A <- a_obj$X


  ## Explicit diagnostic-interaction branch matrices.
  ## C = cumulative/prior BMI terms; G = SDoH/SES/SA terms. Both are train-scaled.
  diag_cum_obj   <- prep_scaled_matrix(dat_num, diag_cum_bmi_vars, tr, binary_idx)
  diag_added_obj <- prep_scaled_matrix(dat_num, diag_added_all_vars, tr, binary_idx)

  C_diag <- diag_cum_obj$X
  G_diag <- diag_added_obj$X
  colnames(C_diag) <- sanitize_names(paste0(diag_cum_bmi_vars, "_z"))
  colnames(G_diag) <- sanitize_names(diag_added_all_vars)

  Xdiag_raw <- make_diag_interaction_matrix(
    Cmat = C_diag,
    Amat = G_diag,
    wave_vec = dat_num$target_wave,
    waves = all_target_waves,
    include_pairwise = include_diag_pairwise_body_x_added,
    include_wave = include_diag_threeway_with_wave
  )

  Xdiag_scaled_obj <- scale_matrix_using_train(
    Xdiag_raw,
    tr_idx = tr,
    standardize = standardize_diag_interactions
  )
  XDIAG <- Xdiag_scaled_obj$X

  diag_feature_lookup <- data.frame(
    feature_index = seq_len(ncol(XDIAG)),
    feature_name = colnames(Xdiag_raw),
    stringsAsFactors = FALSE
  )
  write.csv(diag_feature_lookup, paste0(file_tag, "_diag_interaction_feature_lookup.csv"), row.names = FALSE)
  cat("Explicit diagnostic-interaction features:", ncol(XDIAG), "\n")


  B_tr  <- B[tr,  , drop = FALSE]; B_va  <- B[va,  , drop = FALSE]; B_te2  <- B[te2, , drop = FALSE]
  D_tr  <- D[tr,  , drop = FALSE]; D_va  <- D[va,  , drop = FALSE]; D_te2  <- D[te2, , drop = FALSE]
  S_tr  <- S[tr,  , drop = FALSE]; S_va  <- S[va,  , drop = FALSE]; S_te2  <- S[te2, , drop = FALSE]
  A_tr  <- A[tr,  , drop = FALSE]; A_va  <- A[va,  , drop = FALSE]; A_te2  <- A[te2, , drop = FALSE]
  XDIAG_tr <- XDIAG[tr, , drop = FALSE]; XDIAG_va <- XDIAG[va, , drop = FALSE]; XDIAG_te2 <- XDIAG[te2, , drop = FALSE]

  Y <- matrix(dat_num$target_residual, ncol = 1)
  LGCM <- matrix(dat_num$lgcm_pred, ncol = 1)

  Y_tr  <- Y[tr,  , drop = FALSE]
  Y_va  <- Y[va,  , drop = FALSE]
  Y_te2 <- Y[te2, , drop = FALSE]

  wave_tr  <- dat_num$target_wave[tr]
  wave_va  <- dat_num$target_wave[va]
  wave_te2 <- dat_num$target_wave[te2]

  age_layer_tr  <- dat_num$age_layer[tr]
  age_layer_va  <- dat_num$age_layer[va]
  age_layer_te2 <- dat_num$age_layer[te2]

  age_bin_tr  <- dat_num$age_bin[tr]
  age_bin_va  <- dat_num$age_bin[va]
  age_bin_te2 <- dat_num$age_bin[te2]

  all_age_bins <- sort(unique(dat_num$age_bin))
  all_age_layers <- seq_len(n_age_layers)

  wave_age_tr  <- paste0("w", wave_tr,  "_ageL", age_layer_tr)
  wave_age_va  <- paste0("w", wave_va,  "_ageL", age_layer_va)
  wave_age_te2 <- paste0("w", wave_te2, "_ageL", age_layer_te2)
  all_wave_age_groups <- as.vector(outer(paste0("w", all_target_waves), paste0("_ageL", all_age_layers), paste0))


  linear_fit_idx <- if (is_oof || linear_diag_fit_scope == "train_only") tr else seq_len(nrow(dat_num))
  linear_diag <- build_linear_diagnostic_delta(
    df_all = dat_num,
    fit_idx = linear_fit_idx,
    cum_vars = diag_cum_bmi_vars,
    added_vars = diag_added_all_vars,
    waves = all_target_waves
  )

  linear_diag_delta_all <- linear_diag$delta
  write.csv(linear_diag$fit_table, paste0(file_tag, "_linear_diag_fit_table.csv"), row.names = FALSE)
  cat("\nLinear diagnostic fit table:\n")
  print(linear_diag$fit_table)


  ## Stage 1 inverse-frequency age-layer weights.
  age_layer_train_counts <- table(age_layer_tr)
  age_layer_train_weights <- 1 / as.numeric(age_layer_train_counts)
  names(age_layer_train_weights) <- names(age_layer_train_counts)

  sample_weight_tr_stage1 <- age_layer_train_weights[as.character(age_layer_tr)]
  sample_weight_tr_stage1 <- sample_weight_tr_stage1 / mean(sample_weight_tr_stage1, na.rm = TRUE)

  ## Stage 2 weights = age-layer weights x optional target-wave weights.
  sample_weight_tr_stage2 <- sample_weight_tr_stage1
  if (use_wave_weights_stage2) {
    ww <- wave_weight_map[as.character(wave_tr)]
    ww[is.na(ww)] <- 1
    sample_weight_tr_stage2 <- sample_weight_tr_stage2 * as.numeric(ww)
    sample_weight_tr_stage2 <- sample_weight_tr_stage2 / mean(sample_weight_tr_stage2, na.rm = TRUE)
  }

  stage2_batch_group <- NULL
  if (stage2_balance_by == "target_wave") {
    stage2_batch_group <- paste0("w", wave_tr)
  } else if (stage2_balance_by == "wave_age_layer") {
    stage2_batch_group <- wave_age_tr
  } else if (stage2_balance_by == "none") {
    stage2_batch_group <- NULL
  } else {
    stop("stage2_balance_by must be 'none', 'target_wave', or 'wave_age_layer'.")
  }

  row_id_te2 <- dat_num$row_id[te2]
  id_te2     <- dat_num$id[te2]
  age_te2    <- dat_num$target_age[te2]
  bin_te2    <- dat_num$age_bin[te2]
  obs_te2    <- dat_num$target_residual[te2]
  lgcm_te2   <- LGCM[te2, 1]
  post_meta_te2 <- if (length(post_group_vars) > 0L) {
    dat[te2, c("row_id", post_group_vars), drop = FALSE] %>%
      distinct(row_id, .keep_all = TRUE)
  } else {
    data.frame(row_id = dat$row_id[te2])
  }

  ## ================================================================
  ## 7) TORCH TENSORS
  ## ================================================================
  b_tr  <- torch_tensor(B_tr,  dtype = torch_float(), device = device)
  b_va  <- torch_tensor(B_va,  dtype = torch_float(), device = device)
  b_te2 <- torch_tensor(B_te2, dtype = torch_float(), device = device)

  d_tr  <- torch_tensor(D_tr,  dtype = torch_float(), device = device)
  d_va  <- torch_tensor(D_va,  dtype = torch_float(), device = device)
  d_te2 <- torch_tensor(D_te2, dtype = torch_float(), device = device)

  s_tr  <- torch_tensor(S_tr,  dtype = torch_float(), device = device)
  s_va  <- torch_tensor(S_va,  dtype = torch_float(), device = device)
  s_te2 <- torch_tensor(S_te2, dtype = torch_float(), device = device)

  a_tr  <- torch_tensor(A_tr,  dtype = torch_float(), device = device)
  a_va  <- torch_tensor(A_va,  dtype = torch_float(), device = device)
  a_te2 <- torch_tensor(A_te2, dtype = torch_float(), device = device)

  xdiag_tr  <- torch_tensor(XDIAG_tr,  dtype = torch_float(), device = device)
  xdiag_va  <- torch_tensor(XDIAG_va,  dtype = torch_float(), device = device)
  xdiag_te2 <- torch_tensor(XDIAG_te2, dtype = torch_float(), device = device)

  y_tr  <- torch_tensor(Y_tr,  dtype = torch_float(), device = device)
  y_va  <- torch_tensor(Y_va,  dtype = torch_float(), device = device)
  y_te2 <- torch_tensor(Y_te2, dtype = torch_float(), device = device)

  w_tr_stage1 <- torch_tensor(matrix(sample_weight_tr_stage1, ncol = 1), dtype = torch_float(), device = device)
  w_tr_stage2 <- torch_tensor(matrix(sample_weight_tr_stage2, ncol = 1), dtype = torch_float(), device = device)

  age_onehot_tr  <- torch_tensor(make_onehot_matrix(age_layer_tr,  n_age_layers), dtype = torch_float(), device = device)
  age_onehot_va  <- torch_tensor(make_onehot_matrix(age_layer_va,  n_age_layers), dtype = torch_float(), device = device)
  age_onehot_te2 <- torch_tensor(make_onehot_matrix(age_layer_te2, n_age_layers), dtype = torch_float(), device = device)

  ## ================================================================
  ## 10) TRAIN ONE SEED
  ## ================================================================
  train_one_seed_delta_strategy <- function(seed) {
    torch_manual_seed(seed)
    set.seed(seed)

    n_train <- nrow(B_tr)
    n_batches_stage1 <- ceiling(n_train / batch_size)

    group_metrics_store <- list()
    group_metrics_counter <- 0L

    append_metrics <- function(df) {
      group_metrics_counter <<- group_metrics_counter + 1L
      group_metrics_store[[group_metrics_counter]] <<- df
    }

    ## ----------------------------
    ## Stage 1: body-conditioned model
    ## ----------------------------
    model1 <- body_conditioning_agehead_net(
      b_dim = ncol(B_tr),
      n_age_layers = n_age_layers,
      h1 = 24,
      h2 = 16,
      drop_p = 0.20
    )$to(device = device)

    opt1 <- optim_adam(
      model1$parameters,
      lr = lr_stage1,
      weight_decay = weight_decay_stage1
    )

    best_val_mse1 <- Inf
    best_epoch1 <- NA_integer_
    best_state1 <- NULL
    patience_count1 <- 0L

    for (epoch in seq_len(epochs_stage1)) {
      model1$train()
      idx_all <- sample.int(n_train)
      running_loss <- 0

      for (bb in seq_len(n_batches_stage1)) {
        i1 <- (bb - 1) * batch_size + 1
        i2 <- min(bb * batch_size, n_train)
        idx <- idx_all[i1:i2]

        opt1$zero_grad()

        out <- model1(b_tr[idx, , drop = FALSE])
        pred_sel <- select_head_predictions_torch(out$pred_heads, age_onehot_tr[idx, , drop = FALSE])

        loss <- weighted_mse(pred_sel, y_tr[idx, , drop = FALSE], w_tr_stage1[idx, , drop = FALSE])
        loss$backward()
        opt1$step()

        running_loss <- running_loss + loss$item()
      }

      model1$eval()
      with_no_grad({
        out_va <- model1(b_va)
        pred_va_sel <- select_head_predictions_torch(out_va$pred_heads, age_onehot_va)
        val_mse <- weighted_mse(pred_va_sel, y_va, torch_ones_like(y_va))$item()

        pred_va_raw <- as.numeric(as.array(pred_va_sel$cpu()))
        y_va_raw <- as.numeric(Y_va[, 1])

        rmse_va <- calc_rmse(pred_va_raw, y_va_raw)
        r2_va <- calc_r2(pred_va_raw, y_va_raw)
        pva_va <- calc_prop_var_accounted(pred_va_raw, y_va_raw)
      })

      if (val_mse < best_val_mse1) {
        best_val_mse1 <- val_mse
        best_epoch1 <- epoch
        best_state1 <- clone_state_dict(model1)
        patience_count1 <- 0L
        cat(sprintf("[Seed %d][Stage 1] New best epoch: %d | best val mse = %.4f\n",
                    seed, best_epoch1, best_val_mse1))
      } else {
        patience_count1 <- patience_count1 + 1L
      }

      if (epoch %% verbose_every == 0) {
        cat(sprintf(
          "[Seed %d][Stage 1] Epoch %3d | train loss=%.4f | Val RMSE=%.4f | Val R2=%.4f | Val PVA=%.4f\n",
          seed, epoch, running_loss / n_batches_stage1, rmse_va, r2_va, pva_va
        ))

        m_wave <- make_group_metrics_df(pred_va_raw, y_va_raw, wave_va, all_target_waves,
                                        "stage1", epoch, "val", "target_wave", seed)
        m_bin  <- make_group_metrics_df(pred_va_raw, y_va_raw, age_bin_va, all_age_bins,
                                        "stage1", epoch, "val", "age_bin", seed)
        append_metrics(m_wave); append_metrics(m_bin)

        print_group_metrics(m_wave, sprintf("[Seed %d][Stage 1][Epoch %d] VAL by target_wave", seed, epoch))
        print_group_metrics(m_bin,  sprintf("[Seed %d][Stage 1][Epoch %d] VAL by age_bin", seed, epoch))
      }

      if (patience_count1 >= patience_stage1) {
        cat(sprintf("[Seed %d][Stage 1] Early stopping at epoch %d (best epoch = %d)\n",
                    seed, epoch, best_epoch1))
        break
      }
    }

    if (is.null(best_state1)) stop("No Stage 1 best state saved.")
    model1$load_state_dict(best_state1)
    model1$eval()

    ## Precompute frozen Stage 1 base predictions for training and validation.
    with_no_grad({
      base_tr_heads  <- model1(b_tr)$pred_heads
      base_va_heads  <- model1(b_va)$pred_heads

      base_tr_sel  <- select_head_predictions_torch(base_tr_heads, age_onehot_tr)
      base_va_sel  <- select_head_predictions_torch(base_va_heads, age_onehot_va)
    })

    ## ----------------------------
    ## Stage 2: no-gate full delta training
    ## ----------------------------
    model2 <- stage2_delta_multigate_net(
      b_dim = ncol(B_tr),
      d_dim = ncol(D_tr),
      s_dim = ncol(S_tr),
      a_dim = ncol(A_tr),
      x_dim = ncol(XDIAG_tr),
      n_age_layers = n_age_layers,
      h_branch = 16,
      h_diag = 16,
      h_mix = 72,
      latent_dim = 12,
      drop_p = 0.20,
      zero_delta_heads = TRUE
    )$to(device = device)

    cat("Stage 2 initialized as frozen Stage 1 + learned delta correction.\n")
    cat("Stage 2 strategy: ordinary no-gate validation-selected delta training.\n")
    cat("Stage 2 batch balance:", stage2_balance_by, "\n")
    cat(sprintf("Stage 2 lambda_delta = %.6f | epochs = %d | patience = %d\n",
                lambda_delta_stage2, epochs_stage2, patience_stage2))

    stage2_history_store <- list()
    stage2_history_counter <- 0L
    append_stage2_history <- function(df) {
      stage2_history_counter <<- stage2_history_counter + 1L
      stage2_history_store[[stage2_history_counter]] <<- df
    }

    ## For this graphing/fair-comparison version, the best Stage 2 model is chosen
    ## only from ordinary Stage 2 training epochs using validation MSE. It is not compared against Stage 1
    ## with an accept/reject gate, so the full SES/SA model is allowed to move away
    ## from the body-only drift surface.
    best_val_pva2 <- -Inf
    best_val_mse2 <- Inf
    best_epoch2 <- NA_integer_
    best_phase2 <- "no_gate_validation_selected_epoch"
    best_state2 <- NULL
    bad_epochs2 <- 0L
    accepted_steps2 <- NA_integer_
    rejected_steps2 <- NA_integer_
    lr_current <- lr_stage2
    lambda_delta <- lambda_delta_stage2

    opt2 <- optim_adam(
      model2$parameters,
      lr = lr_current,
      weight_decay = weight_decay_stage2
    )

    for (epoch2 in seq_len(epochs_stage2)) {
      model2$train()
      running_loss <- 0
      running_fit <- 0
      running_delta <- 0
      running_batches <- 0L

      batches <- make_balanced_batches(
        n_train = n_train,
        batch_size = batch_size,
        group_vec = stage2_batch_group,
        balance = !is.null(stage2_batch_group)
      )

      for (bb in seq_along(batches)) {
        idx <- batches[[bb]]

        opt2$zero_grad()

        out_delta <- model2(
          b_tr[idx, , drop = FALSE],
          d_tr[idx, , drop = FALSE],
          s_tr[idx, , drop = FALSE],
          a_tr[idx, , drop = FALSE],
          xdiag_tr[idx, , drop = FALSE]
        )

        delta_sel <- select_head_predictions_torch(out_delta$delta_heads, age_onehot_tr[idx, , drop = FALSE])
        pred_sel <- base_tr_sel[idx, , drop = FALSE] + delta_sel

        fit_loss <- weighted_mse(
          pred_sel,
          y_tr[idx, , drop = FALSE],
          w_tr_stage2[idx, , drop = FALSE]
        )

        delta_loss <- weighted_mean_square(delta_sel, w_tr_stage2[idx, , drop = FALSE])
        loss <- fit_loss + lambda_delta * delta_loss

        loss$backward()
        opt2$step()

        running_loss <- running_loss + loss$item()
        running_fit <- running_fit + fit_loss$item()
        running_delta <- running_delta + delta_loss$item()
        running_batches <- running_batches + 1L
      }

      model2$eval()
      with_no_grad({
        out_va_delta <- model2(b_va, d_va, s_va, a_va, xdiag_va)
        delta_va_sel <- select_head_predictions_torch(out_va_delta$delta_heads, age_onehot_va)
        pred_va_sel <- base_va_sel + delta_va_sel

        val_mse <- weighted_mse(pred_va_sel, y_va, torch_ones_like(y_va))$item()

        pred_va_raw <- as.numeric(as.array(pred_va_sel$cpu()))
        delta_va_raw <- as.numeric(as.array(delta_va_sel$cpu()))
        y_va_raw <- as.numeric(Y_va[, 1])

        rmse_va <- calc_rmse(pred_va_raw, y_va_raw)
        r2_va <- calc_r2(pred_va_raw, y_va_raw)
        pva_va <- calc_prop_var_accounted(pred_va_raw, y_va_raw)
        delta_abs_mean <- mean(abs(delta_va_raw), na.rm = TRUE)
        delta_sd <- sd(delta_va_raw, na.rm = TRUE)
      })

      improved <- is.finite(val_mse) && (val_mse < best_val_mse2 - min_delta_stage2_mse)
      status <- ifelse(improved, "BEST", "NO_IMPROVE")

      if (improved) {
        best_val_pva2 <- pva_va
        best_val_mse2 <- val_mse
        best_epoch2 <- epoch2
        best_state2 <- clone_state_dict(model2)
        bad_epochs2 <- 0L
      } else {
        bad_epochs2 <- bad_epochs2 + 1L
      }

      append_stage2_history(data.frame(
        seed = seed,
        step = epoch2,
        global_epoch = epoch2,
        status = status,
        proposed_val_mse = val_mse,
        proposed_val_rmse = rmse_va,
        proposed_val_r2 = r2_va,
        proposed_val_pva = pva_va,
        retained_best_val_pva = best_val_pva2,
        retained_best_val_mse = best_val_mse2,
        lr_after_step = lr_current,
        lambda_after_step = lambda_delta,
        train_loss_mean = ifelse(running_batches > 0, running_loss / running_batches, NA_real_),
        train_fit_mean = ifelse(running_batches > 0, running_fit / running_batches, NA_real_),
        train_delta_penalty_mean = ifelse(running_batches > 0, running_delta / running_batches, NA_real_),
        proposed_delta_abs_mean = delta_abs_mean,
        proposed_delta_sd = delta_sd,
        accepted_steps = accepted_steps2,
        rejected_steps = rejected_steps2,
        stringsAsFactors = FALSE
      ))

      if (improved || epoch2 %% verbose_every == 0) {
        cat(sprintf(
          "[Seed %d][Stage 2 %s] epoch=%03d | Val PVA=%.4f | Val R2=%.4f | best PVA=%.4f | mean|delta|=%.4f | sd(delta)=%.4f | bad=%d/%d\n",
          seed, status, epoch2, pva_va, r2_va, best_val_pva2, delta_abs_mean, delta_sd, bad_epochs2, patience_stage2
        ))
      }

      if (improved || epoch2 %% stage2_group_metrics_every_steps == 0) {
        m_wave <- make_group_metrics_df(pred_va_raw, y_va_raw, wave_va, all_target_waves,
                                        "stage2_delta_training", epoch2, "val", "target_wave", seed)
        m_bin <- make_group_metrics_df(pred_va_raw, y_va_raw, age_bin_va, all_age_bins,
                                       "stage2_delta_training", epoch2, "val", "age_bin", seed)
        m_age_layer <- make_group_metrics_df(pred_va_raw, y_va_raw, age_layer_va, all_age_layers,
                                             "stage2_delta_training", epoch2, "val", "age_layer", seed)
        m_wave_age <- make_group_metrics_df(pred_va_raw, y_va_raw, wave_age_va, all_wave_age_groups,
                                            "stage2_delta_training", epoch2, "val", "wave_x_age_layer", seed)

        append_metrics(m_wave); append_metrics(m_bin); append_metrics(m_age_layer); append_metrics(m_wave_age)
      }

      if (bad_epochs2 >= patience_stage2) {
        cat(sprintf(
          "[Seed %d][Stage 2 STOP] No validation PVA improvement for %d epochs. best epoch = %d | best PVA = %.4f\n",
          seed, patience_stage2, best_epoch2, best_val_pva2
        ))
        break
      }
    }

    if (is.null(best_state2)) {
      cat(sprintf("[Seed %d][Stage 2 WARNING] No best state found; retaining current Stage 2 state.\n", seed))
      best_state2 <- clone_state_dict(model2)
      best_epoch2 <- epochs_stage2
    }

    model2$load_state_dict(best_state2)
    model2$eval()

    ## ----------------------------
    ## FINAL EVALUATION
    ## ----------------------------
    with_no_grad({
      out_stage1_va  <- model1(b_va)
      out_stage1_te2 <- model1(b_te2)

      base_va_sel_final  <- select_head_predictions_torch(out_stage1_va$pred_heads, age_onehot_va)
      base_te2_sel_final <- select_head_predictions_torch(out_stage1_te2$pred_heads, age_onehot_te2)

      out_delta_va  <- model2(b_va, d_va, s_va, a_va, xdiag_va)
      out_delta_te2 <- model2(b_te2, d_te2, s_te2, a_te2, xdiag_te2)

      delta_va_sel  <- select_head_predictions_torch(out_delta_va$delta_heads, age_onehot_va)
      delta_te2_sel <- select_head_predictions_torch(out_delta_te2$delta_heads, age_onehot_te2)

      pred_stage2_va_sel  <- base_va_sel_final + delta_va_sel
      pred_stage2_te2_sel <- base_te2_sel_final + delta_te2_sel
    })

    pred_stage1_va_sel <- as.numeric(as.array(base_va_sel_final$cpu()))
    pred_stage2_va_sel <- as.numeric(as.array(pred_stage2_va_sel$cpu()))
    delta_va_raw <- as.numeric(as.array(delta_va_sel$cpu()))

    pred_stage1_te2_sel <- as.numeric(as.array(base_te2_sel_final$cpu()))
    pred_stage2_te2_sel <- as.numeric(as.array(pred_stage2_te2_sel$cpu()))
    delta_te2_raw <- as.numeric(as.array(delta_te2_sel$cpu()))

    linear_delta_va_raw <- linear_diag_delta_all[va]
    linear_delta_te2_raw <- linear_diag_delta_all[te2]

    align_val_overall <- make_alignment_df(
      nn_delta = delta_va_raw,
      linear_delta = linear_delta_va_raw,
      split = "val",
      group_vec = NULL,
      group_type = "overall",
      seed = seed
    )
    align_test2_overall <- make_alignment_df(
      nn_delta = delta_te2_raw,
      linear_delta = linear_delta_te2_raw,
      split = holdout_split,
      group_vec = NULL,
      group_type = "overall",
      seed = seed
    )
    align_val_wave <- make_alignment_df(
      nn_delta = delta_va_raw,
      linear_delta = linear_delta_va_raw,
      split = "val",
      group_vec = wave_va,
      group_type = "target_wave",
      all_groups = all_target_waves,
      seed = seed
    )
    align_test2_wave <- make_alignment_df(
      nn_delta = delta_te2_raw,
      linear_delta = linear_delta_te2_raw,
      split = holdout_split,
      group_vec = wave_te2,
      group_type = "target_wave",
      all_groups = all_target_waves,
      seed = seed
    )
    align_val_wave_age <- make_alignment_df(
      nn_delta = delta_va_raw,
      linear_delta = linear_delta_va_raw,
      split = "val",
      group_vec = wave_age_va,
      group_type = "wave_x_age_layer",
      all_groups = all_wave_age_groups,
      seed = seed
    )
    align_test2_wave_age <- make_alignment_df(
      nn_delta = delta_te2_raw,
      linear_delta = linear_delta_te2_raw,
      split = holdout_split,
      group_vec = wave_age_te2,
      group_type = "wave_x_age_layer",
      all_groups = all_wave_age_groups,
      seed = seed
    )
    alignment_df_seed <- bind_rows(
      align_val_overall, align_test2_overall,
      align_val_wave, align_test2_wave,
      align_val_wave_age, align_test2_wave_age
    )

    pred_stage1_te2_heads <- as.array(out_stage1_te2$pred_heads$cpu())
    pred_delta_te2_heads  <- as.array(out_delta_te2$delta_heads$cpu())
    pred_stage2_te2_heads <- pred_stage1_te2_heads + pred_delta_te2_heads

    y_va_raw <- as.numeric(Y_va[, 1])
    y_te2_raw <- as.numeric(Y_te2[, 1])

    stage1_val_mse  <- calc_mse(pred_stage1_va_sel, y_va_raw)
    stage1_val_rmse <- calc_rmse(pred_stage1_va_sel, y_va_raw)
    stage1_val_r2   <- calc_r2(pred_stage1_va_sel, y_va_raw)
    stage1_val_pva  <- calc_prop_var_accounted(pred_stage1_va_sel, y_va_raw)

    final_val_mse  <- calc_mse(pred_stage2_va_sel, y_va_raw)
    final_val_rmse <- calc_rmse(pred_stage2_va_sel, y_va_raw)
    final_val_r2   <- calc_r2(pred_stage2_va_sel, y_va_raw)
    final_val_pva  <- calc_prop_var_accounted(pred_stage2_va_sel, y_va_raw)

    stage1_test2_mse  <- calc_mse(pred_stage1_te2_sel, y_te2_raw)
    stage1_test2_rmse <- calc_rmse(pred_stage1_te2_sel, y_te2_raw)
    stage1_test2_r2   <- calc_r2(pred_stage1_te2_sel, y_te2_raw)
    stage1_test2_pva  <- calc_prop_var_accounted(pred_stage1_te2_sel, y_te2_raw)

    final_test2_mse  <- calc_mse(pred_stage2_te2_sel, y_te2_raw)
    final_test2_rmse <- calc_rmse(pred_stage2_te2_sel, y_te2_raw)
    final_test2_r2   <- calc_r2(pred_stage2_te2_sel, y_te2_raw)
    final_test2_pva  <- calc_prop_var_accounted(pred_stage2_te2_sel, y_te2_raw)

    ## Group metrics for final val/test2.
    val_stage1_by_bin <- make_group_metrics_df(pred_stage1_va_sel, y_va_raw, age_bin_va, all_age_bins,
                                               "stage1", NA_integer_, "val", "age_bin", seed)
    val_final_by_bin <- make_group_metrics_df(pred_stage2_va_sel, y_va_raw, age_bin_va, all_age_bins,
                                              "stage2_delta", NA_integer_, "val", "age_bin", seed)
    test_stage1_by_bin <- make_group_metrics_df(pred_stage1_te2_sel, y_te2_raw, age_bin_te2, all_age_bins,
                                                "stage1", NA_integer_, holdout_split, "age_bin", seed)
    test_final_by_bin <- make_group_metrics_df(pred_stage2_te2_sel, y_te2_raw, age_bin_te2, all_age_bins,
                                               "stage2_delta", NA_integer_, holdout_split, "age_bin", seed)

    val_stage1_by_wave <- make_group_metrics_df(pred_stage1_va_sel, y_va_raw, wave_va, all_target_waves,
                                                "stage1", NA_integer_, "val", "target_wave", seed)
    val_final_by_wave <- make_group_metrics_df(pred_stage2_va_sel, y_va_raw, wave_va, all_target_waves,
                                               "stage2_delta", NA_integer_, "val", "target_wave", seed)
    test_stage1_by_wave <- make_group_metrics_df(pred_stage1_te2_sel, y_te2_raw, wave_te2, all_target_waves,
                                                 "stage1", NA_integer_, holdout_split, "target_wave", seed)
    test_final_by_wave <- make_group_metrics_df(pred_stage2_te2_sel, y_te2_raw, wave_te2, all_target_waves,
                                                "stage2_delta", NA_integer_, holdout_split, "target_wave", seed)

    val_stage1_by_agelayer <- make_group_metrics_df(pred_stage1_va_sel, y_va_raw, age_layer_va, all_age_layers,
                                                    "stage1", NA_integer_, "val", "age_layer", seed)
    val_final_by_agelayer <- make_group_metrics_df(pred_stage2_va_sel, y_va_raw, age_layer_va, all_age_layers,
                                                   "stage2_delta", NA_integer_, "val", "age_layer", seed)
    test_stage1_by_agelayer <- make_group_metrics_df(pred_stage1_te2_sel, y_te2_raw, age_layer_te2, all_age_layers,
                                                     "stage1", NA_integer_, holdout_split, "age_layer", seed)
    test_final_by_agelayer <- make_group_metrics_df(pred_stage2_te2_sel, y_te2_raw, age_layer_te2, all_age_layers,
                                                    "stage2_delta", NA_integer_, holdout_split, "age_layer", seed)

    val_stage1_by_wave_age <- make_group_metrics_df(pred_stage1_va_sel, y_va_raw, wave_age_va, all_wave_age_groups,
                                                    "stage1", NA_integer_, "val", "wave_x_age_layer", seed)
    val_final_by_wave_age <- make_group_metrics_df(pred_stage2_va_sel, y_va_raw, wave_age_va, all_wave_age_groups,
                                                   "stage2_delta", NA_integer_, "val", "wave_x_age_layer", seed)
    test_stage1_by_wave_age <- make_group_metrics_df(pred_stage1_te2_sel, y_te2_raw, wave_age_te2, all_wave_age_groups,
                                                     "stage1", NA_integer_, holdout_split, "wave_x_age_layer", seed)
    test_final_by_wave_age <- make_group_metrics_df(pred_stage2_te2_sel, y_te2_raw, wave_age_te2, all_wave_age_groups,
                                                    "stage2_delta", NA_integer_, holdout_split, "wave_x_age_layer", seed)

    list(
      stage1_best_epoch = best_epoch1,
      stage1_best_val_mse = best_val_mse1,
      stage2_best_epoch = best_epoch2,
      stage2_best_phase = best_phase2,
      stage2_best_val_mse = best_val_mse2,
      stage2_best_val_pva = best_val_pva2,
      stage2_accepted_steps = accepted_steps2,
      stage2_rejected_steps = rejected_steps2,
      stage2_final_lr = lr_current,
      stage2_final_lambda_delta = lambda_delta,

      stage1_val_mse = stage1_val_mse,
      stage1_val_rmse = stage1_val_rmse,
      stage1_val_r2 = stage1_val_r2,
      stage1_val_pva = stage1_val_pva,
      final_val_mse = final_val_mse,
      final_val_rmse = final_val_rmse,
      final_val_r2 = final_val_r2,
      final_val_pva = final_val_pva,
      delta_val_abs_mean = mean(abs(delta_va_raw), na.rm = TRUE),
      delta_val_sd = sd(delta_va_raw, na.rm = TRUE),
      linear_diag_delta_val_abs_mean = mean(abs(linear_delta_va_raw), na.rm = TRUE),
      nn_linear_delta_val_cor = align_val_overall$cor_nn_linear_delta[1],
      nn_linear_delta_val_r2 = align_val_overall$r2_nn_delta_on_linear_delta[1],

      stage1_test2_mse = stage1_test2_mse,
      stage1_test2_rmse = stage1_test2_rmse,
      stage1_test2_r2 = stage1_test2_r2,
      stage1_test2_pva = stage1_test2_pva,
      final_test2_mse = final_test2_mse,
      final_test2_rmse = final_test2_rmse,
      final_test2_r2 = final_test2_r2,
      final_test2_pva = final_test2_pva,
      delta_test2_abs_mean = mean(abs(delta_te2_raw), na.rm = TRUE),
      delta_test2_sd = sd(delta_te2_raw, na.rm = TRUE),
      linear_diag_delta_test2_abs_mean = mean(abs(linear_delta_te2_raw), na.rm = TRUE),
      nn_linear_delta_test2_cor = align_test2_overall$cor_nn_linear_delta[1],
      nn_linear_delta_test2_r2 = align_test2_overall$r2_nn_delta_on_linear_delta[1],

      linear_diag_alignment = alignment_df_seed,
      stage2_accept_history = bind_rows(stage2_history_store),

      group_metrics_training = bind_rows(group_metrics_store),
      group_metrics_final = bind_rows(
        val_stage1_by_bin, val_final_by_bin, test_stage1_by_bin, test_final_by_bin,
        val_stage1_by_wave, val_final_by_wave, test_stage1_by_wave, test_final_by_wave,
        val_stage1_by_agelayer, val_final_by_agelayer, test_stage1_by_agelayer, test_final_by_agelayer,
        val_stage1_by_wave_age, val_final_by_wave_age, test_stage1_by_wave_age, test_final_by_wave_age
      ),

      pred_test2_stage1_heads = pred_stage1_te2_heads,
      pred_test2_delta_heads  = pred_delta_te2_heads,
      pred_test2_final_heads  = pred_stage2_te2_heads,
      pred_test2_stage1_sel   = pred_stage1_te2_sel,
      pred_test2_delta_sel    = delta_te2_raw,
      pred_test2_final_sel    = pred_stage2_te2_sel
    )
  }

  ## ================================================================
  ## 11) RUN
  ## ================================================================
  results <- lapply(seeds, function(s) train_one_seed_delta_strategy(seed = s))

  ## ================================================================
  ## 12) METRICS SUMMARY
  ## ================================================================
  results_df <- bind_rows(lapply(seq_along(results), function(i) {
    r <- results[[i]]
    data.frame(
      seed = seeds[i],
      stage2_strategy = "frozen_stage1_plus_diaginteraction_delta_no_gate_validation_selected",
      stage2_balance_by = stage2_balance_by,
      age_heads = n_age_layers,

      stage1_best_epoch = r$stage1_best_epoch,
      stage1_best_val_mse = r$stage1_best_val_mse,
      stage2_best_epoch = r$stage2_best_epoch,
      stage2_best_phase = r$stage2_best_phase,
      stage2_best_val_mse = r$stage2_best_val_mse,
      stage2_best_val_pva = r$stage2_best_val_pva,
      stage2_accepted_steps = r$stage2_accepted_steps,
      stage2_rejected_steps = r$stage2_rejected_steps,
      stage2_final_lr = r$stage2_final_lr,
      stage2_final_lambda_delta = r$stage2_final_lambda_delta,

      stage1_val_mse = r$stage1_val_mse,
      stage1_val_rmse = r$stage1_val_rmse,
      stage1_val_r2 = r$stage1_val_r2,
      stage1_val_pva = r$stage1_val_pva,
      final_val_mse = r$final_val_mse,
      final_val_rmse = r$final_val_rmse,
      final_val_r2 = r$final_val_r2,
      final_val_pva = r$final_val_pva,
      delta_val_abs_mean = r$delta_val_abs_mean,
      delta_val_sd = r$delta_val_sd,
      linear_diag_delta_val_abs_mean = r$linear_diag_delta_val_abs_mean,
      nn_linear_delta_val_cor = r$nn_linear_delta_val_cor,
      nn_linear_delta_val_r2 = r$nn_linear_delta_val_r2,

      stage1_test2_mse = r$stage1_test2_mse,
      stage1_test2_rmse = r$stage1_test2_rmse,
      stage1_test2_r2 = r$stage1_test2_r2,
      stage1_test2_pva = r$stage1_test2_pva,
      final_test2_mse = r$final_test2_mse,
      final_test2_rmse = r$final_test2_rmse,
      final_test2_r2 = r$final_test2_r2,
      final_test2_pva = r$final_test2_pva,
      delta_test2_abs_mean = r$delta_test2_abs_mean,
      delta_test2_sd = r$delta_test2_sd,
      linear_diag_delta_test2_abs_mean = r$linear_diag_delta_test2_abs_mean,
      nn_linear_delta_test2_cor = r$nn_linear_delta_test2_cor,
      nn_linear_delta_test2_r2 = r$nn_linear_delta_test2_r2
    )
  }))

  print(results_df)
  write.csv(results_df, paste0(file_tag, "_metrics_by_seed.csv"), row.names = FALSE)

  summary_df <- results_df %>%
    summarise(
      n_seeds = n(),
      stage1_val_r2_mean = mean(stage1_val_r2, na.rm = TRUE),
      final_val_r2_mean = mean(final_val_r2, na.rm = TRUE),
      stage1_val_pva_mean = mean(stage1_val_pva, na.rm = TRUE),
      final_val_pva_mean = mean(final_val_pva, na.rm = TRUE),
      stage1_test2_r2_mean = mean(stage1_test2_r2, na.rm = TRUE),
      final_test2_r2_mean = mean(final_test2_r2, na.rm = TRUE),
      stage1_test2_pva_mean = mean(stage1_test2_pva, na.rm = TRUE),
      final_test2_pva_mean = mean(final_test2_pva, na.rm = TRUE),
      delta_test2_abs_mean = mean(delta_test2_abs_mean, na.rm = TRUE)
    )

  cat("\nSummary across seeds:\n")
  print(summary_df)
  write.csv(summary_df, paste0(file_tag, "_metrics_summary_across_seeds.csv"), row.names = FALSE)

  ## ================================================================
  ## 13) SAVE GROUP METRICS
  ## ================================================================
  training_group_metrics_df <- bind_rows(lapply(results, function(r) r$group_metrics_training))
  final_group_metrics_df <- bind_rows(lapply(results, function(r) r$group_metrics_final))
  stage2_training_history_df <- bind_rows(lapply(results, function(r) r$stage2_accept_history))

  write.csv(stage2_training_history_df, paste0(file_tag, "_stage2_training_history.csv"), row.names = FALSE)
  write.csv(stage2_training_history_df, paste0(file_tag, "_stage2_accept_reject_history.csv"), row.names = FALSE)  ## backward-compatible filename
  write.csv(training_group_metrics_df, paste0(file_tag, "_during_training_group_metrics.csv"), row.names = FALSE)
  write.csv(final_group_metrics_df, paste0(file_tag, "_final_group_metrics_long.csv"), row.names = FALSE)

  linear_diag_alignment_df <- bind_rows(lapply(results, function(r) r$linear_diag_alignment))
  write.csv(linear_diag_alignment_df, paste0(file_tag, "_linear_diag_delta_alignment.csv"), row.names = FALSE)

  cat("\nStage 2 no-gate training history head:\n")
  print(head(stage2_training_history_df, 20))

  cat("\nLinear diagnostic delta alignment, overall rows:\n")
  print(linear_diag_alignment_df %>% filter(group_type == "overall"))

  cat("\nHead of final group metrics:\n")
  print(head(final_group_metrics_df, 20))

  ## ================================================================
  ## 14) SAVE HELD-OUT PREDICTIONS BY SEED
  ## ================================================================
  preds_long_df <- bind_rows(lapply(seq_along(results), function(i) {
    r <- results[[i]]
    out <- data.frame(
      row_id = row_id_te2,
      id = id_te2,
      seed = seeds[i],
      target_wave = wave_te2,
      target_age = age_te2,
      age_bin = bin_te2,
      age_layer = age_layer_te2,
      obs_target_residual = obs_te2,
      lgcm_pred = lgcm_te2,

      pred_stage1_residual = r$pred_test2_stage1_sel,
      pred_stage2_delta = r$pred_test2_delta_sel,
      pred_final_residual = r$pred_test2_final_sel,
      linear_diag_delta = linear_diag_delta_all[te2],

      recon_stage1_bmi = lgcm_te2 + r$pred_test2_stage1_sel,
      recon_final_bmi = lgcm_te2 + r$pred_test2_final_sel,
      delta_final_minus_stage1_bmi = r$pred_test2_delta_sel
    )

    for (g in seq_len(n_age_layers)) {
      out[[paste0("pred_stage1_head", g)]] <- r$pred_test2_stage1_heads[, g]
      out[[paste0("pred_delta_head", g)]]  <- r$pred_test2_delta_heads[, g]
      out[[paste0("pred_final_head", g)]]  <- r$pred_test2_final_heads[, g]
    }

    out
  })) %>%
    left_join(post_meta_te2, by = "row_id")

  if (is_oof) {
    prediction_columns <- c("pred_stage1_residual", "pred_stage2_delta", "pred_final_residual")
    if (!all(vapply(preds_long_df[prediction_columns], function(x) all(is.finite(x)), logical(1)))) {
      stop("Nonfinite held-out predictions in outer fold ", fold, ".")
    }
    preds_long_df$oof_fold <- fold
  }
  write.csv(
    preds_long_df, paste0(file_tag, "_", holdout_split, "_predictions_by_seed.csv"),
    row.names = FALSE
  )

  ## ================================================================
  ## 15) SAVE MEAN HELD-OUT PREDICTIONS ACROSS SEEDS
  ## ================================================================
  preds_avg_df <- preds_long_df %>%
    group_by(row_id, id, target_wave, target_age, age_bin, age_layer, obs_target_residual, lgcm_pred) %>%
    summarise(
      pred_stage1_residual_mean = mean(pred_stage1_residual, na.rm = TRUE),
      pred_stage2_delta_mean = mean(pred_stage2_delta, na.rm = TRUE),
      pred_final_residual_mean = mean(pred_final_residual, na.rm = TRUE),
      recon_stage1_bmi_mean = mean(recon_stage1_bmi, na.rm = TRUE),
      recon_final_bmi_mean = mean(recon_final_bmi, na.rm = TRUE),
      delta_final_minus_stage1_bmi_mean = mean(delta_final_minus_stage1_bmi, na.rm = TRUE),
      across(starts_with("pred_stage1_head"), ~ mean(.x, na.rm = TRUE)),
      across(starts_with("pred_delta_head"), ~ mean(.x, na.rm = TRUE)),
      across(starts_with("pred_final_head"), ~ mean(.x, na.rm = TRUE)),
      .groups = "drop"
    ) %>%
    left_join(post_meta_te2, by = "row_id")

  if (is_oof) {
    preds_avg_df$oof_fold <- fold
  }
  write.csv(
    preds_avg_df, paste0(file_tag, "_", holdout_split, "_predictions_mean_across_seeds.csv"),
    row.names = FALSE
  )

  ## ================================================================
  ## 16) QUICK CHECKS
  ## ================================================================
  cat("\nHeld-out rows by target wave:\n")
  print(table(preds_avg_df$target_wave))

  cat("\nHeld-out rows by age layer:\n")
  print(table(preds_avg_df$age_layer))

  cat("\nHead of mean held-out predictions:\n")
  print(head(preds_avg_df))

  cat("\nDone. Files saved with tag: ", file_tag, "\n", sep = "")

  preds_avg_df
}

## ================================================================
## RUN ALL RESPONDENT FOLDS OR THE ORIGINAL TEST2 SPLIT
## ================================================================
uniq_ids <- unique(dat_num_base$id)
n_ids <- length(uniq_ids)

if (prediction_mode == "oof") {
  if (length(oof_folds) != 1L || !is.finite(oof_folds) ||
      oof_folds < 2L || oof_folds > n_ids || oof_folds != floor(oof_folds)) {
    stop("oof_folds must be an integer between 2 and the number of eligible respondents.")
  }
  if (anyNA(dat_num_base$row_id) || anyDuplicated(dat_num_base$row_id)) {
    stop("Cross-fitting requires a unique, nonmissing row_id for every eligible input row.")
  }

  set.seed(split_seed)
  shuffled_ids <- sample(uniq_ids)
  respondent_folds <- split(shuffled_ids, rep_len(seq_len(oof_folds), n_ids))

  fold_predictions <- lapply(seq_len(oof_folds), function(fold) {
    holdout_ids <- respondent_folds[[fold]]
    remaining_ids <- setdiff(uniq_ids, holdout_ids)
    n_val <- ceiling(0.20 * length(remaining_ids))
    if (n_val >= length(remaining_ids)) {
      stop("Too few respondents for training and validation in outer fold ", fold, ".")
    }

    set.seed(split_seed + fold)
    val_ids <- sample(remaining_ids, size = n_val)
    fold_tag <- sprintf("%s_fold%02d", report_tag, fold)
    cat(sprintf("\nOuter fold %d/%d\n", fold, oof_folds))
    run_training_split(holdout_ids, val_ids, file_tag = fold_tag, fold = fold)
  })

  oof_predictions <- bind_rows(fold_predictions)
  row_position <- match(dat_num_base$row_id, oof_predictions$row_id)
  if (nrow(oof_predictions) != nrow(dat_num_base) ||
      anyDuplicated(oof_predictions$row_id) || anyNA(row_position)) {
    stop("Expected exactly one out-of-fold prediction for each eligible input row.")
  }
  oof_predictions <- oof_predictions[row_position, , drop = FALSE]

  folded_ids <- unlist(respondent_folds, use.names = FALSE)
  folded_id_indices <- rep(seq_along(respondent_folds), lengths(respondent_folds))
  expected_fold <- folded_id_indices[match(dat_num_base$id, folded_ids)]
  if (!identical(as.character(oof_predictions$id), as.character(dat_num_base$id)) ||
      any(oof_predictions$oof_fold != expected_fold)) {
    stop("Saved predictions do not match the expected respondent and outer fold.")
  }

  oof_path <- paste0(report_tag, "_predictions_mean_across_seeds.csv")
  write.csv(oof_predictions, oof_path, row.names = FALSE)
  cat("\nSaved", nrow(oof_predictions), "out-of-fold predictions for",
      n_ids, "respondents to", oof_path, "\n")
} else {
  set.seed(split_seed)
  n_test2 <- ceiling(0.20 * n_ids)
  test2_ids <- sample(uniq_ids, size = n_test2)
  remain_ids <- setdiff(uniq_ids, test2_ids)
  n_val <- ceiling(0.20 * length(remain_ids))
  val_ids <- sample(remain_ids, size = n_val)
  run_training_split(test2_ids, val_ids, file_tag = file_tag)
}
