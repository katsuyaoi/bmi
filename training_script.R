# BMI_AC_01_train_weights.R
# Run once with source("BMI_AC_01_train_weights.R") in a fresh R session.
# Input: age_embedded_model_input.csv, including the precomputed LGCM residuals.
# Dependencies: dplyr and torch, with its backend installed.
# Each new fit trains A and C independently in every fold and seed.
# Saves each validation-selected model immediately in a compact RDS file.
# Saves predictions, performance and diagnostic contrasts. No reporting scripts run here.
# Keep the original prepared CSV and the entire AC_weights subfolder together.
# Changing projection references or reporting options does not require refitting.

local({
# "auto" fits on the first run, then loads completed models and fits missing ones.
# "load" requires all models to be saved and never starts training.
# "fresh" trains both models from scratch in a new set. Old results are kept.
mode <- "auto"
# Optional in auto/load mode. Point at a specific set containing manifest.rds.
# Otherwise the newest set for this project is used and checked for compatibility.
checkpoint_directory <- NULL
input_directory <- NULL  # Optional path to the folder with the original CSV.
stopifnot(length(mode)==1L, mode %in% c("auto","load","fresh"))
if (mode=="fresh" && !is.null(checkpoint_directory))
  stop("Leave checkpoint_directory NULL for a new fit.")
# Locate the prepared dataset before doing any training.
roots <- if (is.null(input_directory)) {
  unique(c(getwd(), "",
                     ""))
} else input_directory
found <- roots[file.exists(file.path(roots,"age_embedded_model_input.csv"))]
if (!length(found)) stop("Set input_directory to the folder containing age_embedded_model_input.csv.")
input_directory <- normalizePath(found[1L],winslash="/",mustWork=TRUE)
data_file <- file.path(input_directory,"age_embedded_model_input.csv")
if (!requireNamespace("dplyr",quietly=TRUE)) stop("Install dplyr first.")
if (!requireNamespace("torch",quietly=TRUE)) stop("Install torch and its backend first.")
suppressPackageStartupMessages({
  library(torch)
  library(dplyr)
})
device <- torch_device(if (torch::cuda_is_available()) "cuda" else "cpu")
message("Using ",device$type," and ",data_file)
result_root <- file.path(input_directory,"residual_result")
dir.create(result_root,showWarnings=FALSE,recursive=TRUE)
run_dir <- tempfile(pattern=paste0("AC_",mode,"_",format(Sys.time(),"%Y%m%d_%H%M%S"),"_"),
                    tmpdir=result_root)
if (!dir.create(run_dir,showWarnings=FALSE)) stop("Cannot create fresh output directory ",run_dir)
message("New output directory: ",run_dir)
prediction_name <- "bmi_AC_oof_predictions_mean_across_seeds.csv"

# 1. Fit or restore the fold-specific networks. No old prediction CSV is used.
run_log <- new.env(parent=emptyenv())
run_log$trained <- 0L
run_log$loaded <- 0L
local({
write_seed_predictions <- FALSE # Opt in for the original large per-seed CSV files.
reference_row_id <- NULL # Optional row_id from the input CSV (not respondent ID).
# Optional named, raw-scale replacements, e.g. c(black=0, hispanic=0, others=0,
# pinc=7, fed=3). Change all three race indicators together.
# Race, pinc and fed overrides affect C_fixed only. The remaining overrides
# apply to available values in both projections. Counts and recency cannot be
# overridden. Original group labels are always used for summaries.
fixed_overrides <- numeric(0)
# The default selects a central joint profile in the modal race category of
# the median wave. This selects only social covariates, never the wave input.
# Inspect bmi_AC_oof_fixed_profile.csv for the exact values.
split_seed <- 123L
oof_folds <- 5L
seeds <- 1:10
n_age_layers <- 7L
age_layer_mode <- "equal_width"
batch_size <- 256L
max_epochs <- 120L
patience <- 15L
# Same search budget. Each fold, seed and model selects by validation MSE.
grid <- data.frame(h1 = c(24L,48L), h2 = c(16L,24L), dropout = c(0.20,0.20),
                   lr = c(5e-4,5e-4), decay = c(5e-4,5e-4))
stopifnot(length(seeds) >= 1L, !anyDuplicated(seeds), nrow(grid) >= 1L,
          max_epochs > 0L, patience > 0L, batch_size >= 2L)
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

body_vars <- c(
  "female",
  "target_age",
  "body_last_bmi",
  "body_bmi_lag2",
  "body_bmi_lag3",
  "body_cum_mean_bmi",
  "body_n_bmi_obs",
  "body_years_since_last_bmi"
)


race_vars <- c("black", "hispanic", "others")
origin_vars <- c(race_vars, "pinc", "fed")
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


extra_vars <- c(origin_vars, ses_core_vars, sa_core_vars)
model_vars <- c(body_vars, extra_vars)
stopifnot(!anyDuplicated(model_vars), !any(model_vars %in%
          c("id","row_id","target_residual","lgcm_pred","target_wave")))

out_dir <- run_dir
file_tag <- file.path(out_dir, "bmi_AC")
message("Using ", data_file, "\nWriting to ", out_dir)


report_tag <- paste0(file_tag, "_oof")
write.csv(grid, paste0(report_tag, "_search_grid.csv"), row.names = FALSE)
dat <- read.csv(data_file, check.names = FALSE, stringsAsFactors = FALSE, colClasses = c(id = "character"))
required <- c("id","target_residual","lgcm_pred","target_age","target_wave",model_vars[model_vars != "target_age"])
if (anyDuplicated(names(dat))) stop("Duplicate input column names.")
if (length(setdiff(required, names(dat)))) {
  stop("Missing study columns: ", paste(setdiff(required, names(dat)), collapse = ", "))
}
if (!("row_id" %in% names(dat))) dat$row_id <- seq_len(nrow(dat))
for (v in setdiff(c(required, "row_id"), "id")) {
  z <- dat[[v]]
  x <- suppressWarnings(as.numeric(z))
  if (any(!is.na(z) & !is.finite(x) & nzchar(trimws(as.character(z))))) stop("Invalid numeric input in ", v)
  dat[[v]] <- x
}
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
dat$row_id <- suppressWarnings(as.numeric(as.character(dat$row_id)))
if (any(!is.finite(dat$row_id)) || anyDuplicated(dat$row_id)) stop("Invalid or duplicate row_id.")
if ("body_last_bmi_from_target_wave" %in% names(dat) &&
    any(dat$body_last_bmi_from_target_wave == 1, na.rm = TRUE)) {
  stop("Prior BMI includes same-wave BMI. Check the input builder.")
}
all_target_waves <- sort(unique(dat$target_wave))
cat("Rows:", nrow(dat), "\n")
cat("Unique ids:", length(unique(dat$id)), "\n")
cat("Target waves present:", paste(all_target_waves, collapse = ", "), "\n")

## ================================================================

dat_num_base <- dat
if (any(!nzchar(trimws(dat$id)))) stop("Empty respondent ID in eligible samples.")
wave_names <- paste0("wave_", all_target_waves)
features <- c(body_vars, extra_vars, wave_names)
# Split the social input block only for projection. Network inputs stay identical.
history_cols <- c(ses_core_vars, sa_core_vars)
count_recency <- grep("_(n_obs|years_since)$", history_cols, value = TRUE)
wave_history <- make_hist_names("ses_t")
timing_vars <- union(count_recency, wave_history)
# Explicitly enumerate the only social values that may be replaced. Unknown
# inputs must fail the partition check instead of being standardized by default.
value_vars <- c("ses_cog_ft","ses_cog_high","ses_dem_ft","ses_dem_high",
                "ses_ctl_ft","ses_ctl_high","ses_ed_highest",
                unlist(lapply(c("ses_inc", "ses_ed", "sa_sad", "sa_dep", "sa_happy",
                                "sa_opt", "sa_respect", "sa_hlth"),
                              function(v) paste0(v, c("", "_lag2", "_lag3", "_cum_mean"))),
                       use.names = FALSE))
# Original order for the reference values, fold encodings and audit files.
value_vars <- history_cols[history_cols %in% value_vars]
stopifnot(length(count_recency) == 18L, length(timing_vars) == 22L,
          length(value_vars) == 39L, !any(value_vars %in% timing_vars),
          setequal(grep("^ses_t($|_)", features, value = TRUE), wave_history),
          sum(endsWith(timing_vars, "_n_obs")) == 9L,
          sum(endsWith(timing_vars, "_years_since")) == 9L,
          setequal(c(origin_vars, timing_vars, value_vars), extra_vars))
retained <- c(body_vars, timing_vars, wave_names)
feature_spec <- data.frame(
  feature = features, A = features %in% body_vars, C_observed = TRUE,
  varies_in_C_standardized = features %in% c(retained, origin_vars),
  varies_in_C_fixed = features %in% retained,
  standardize_if_available = features %in% value_vars,
  preserve_count_or_recency = features %in% count_recency,
  preserve_wave_history = features %in% wave_history
)
write.csv(feature_spec, paste0(report_tag, "_features.csv"), row.names = FALSE)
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
  fill <- numeric(length(vars))

  if (length(scale_cols) > 0) {
    for (j in scale_cols) {
      xj_tr <- X[tr_idx, j]
      mu_j <- mean(xj_tr, na.rm = TRUE)
      sd_j <- sd(xj_tr, na.rm = TRUE)
      if (!is.finite(mu_j)) mu_j <- 0
      if (!is.finite(sd_j) || sd_j == 0) sd_j <- 1
      fill[j] <- mu_j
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
      fill[j] <- fill_j
      X[is.na(X[, j]), j] <- fill_j
    }
  }

  X[!is.finite(X)] <- 0
  list(X = X, vars = vars, mu = mu, sd = sdv, fill = fill)
}

# Apply the training-fold rules to the unchanged input. This includes the
# distinct mean imputation used for unscaled binary variables.
apply_scaling <- function(df, spec) {
  X <- as.matrix(df[,spec$vars,drop=FALSE])
  for (j in seq_along(spec$vars)) {
    X[is.na(X[,j]),j] <- spec$fill[j]
    X[,j] <- (X[,j] - spec$mu[j]) / spec$sd[j]
  }
  X[!is.finite(X)] <- 0
  spec$X <- X
  spec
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

clone_state_dict <- function(model) {
  sd <- model$state_dict()
  lapply(sd, function(x) x$clone())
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
  list(layer=head_lookup[head_id], breaks=breaks, head_lookup=head_lookup)
}

## ================================================================
residual_net <- nn_module(
  "residual_net",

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

## Common raw reference for projection ONLY. The same values are used in all
## folds. This pooled, descriptive reference never enters fitting, tuning,
## age-head construction or evaluation on observed covariates.
make_reference <- function(x, vars, override, requested_row) {
  race <- as.matrix(x[, race_vars, drop = FALSE])
  if (any(!is.na(race) & !(race %in% c(0, 1))) ||
      any(rowSums(race, na.rm = TRUE) > 1)) {
    stop("Expected mutually exclusive black, hispanic and others flags (0/1).")
  }
  ok <- which(complete.cases(x[, origin_vars, drop = FALSE]))
  if (!length(ok)) stop("No complete race and childhood SES profile.")
  if (is.null(requested_row)) {
    waves <- sort(unique(x$target_wave[ok]))
    w <- waves[which.min(abs(waves - median(x$target_wave)))]
    ok <- ok[x$target_wave[ok] == w]
    code <- as.numeric(race[ok, , drop = FALSE] %*% c(1, 2, 3))
    modal_code <- which.max(tabulate(code + 1L, nbins = 4L)) - 1L
    ok <- ok[code == modal_code]
    # Choose a single row near the median profile within this wave/category.
    # Missing entries incur a unit penalty and are filled once below.
    score <- numeric(length(ok))
    for (v in setdiff(vars, race_vars)) {
      a <- x[[v]][ok]
      good <- is.finite(a)
      if (!any(good)) next
      s <- sd(a[good])
      if (!is.finite(s) || s < 1e-10) s <- 1
      score <- score + ifelse(good, ((a - median(a[good])) / s)^2, 1)
    }
    k <- ok[which.min(score)]
  } else {
    if (length(requested_row) != 1L) stop("Provide one reference_row_id.")
    k <- match(requested_row, x$row_id)
    if (is.na(k) || !(k %in% ok)) stop("Reference row missing or social origins incomplete.")
  }
  # Use the same donor selection rule across scenarios. Never replace timing fields.
  z <- setdiff(vars, timing_vars)
  raw <- vapply(z, function(v) as.numeric(x[[v]][k]), numeric(1))
  src <- setNames(rep("reference row", length(z)), z)
  for (v in z[!is.finite(raw)]) {
    a <- x[[v]]
    a <- a[is.finite(a)]
    if (!length(a)) {
      raw[v] <- 0
      src[v] <- "all missing, zero"
    } else {
      raw[v] <- unname(quantile(a, 0.5, type = 1))
      src[v] <- "pooled lower median"
    }
  }
  if (length(override)) {
    nm <- names(override)
    if (any(nm %in% timing_vars)) stop("All timing inputs including the ses_t history must retain their observed encoding.")
    if ("target_wave" %in% nm) stop("Every C projection retains observed survey wave.")
    if (!is.numeric(override) || is.null(nm) || anyDuplicated(nm) ||
        !all(nm %in% z) || any(!is.finite(override))) stop("Invalid fixed_overrides.")
    if (any(nm %in% race_vars) && !all(race_vars %in% nm)) {
      stop("Specify all three race indicators together.")
    }
    for (v in nm) {
      a <- x[[v]][is.finite(x[[v]])]
      if (!length(a) || override[v] < min(a) || override[v] > max(a)) {
        stop("Reference outside observed range for ", v)
      }
      if ((is_binary_col(a) || v %in% origin_vars) && !(override[v] %in% a)) {
        stop("Invalid reference category for ", v)
      }
    }
    raw[nm] <- override
    src[nm] <- "override"
  }
  stopifnot(all(is.finite(raw)), all(raw[race_vars] %in% 0:1), sum(raw[race_vars]) <= 1)
  for (p in c("ses_cog", "ses_dem", "ses_ctl")) {
    if (raw[paste0(p, "_high")] > raw[paste0(p, "_ft")]) {
      stop("Inconsistent occupational indicators for ", p, ". Set fixed_overrides.")
    }
  }
  profile <- data.frame(variable = z, reference_value = unname(raw), source = unname(src))
  profile$used_in_C_standardized <- !z %in% origin_vars
  profile$used_in_C_fixed <- TRUE
  profile$only_where_available <- z %in% value_vars
  write.csv(profile, paste0(report_tag, "_fixed_profile.csv"), row.names = FALSE)
  print(profile[z %in% origin_vars, ])
  raw
}

## Transform fixed raw values with the current fold's fitted preprocessing.
fixed_block <- function(obj, vars, n) {
  j <- match(vars, obj$vars)
  stopifnot(!anyNA(j))
  encoded <- (common_ref[vars] - obj$mu[j]) / obj$sd[j]
  stopifnot(all(is.finite(encoded)))
  matrix(rep(unname(encoded), each = n), nrow = n, ncol = length(vars),
         dimnames = list(NULL, vars))
}

common_ref <- make_reference(
  dat_num_base[, c("row_id", extra_vars, "target_wave"), drop = FALSE],
  extra_vars, fixed_overrides, reference_row_id
)


# Fit only on training data. Holdout tensors are never supplied to this function.
as_tensor <- function(x) torch_tensor(x, dtype = torch_float(), device = device)
predict_rows <- function(net, x, heads) {
  select_head_predictions_torch(net(x)$pred_heads, heads)
}
fit_one <- function(Xtr, Xva, training, validation, fold, seed, model_name) {
  xtr <- as_tensor(Xtr)
  xva <- as_tensor(Xva)
  # Reset R's sampler at each epoch, independently of network initialization
  # and early stopping, so the two models see identical rows in that epoch.
  candidates <- vector("list", nrow(grid))
  best_loss <- Inf
  winner <- NULL
  for (k in seq_len(nrow(grid))) {
    cfg <- grid[k, ]
    offset <- if (model_name == "A") 1L else 2L
    init <- as.integer(1000000L * fold + 10000L * seed + 100L * k + offset)
    torch_manual_seed(init)
    net <- residual_net(b_dim = ncol(Xtr), n_age_layers = n_age_layers,
                        h1 = cfg$h1, h2 = cfg$h2, drop_p = cfg$dropout)$to(device = device)
    opt <- optim_adam(net$parameters, lr = cfg$lr, weight_decay = cfg$decay)
    min_mse <- Inf
    state <- NULL
    stale <- 0L
    for (epoch in seq_len(max_epochs)) {
      net$train()
      set.seed(as.integer(1000000L * fold + seed * 10000L + epoch))
      order_tr <- sample.int(length(training$idx))
      for (lo in seq.int(1L, length(order_tr), by = batch_size)) {
        idx <- order_tr[lo:min(length(order_tr), lo + batch_size - 1L)]
        opt$zero_grad()
        pred <- predict_rows(net, xtr[idx, , drop = FALSE], training$heads[idx, , drop = FALSE])
        loss <- weighted_mse(pred, training$y[idx, , drop = FALSE],
                             training$weight[idx, , drop = FALSE])
        loss$backward()
        opt$step()
      }
      net$eval()
      with_no_grad({
        pv <- predict_rows(net, xva, validation$heads)
        value <- torch_mean((pv - validation$y)^2)$item()
      })
      if (!is.finite(value)) stop("Non-finite validation MSE for ", model_name, " in fold ", fold)
      if (value < min_mse) {
        min_mse <- value
        best_epoch <- epoch
        state <- clone_state_dict(net)
        stale <- 0L
      } else {
        stale <- stale + 1L
        if (stale >= patience) break
      }
    }
    candidates[[k]] <- data.frame(oof_fold = fold, seed = seed, model = model_name,
                                  candidate = k, init_seed = init, inputs = ncol(Xtr),
                                  best_epoch = best_epoch, epochs_run = epoch, val_mse = min_mse)
    if (min_mse < best_loss) {
      net$load_state_dict(state)
      net$eval()
      winner <- net
      best_loss <- min_mse
      best_k <- k
    }
  }
  history <- bind_rows(candidates)
  history$selected <- history$candidate == best_k
  list(net = winner, history = history)
}

# Evaluate a fitted network. All three C projections use the same selected checkpoint.
score_network <- function(net, design, heads) {
  net$eval()
  with_no_grad({
    pr <- predict_rows(net, as_tensor(design), heads)
    out <- as.numeric(as.array(pr$cpu()))
  })
  if (length(out) != nrow(design) || !all(is.finite(out))) stop("Prediction failure.")
  out
}

# A checkpoint contains ordinary R arrays, never live torch pointers or
# optimizer state. Numeric arrays retain all the original float32 precision.
# Save within the destination directory, validate the file, then rename it.
save_checked <- function(obj, path, verify) {
  if (file.exists(path)) stop("Checkpoint already exists: ",path)
  tmp <- tempfile(pattern=".partial_",tmpdir=dirname(path))
  on.exit(unlink(tmp),add=TRUE)
  saveRDS(obj,tmp,compress="gzip")
  saved <- readRDS(tmp)
  if (!identical(obj,saved)) stop("Checkpoint serialization mismatch: ",path)
  verify(saved)
  if (file.exists(path) || !file.rename(tmp,path)) stop("Cannot install checkpoint: ",path)
  invisible(path)
}
weight_path <- function(fold,seed,model) {
  file.path(weights_dir,sprintf("fold%02d_seed%02d_%s.rds",fold,seed,model))
}
to_arrays <- function(net) {
  lapply(net$state_dict(),function(t) {
    x <- t$detach()$cpu()
    array(as.numeric(as.array(x)),dim=as.integer(x$size()))
  })
}
# Reconstruct the selected architecture and verify scores on a small subset
# of this fold's observed design. Projection changes cannot affect this test.
restore_network <- function(cp, model, fold, seed, design, probe_heads) {
  if (!identical(cp$set_id,manifest$set_id) || !identical(cp$model,model) ||
      !identical(cp$fold,fold) || !identical(cp$seed,seed) ||
      !identical(cp$features,colnames(design)))
    stop("Checkpoint belongs to another model, fold, seed or feature list.")
  chosen <- cp$history[cp$history$selected,,drop=FALSE]
  stopifnot(nrow(chosen)==1L,chosen$model==model,chosen$seed==seed,
            chosen$oof_fold==fold,chosen$inputs==ncol(design),
            chosen$candidate %in% seq_len(nrow(grid)))
  cfg <- grid[chosen$candidate,,drop=FALSE]
  net <- residual_net(b_dim=ncol(design),n_age_layers=n_age_layers,
                      h1=cfg$h1,h2=cfg$h2,drop_p=cfg$dropout)$to(device=device)
  stopifnot(identical(names(cp$weights),names(net$state_dict())))
  net$load_state_dict(lapply(cp$weights,as_tensor))
  net$eval()
  if (!identical(to_arrays(net),cp$weights)) stop("Restored weights changed in memory.")
  actual <- score_network(net,design,probe_heads)
  if (length(actual)!=length(cp$probe) ||
      !isTRUE(all(abs(actual-cp$probe) <= 1e-4*(1+abs(cp$probe)))))
    stop("Restored model failed its observed prediction check.")
  list(net=net,history=cp$history)
}

# Data identity and training configuration are separate from the projection
# settings, allowing the latter to be changed without repeating any fitting.
configuration <- list(format=1L,input_md5=unname(tools::md5sum(data_file)),
  rows=nrow(dat_num_base),body=body_vars,extra=extra_vars,waves=all_target_waves,
  features=features,split_seed=split_seed,folds=oof_folds,seeds=seeds,
  n_heads=n_age_layers,age_layer_mode=age_layer_mode,batch_size=batch_size,
  max_epochs=max_epochs,patience=patience,grid=grid)
stopifnot(!is.na(configuration$input_md5))
weights_root <- file.path(result_root,"AC_weights")
if (!dir.exists(weights_root) && mode!="load")
  dir.create(weights_root,recursive=TRUE,showWarnings=FALSE)
available_sets <- sort(list.files(weights_root,pattern="^set_",full.names=TRUE),decreasing=TRUE)
available_sets <- available_sets[file.exists(file.path(available_sets,"manifest.rds"))]
weights_dir <- checkpoint_directory
if (mode!="fresh" && is.null(weights_dir) && length(available_sets))
  weights_dir <- available_sets[1L]
new_set <- is.null(weights_dir)
if (new_set && mode=="load") stop("No checkpoint set found. No training was started.")
if (new_set) {
  weights_dir <- tempfile(pattern=paste0("set_",format(Sys.time(),"%Y%m%d_%H%M%S"),"_"),
                          tmpdir=weights_root)
  if (!dir.create(weights_dir,showWarnings=FALSE)) stop("Cannot create ",weights_dir)
}
weights_dir <- normalizePath(weights_dir,winslash="/",mustWork=TRUE)
manifest_path <- file.path(weights_dir,"manifest.rds")
run_log$weights <- weights_dir
message("Checkpoint directory: ",weights_dir)
if (!new_set) {
  if (!file.exists(manifest_path)) stop("No manifest in ",weights_dir)
  manifest <- readRDS(manifest_path)
  if (!identical(manifest$config,configuration))
    stop("CSV or training settings differ from this checkpoint set. Select the correct ",
         "checkpoint_directory or explicitly choose fresh mode. No training started.")
  if (!identical(manifest$torch,as.character(packageVersion("torch"))))
    message("torch version differs from the original run. Each model will be verified.")
}
expected_weights <- unlist(lapply(seq_len(oof_folds),function(k)
  unlist(lapply(seeds,function(seed) weight_path(k,seed,c("A","C"))),use.names=FALSE)),
  use.names=FALSE)
stopifnot(length(expected_weights)==2L*oof_folds*length(seeds),!anyDuplicated(expected_weights))
if (mode=="load" && any(!file.exists(expected_weights)))
  stop("Incomplete checkpoint set. No training started. Use auto to finish missing models.")
message(sum(file.exists(expected_weights))," of ",length(expected_weights)," selected models saved.")
writeLines(c(paste("Mode",mode),paste("Weights",weights_dir),
             paste("Input MD5",configuration$input_md5)),file.path(run_dir,"checkpoint_source.txt"))

# Exploratory interaction between six prior-body-history inputs and race/ethnicity.
# No diagnostic call contributes to model selection or accuracy. The network
# sees the same age, sex, wave, SES and other inputs in all eight evaluations.
history_vars <- setdiff(body_vars, c("target_age", "female"))
ni_cols <- c("I_black", "I_hispanic", "I_others")
ni_counts <- c("train_white","train_black","train_hispanic","train_others")
stopifnot(identical(race_vars, c("black","hispanic","others")),
          length(history_vars) == 6L)

make_reference_histories <- function(x, C, tr, test) {
  # A central observed history from the training fold in each completed-age,
  # sex and wave cell. Take the entire encoded block from one donor so the
  # lagged BMIs, counts and timings stay together. No outcome in the rule.
  eligible <- x$female %in% 0:1 & is.finite(x$body_n_bmi_obs) &
              x$body_n_bmi_obs > 0 & is.finite(x$body_last_bmi)
  key <- paste(floor(x$target_age), x$female, x$target_wave, sep = "/")
  pool <- tr[eligible[tr]]
  buckets <- split(pool, key[pool])
  donor <- rep(NA_integer_, length(test))
  support <- matrix(0L, length(test), 4L, dimnames = list(NULL, ni_counts))
  use <- which(eligible[test])
  for (idx in split(use, key[test[use]])) {
    j <- buckets[[key[test[idx[1L]]]]]
    if (!length(j)) next
    H <- C[j, history_vars, drop = FALSE]
    center <- apply(H, 2L, median)
    donor[idx] <- j[which.min(rowSums(sweep(H, 2L, center, "-")^2))]
    flags <- as.matrix(x[j, race_vars, drop = FALSE])
    categories <- as.numeric(flags %*% c(1, 2, 3))
    counts <- tabulate(as.integer(categories + 1L), nbins = 4L)
    support[idx, ] <- matrix(rep(counts, each = length(idx)), ncol = 4L)
  }
  ok <- which(!is.na(donor))
  stopifnot(all(donor[ok] %in% tr), all(key[donor[ok]] == key[test[ok]]))
  reference <- C[test, , drop = FALSE]
  if (length(ok)) reference[ok, history_vars] <- C[donor[ok], history_vars, drop = FALSE]
  other <- setdiff(colnames(C), history_vars)
  stopifnot(all(reference[, other, drop = FALSE] == C[test, other, drop = FALSE]))
  list(reference = reference, counts = support, ok = ok,
       status = ifelse(!eligible[test], "no_history_or_sex",
                       ifelse(is.na(donor), "no_matched_history", "eligible")))
}

history_race_I <- function(net, held, ref, heads) {
  # For category r, d(r) = f(history,r,X) - f(reference_history,r,X).
  # Save d(r) - d(NH White) for r = NH Black, Hispanic, Other. Any other
  # pair can be reconstructed by subtraction. These are contrasts in model
  # predictions on the BMI scale, not effects of changing race/ethnicity.
  difference <- function(r) {
    h <- held
    h0 <- ref
    h[, race_vars] <- 0
    h0[, race_vars] <- 0
    if (r > 0L) {
      h[, race_vars[r]] <- 1
      h0[, race_vars[r]] <- 1
    }
    score_network(net, h, heads) - score_network(net, h0, heads)
  }
  base <- difference(0L)
  out <- do.call(cbind, lapply(seq_along(race_vars), function(r) difference(r) - base))
  colnames(out) <- ni_cols
  out
}

# Fold maps are stored only once. They use original CSV row positions.
make_fold_plan <- function(fold) {
  x <- dat_num_base
  holdout_ids <- respondent_folds[[fold]]
  remaining_ids <- setdiff(uniq_ids,holdout_ids)
  n_val <- ceiling(0.20*length(remaining_ids))
  if (n_val>=length(remaining_ids)) stop("Too few training respondents in fold ",fold)
  set.seed(split_seed+fold)
  val_ids <- sample(remaining_ids,size=n_val)
  test <- which(x$id %in% holdout_ids)
  va <- which(x$id %in% val_ids)
  tr <- which(!x$id %in% c(holdout_ids,val_ids))
  compact <- function(vars) {
    fit <- prep_scaled_matrix(x,vars,tr,tr)
    fit$X <- NULL
    fit
  }
  list(tr=tr,va=va,test=test,age=make_fold_age_layers(x$target_age,tr,n_age_layers,age_layer_mode),
       body=compact(body_vars),social=compact(extra_vars))
}
run_training_split <- function(plan,file_tag,fold,preflight=FALSE) {
  x <- dat_num_base
  tr <- plan$tr
  va <- plan$va
  test <- plan$test
  layer <- plan$age$layer
  stopifnot(length(tr)>0L,length(va)>0L,length(test)>0L,
            identical(sort(c(tr,va,test)),seq_len(nrow(x))),
            !any(x$id[tr] %in% x$id[c(va,test)]),!any(x$id[va] %in% x$id[test]),
            identical(plan$body$vars,body_vars),identical(plan$social$vars,extra_vars),
            length(layer)==nrow(x),all(layer %in% seq_len(n_age_layers)))
  split <- rep("train", nrow(x))
  split[test] <- "holdout"
  split[va] <- "validation"
  if (!preflight) {
    write.csv(data.frame(row_id = x$row_id, id = x$id, split, age_layer = layer),
              paste0(file_tag, "_split_rows.csv"), row.names = FALSE)
  }
  # Shared body block, fitted on training respondents only. The only
  # architecture difference is the number of input columns in the first layer.
  body <- apply_scaling(x,plan$body)
  social <- apply_scaling(x,plan$social)
  if (preflight && new_set) {
    stopifnot(identical(body$X,prep_scaled_matrix(x,body_vars,tr,tr)$X),
              identical(social$X,prep_scaled_matrix(x,extra_vars,tr,tr)$X))
  }
  A <- body$X
  wave <- make_onehot_matrix(match(x$target_wave, all_target_waves), length(all_target_waves))
  colnames(wave) <- wave_names
  C <- cbind(A, social$X, wave)
  # Availability is taken BEFORE imputation. A positive count need not imply
  # that a current or lagged value is available (e.g., a stale history).
  observed <- C[test, , drop = FALSE]
  available <- is.finite(as.matrix(x[test, value_vars, drop = FALSE]))
  projected <- observed[, value_vars, drop = FALSE]
  refs <- fixed_block(social, value_vars, length(test))
  stopifnot(identical(colnames(available), colnames(refs)),
            identical(colnames(projected), colnames(refs)))
  projected[available] <- refs[available]
  standardized <- observed
  standardized[, value_vars] <- projected
  fixed <- standardized
  origin_ref <- fixed_block(social, origin_vars, length(test))
  fixed[, origin_vars] <- origin_ref
  stopifnot(identical(colnames(C), features), all(is.finite(C)),
            all(standardized[, origin_vars, drop = FALSE] == observed[, origin_vars, drop = FALSE]),
            all(fixed[, origin_vars, drop = FALSE] == origin_ref),
            all(fixed[, setdiff(features, origin_vars), drop = FALSE] ==
                standardized[, setdiff(features, origin_vars), drop = FALSE]))
  # Check every held-out row after encoding. Timing must be unchanged even
  # where a historical value was unavailable and imputed during preprocessing.
  count_changed_time <- function(m) sum(rowSums(
    m[, wave_history, drop = FALSE] != observed[, wave_history, drop = FALSE]) > 0)
  changed_std <- count_changed_time(standardized)
  changed_fixed <- count_changed_time(fixed)
  stopifnot(changed_std == 0L, changed_fixed == 0L)
  for (m in list(standardized, fixed)) {
    values <- m[, value_vars, drop = FALSE]
    stopifnot(all(is.finite(m)),
              all(m[, retained, drop = FALSE] == observed[, retained, drop = FALSE]),
              all(values[available] == refs[available]),
              all(values[!available] == observed[, value_vars, drop = FALSE][!available]))
  }
  # Verify the actual encoded wave in each scoring matrix against the raw row.
  decode_wave <- function(m) {
    z <- m[, wave_names, drop = FALSE]
    stopifnot(all(z == wave[test, , drop = FALSE]), all(rowSums(z) == 1))
    all_target_waves[max.col(z, ties.method = "first")]
  }
  projected_wave <- decode_wave(standardized)
  stopifnot(all(projected_wave == x$target_wave[test]),
            all(decode_wave(fixed) == projected_wave))
  n_layer <- tabulate(layer[tr], nbins = n_age_layers)
  # Count support at each held-out row's actual wave and prediction head.
  cell <- layer + n_age_layers * (match(x$target_wave, all_target_waves) - 1L)
  support <- expand.grid(age_layer = seq_len(n_age_layers), target_wave = all_target_waves)
  support$oof_fold <- fold
  support$n_train <- tabulate(cell[tr], nbins = nrow(support))
  support$n_heldout <- tabulate(cell[test], nbins = nrow(support))
  n_wave <- support$n_train[cell[test]]
  stopifnot(all(support$target_wave[cell[test]] == projected_wave),
            all(support$age_layer[cell[test]] == layer[test]))
  if (preflight) {
    # No torch calls or per-row files during this pass.
    return(data.frame(fold = fold, heldout_rows = length(test),
                      timing_fields_retained = length(timing_vars),
                      n_changed_ses_t_standardized = changed_std,
                      n_changed_ses_t_fixed = changed_fixed,
                      available_cells_standardized = sum(available),
                      unavailable_cells_preserved = sum(!available),
                      rows_without_wave_support = sum(n_wave == 0L)))
  }
  write.csv(support, paste0(file_tag, "_projection_support.csv"), row.names = FALSE)
  if (any(n_wave == 0L)) message("Some observed wave and age-head combinations lack training rows.")
  result <- x[test, c("row_id","id","target_age","target_wave","lgcm_pred",
                      "female",origin_vars,"body_n_bmi_obs"), drop = FALSE]
  result$oof_fold <- fold
  result$age_layer <- layer[test]
  result$origin_imputed <- as.integer(!complete.cases(result[, origin_vars, drop = FALSE]))
  result$projection_wave <- projected_wave
  result$n_train_at_observed_wave <- n_wave
  ni <- make_reference_histories(x, C, tr, test)
  message("Interaction coverage in fold ", fold, ": ", length(ni$ok), "/", length(test))
  ni_total <- matrix(0, nrow = length(test), ncol = 3L, dimnames = list(NULL, ni_cols))

  # A and C use the November body model's inverse head frequencies and
  # shuffled minibatches without replacement. No wave-specific weighting.
  head_matrix <- make_onehot_matrix(layer, n_age_layers)
  wt <- 1 / n_layer[layer[tr]]
  wt <- wt / mean(wt)
  training <- list(idx = tr, y = as_tensor(matrix(x$target_residual[tr], ncol = 1L)),
                   heads = as_tensor(head_matrix[tr, , drop = FALSE]),
                   weight = as_tensor(matrix(wt, ncol = 1L)))
  validation <- list(idx = va, y = as_tensor(matrix(x$target_residual[va], ncol = 1L)),
                     heads = as_tensor(head_matrix[va, , drop = FALSE]))
  ht <- as_tensor(head_matrix[test, , drop = FALSE])
  held_A <- A[test, , drop = FALSE]
  held_C <- C[test, , drop = FALSE]
  stopifnot(isTRUE(all.equal(held_C[,body_vars,drop = FALSE], held_A, check.attributes = FALSE)))
  draws <- vector("list", length(seeds))
  audits <- vector("list", length(seeds))
  probe_rows <- unique(as.integer(round(seq(1,length(test),length.out=min(16L,length(test))))))
  probe_heads <- as_tensor(head_matrix[test[probe_rows],,drop=FALSE])
  # Before a long job, test a complete write, reload and forward pass
  # on small untrained A and C networks. These disposable objects can never
  # be mistaken for trained checkpoints. fit_one resets the RNG afterwards.
  if (mode!="load" && fold==1L && any(!file.exists(expected_weights))) {
    check_storage <- function(model, held) {
      tmp <- tempfile(".model_test_",tmpdir=weights_dir)
      on.exit(unlink(tmp),add=TRUE)
      design <- held[probe_rows,,drop=FALSE]
      cfg <- grid[1L,,drop=FALSE]
      net <- residual_net(b_dim=ncol(held),n_age_layers=n_age_layers,
                          h1=cfg$h1,h2=cfg$h2,drop_p=cfg$dropout)$to(device=device)
      net$eval()
      trial <- list(set_id=manifest$set_id,model=model,fold=fold,seed=seeds[1L],
                    features=colnames(held),weights=to_arrays(net),
                    history=data.frame(model=model,oof_fold=fold,seed=seeds[1L],
                                       selected=TRUE,inputs=ncol(held),candidate=1L),
                    probe=score_network(net,design,probe_heads))
      save_checked(trial,tmp,function(cp)
        restore_network(cp,model,fold,seeds[1L],design,probe_heads))
    }
    check_storage("A",held_A)
    check_storage("C",held_C)
    message("Checkpoint readback and prediction checks passed for A and C.")
  }
  obtain <- function(model,seed,X,held) {
    path <- weight_path(fold,seed,model)
    probe_design <- held[probe_rows,,drop=FALSE]
    restore <- function(cp) restore_network(cp,model,fold,seed,probe_design,probe_heads)
    if (file.exists(path)) {
      if (new_set || mode=="fresh") stop("Unexpected existing checkpoint in a new set.")
      result <- restore(readRDS(path))
      run_log$loaded <- run_log$loaded + 1L
      message("Loaded and verified ",basename(path))
      return(result)
    }
    if (mode=="load") stop("Missing checkpoint. No training started: ",path)
    message("Training fold ",fold,", seed ",seed,", Model ",model)
    result <- fit_one(X[tr,,drop=FALSE],X[va,,drop=FALSE],training,validation,fold,seed,model)
    cp <- list(set_id=manifest$set_id,model=model,fold=fold,seed=seed,features=colnames(held),
               history=result$history,weights=to_arrays(result$net),
               probe=score_network(result$net,probe_design,probe_heads))
    save_checked(cp,path,restore)
    run_log$trained <- run_log$trained + 1L
    message("Saved and verified ",basename(path))
    result
  }
  for (i in seq_along(seeds)) {
    seed <- seeds[i]
    a <- obtain("A",seed,A,held_A)
    cfit <- obtain("C",seed,C,held_C)
    audits[[i]] <- bind_rows(a$history, cfit$history)
    draws[[i]] <- data.frame(row_id = result$row_id, id = result$id, oof_fold = fold, seed = seed,
       A = score_network(a$net, held_A, ht),
       C_observed = score_network(cfit$net, held_C, ht),
       C_standardized = score_network(cfit$net, standardized, ht),
       C_fixed = score_network(cfit$net, fixed, ht))
    # Score in evaluation mode before releasing this fold/seed's network.
    ni_total <- ni_total + history_race_I(cfit$net, held_C, ni$reference, ht)
    rm(a, cfit)
    invisible(gc())
  }
  by_seed <- bind_rows(draws)
  audit <- bind_rows(audits)
  stopifnot(nrow(audit) == 2L * length(seeds) * nrow(grid),
            sum(audit$selected) == 2L * length(seeds),
            nrow(by_seed) == nrow(result) * length(seeds),
            !anyDuplicated(by_seed[c("row_id", "seed")]))
  # Exactly one selected, independently trained network per model and seed.
  chosen <- audit[audit$selected, , drop = FALSE]
  stopifnot(setequal(chosen$model, c("A","C")), setequal(chosen$seed, seeds),
            all(table(chosen$model,chosen$seed)==1L), !anyDuplicated(audit$init_seed))
  write.csv(audit, paste0(file_tag, "_validation.csv"), row.names = FALSE)
  if (write_seed_predictions) {
    write.csv(by_seed, paste0(file_tag, "_predictions_by_seed.csv"), row.names = FALSE)
  }
  ni_mean <- ni_total / length(seeds)
  stopifnot(all(is.finite(ni_mean)))
  ni_mean[ni$status != "eligible", ] <- NA_real_
  result$ni_status <- ni$status
  result[ni_cols] <- as.data.frame(ni_mean)
  result[ni_counts] <- as.data.frame(ni$counts)
  for (v in c("A","C_observed","C_standardized","C_fixed")) {
    mat <- do.call(cbind, lapply(draws, function(d) d[[v]]))
    result[[v]] <- rowMeans(mat)
  }
  result$n_seeds <- length(seeds)
  result$obs_target_residual <- x$target_residual[test]
  result$standardized_minus_A <- result$C_standardized - result$A
  result$observed_minus_standardized <- result$C_observed - result$C_standardized
  result$standardized_minus_fixed <- result$C_standardized - result$C_fixed
  result$fixed_minus_A <- result$C_fixed - result$A
  result$observed_minus_A <- result$C_observed - result$A
  result$observed_minus_fixed <- result$C_observed - result$C_fixed
  result
}

# Paired accuracy evaluation uses the observed inputs only. Both standardized
# projections are descriptive and excluded from tuning and accuracy evaluation.
write_scores <- function(d) {
  score <- function(q, label) {
    y <- q$obs_target_residual
    e1 <- (y - q$A)^2
    e2 <- (y - q$C_observed)^2
    denom <- sum((y - mean(y))^2)
    data.frame(sample = label, n_rows = nrow(q), n_ids = n_distinct(q$id),
               rmse_A = sqrt(mean(e1)), rmse_C = sqrt(mean(e2)),
               mae_A = mean(abs(y - q$A)), mae_C = mean(abs(y - q$C_observed)),
               R2_A = if (denom > 0) 1 - sum(e1)/denom else NA_real_,
               R2_C = if (denom > 0) 1 - sum(e2)/denom else NA_real_,
               mse_reduction_A_to_C = mean(e1 - e2))
  }
  metrics <- bind_rows(score(d, "pooled"), bind_rows(lapply(seq_len(oof_folds),
    function(k) score(d[d$oof_fold == k, ], paste0("fold_", k)))))
  print(metrics)
  write.csv(metrics, paste0(report_tag, "_accuracy.csv"), row.names = FALSE)

}

## RUN ALL FIVE RESPONDENT FOLDS
## ================================================================
uniq_ids <- unique(dat_num_base$id)
n_ids <- length(uniq_ids)

{
  if (length(oof_folds) != 1L || !is.finite(oof_folds) ||
      oof_folds < 2L || oof_folds > n_ids || oof_folds != floor(oof_folds)) {
    stop("oof_folds must be an integer between 2 and the number of eligible respondents.")
  }
  if (anyNA(dat_num_base$row_id) || anyDuplicated(dat_num_base$row_id)) {
    stop("Cross-fitting requires a unique, nonmissing row_id for every eligible input row.")
  }

  if (new_set) {
    set.seed(split_seed)
    shuffled_ids <- sample(uniq_ids)
    respondent_folds <- split(shuffled_ids,rep_len(seq_len(oof_folds),n_ids))
    manifest <- list(config=configuration,set_id=basename(weights_dir),
                     torch=as.character(packageVersion("torch")),R=R.version.string,
                     plans=lapply(seq_len(oof_folds),make_fold_plan))
  }
  stopifnot(length(manifest$plans)==oof_folds)
  respondent_folds <- lapply(manifest$plans,function(p) unique(dat_num_base$id[p$test]))
  run_fold <- function(fold,preflight=FALSE) {
    fold_tag <- sprintf("%s_fold%02d",report_tag,fold)
    if (!preflight) message("Outer fold ",fold,"/",oof_folds)
    run_training_split(manifest$plans[[fold]],fold_tag,fold,preflight)
  }
  {
    message("Checking both projections across all folds before fitting...")
    checks <- bind_rows(lapply(seq_len(oof_folds), run_fold, preflight = TRUE))
    stopifnot(nrow(checks) == oof_folds, sum(checks$heldout_rows) == nrow(dat_num_base),
              all(checks$timing_fields_retained == 22L),
              all(checks$n_changed_ses_t_standardized == 0L),
              all(checks$n_changed_ses_t_fixed == 0L),
              all(checks$available_cells_standardized + checks$unavailable_cells_preserved ==
                  checks$heldout_rows * length(value_vars)))
    print(checks)
    write.csv(checks, paste0(report_tag, "_projection_checks.csv"), row.names = FALSE)
    message("All projection checks passed. No ses_t values changed.")
  }
  if (new_set) save_checked(manifest,manifest_path,function(obj) invisible(TRUE))
  fold_predictions <- lapply(seq_len(oof_folds), run_fold)
  stopifnot(all(file.exists(expected_weights)),
            run_log$trained+run_log$loaded==length(expected_weights))
  message("Model totals: ",run_log$trained," trained, ",run_log$loaded," loaded.")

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

  stopifnot(setequal(unique(oof_predictions$id), uniq_ids),
            !anyDuplicated(unique(oof_predictions[c("id", "oof_fold")])$id))
  coverage <- oof_predictions %>%
    group_by(oof_fold) %>%
    summarise(n_ids = n_distinct(id), n_rows = n(),
              n_rows_without_wave_support = sum(n_train_at_observed_wave == 0), .groups = "drop")
  write.csv(coverage, paste0(report_tag, "_coverage.csv"), row.names = FALSE)
  print(coverage)
  {
    # Keep the original pooled table format. Save the three independent
    # signed contrasts in one small compressed file, keyed to this same run.
    diagnostic_cols <- c("ni_status", ni_cols, ni_counts)
    diagnostic <- oof_predictions[c("row_id", "oof_fold", diagnostic_cols)]
    oof_predictions <- oof_predictions[setdiff(names(oof_predictions), diagnostic_cols)]
    stopifnot(all(is.finite(as.matrix(oof_predictions[c("A","C_observed",
                    "C_standardized","C_fixed")]))), all(oof_predictions$n_seeds==length(seeds)))
    write_scores(oof_predictions)
    oof_path <- paste0(report_tag, "_predictions_mean_across_seeds.csv")
    stopifnot(identical(oof_path, file.path(run_dir,prediction_name)))
    write.csv(oof_predictions, oof_path, row.names = FALSE)
    saveRDS(list(pooled_md5 = unname(tools::md5sum(oof_path)), data = diagnostic),
            paste0(report_tag, "_history_race.rds"), compress = "xz")
    message("Verified complete coverage. Saved ", nrow(oof_predictions),
            " rows for ", n_ids, " respondents to ", oof_path)
  }
}

})
invisible(gc())
# The reporting scripts only pick up completed runs.
required_files <- c(prediction_name, "bmi_AC_oof_features.csv", "bmi_AC_oof_accuracy.csv",
                    "bmi_AC_oof_projection_checks.csv","bmi_AC_oof_history_race.rds")
paths <- file.path(run_dir,required_files)
if (!all(file.exists(paths) & file.size(paths)>0)) stop("Missing training outputs in ", run_dir)
check <- readRDS(file.path(run_dir,"bmi_AC_oof_history_race.rds"))
stopifnot(identical(check$pooled_md5,unname(tools::md5sum(file.path(run_dir,prediction_name)))))
writeLines(c(paste("Checkpoints:",run_log$weights),paste("Mode:",mode),
             paste("Trained:",run_log$trained,"Loaded:",run_log$loaded),
             capture.output(sessionInfo())),
           file.path(run_dir, "completed_run.txt"))
message("Predictions ready in ",run_dir)
message("Run 02 or 03 independently. Both default to the latest completed run.")
invisible(run_dir)
})
