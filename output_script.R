# Out-of-fold BMI prediction summaries for Tables 2 and 3.
# The body-history figure describes location and dispersion at each age.
# Table 2 compares medians and IQRs between adjacent age bins within groups.
# Table 3 describes learned adjustments within each group and age bin.
# Both tables use the combined, seed-averaged CSV from the cross-fit training script.
# The two SES classifications from the original script are retained below.
# Each figure is exported as one 600-dpi JPG with Race (A) above SES (B).
# Figure titles, legends, and explanatory notes are omitted.

## ================================================================
## 0) PACKAGES
## ================================================================
required_packages <- "dplyr"

for (pkg in required_packages) {
  if (!requireNamespace(pkg, quietly = TRUE)) {
    install.packages(pkg)
  }
}

suppressPackageStartupMessages({
  library(dplyr)
})

## ================================================================
## 1) USER CONFIGURATION
## ================================================================
# Set this to your BMI_NN folder to choose it explicitly. With NULL, the
# script checks the current folder and the project's usual Box locations.
input_directory <- NULL
project_directories <- c(
  "",
  ""
)

preferred_file_tags <- c(
  "residual_staged_bodyhistory_then_SA_SES_interaction"
)

active_file_tag <- preferred_file_tags[1]
model_input_file <- "age_embedded_model_input.csv"

## Five-year age bins below 35, with one pooled 35+ bin.
age_bin_width <- 5L
pooled_age_start <- 35L

## Main represented groups.
grouping_set <- c("SES", "Race")
sex_values <- c("Male", "Female")

# Table 2 resamples respondents conditional on the saved predictions and groups.
# Intervals and the joint test share a family of eligible contrasts within each
# group. Both age bins must meet the adequate-support thresholds below.
adjacent_bootstrap_draws <- 1999L
adjacent_bootstrap_seed <- 20261116L
write_wasserstein_supplement <- FALSE

# Publication image exports: 7800 x 8400 pixels per combined JPG at these defaults.
figure_jpeg_dpi <- 600L
figure_width_inches <- 13
figure_height_inches <- 14

## ================================================================
## 2) FILE-TAG HELPERS
## ================================================================
prediction_suffix <- "_oof_predictions_mean_across_seeds.csv"

prediction_file_exists <- function(tag, path = ".") {
  file.exists(file.path(path, paste0(tag, prediction_suffix)))
}

available_prediction_tags <- function(path = ".") {
  files <- list.files(path = path, full.names = FALSE)
  files <- files[endsWith(files, prediction_suffix)]
  tags <- substr(files, 1L, nchar(files) - nchar(prediction_suffix))
  sort(unique(tags[nzchar(tags)]))
}

resolve_input_directory <- function(configured_directory) {
  if (!is.null(configured_directory)) {
    if (!dir.exists(configured_directory)) {
      stop("The configured input_directory does not exist: ",
           configured_directory, call. = FALSE)
    }
    return(configured_directory)
  }

  candidates <- unique(c(getwd(), project_directories))
  for (folder in candidates) {
    if (file.exists(file.path(folder, model_input_file)) &&
        length(available_prediction_tags(folder)) > 0L) {
      return(folder)
    }
  }

  stop(
    "Could not find both input CSVs in the same folder. Folders checked:\n  ",
    paste(candidates, collapse = "\n  "),
    "\nSet input_directory to the folder containing ", model_input_file,
    " and a prediction CSV ending in ", prediction_suffix, ".",
    call. = FALSE
  )
}

resolve_prediction_file_tag <- function(
    requested_tag = active_file_tag,
    path = ".") {

  if (!is.na(requested_tag) &&
      nzchar(requested_tag) &&
      prediction_file_exists(requested_tag, path)) {
    return(requested_tag)
  }

  for (tag in preferred_file_tags) {
    if (prediction_file_exists(tag, path)) {
      cat(
        "Requested/default file tag was not found.\n",
        "Using available preferred tag:\n  ",
        tag,
        "\n",
        sep = ""
      )
      return(tag)
    }
  }

  available <- available_prediction_tags(path)

  if (length(available) == 1L) {
    cat(
      "Using the only available combined out-of-fold prediction tag:\n  ",
      available,
      "\n",
      sep = ""
    )
    return(available)
  }

  stop(
    "Could not resolve the combined out-of-fold prediction file in: ",
    normalizePath(path, mustWork = FALSE),
    "\nExpected filename: ", requested_tag, prediction_suffix,
    "\nAvailable tags: ",
    if (length(available)) paste(available, collapse = ", ") else "(none)",
    call. = FALSE
  )
}

safe_filename <- function(x) {
  x <- gsub("[^A-Za-z0-9_\\-]+", "_", x)
  x <- gsub("_+", "_", x)
  x <- gsub("^_|_$", "", x)
  x
}

assert_writable_output_path <- function(path) {
  parent <- dirname(path)
  if (!dir.exists(parent)) dir.create(parent, recursive = TRUE, showWarnings = FALSE)
  if (!dir.exists(parent)) stop("Output directory could not be created: ", parent, call. = FALSE)

  full_path <- normalizePath(path, mustWork = FALSE)
  if (.Platform$OS.type == "windows" && nchar(full_path) >= 240L) {
    stop("Output path is still too long for Windows:\\n", full_path, call. = FALSE)
  }
  invisible(path)
}

## ================================================================
## 3) GROUPING HELPERS
## ================================================================
add_sex_groups <- function(df) {
  df %>%
    mutate(
      female = suppressWarnings(as.numeric(female)),
      sex_label = case_when(
        female == 1 ~ "Female",
        female == 0 ~ "Male",
        TRUE ~ "Unknown sex"
      ),
      sex_label = factor(
        sex_label,
        levels = c("Male", "Female", "Unknown sex")
      )
    )
}

add_race_groups <- function(df) {
  df %>%
    mutate(
      black = suppressWarnings(as.numeric(black)),
      hispanic = suppressWarnings(as.numeric(hispanic)),
      others = suppressWarnings(as.numeric(others)),
      race_group = case_when(
        black == 1 ~ "NH Black",
        hispanic == 1 ~ "Hispanic",
        others == 1 ~ "Other race/ethnicity",
        black == 0 & hispanic == 0 & others == 0 ~ "NH White",
        TRUE ~ "Unknown"
      ),
      race_group = factor(
        race_group,
        levels = c(
          "NH White",
          "NH Black",
          "Hispanic",
          "Other race/ethnicity",
          "Unknown"
        )
      )
    )
}

add_ses_groups <- function(df) {
  df <- df %>%
    mutate(
      pinc = suppressWarnings(as.numeric(pinc)),
      fed = suppressWarnings(as.numeric(fed))
    )

  income_median <- median(df$pinc, na.rm = TRUE)
  education_median <- median(df$fed, na.rm = TRUE)

  df %>%
    mutate(
      ses_group = case_when(
        !is.na(pinc) & !is.na(fed) &
          pinc < income_median & fed < education_median ~ "Low SES",

        !is.na(pinc) & !is.na(fed) &
          pinc > income_median & fed > education_median ~ "High SES",

        TRUE ~ "Middle SES"
      ),
      ses_group = factor(
        ses_group,
        levels = c("Low SES", "Middle SES", "High SES"),
        ordered = TRUE
      )
    )
}

get_group_variable <- function(grouping = c("SES", "Race")) {
  grouping <- match.arg(grouping)

  switch(
    grouping,
    SES = "ses_group",
    Race = "race_group"
  )
}

## ================================================================
## 4) GLOBAL AGE BINS
## ================================================================
add_age_bins <- function(
    df,
    age_column = "target_age",
    width = age_bin_width) {

  age <- suppressWarnings(as.numeric(df[[age_column]]))

  if (all(is.na(age))) {
    stop("All target ages are missing.", call. = FALSE)
  }

  observed_age <- age[is.finite(age)]
  if (length(observed_age) == 0L) {
    stop("No finite target ages are available.", call. = FALSE)
  }

  minimum_break <- floor(min(observed_age) / width) * width
  maximum_break <- floor(max(observed_age) / width) * width + width

  breaks <- seq(
    from = minimum_break,
    to = maximum_break,
    by = width
  )

  has_pooled_bin <- max(observed_age) >= pooled_age_start
  if (has_pooled_bin) {
    breaks <- c(breaks[breaks < pooled_age_start], pooled_age_start, maximum_break)
  }

  labels <- paste0(
    head(breaks, -1L),
    "-",
    tail(breaks, -1L) - 1L
  )
  if (has_pooled_bin) {
    labels[length(labels)] <- paste0(pooled_age_start, "+")
  }

  bin_id <- cut(
    age,
    breaks = breaks,
    include.lowest = TRUE,
    right = FALSE,
    labels = FALSE
  )

  df$age5_lower <- breaks[bin_id]
  df$age5_upper <- breaks[bin_id + 1L]
  df$age5_mid <- (df$age5_lower + df$age5_upper - 1L) / 2

  df$age5_label <- factor(
    labels[bin_id],
    levels = labels,
    ordered = TRUE
  )

  attr(df, "age5_breaks") <- breaks
  attr(df, "age5_labels") <- labels

  df
}

## ================================================================
## 5) LOAD COMBINED OUT-OF-FOLD PREDICTIONS
## ================================================================
load_oof_analysis_data <- function(
    file_tag = active_file_tag,
    input_file = model_input_file) {

  resolved_tag <- resolve_prediction_file_tag(file_tag)
  active_file_tag <<- resolved_tag

  prediction_file <- paste0(resolved_tag, prediction_suffix)

  if (!file.exists(prediction_file)) {
    stop(
      "Missing prediction file: ",
      prediction_file,
      call. = FALSE
    )
  }

  if (!file.exists(input_file)) {
    stop(
      "Missing model-input file: ",
      input_file,
      call. = FALSE
    )
  }

  predictions <- read.csv(
    prediction_file,
    header = TRUE,
    check.names = FALSE,
    stringsAsFactors = FALSE
  )

  model_data <- read.csv(
    input_file,
    header = TRUE,
    check.names = FALSE,
    stringsAsFactors = FALSE
  )

  if (!("row_id" %in% names(model_data))) {
    model_data$row_id <- seq_len(nrow(model_data))
  }

  predictions$id <- as.character(predictions$id)
  model_data$id <- as.character(model_data$id)

  required_prediction_columns <- c(
    "row_id",
    "id",
    "target_wave",
    "target_age",
    "oof_fold",
    "pred_stage1_residual_mean",
    "pred_stage2_delta_mean"
  )

  missing_predictions <- setdiff(
    required_prediction_columns,
    names(predictions)
  )

  if (length(missing_predictions) > 0L) {
    stop(
      "Combined out-of-fold prediction file is missing: ",
      paste(missing_predictions, collapse = ", "),
      call. = FALSE
    )
  }

  predictions$row_id <- suppressWarnings(as.numeric(predictions$row_id))
  if (!nrow(predictions) || anyNA(predictions$row_id) ||
      anyNA(predictions$id) || anyDuplicated(predictions$row_id)) {
    stop("The combined prediction CSV must contain one row per nonmissing row_id and respondent ID.",
         call. = FALSE)
  }

  predictions$oof_fold <- suppressWarnings(as.numeric(predictions$oof_fold))
  if (any(!is.finite(predictions$oof_fold)) ||
      any(predictions$oof_fold < 1 | predictions$oof_fold != floor(predictions$oof_fold)) ||
      anyDuplicated(unique(predictions[c("id", "oof_fold")])$id)) {
    stop("The combined prediction CSV must assign each respondent to one valid outer fold.",
         call. = FALSE)
  }

  required_covariates <- c(
    "row_id",
    "id",
    "female",
    "black",
    "hispanic",
    "others",
    "pinc",
    "fed"
  )

  missing_covariates <- setdiff(
    required_covariates,
    names(model_data)
  )

  if (length(missing_covariates) > 0L) {
    stop(
      "Model-input file is missing grouping variables: ",
      paste(missing_covariates, collapse = ", "),
      call. = FALSE
    )
  }

  model_data$row_id <- suppressWarnings(as.numeric(model_data$row_id))
  covariates <- model_data %>%
    select(all_of(required_covariates)) %>%
    distinct(row_id, id, .keep_all = TRUE)

  unmatched <- anti_join(predictions, covariates, by = c("row_id", "id"))
  if (nrow(unmatched)) {
    stop(nrow(unmatched), " out-of-fold prediction rows have no matching row_id and id in ",
         input_file, ". Use the model-input CSV from this training run.", call. = FALSE)
  }

  # Preserve the original augmented comparison's full-input SES cutoffs.
  # Table 2 continues to use add_ses_groups() on the joined prediction rows.
  income_median <- median(suppressWarnings(as.numeric(model_data$pinc)), na.rm = TRUE)
  education_median <- median(suppressWarnings(as.numeric(model_data$fed)), na.rm = TRUE)

  out <- predictions %>%
    transmute(
      row_id,
      id,
      oof_fold,
      target_wave = suppressWarnings(as.numeric(target_wave)),
      target_age = suppressWarnings(as.numeric(target_age)),
      stage1_prediction =
        suppressWarnings(as.numeric(pred_stage1_residual_mean)),
      stage2_delta =
        suppressWarnings(as.numeric(pred_stage2_delta_mean))
    ) %>%
    left_join(
      covariates,
      by = c("row_id", "id")
    ) %>%
    add_sex_groups() %>%
    add_race_groups() %>%
    add_ses_groups() %>%
    mutate(
      adjustment_ses_group = case_when(
        is.finite(pinc) & is.finite(fed) &
          pinc < income_median & fed < education_median ~ "Low SES",
        is.finite(pinc) & is.finite(fed) &
          pinc > income_median & fed > education_median ~ "High SES",
        is.finite(pinc) & is.finite(fed) ~ "Middle SES",
        TRUE ~ NA_character_
      )
    ) %>%
    add_age_bins(
      age_column = "target_age",
      width = age_bin_width
    )

  if (anyDuplicated(out$row_id) > 0L) {
    stop(
      "Joining grouping variables duplicated out-of-fold row_id values.",
      call. = FALSE
    )
  }

  out <- out %>%
    filter(
      is.finite(target_age),
      !is.na(age5_label),
      !is.na(sex_label),
      sex_label %in% sex_values
    )

  age_lookup <- out %>%
    group_by(
      age5_label,
      age5_lower,
      age5_upper,
      age5_mid
    ) %>%
    summarise(
      n_rows = n(),
      n_ids = n_distinct(id),
      .groups = "drop"
    ) %>%
    arrange(age5_mid)


  cat("\n============================================================\n")
  cat("Loaded combined seed-averaged out-of-fold predictions.\n")
  cat("File tag: ", resolved_tag, "\n", sep = "")
  cat("Rows: ", nrow(out), "\n", sep = "")
  cat("Unique IDs: ", n_distinct(out$id), "\n", sep = "")
  cat("Age bins: ", nrow(age_lookup), "\n", sep = "")
  cat("============================================================\n\n")

  print(age_lookup)

  out
}

## ================================================================
## 6) EXACT EMPIRICAL ONE-DIMENSIONAL WASSERSTEIN DISTANCE
## ================================================================
wasserstein_1d_empirical <- function(x, y) {
  x <- sort(as.numeric(x[is.finite(x)]))
  y <- sort(as.numeric(y[is.finite(y)]))

  if (length(x) == 0L || length(y) == 0L) {
    return(NA_real_)
  }

  support <- sort(unique(c(x, y)))

  if (length(support) == 1L) {
    return(0)
  }

  interval_left <- support[-length(support)]
  interval_width <- diff(support)

  cdf_x <- findInterval(interval_left, x) / length(x)
  cdf_y <- findInterval(interval_left, y) / length(y)

  sum(abs(cdf_x - cdf_y) * interval_width)
}

## ================================================================
## 7) PAIRWISE DISTANCES FOR ONE REPRESENTED GROUP
## ================================================================
make_age_pairs <- function(age_levels) {
  if (length(age_levels) < 2L) {
    return(data.frame())
  }

  pair_matrix <- utils::combn(age_levels, 2L)

  data.frame(
    age_bin_1 = pair_matrix[1, ],
    age_bin_2 = pair_matrix[2, ],
    stringsAsFactors = FALSE
  )
}

###############################################################################
## FORMAL PAIRWISE DISTRIBUTION TESTS; NO GRAPHS
###############################################################################
minimum_rows_per_age_bin <- 10L
minimum_ids_per_age_bin <- 8L
recommended_rows_per_age_bin <- 30L
recommended_ids_per_age_bin <- 15L
multiplier_B <- 999L
multiplier_seed <- 20260709L
cdf_grid_probabilities <- seq(0.05, 0.95, by = 0.025)
alpha <- 0.05
out_dir <- "oof_manuscript_results"

format_p <- function(p) {
  if (is.na(p)) return("")
  if (p < 0.001) return("<.001")
  sprintf("%.3f", p)
}

format_signed <- function(x, digits = 2L) {
  if (!is.finite(x)) return("")
  sprintf(paste0("%+.", digits, "f"), x)
}

get_group_levels <- function(grouping = c("SES", "Race")) {
  grouping <- match.arg(grouping)
  if (grouping == "SES") {
    c("Low SES", "Middle SES", "High SES")
  } else {
    c("NH White", "NH Black", "Hispanic", "Other race/ethnicity")
  }
}

## Omnibus equality test for the complete empirical distributions.
## Respondent-level multiplier weights preserve within-ID dependence.
cluster_multiplier_cdf_test <- function(dat, bin_1, bin_2, B, seed) {
  d <- dat %>%
    filter(
      as.character(age5_label) %in% c(bin_1, bin_2),
      is.finite(analysis_value),
      !is.na(id)
    ) %>%
    mutate(id = as.character(id), age5_label = as.character(age5_label))

  i1 <- d$age5_label == bin_1
  i2 <- d$age5_label == bin_2
  y1 <- d$analysis_value[i1]
  y2 <- d$analysis_value[i2]
  id1 <- unique(d$id[i1])
  id2 <- unique(d$id[i2])

  n1 <- length(y1); n2 <- length(y2)
  g1 <- length(id1); g2 <- length(id2)

  support <- if (
    n1 >= recommended_rows_per_age_bin &&
    n2 >= recommended_rows_per_age_bin &&
    g1 >= recommended_ids_per_age_bin &&
    g2 >= recommended_ids_per_age_bin
  ) "ADEQUATE" else "LOW SUPPORT"

  base <- data.frame(
    age_bin_1 = bin_1,
    age_bin_2 = bin_2,
    n_rows_bin_1 = n1,
    n_rows_bin_2 = n2,
    n_ids_bin_1 = g1,
    n_ids_bin_2 = g2,
    n_ids_overlap = length(intersect(id1, id2)),
    support_quality = support,

    ## Direction is defined as the later age bin minus the earlier age bin.
    median_bin_1 = if (n1 > 0L) median(y1, na.rm = TRUE) else NA_real_,
    median_bin_2 = if (n2 > 0L) median(y2, na.rm = TRUE) else NA_real_,
    median_difference_later_minus_earlier = if (n1 > 0L && n2 > 0L) {
      median(y2, na.rm = TRUE) - median(y1, na.rm = TRUE)
    } else NA_real_,
    median_direction = if (n1 > 0L && n2 > 0L) {
      median_difference <- median(y2, na.rm = TRUE) - median(y1, na.rm = TRUE)

      if (median_difference > 0) {
        "HIGHER IN LATER BIN"
      } else if (median_difference < 0) {
        "LOWER IN LATER BIN"
      } else {
        "NO MEDIAN SHIFT"
      }
    } else {
      NA_character_
    },

    wasserstein_distance = if (n1 > 0L && n2 > 0L) {
      wasserstein_1d_empirical(y1, y2)
    } else NA_real_,
    stringsAsFactors = FALSE
  )

  sufficient <- n1 >= minimum_rows_per_age_bin &&
    n2 >= minimum_rows_per_age_bin &&
    g1 >= minimum_ids_per_age_bin &&
    g2 >= minimum_ids_per_age_bin

  if (!sufficient) {
    return(base %>% mutate(
      maximum_cdf_gap = NA_real_,
      studentized_max_statistic = NA_real_,
      p_raw = NA_real_,
      number_of_thresholds = NA_integer_,
      test_status = "INSUFFICIENT"
    ))
  }

  thresholds <- unique(as.numeric(quantile(
    d$analysis_value,
    probs = cdf_grid_probabilities,
    type = 8,
    names = FALSE,
    na.rm = TRUE
  )))
  thresholds <- thresholds[
    thresholds > min(d$analysis_value) &
      thresholds < max(d$analysis_value)
  ]

  if (length(thresholds) < 3L) {
    return(base %>% mutate(
      maximum_cdf_gap = NA_real_,
      studentized_max_statistic = NA_real_,
      p_raw = NA_real_,
      number_of_thresholds = length(thresholds),
      test_status = "INSUFFICIENT"
    ))
  }

  ind <- outer(d$analysis_value, thresholds, FUN = "<=") * 1
  F1 <- colMeans(ind[i1, , drop = FALSE])
  F2 <- colMeans(ind[i2, , drop = FALSE])
  delta <- F1 - F2

  c1 <- sweep(ind[i1, , drop = FALSE], 2L, F1, "-")
  c2 <- sweep(ind[i2, , drop = FALSE], 2L, F2, "-")
  u1 <- rowsum(c1, d$id[i1], reorder = FALSE) / n1
  u2 <- rowsum(c2, d$id[i2], reorder = FALSE) / n2

  ids <- sort(unique(d$id))
  G <- length(ids)
  Tn <- length(thresholds)
  a1 <- matrix(0, G, Tn, dimnames = list(ids, NULL))
  a2 <- matrix(0, G, Tn, dimnames = list(ids, NULL))
  a1[rownames(u1), ] <- u1
  a2[rownames(u2), ] <- u2
  psi <- a1 - a2

  correction <- if (G > 1L) G / (G - 1L) else 1
  se <- sqrt(colSums(psi^2) * correction)
  valid <- is.finite(se) & se > .Machine$double.eps

  if (sum(valid) < 3L) {
    return(base %>% mutate(
      maximum_cdf_gap = max(abs(delta), na.rm = TRUE),
      studentized_max_statistic = NA_real_,
      p_raw = NA_real_,
      number_of_thresholds = sum(valid),
      test_status = "INSUFFICIENT"
    ))
  }

  psi <- psi[, valid, drop = FALSE]
  delta <- delta[valid]
  se <- se[valid]
  observed <- max(abs(delta / se))

  set.seed(seed)
  xi <- matrix(rnorm(G * B), nrow = G, ncol = B)
  process <- t(psi) %*% xi
  process <- sweep(process, 1L, se, "/")
  boot_stats <- apply(abs(process), 2L, max)
  p <- (1 + sum(boot_stats >= observed)) / (B + 1)

  base %>% mutate(
    maximum_cdf_gap = max(abs(delta)),
    studentized_max_statistic = observed,
    p_raw = p,
    number_of_thresholds = length(se),
    test_status = "TESTED"
  )
}

analyze_one_matrix <- function(
    dat, grouping, sex, group_value, age_levels, matrix_index) {

  group_var <- get_group_variable(grouping)

  sub <- dat %>%
    filter(
      as.character(.data$sex_label) == .env$sex,
      as.character(.data[[group_var]]) == .env$group_value
    )

  pairs <- make_age_pairs(age_levels)

  ans <- bind_rows(lapply(seq_len(nrow(pairs)), function(i) {
    cluster_multiplier_cdf_test(
      dat = sub,
      bin_1 = pairs$age_bin_1[i],
      bin_2 = pairs$age_bin_2[i],
      B = multiplier_B,
      seed = multiplier_seed + matrix_index * 1000L + i
    )
  })) %>%
    mutate(
      grouping = grouping,
      sex = sex,
      group_value = group_value,
      n_group_rows = nrow(sub),
      n_group_ids = n_distinct(sub$id),
      .before = 1
    )

  valid <- which(ans$test_status == "TESTED" & is.finite(ans$p_raw))
  ans$p_holm <- NA_real_
  ans$p_bh <- NA_real_

  if (length(valid) > 0L) {
    ans$p_holm[valid] <- p.adjust(ans$p_raw[valid], method = "holm")
    ans$p_bh[valid] <- p.adjust(ans$p_raw[valid], method = "BH")
  }

  ans$determination <- case_when(
    ans$test_status != "TESTED" ~ "INSUFFICIENT",
    ans$p_holm < alpha ~ "DIFFERENT",
    TRUE ~ "NOT DETERMINED"
  )

  ans
}

make_combined_matrix_table <- function(master, age_levels) {
  keys <- master %>%
    distinct(grouping, sex, group_value) %>%
    arrange(grouping, sex, group_value)

  blocks <- lapply(seq_len(nrow(keys)), function(k) {
    key <- keys[k, , drop = FALSE]

    df <- master %>%
      filter(
        .data$grouping == .env$key$grouping,
        .data$sex == .env$key$sex,
        .data$group_value == .env$key$group_value
      )

    m <- matrix(
      "",
      nrow = length(age_levels),
      ncol = length(age_levels),
      dimnames = list(age_levels, age_levels)
    )

    diag(m) <- "W1=0.00 | dMed=+0.00 | SELF"

    for (r in seq_len(nrow(df))) {
      rr <- match(df$age_bin_2[r], age_levels)
      cc <- match(df$age_bin_1[r], age_levels)

      if (!is.na(rr) && !is.na(cc) && rr > cc) {
        cell <- if (df$determination[r] == "INSUFFICIENT") {
          if (is.finite(df$wasserstein_distance[r])) {
            paste0(
              "W1=", sprintf("%.2f", df$wasserstein_distance[r]),
              " | dMed=",
              format_signed(df$median_difference_later_minus_earlier[r]),
              " | INSUFFICIENT"
            )
          } else {
            "INSUFFICIENT"
          }
        } else {
          paste0(
            "W1=", sprintf("%.2f", df$wasserstein_distance[r]),
            " | dMed=",
            format_signed(df$median_difference_later_minus_earlier[r]),
            " | pH=", format_p(df$p_holm[r]),
            " | ", df$determination[r],
            ifelse(
              df$support_quality[r] == "LOW SUPPORT",
              " [LOW SUPPORT]",
              ""
            )
          )
        }

        m[rr, cc] <- cell
      }
    }

    data.frame(
      grouping = key$grouping,
      sex = key$sex,
      group_value = key$group_value,
      later_age_bin = age_levels,
      m,
      check.names = FALSE,
      stringsAsFactors = FALSE
    )
  })

  bind_rows(blocks)
}

make_wasserstein_matrix <- function(wide, age_levels) {
  if (length(age_levels) < 2L) {
    stop("The Wasserstein matrix requires at least two observed age bins.", call. = FALSE)
  }

  body_history <- wide %>%
    mutate(analysis_value = stage1_prediction) %>%
    filter(is.finite(analysis_value))

  results <- list()
  matrix_index <- 0L
  for (grouping in grouping_set) {
    for (sex in sex_values) {
      for (group_value in get_group_levels(grouping)) {
        matrix_index <- matrix_index + 1L
        results[[matrix_index]] <- analyze_one_matrix(
          dat = body_history,
          grouping = grouping,
          sex = sex,
          group_value = group_value,
          age_levels = age_levels,
          matrix_index = matrix_index
        )
      }
    }
  }

  make_combined_matrix_table(bind_rows(results), age_levels)
}

## ================================================================
## RESULTS SUMMARIES AND ADJACENT-AGE COMPARISONS
## ================================================================

prediction_rows <- function(wide, value_column, ses_column) {
  parts <- lapply(grouping_set, function(grouping) {
    group_column <- if (grouping == "SES") ses_column else "race_group"
    group_value <- as.character(wide[[group_column]])
    keep <- is.finite(wide[[value_column]]) & !is.na(wide$id) &
      group_value %in% get_group_levels(grouping)

    data.frame(
      grouping = rep(grouping, sum(keep)),
      sex = wide$sex_label[keep],
      group_value = group_value[keep],
      age_bin = wide$age5_label[keep],
      id = wide$id[keep],
      value = wide[[value_column]][keep]
    )
  })
  do.call(rbind, parts)
}

summarize_predictions <- function(rows) {
  rows %>%
    group_by(grouping, sex, group_value, age_bin) %>%
    summarise(
      n_rows = n(),
      n_ids = n_distinct(id),
      p10 = quantile(value, 0.10, names = FALSE),
      p25 = quantile(value, 0.25, names = FALSE),
      median = median(value),
      p75 = quantile(value, 0.75, names = FALSE),
      p90 = quantile(value, 0.90, names = FALSE),
      iqr = p75 - p25,
      .groups = "drop"
    ) %>%
    mutate(
      support = case_when(
        n_rows < minimum_rows_per_age_bin | n_ids < minimum_ids_per_age_bin ~
          "INSUFFICIENT",
        n_rows < recommended_rows_per_age_bin | n_ids < recommended_ids_per_age_bin ~
          "LOW SUPPORT",
        TRUE ~ "ADEQUATE"
      )
    ) %>%
    arrange(grouping, sex, group_value, age_bin)
}

make_adjacent_contrasts <- function(rows, summary, age_levels, B, seed) {
  # Keep empty age bins in the sequence so comparisons cannot skip over a gap.
  earlier <- seq_len(length(age_levels) - 1L)
  later <- earlier + 1L
  bin <- match(as.character(rows$age_bin), age_levels)
  age_stats <- summary[match(age_levels, as.character(summary$age_bin)), ]
  n_rows <- ifelse(is.na(age_stats$n_rows), 0L, age_stats$n_rows)
  n_ids <- ifelse(is.na(age_stats$n_ids), 0L, age_stats$n_ids)
  supported <- n_rows >= recommended_rows_per_age_bin &
    n_ids >= recommended_ids_per_age_bin

  out <- data.frame(
    earlier_age_bin = age_levels[earlier],
    later_age_bin = age_levels[later],
    n_rows_earlier = n_rows[earlier],
    n_rows_later = n_rows[later],
    n_ids_earlier = n_ids[earlier],
    n_ids_later = n_ids[later],
    # Initial values are the earlier age bin in each comparison row.
    # Their CIs are pointwise percentile intervals. Change CIs below remain
    # simultaneous across eligible transitions and both statistics.
    earlier_median = age_stats$median[earlier],
    earlier_median_ci_lower = NA_real_,
    earlier_median_ci_upper = NA_real_,
    earlier_iqr = age_stats$iqr[earlier],
    earlier_iqr_ci_lower = NA_real_,
    earlier_iqr_ci_upper = NA_real_,
    earlier_ci_status = "INSUFFICIENT SUPPORT",
    earlier_bootstrap_draws = NA_integer_,
    median_change = age_stats$median[later] - age_stats$median[earlier],
    median_ci_lower = NA_real_,
    median_ci_upper = NA_real_,
    median_status = "INSUFFICIENT SUPPORT",
    iqr_change = age_stats$iqr[later] - age_stats$iqr[earlier],
    iqr_ci_lower = NA_real_,
    iqr_ci_upper = NA_real_,
    iqr_status = "INSUFFICIENT SUPPORT",
    group_joint_p = NA_real_,
    group_tested_contrasts = 0L,
    group_bootstrap_draws = NA_integer_
  )

  eligible <- which(supported[earlier] & supported[later])
  initial_eligible <- which(supported[earlier])
  if (!length(eligible) && !length(initial_eligible)) return(out)

  # A respondent has one bootstrap multiplicity shared across all their age bins.
  ids <- unique(rows$id)
  id_index <- match(rows$id, ids)
  bins_used <- sort(unique(c(earlier[initial_eligible], later[eligible])))
  bin_rows <- lapply(bins_used, function(k) which(bin == k))
  earlier_index <- match(earlier[eligible], bins_used)
  later_index <- match(later[eligible], bins_used)

  n_pairs <- length(eligible)
  observed <- c(out$median_change[eligible], out$iqr_change[eligible])
  boot <- matrix(NA_real_, nrow = B, ncol = 2L * n_pairs)
  initial_medians <- matrix(NA_real_, nrow = B, ncol = length(bins_used))
  initial_iqrs <- matrix(NA_real_, nrow = B, ncol = length(bins_used))
  set.seed(seed)
  for (draw in seq_len(B)) {
    multiplicity <- tabulate(sample.int(length(ids), replace = TRUE), nbins = length(ids))
    quartiles <- vapply(bin_rows, function(idx) {
      values <- rep(rows$value[idx], multiplicity[id_index[idx]])
      if (!length(values)) return(rep(NA_real_, 3L))
      quantile(values, c(0.25, 0.50, 0.75), names = FALSE)
    }, numeric(3L))

    medians <- quartiles[2L, ]
    iqrs <- quartiles[3L, ] - quartiles[1L, ]
    initial_medians[draw, ] <- medians
    initial_iqrs[draw, ] <- iqrs
    boot[draw, ] <- c(
      medians[later_index] - medians[earlier_index],
      iqrs[later_index] - iqrs[earlier_index]
    )
  }

  # Resample respondents across all their waves. Each initial-bin interval
  # uses draws with a finite median and IQR for that bin.
  for (comparison in initial_eligible) {
    column <- match(earlier[comparison], bins_used)
    valid_draws <- is.finite(initial_medians[, column]) &
      is.finite(initial_iqrs[, column])
    out$earlier_bootstrap_draws[comparison] <- sum(valid_draws)
    if (sum(valid_draws) < ceiling(0.95 * B)) {
      out$earlier_ci_status[comparison] <- "TOO FEW COMPLETE BOOTSTRAP DRAWS"
      next
    }

    median_interval <- quantile(
      initial_medians[valid_draws, column],
      probs = c(alpha / 2, 1 - alpha / 2), names = FALSE
    )
    iqr_interval <- quantile(
      initial_iqrs[valid_draws, column],
      probs = c(alpha / 2, 1 - alpha / 2), names = FALSE
    )
    out$earlier_median_ci_lower[comparison] <- median_interval[1L]
    out$earlier_median_ci_upper[comparison] <- median_interval[2L]
    out$earlier_iqr_ci_lower[comparison] <- iqr_interval[1L]
    out$earlier_iqr_ci_upper[comparison] <- iqr_interval[2L]
    out$earlier_ci_status[comparison] <- "ESTIMATED"
  }
  if (!length(eligible)) return(out)

  boot <- boot[complete.cases(boot), , drop = FALSE]
  n_boot <- nrow(boot)
  out$group_bootstrap_draws <- n_boot
  if (n_boot < ceiling(0.95 * B)) {
    out$median_status[eligible] <- "TOO FEW COMPLETE BOOTSTRAP DRAWS"
    out$iqr_status[eligible] <- "TOO FEW COMPLETE BOOTSTRAP DRAWS"
    return(out)
  }

  # Estimate a common critical value across both statistics and all eligible
  # transitions. Center the bootstrap contrasts at the observed contrasts.
  boot_se <- apply(boot, 2L, sd)
  valid <- is.finite(boot_se) & boot_se > 0
  status <- ifelse(valid, "TESTED", "ZERO BOOTSTRAP VARIANCE")
  out$median_status[eligible] <- status[seq_len(n_pairs)]
  out$iqr_status[eligible] <- status[n_pairs + seq_len(n_pairs)]
  if (!any(valid)) return(out)

  centered <- sweep(boot[, valid, drop = FALSE], 2L, observed[valid], "-")
  standardized <- sweep(centered, 2L, boot_se[valid], "/")
  boot_max <- apply(abs(standardized), 1L, max)
  observed_max <- max(abs(observed[valid] / boot_se[valid]))
  critical <- unname(quantile(boot_max, 1 - alpha, type = 1))

  lower <- upper <- rep(NA_real_, length(observed))
  lower[valid] <- observed[valid] - critical * boot_se[valid]
  upper[valid] <- observed[valid] + critical * boot_se[valid]
  out$median_ci_lower[eligible] <- lower[seq_len(n_pairs)]
  out$median_ci_upper[eligible] <- upper[seq_len(n_pairs)]
  out$iqr_ci_lower[eligible] <- lower[n_pairs + seq_len(n_pairs)]
  out$iqr_ci_upper[eligible] <- upper[n_pairs + seq_len(n_pairs)]
  out$group_joint_p <- (1 + sum(boot_max >= observed_max)) / (n_boot + 1)
  out$group_tested_contrasts <- sum(valid)
  out
}

make_adjacent_age_table <- function(rows, summary, age_levels, B, seed) {
  if (length(age_levels) < 2L) {
    stop("Table 2 requires at least two age bins.", call. = FALSE)
  }
  keys <- unique(summary[c("grouping", "sex", "group_value")])

  results <- lapply(seq_len(nrow(keys)), function(k) {
    key <- keys[k, ]
    in_group <- function(dat) {
      dat$grouping == key$grouping & dat$sex == key$sex &
        dat$group_value == key$group_value
    }
    contrasts <- make_adjacent_contrasts(
      rows[in_group(rows), , drop = FALSE],
      summary[in_group(summary), , drop = FALSE],
      age_levels, B, seed + k
    )
    # The joint p-value is the same for every row in this group.
    cbind(key[rep(1L, nrow(contrasts)), , drop = FALSE], contrasts)
  })
  do.call(rbind, results)
}

plot_prediction_profile <- function(summary, age_levels, path, adjustments = FALSE) {
  # One combined JPG: Panel A (Race), then Panel B (SES).
  # Retain axes, sex/group identifiers, and A/B labels only.
  # Figure-level titles, legends, and explanatory notes are omitted.
  if (length(figure_jpeg_dpi) != 1L || !is.finite(figure_jpeg_dpi) ||
      figure_jpeg_dpi <= 0 ||
      length(figure_width_inches) != 1L || !is.finite(figure_width_inches) ||
      figure_width_inches <= 0 ||
      length(figure_height_inches) != 1L || !is.finite(figure_height_inches) ||
      figure_height_inches <= 0) {
    stop("JPG resolution and dimensions must be positive finite values.", call. = FALSE)
  }
  # All panels within a figure use the same scale and zero reference.
  quartile_columns <- c("p25", "p75")
  limit <- max(abs(unlist(summary[quartile_columns], use.names = FALSE)))
  y_label <- if (adjustments) "Adjustment (BMI units)" else "Predicted residual (BMI units)"
  if (!is.finite(limit) || limit == 0) limit <- 0.01
  y_limits <- c(-limit, limit) * 1.08
  if (!adjustments) {
    y_limits <- c(-5, 5)
    axis_ticks <- c(-5, -2.5, 0, 2.5, 5)
    y_tick_labels <- c("-5+", "-2.5", "0", "2.5", "5+")
  }
  ages <- seq_along(age_levels)
  axis_labels <- ifelse(ages %% 2L == 1L, age_levels, "")
  if (length(ages) <= 8L) axis_labels <- age_levels

  grDevices::jpeg(
    filename = path,
    width = figure_width_inches, height = figure_height_inches,
    units = "in", res = figure_jpeg_dpi, quality = 100, bg = "white"
  )
  on.exit(grDevices::dev.off(), add = TRUE)

  # Place data panels directly on the device. A and B do not receive
  # separate, shallow plot regions, which can trigger "figure margins too large".
  # Use physical margins (inches), independent of line-height recalculation.
  first_panel <- TRUE
  for (grouping in c("Race", "SES")) {
    groups <- get_group_levels(grouping)
    block_bottom <- if (grouping == "Race") 0.53 else 0.03
    block_top <- if (grouping == "Race") 0.98 else 0.48
    cell_width <- 0.96 / length(groups)
    cell_height <- (block_top - block_bottom) / length(sex_values)

    for (sex_value in sex_values) {
      for (group in groups) {
        row_number <- match(sex_value, sex_values)
        column_number <- match(group, groups)
        x_left <- 0.02 + (column_number - 1L) * cell_width
        x_right <- x_left + cell_width
        y_top <- block_top - (row_number - 1L) * cell_height
        y_bottom <- y_top - cell_height
        margin_scale <- min(
          1, figure_width_inches * cell_width / 1.8,
          figure_height_inches * cell_height / 2
        )
        # Clear the previous margins before selecting the next panel rectangle.
        graphics::par(mai = c(0, 0, 0, 0), oma = c(0, 0, 0, 0))
        graphics::par(
          fig = c(x_left, x_right, y_bottom, y_top),
          mai = c(0.50, 0.60, 0.50, 0.12) * margin_scale,
          cex = 0.8, mgp = c(2.6, 0.65, 0), new = !first_panel
        )
        in_panel <- summary$grouping == grouping &
          summary$sex == sex_value & summary$group_value == group
        panel <- summary[in_panel, , drop = FALSE]
        panel <- panel[match(age_levels, as.character(panel$age_bin)), ]
        if (!adjustments) {
          # Cap the coordinates supplied to graphics in this panel.
          panel$p25 <- pmax(-5, pmin(5, panel$p25))
          panel$median <- pmax(-5, pmin(5, panel$median))
          panel$p75 <- pmax(-5, pmin(5, panel$p75))
        }
        present <- is.finite(panel$median)

        graphics::plot(
          ages, rep(0, length(ages)), type = "n", xaxt = "n",
          yaxt = if (adjustments) "s" else "n",
          yaxs = if (adjustments) "r" else "i",
          ylim = y_limits, xlab = "", ylab = y_label,
          main = paste(sex_value, group, sep = " / "), cex.main = 1
        )
        first_panel <- FALSE
        if (row_number == 1L && column_number == 1L) {
          graphics::mtext(
            if (grouping == "Race") "A" else "B",
            side = 3, line = 2.35, adj = 0, font = 2, cex = 1.1
          )
        }
        graphics::axis(1, at = ages, labels = axis_labels, las = 2, cex.axis = 0.8)
        if (!adjustments) graphics::axis(2, at = axis_ticks, labels = y_tick_labels)
        if (any(present) && !adjustments) {
          # Draw the quartile band separately on either side of empty bins.
          runs <- split(ages[present], cumsum(!present)[present])
          for (run in runs) {
            if (length(run) > 1L) {
              graphics::polygon(
                c(run, rev(run)), c(panel$p25[run], rev(panel$p75[run])),
                col = "#D7E7F0", border = NA
              )
            }
          }
          graphics::segments(ages, panel$p25, ages, panel$p75, col = "#6091AA")
        }
        graphics::abline(h = 0, lty = 2, col = "grey45")
        if (any(present)) {
          if (adjustments) {
            graphics::segments(ages, panel$p25, ages, panel$p75, col = "#2E719B", lwd = 4)
          }
          graphics::lines(ages, panel$median, col = "#153C57", lwd = 1.4)
          graphics::points(
            ages[present], panel$median[present],
            pch = ifelse(panel$support[present] == "ADEQUATE", 16, 1),
            col = "#153C57", cex = 0.9
          )
        }
      }
    }

  }

  invisible(path)
}


setwd(resolve_input_directory(input_directory))
cat("Input folder: ", getwd(), "\n", sep = "")
wide <- load_oof_analysis_data()
age_levels <- levels(wide$age5_label)

body_rows <- prediction_rows(wide, "stage1_prediction", "ses_group")
adjustment_rows <- prediction_rows(wide, "stage2_delta", "adjustment_ses_group")
if (!nrow(body_rows)) stop("No finite body-history predictions in the represented groups.", call. = FALSE)
if (!nrow(adjustment_rows)) stop("No finite learned adjustments in the represented groups.", call. = FALSE)

body_summary <- summarize_predictions(body_rows)
table2 <- make_adjacent_age_table(
  body_rows, body_summary, age_levels, adjacent_bootstrap_draws, adjacent_bootstrap_seed
)
table3 <- summarize_predictions(adjustment_rows)

body_summary_path <- file.path(out_dir, "body_history_quartiles.csv")
body_figure_path <- file.path(out_dir, "Figure1.jpg")
table2_path <- file.path(out_dir, "table2_adjacent_age_contrasts.csv")
table3_path <- file.path(out_dir, "table3_adjustment_summary.csv")
adjustment_figure_path <- file.path(out_dir, "Figure2.jpg")
paths <- c(body_summary_path, body_figure_path, table2_path, table3_path, adjustment_figure_path)
invisible(lapply(paths, assert_writable_output_path))

write.csv(body_summary, body_summary_path, row.names = FALSE, na = "")
write.csv(table2, table2_path, row.names = FALSE, na = "")
write.csv(table3, table3_path, row.names = FALSE, na = "")
plot_prediction_profile(body_summary, age_levels, body_figure_path)
plot_prediction_profile(table3, age_levels, adjustment_figure_path, adjustments = TRUE)

if (write_wasserstein_supplement) {
  supplement_path <- file.path(out_dir, "supplement_body_history_wasserstein_matrix.csv")
  assert_writable_output_path(supplement_path)
  wasserstein <- make_wasserstein_matrix(wide, levels(droplevels(wide$age5_label)))
  write.csv(wasserstein, supplement_path, row.names = FALSE, na = "")
  paths <- c(paths, supplement_path)
}

cat("\nSaved:\n", paste(paths, collapse = "\n"), "\n", sep = "")
