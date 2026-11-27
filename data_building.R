###############################################################################
## AGE-EMBEDDED TARGET / PREDICTOR BUILDER
## PRIOR-ONLY BODY HISTORY + CONTEMPORANEOUS SES/SA HISTORY
##
## DATA SOURCES
##   - predictor source: bmi_ses_ver2.csv + bmi_socioaffective.csv
##   - target source:    bmi_ses_ver2.csv
##
## PURPOSE
##   1) Build person x target-age-bin rows
##   2) Keep target residual observed-only (no target carry-forward)
##   3) Carry BODY predictors forward from prior waves only
##   4) Allow SES and SA predictors observed at or before the target wave
##   5) Add contemporaneous/history summaries for SES and SA:
##        - target-wave value when observed; otherwise last prior value
##        - second and third most recent available values
##        - cumulative mean through the target wave
##        - number of observations through the target wave
##        - recency / source-wave indicators
##      For education, also add the highest value observed through the target wave.
##      Occupational measures coded 0/1/2 are treated as hierarchical
##      categories rather than standardized continuous measures:
##        0 = unemployed after leaving school
##        1 = ever worked full-time
##        2 = ever worked in a job above the criterion's 75th percentile
##      Each is converted into two nested dichotomous indicators through the
##      target wave: ever full-time (1/2 versus 0) and ever high-rated (2 versus
##      0/1). No lags or cumulative means are created for these indicators.
##   6) Save verification files so temporal alignment can be audited.
##
## TEMPORAL ORDERING
##   BODY inputs are strictly prior to the target residual:
##     source_wave < target_wave
##   SES and SA inputs may include the target occasion:
##     source_wave <= target_wave
##   Thus, BMI history cannot contain the target BMI, whereas Stage 2 may use
##   socioeconomic attainment and socio-affective experiences measured at the
##   same wave as the target residual. When a target-wave SES/SA value is
##   unavailable, the most recent earlier observation is carried forward.
##
## OUTPUT
##   - age_embedded_model_input.csv
##
##   The existing model-input filename is overwritten deliberately so the
##   training and graphing scripts do not require a second saved dataset.
##   Alignment summaries and audit examples are printed but not saved as
##   separate data files.
###############################################################################

if (!requireNamespace("dplyr", quietly = TRUE)) install.packages("dplyr")
if (!requireNamespace("tidyr", quietly = TRUE)) install.packages("tidyr")
if (!requireNamespace("purrr", quietly = TRUE)) install.packages("purrr")

suppressPackageStartupMessages({
  library(dplyr)
  library(tidyr)
  library(purrr)
})

#setwd("C:/Users/katsu/Box/temporary workspace/BMI_NN")
setwd("")

## ================================================================
## 0) CONFIG
## ================================================================
source_waves <- 1:5
target_waves <- 2:5

age_bin_width <- 1.0
max_stale_years <- Inf

static_vars <- c("black", "hispanic", "others", "female", "pinc", "fed")

#source files available upon approval by Add Health per user contract#
predictor_file <- "bmi_ses_ver2.csv"
sa_file        <- "bmi_socioaffective.csv"
model_input_file <- "age_embedded_model_input.csv"

## Timing design used below:
##   BODY: source_wave <  target_wave
##   SES:  source_wave <= target_wave
##   SA:   source_wave <= target_wave

## ================================================================
## 1) LOAD DATA
## ================================================================
df_pred <- read.csv(predictor_file, header = TRUE)
df_sa   <- read.csv(sa_file, header = TRUE)

if (!("id" %in% names(df_pred))) stop("Predictor file missing 'id'.")
if (!("id" %in% names(df_sa)))   stop("SA file missing 'id'.")

df_pred$id <- as.character(df_pred$id)
df_sa$id   <- as.character(df_sa$id)

if (any(duplicated(df_sa$id))) {
  message("SA file has duplicated ids; collapsing to first row per id.")
  df_sa <- df_sa %>%
    group_by(id) %>%
    summarise(across(everything(), ~ dplyr::first(.x)), .groups = "drop")
}

overlap <- intersect(names(df_pred), names(df_sa))
overlap <- setdiff(overlap, "id")
if (length(overlap) > 0) {
  message(
    "Overlapping predictor/SA columns detected; suffixing SA overlaps with '_sa': ",
    paste(overlap, collapse = ", ")
  )
  names(df_sa)[match(overlap, names(df_sa))] <- paste0(overlap, "_sa")
}

df_cov <- df_pred %>% left_join(df_sa, by = "id")

if (anyDuplicated(df_cov$id) > 0) {
  stop("Merged predictor data contain duplicated ids after SA collapse.")
}

cat("Predictor/target rows:", nrow(df_cov), " | cols:", ncol(df_cov), "\n")
cat("Target residuals and LGCM predicted BMI are read from ", predictor_file, ".\n", sep = "")

## ================================================================
## 2) HELPERS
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

pick_sa_name <- function(v, df_names) {
  if (v %in% df_names) return(v)
  v_sa <- paste0(v, "_sa")
  if (v_sa %in% df_names) return(v_sa)
  stop("Missing SA variable: ", v, " (and ", v_sa, ")")
}

col_or_na <- function(d, nm) {
  if (nm %in% names(d)) d[[nm]] else rep(NA_real_, nrow(d))
}

assign_age_bin <- function(x, breaks) {
  as.integer(cut(
    x,
    breaks = breaks,
    include.lowest = TRUE,
    right = FALSE,
    labels = FALSE
  ))
}

history_snapshot <- function(events_df, value_col, target_age, target_wave, highest = FALSE) {
  e <- events_df[!is.na(events_df[[value_col]]), , drop = FALSE]

  if (nrow(e) == 0) {
    return(list(
      last = NA_real_,
      lag2 = NA_real_,
      lag3 = NA_real_,
      cum_mean = NA_real_,
      highest = NA_real_,
      n_obs = 0L,
      source_age = NA_real_,
      source_wave = NA_integer_,
      years_since = NA_real_,
      from_target_wave = NA_integer_
    ))
  }

  e <- e[order(e$source_age, e$source_wave), , drop = FALSE]
  vals <- as.numeric(e[[value_col]])
  vals <- vals[is.finite(vals)]

  if (length(vals) == 0) {
    return(list(
      last = NA_real_,
      lag2 = NA_real_,
      lag3 = NA_real_,
      cum_mean = NA_real_,
      highest = NA_real_,
      n_obs = 0L,
      source_age = NA_real_,
      source_wave = NA_integer_,
      years_since = NA_real_,
      from_target_wave = NA_integer_
    ))
  }

  row_last <- e[nrow(e), , drop = FALSE]
  years_since <- as.numeric(target_age - row_last$source_age[1])

  out <- list(
    last = vals[length(vals)],
    lag2 = if (length(vals) >= 2) vals[length(vals) - 1] else NA_real_,
    lag3 = if (length(vals) >= 3) vals[length(vals) - 2] else NA_real_,
    cum_mean = mean(vals, na.rm = TRUE),
    highest = if (highest) max(vals, na.rm = TRUE) else NA_real_,
    n_obs = as.integer(length(vals)),
    source_age = as.numeric(row_last$source_age[1]),
    source_wave = as.integer(row_last$source_wave[1]),
    years_since = years_since,
    from_target_wave = as.integer(row_last$source_wave[1] == target_wave)
  )

  if (!is.infinite(max_stale_years) &&
      is.finite(out$years_since) &&
      out$years_since > max_stale_years) {
    out$last <- NA_real_
    out$lag2 <- NA_real_
    out$lag3 <- NA_real_
    out$cum_mean <- NA_real_
    out$highest <- NA_real_
  }

  out
}

append_history <- function(out, prefix, h, include_highest = FALSE) {
  out[[prefix]] <- h$last
  out[[paste0(prefix, "_source_age")]] <- h$source_age
  out[[paste0(prefix, "_source_wave")]] <- h$source_wave
  out[[paste0(prefix, "_years_since")]] <- h$years_since
  out[[paste0(prefix, "_from_target_wave")]] <- h$from_target_wave

  ## History variables through the eligible occasion. For BODY, eligibility is
  ## strictly prior. For SES/SA, eligibility includes the target wave.
  out[[paste0(prefix, "_lag2")]] <- h$lag2
  out[[paste0(prefix, "_lag3")]] <- h$lag3
  out[[paste0(prefix, "_cum_mean")]] <- h$cum_mean
  out[[paste0(prefix, "_n_obs")]] <- h$n_obs

  if (include_highest) {
    out[[paste0(prefix, "_highest")]] <- h$highest
  }

  out
}

occupational_snapshot <- function(events_df, value_col, target_age, target_wave) {
  e <- events_df[!is.na(events_df[[value_col]]), , drop = FALSE]

  if (nrow(e) == 0) {
    return(list(
      ever_ft = NA_integer_,
      ever_high = NA_integer_,
      highest = NA_real_,
      n_obs = 0L,
      source_age = NA_real_,
      source_wave = NA_integer_,
      years_since = NA_real_,
      from_target_wave = NA_integer_
    ))
  }

  e <- e[order(e$source_age, e$source_wave), , drop = FALSE]
  vals <- as.numeric(e[[value_col]])
  vals <- vals[is.finite(vals) & vals %in% 0:2]

  if (length(vals) == 0) {
    return(list(
      ever_ft = NA_integer_,
      ever_high = NA_integer_,
      highest = NA_real_,
      n_obs = 0L,
      source_age = NA_real_,
      source_wave = NA_integer_,
      years_since = NA_real_,
      from_target_wave = NA_integer_
    ))
  }

  row_last <- e[nrow(e), , drop = FALSE]
  highest <- max(vals)

  list(
    ever_ft = as.integer(highest >= 1),
    ever_high = as.integer(highest == 2),
    highest = highest,
    n_obs = as.integer(length(vals)),
    source_age = as.numeric(row_last$source_age[1]),
    source_wave = as.integer(row_last$source_wave[1]),
    years_since = as.numeric(target_age - row_last$source_age[1]),
    from_target_wave = as.integer(row_last$source_wave[1] == target_wave)
  )
}

append_occupational <- function(out, prefix, h) {
  out[[paste0(prefix, "_ft")]] <- h$ever_ft
  out[[paste0(prefix, "_high")]] <- h$ever_high
  out[[paste0(prefix, "_source_age")]] <- h$source_age
  out[[paste0(prefix, "_source_wave")]] <- h$source_wave
  out[[paste0(prefix, "_years_since")]] <- h$years_since
  out[[paste0(prefix, "_from_target_wave")]] <- h$from_target_wave
  out[[paste0(prefix, "_n_obs")]] <- h$n_obs
  out
}

## ================================================================
## 3) NUMERIC COERCION
## ================================================================
pred_need_cols <- unique(c(
  "id",
  static_vars,
  paste0("age_", source_waves),
  paste0("bmi_", source_waves),
  paste0("inc_", source_waves),
  paste0("ed_", source_waves),
  paste0("cogdemand_", intersect(source_waves, 3:5)),
  paste0("jobdeman_", intersect(source_waves, 3:5)),
  paste0("jobcontrol_", intersect(source_waves, 3:5)),
  paste0("t_", intersect(source_waves, 3:5)),
  paste0("res3_", target_waves),
  paste0("pred3_", target_waves)
))

required_target_cols <- unique(c(
  paste0("age_", target_waves),
  paste0("res3_", target_waves),
  paste0("pred3_", target_waves)
))

missing_target_cols <- setdiff(required_target_cols, names(df_cov))
if (length(missing_target_cols) > 0) {
  stop(
    predictor_file,
    " is missing required target / LGCM columns: ",
    paste(missing_target_cols, collapse = ", ")
  )
}

sa_base_names <- c("sad", "dep", "happy", "opt", "respect", "hlth")

sa_need_cols <- unlist(lapply(source_waves, function(w) {
  sapply(sa_base_names, function(v) pick_sa_name(paste0(v, "_", w), names(df_cov)))
}), use.names = FALSE)

pred_need_cols <- unique(c(pred_need_cols, sa_need_cols))
pred_need_cols <- pred_need_cols[pred_need_cols %in% names(df_cov)]

df_cov_num <- data.frame(
  id = as.character(df_cov$id),
  to_num_df(df_cov[, setdiff(pred_need_cols, "id"), drop = FALSE])
)

## ================================================================
## 4) BUILD TARGET EVENTS
## ================================================================
target_events <- bind_rows(lapply(target_waves, function(w) {
  age_col  <- paste0("age_", w)
  res_col  <- paste0("res3_", w)
  lgcm_col <- paste0("pred3_", w)

  data.frame(
    id = df_cov_num$id,
    target_wave = w,
    target_age  = col_or_na(df_cov_num, age_col),
    target_residual = col_or_na(df_cov_num, res_col),
    lgcm_pred = col_or_na(df_cov_num, lgcm_col),
    stringsAsFactors = FALSE
  )
})) %>%
  filter(!is.na(target_age), !is.na(target_residual))

if (nrow(target_events) == 0) {
  stop("No observed target residual rows found in ", predictor_file, ".")
}

age_min <- floor(min(target_events$target_age, na.rm = TRUE))
age_max <- ceiling(max(target_events$target_age, na.rm = TRUE))

age_breaks <- seq(age_min, age_max + age_bin_width, by = age_bin_width)
if (tail(age_breaks, 1) <= age_max) {
  age_breaks <- c(age_breaks, tail(age_breaks, 1) + age_bin_width)
}

age_bin_table <- data.frame(
  age_bin = seq_len(length(age_breaks) - 1),
  age_bin_lower = age_breaks[-length(age_breaks)],
  age_bin_upper = age_breaks[-1],
  stringsAsFactors = FALSE
) %>%
  mutate(age_bin_mid = (age_bin_lower + age_bin_upper) / 2)

target_events <- target_events %>%
  mutate(age_bin = assign_age_bin(target_age, age_breaks)) %>%
  left_join(age_bin_table, by = "age_bin")

target_dups <- target_events %>%
  count(id, age_bin, name = "n_targets_in_bin") %>%
  filter(n_targets_in_bin > 1)

target_rows <- target_events %>%
  arrange(id, age_bin, desc(target_age), desc(target_wave)) %>%
  group_by(id, age_bin) %>%
  slice(1) %>%
  ungroup()

cat("Observed target rows after resolving duplicates:", nrow(target_rows), "\n")

## ================================================================
## 5) BUILD SOURCE EVENT TABLES
## ================================================================
body_events <- bind_rows(lapply(source_waves, function(w) {
  data.frame(
    id = df_cov_num$id,
    source_wave = w,
    source_age  = col_or_na(df_cov_num, paste0("age_", w)),
    bmi_value   = col_or_na(df_cov_num, paste0("bmi_", w)),
    stringsAsFactors = FALSE
  )
})) %>%
  filter(!is.na(source_age), !is.na(bmi_value)) %>%
  mutate(source_age_bin = assign_age_bin(source_age, age_breaks))

ses_events <- bind_rows(lapply(source_waves, function(w) {
  data.frame(
    id = df_cov_num$id,
    source_wave = w,
    source_age  = col_or_na(df_cov_num, paste0("age_", w)),
    inc = col_or_na(df_cov_num, paste0("inc_", w)),
    ed  = col_or_na(df_cov_num, paste0("ed_", w)),
    cogdemand = if (w >= 3) col_or_na(df_cov_num, paste0("cogdemand_", w)) else rep(NA_real_, nrow(df_cov_num)),
    jobdeman  = if (w >= 3) col_or_na(df_cov_num, paste0("jobdeman_",  w)) else rep(NA_real_, nrow(df_cov_num)),
    jobcontrol = if (w >= 3) col_or_na(df_cov_num, paste0("jobcontrol_", w)) else rep(NA_real_, nrow(df_cov_num)),
    t_value   = if (w >= 3) col_or_na(df_cov_num, paste0("t_", w)) else rep(NA_real_, nrow(df_cov_num)),
    stringsAsFactors = FALSE
  )
})) %>%
  filter(!is.na(source_age)) %>%
  mutate(source_age_bin = assign_age_bin(source_age, age_breaks))

sa_events <- bind_rows(lapply(source_waves, function(w) {
  data.frame(
    id = df_cov_num$id,
    source_wave = w,
    source_age  = col_or_na(df_cov_num, paste0("age_", w)),
    sad     = col_or_na(df_cov_num, pick_sa_name(paste0("sad_", w), names(df_cov_num))),
    dep     = col_or_na(df_cov_num, pick_sa_name(paste0("dep_", w), names(df_cov_num))),
    happy   = col_or_na(df_cov_num, pick_sa_name(paste0("happy_", w), names(df_cov_num))),
    opt     = col_or_na(df_cov_num, pick_sa_name(paste0("opt_", w), names(df_cov_num))),
    respect = col_or_na(df_cov_num, pick_sa_name(paste0("respect_", w), names(df_cov_num))),
    hlth    = col_or_na(df_cov_num, pick_sa_name(paste0("hlth_", w), names(df_cov_num))),
    stringsAsFactors = FALSE
  )
})) %>%
  filter(!is.na(source_age)) %>%
  mutate(source_age_bin = assign_age_bin(source_age, age_breaks))

## ================================================================
## 6) STATIC LOOKUP
## ================================================================
static_lookup <- df_cov_num %>%
  select(id, all_of(static_vars)) %>%
  distinct(id, .keep_all = TRUE)

## ================================================================
## 7) BUILD AGE-EMBEDDED SNAPSHOT FOR EACH TARGET ROW
## ================================================================
build_target_snapshot <- function(i) {
  tr <- target_rows[i, , drop = FALSE]

  person_id    <- tr$id[1]
  target_wave  <- as.integer(tr$target_wave[1])
  target_age   <- as.numeric(tr$target_age[1])
  target_bin   <- as.integer(tr$age_bin[1])

  st <- static_lookup[static_lookup$id == person_id, , drop = FALSE]
  if (nrow(st) == 0) stop("Static row missing for id: ", person_id)

  body_elig <- body_events %>%
    filter(
      id == person_id,
      source_wave < target_wave,
      source_age <= target_age
    ) %>%
    arrange(source_age, source_wave)

  ses_elig <- ses_events %>%
    filter(
      id == person_id,
      source_wave <= target_wave,
      source_age <= target_age
    ) %>%
    arrange(source_age, source_wave)

  sa_elig <- sa_events %>%
    filter(
      id == person_id,
      source_wave <= target_wave,
      source_age <= target_age
    ) %>%
    arrange(source_age, source_wave)

  body_hist <- history_snapshot(body_elig, "bmi_value", target_age, target_wave)

  out <- list(
    id = person_id,
    target_wave = target_wave,
    target_age = target_age,
    age_bin = target_bin,
    age_bin_lower = tr$age_bin_lower[1],
    age_bin_upper = tr$age_bin_upper[1],
    age_bin_mid   = tr$age_bin_mid[1],
    target_residual = tr$target_residual[1],
    lgcm_pred = tr$lgcm_pred[1],

    black = st$black[1],
    hispanic = st$hispanic[1],
    others = st$others[1],
    female = st$female[1],
    pinc = st$pinc[1],
    fed = st$fed[1],

    body_last_bmi = body_hist$last,
    body_bmi_lag2 = body_hist$lag2,
    body_bmi_lag3 = body_hist$lag3,
    body_cum_mean_bmi = body_hist$cum_mean,
    body_n_bmi_obs = body_hist$n_obs,
    body_last_bmi_source_age = body_hist$source_age,
    body_last_bmi_source_wave = body_hist$source_wave,
    body_years_since_last_bmi = body_hist$years_since,
    body_last_bmi_from_target_wave = body_hist$from_target_wave
  )

  ses_map <- list(
    inc = list(col = "inc", highest = FALSE),
    ed = list(col = "ed", highest = TRUE),
    t = list(col = "t_value", highest = FALSE)
  )

  for (nm in names(ses_map)) {
    h <- history_snapshot(
      ses_elig,
      ses_map[[nm]]$col,
      target_age,
      target_wave,
      highest = isTRUE(ses_map[[nm]]$highest)
    )
    out <- append_history(out, paste0("ses_", nm), h, include_highest = isTRUE(ses_map[[nm]]$highest))
  }

  occ_map <- c(
    cog = "cogdemand",
    dem = "jobdeman",
    ctl = "jobcontrol"
  )

  for (nm in names(occ_map)) {
    h <- occupational_snapshot(
      ses_elig,
      occ_map[[nm]],
      target_age,
      target_wave
    )
    out <- append_occupational(out, paste0("ses_", nm), h)
  }

  sa_map <- c("sad", "dep", "happy", "opt", "respect", "hlth")
  for (nm in sa_map) {
    h <- history_snapshot(sa_elig, nm, target_age, target_wave)
    out <- append_history(out, paste0("sa_", nm), h, include_highest = FALSE)
  }

  as.data.frame(out, stringsAsFactors = FALSE)
}

model_input_df <- bind_rows(lapply(seq_len(nrow(target_rows)), build_target_snapshot))

cat("Age-embedded model rows:", nrow(model_input_df), "\n")

## ================================================================
## 8) TEMPORAL ALIGNMENT CHECKS
## ================================================================
alignment_checks <- data.frame(
  check = c(
    "body_same_wave_count",
    "ses_same_wave_count",
    "sa_same_wave_count"
  ),
  count = c(
    sum(model_input_df$body_last_bmi_from_target_wave == 1, na.rm = TRUE),
    sum(unlist(model_input_df[grep("^ses_.*_from_target_wave$", names(model_input_df))]) == 1, na.rm = TRUE),
    sum(unlist(model_input_df[grep("^sa_.*_from_target_wave$", names(model_input_df))]) == 1, na.rm = TRUE)
  )
)

cat("\n===== TEMPORAL ALIGNMENT CHECKS =====\n")
print(alignment_checks)

if (alignment_checks$count[alignment_checks$check == "body_same_wave_count"] > 0) {
  stop("Target-wave BMI entered the body-history predictors. BODY must remain prior-only.")
}

cat(
  "SES/SA same-wave counts are expected when target-wave measures are observed; ",
  "otherwise the most recent prior value is used.\n",
  sep = ""
)

## ================================================================
## 9) PRIMARY OUTPUT AND VERIFICATION SUMMARIES
## ================================================================
write.csv(model_input_df, model_input_file, row.names = FALSE)
cat("Model input written: ", model_input_file, "\n", sep = "")

counts_by_bin <- model_input_df %>%
  count(target_wave, age_bin, age_bin_lower, age_bin_upper, name = "n_rows") %>%
  arrange(target_wave, age_bin)

recency_vars <- grep("(_years_since$|_n_obs$)", names(model_input_df), value = TRUE)
recency_summary <- bind_rows(lapply(recency_vars, function(v) {
  x <- model_input_df[[v]]
  data.frame(
    metric = v,
    mean = mean(x, na.rm = TRUE),
    p50 = median(x, na.rm = TRUE),
    p90 = as.numeric(quantile(x, 0.90, na.rm = TRUE)),
    missing_rate = mean(is.na(x)),
    stringsAsFactors = FALSE
  )
}))

set.seed(123)
audit_cols <- c(
  "id", "target_wave", "target_age", "age_bin", "target_residual", "lgcm_pred",
  "body_last_bmi", "body_bmi_lag2", "body_bmi_lag3", "body_cum_mean_bmi",
  "body_last_bmi_source_wave", "body_last_bmi_source_age", "body_years_since_last_bmi",
  "ses_inc", "ses_inc_lag2", "ses_inc_cum_mean", "ses_inc_source_wave", "ses_inc_source_age", "ses_inc_years_since", "ses_inc_from_target_wave",
  "ses_ed", "ses_ed_highest", "ses_ed_source_wave", "ses_ed_source_age", "ses_ed_years_since", "ses_ed_from_target_wave",
  "ses_cog_ft", "ses_cog_high", "ses_cog_source_wave", "ses_cog_years_since", "ses_cog_from_target_wave",
  "ses_dem_ft", "ses_dem_high", "ses_dem_source_wave", "ses_dem_years_since", "ses_dem_from_target_wave",
  "ses_ctl_ft", "ses_ctl_high", "ses_ctl_source_wave", "ses_ctl_years_since", "ses_ctl_from_target_wave",
  "sa_sad", "sa_sad_lag2", "sa_sad_cum_mean", "sa_sad_source_wave", "sa_sad_source_age", "sa_sad_years_since", "sa_sad_from_target_wave",
  "sa_dep", "sa_dep_lag2", "sa_dep_cum_mean", "sa_dep_source_wave", "sa_dep_years_since", "sa_dep_from_target_wave",
  "sa_happy", "sa_happy_lag2", "sa_happy_cum_mean", "sa_happy_source_wave", "sa_happy_years_since", "sa_happy_from_target_wave",
  "sa_opt", "sa_opt_lag2", "sa_opt_cum_mean", "sa_opt_source_wave", "sa_opt_years_since", "sa_opt_from_target_wave"
)

audit_sample <- model_input_df %>%
  sample_n(min(200, nrow(model_input_df))) %>%
  select(any_of(audit_cols))

## ================================================================
## 10) VERIFICATION PRINTS
## ================================================================
cat("\n===== TARGET ROW COUNTS BY WAVE AND AGE BIN =====\n")
print(counts_by_bin)

cat("\n===== RECENCY / HISTORY SUMMARY =====\n")
print(recency_summary)

cat("\n===== HEAD OF AGE-EMBEDDED MODEL INPUT =====\n")
print(
  model_input_df %>%
    select(any_of(c(
      "id", "target_wave", "target_age", "age_bin", "target_residual", "lgcm_pred",
      "body_last_bmi", "body_bmi_lag2", "body_cum_mean_bmi", "body_years_since_last_bmi",
      "ses_inc", "ses_inc_lag2", "ses_inc_cum_mean", "ses_inc_source_wave", "ses_inc_from_target_wave",
      "ses_ed", "ses_ed_highest", "ses_ed_source_wave", "ses_ed_from_target_wave",
      "ses_cog_ft", "ses_cog_high", "ses_cog_source_wave", "ses_cog_from_target_wave",
      "ses_dem_ft", "ses_dem_high", "ses_dem_source_wave", "ses_dem_from_target_wave",
      "ses_ctl_ft", "ses_ctl_high", "ses_ctl_source_wave", "ses_ctl_from_target_wave",
      "sa_sad", "sa_sad_lag2", "sa_sad_cum_mean", "sa_sad_source_wave", "sa_sad_from_target_wave"
    ))) %>%
    head(20)
)

## ================================================================
## 11) AUDIT FUNCTIONS
## ================================================================
inspect_person_target <- function(person_id) {
  cat("\n==============================\n")
  cat("PERSON:", person_id, "\n")
  cat("==============================\n")

  cat("\n--- TARGET ROWS ---\n")
  print(target_rows %>% filter(id == person_id))

  cat("\n--- BODY EVENTS ---\n")
  print(body_events %>% filter(id == person_id) %>% arrange(source_wave))

  cat("\n--- SES EVENTS ---\n")
  print(ses_events %>% filter(id == person_id) %>% arrange(source_wave))

  cat("\n--- SA EVENTS ---\n")
  print(sa_events %>% filter(id == person_id) %>% arrange(source_wave))

  cat("\n--- MODEL INPUT ROWS ---\n")
  print(model_input_df %>% filter(id == person_id))
}

inspect_target_row <- function(person_id, target_wave_value) {
  cat("\n==============================\n")
  cat("PERSON:", person_id, " | TARGET WAVE:", target_wave_value, "\n")
  cat("==============================\n")

  row_use <- model_input_df %>%
    filter(id == person_id, target_wave == target_wave_value)

  if (nrow(row_use) == 0) {
    cat("No row found.\n")
    return(invisible(NULL))
  }

  print(row_use)

  target_age_use <- row_use$target_age[1]

  cat("\n--- ELIGIBLE BODY EVENTS (source_wave < target_wave) ---\n")
  print(
    body_events %>%
      filter(
        id == person_id,
        source_wave < target_wave_value,
        source_age <= target_age_use
      ) %>%
      arrange(source_age, source_wave)
  )

  cat("\n--- ELIGIBLE SES EVENTS (source_wave <= target_wave) ---\n")
  print(
    ses_events %>%
      filter(
        id == person_id,
        source_wave <= target_wave_value,
        source_age <= target_age_use
      ) %>%
      arrange(source_age, source_wave)
  )

  cat("\n--- ELIGIBLE SA EVENTS (source_wave <= target_wave) ---\n")
  print(
    sa_events %>%
      filter(
        id == person_id,
        source_wave <= target_wave_value,
        source_age <= target_age_use
      ) %>%
      arrange(source_age, source_wave)
  )
}

## ================================================================
## 12) QUICK EXAMPLES
## ================================================================
example_id <- model_input_df$id[1]
inspect_person_target(example_id)

example_id2 <- model_input_df$id[1]
example_wave2 <- model_input_df$target_wave[1]
inspect_target_row(example_id2, example_wave2)

cat("\nDONE. Prior-only BODY and contemporaneous SES/SA input prepared.\n")
cat("Model input: ", model_input_file, "\n", sep = "")
