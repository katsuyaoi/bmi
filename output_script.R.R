# BMI_AC_03_manuscript_figures.R
# Manuscript graphs: clean vector PDFs and 600-dpi images in High_resolution/.
# Figure numbers, captions and notes are saved separately in Figure_captions.txt.
# Observed-versus-A overlay, Figures 1-3, supplementary figures, Table 2 and performance reports. Runs without 02.
# Adverse scenario. Use directly with the original completed 01 run and saved weights.
# Requires dplyr. Independently scores the saved C arrays in base R. No fitting.
# Figure 3 uses non-Hispanic White, high-SES origins (parental income 11, education 5).
# The earlier adverse runner is unnecessary. Old predictions and fitted weights stay intact.
# Leave input_directory NULL to find the newest completed run in this project.
# For a specific run, set it to the folder containing the pooled prediction CSV.
local({
input_directory <- NULL  # A run folder, the BMI_NN folder or residual_result
# Optional paths for a moved project. Defaults use the source run's checkpoint
# record and the original CSV in the parent of residual_result.
checkpoint_directory <- NULL  # Folder containing manifest.rds and fold##_seed##_C.rds
prepared_csv <- NULL          # Full path to age_embedded_model_input.csv
write_pngs <- TRUE   # Lossless copies for publication.
write_jpegs <- TRUE  # Maximum-quality JPEG copies.
image_dpi <- 600L
# Display limits only. Raw predictions and all summaries remain unchanged.
bmi_axis <- function(difference, key) {
  # Figure 3 needs room for the full interquartile bands under the high-SES reference.
  limit <- if (!difference) 5 else if (key == "fixed_minus_standardized") 3 else 2
  step <- if (difference) 0.25 else 0.5
  major <- seq(-limit, limit, by = step)
  list(limits=c(-limit,limit), major=major,
       note=sprintf("Display capped at -%d and +%d BMI units.",limit,limit),
       labels=as.character(major), cap=function(y) pmax(-limit,pmin(limit,y)))
}

B_draws <- 1999L
bootstrap_seed <- 20261116L
include_supplement <- TRUE
include_history_race <- TRUE
stopifnot(B_draws >= 1L, B_draws == as.integer(B_draws))
age_bin_width <- 5L
pooled_age_start <- 35L
grouping_set <- c("SES", "Race")
sex_values <- c("Male", "Female")
write_pdf <- TRUE
alpha <- 0.05
minimum_rows_per_age_bin <- 10L
minimum_ids_per_age_bin <- 8L
recommended_rows_per_age_bin <- 30L
recommended_ids_per_age_bin <- 15L

if (!requireNamespace("dplyr", quietly=TRUE)) stop("Install dplyr first.")
suppressPackageStartupMessages(library(dplyr))
prediction_name <- "bmi_AC_oof_predictions_mean_across_seeds.csv"
locate_run <- function(input_directory) {
  roots <- if (is.null(input_directory)) {
    unique(c(getwd(), "",
                      ""))
  } else input_directory
  for (root in roots) {
    if (!dir.exists(root)) next
    if (file.exists(file.path(root,prediction_name)))
      return(normalizePath(root,winslash="/",mustWork=TRUE))
    project <- if (dir.exists(file.path(root,"residual_result"))) file.path(root,"residual_result") else root
    candidates <- list.files(project,pattern="^AC_(auto|load|fresh)_",full.names=TRUE)
    done <- candidates[file.exists(file.path(candidates,"completed_run.txt"))]
    if (!length(done)) next
    stamp <- file.info(file.path(done,"completed_run.txt"))$mtime
    picked <- done[order(stamp,basename(done),decreasing=TRUE)[1L]]
    return(normalizePath(picked,winslash="/",mustWork=TRUE))
  }
  stop("No finished AC run found. Set input_directory to the run folder or run 01 first.")
}
run_dir <- locate_run(input_directory)
message("Reading saved results from ",run_dir)
required_files <- c(prediction_name,"bmi_AC_oof_features.csv","bmi_AC_oof_projection_checks.csv",
                    "bmi_AC_oof_accuracy.csv","bmi_AC_oof_history_race.rds")
if (!all(file.exists(file.path(run_dir,required_files))))
  stop("Incomplete AC output folder. Check input_directory.")
checks <- read.csv(file.path(run_dir,"bmi_AC_oof_projection_checks.csv"))
if (!all(c("fold","heldout_rows","timing_fields_retained","n_changed_ses_t_standardized",
           "n_changed_ses_t_fixed") %in% names(checks)) ||
    nrow(checks)!=5L || !setequal(checks$fold,1:5) ||
    !isTRUE(all(checks$timing_fields_retained==22L &
                checks$n_changed_ses_t_standardized==0L & checks$n_changed_ses_t_fixed==0L)))
  stop("This run lacks the verified survey timing correction.")
verify_run <- function(pred) {
  counts <- tabulate(pred$oof_fold, nbins=5L)
  if (!all(counts[checks$fold]==checks$heldout_rows) || sum(counts)!=nrow(pred))
    stop("Predictions and timing checks have different fold sizes.")
  diagnostic <- readRDS(file.path(run_dir,"bmi_AC_oof_history_race.rds"))
  if (!identical(diagnostic$pooled_md5,unname(tools::md5sum(file.path(run_dir,prediction_name)))))
    stop("Diagnostic and prediction files do not belong to the same run.")
}
new_report_folder <- function(name) {
  base <- file.path(run_dir,name)
  path <- base
  i <- 1L
  while (file.exists(path)) {
    i <- i+1L
    path <- paste0(base,"_",i)
  }
  if (!dir.create(path,recursive=TRUE)) stop("Cannot create ",path)
  path
}
p <- read.csv(file.path(run_dir, prediction_name), stringsAsFactors = FALSE,
              colClasses = c(id = "character"), check.names = FALSE)
required <- c("row_id","id","target_age","target_wave","projection_wave","female",
              "black","hispanic","others","pinc","fed","body_n_bmi_obs","oof_fold",
              "n_seeds","n_train_at_observed_wave","obs_target_residual",
              "A","C_observed","observed_minus_A","C_standardized","C_fixed")
absent <- setdiff(required, names(p))
if (length(absent)) stop("Check the corrected run folder. Missing: ", paste(absent, collapse=", "))
if (!nrow(p) || anyDuplicated(names(p)) || anyDuplicated(p$row_id) ||
    anyNA(p$id) || any(!nzchar(trimws(p$id)))) stop("Invalid rows, IDs or duplicate columns.")
for (v in setdiff(required, "id")) {
  x <- suppressWarnings(as.numeric(p[[v]]))
  if (any(!is.na(p[[v]]) & !is.finite(x))) stop("Invalid values in ",v)
  p[[v]] <- x
}
must <- setdiff(required,c("id","female","black","hispanic","others","pinc","fed","body_n_bmi_obs"))
if (any(!is.finite(as.matrix(p[must]))) || !setequal(p$oof_fold, 1:5) ||
    anyDuplicated(unique(p[c("id","oof_fold")])$id) || length(unique(p$n_seeds)) != 1L ||
    any(p$n_seeds < 1) || any(p$projection_wave != p$target_wave)) {
  stop("Incomplete predictions, inconsistent respondent folds, or changed wave.")
}
spec_path <- file.path(run_dir,"bmi_AC_oof_features.csv")
if (file.exists(spec_path)) {
  spec <- read.csv(spec_path, stringsAsFactors=FALSE)
  wh <- spec$feature %in% c("ses_t","ses_t_lag2","ses_t_lag3","ses_t_cum_mean",
                             "ses_t_n_obs","ses_t_years_since")
  if (sum(wh) != 6L || !("preserve_wave_history" %in% names(spec)) ||
      !identical(spec$preserve_wave_history,wh) || any(spec$standardize_if_available[wh]) ||
      !all(spec$varies_in_C_standardized[wh]) || !all(spec$varies_in_C_fixed[wh]))
    stop("This run does not preserve the full ses_t history. Use the all-timing run.")
  timing <- grepl("^(ses_|sa_).*_(n_obs|years_since)$",spec$feature)
  wave <- startsWith(spec$feature,"wave_")
  if (!all(c("standardize_if_available","preserve_count_or_recency",
             "varies_in_C_standardized","varies_in_C_fixed") %in% names(spec)) ||
      sum(timing) != 18L || !any(wave) || !identical(timing,spec$preserve_count_or_recency) ||
      !all(spec$varies_in_C_standardized[timing|wave]) ||
      !all(spec$varies_in_C_fixed[timing|wave]) || any(spec$standardize_if_available[timing|wave]))
    stop("Use the observed-timing version of the predictions and feature list.")
} else stop("Missing feature list for the all-timing run.")
if (!any(is.finite(p$pinc)) || !any(is.finite(p$fed))) stop("Parental SES columns unavailable.")
# Subtract within person-wave BEFORE summarizing the differences.
check_delta <- function(left,right,field) {
  z <- left-right
  if (field %in% names(p) && !isTRUE(all.equal(z,as.numeric(p[[field]]),
       tolerance=1e-8,check.attributes=FALSE))) stop("Incorrect paired differences: ",field)
  z
}
p$observed_minus_A <- check_delta(p$C_observed,p$A,"observed_minus_A")
p$observed_minus_standardized <- check_delta(p$C_observed,p$C_standardized,"observed_minus_standardized")
# Check the original 01 column in its saved direction, then discard it.
invisible(check_delta(p$C_standardized,p$C_fixed,"standardized_minus_fixed"))
p$standardized_minus_fixed <- NULL

# Pooled performance uses all eligible rows. C always uses its observed inputs here.
score <- function(q, label) {
  y <- q$obs_target_residual
  ea <- (y-q$A)^2
  ec <- (y-q$C_observed)^2
  ss <- sum((y-mean(y))^2)
  data.frame(sample=label,n_rows=nrow(q),n_ids=length(unique(q$id)),
    rmse_A=sqrt(mean(ea)),rmse_C=sqrt(mean(ec)),
    mae_A=mean(abs(y-q$A)),mae_C=mean(abs(y-q$C_observed)),
    R2_A=if(ss>0) 1-sum(ea)/ss else NA_real_, R2_C=if(ss>0) 1-sum(ec)/ss else NA_real_,
    mse_reduction_A_to_C=mean(ea-ec))
}
accuracy <- bind_rows(score(p,"pooled"),
  bind_rows(lapply(1:5,function(k) score(p[p$oof_fold==k,],paste0("fold_",k)))))
accpath <- file.path(run_dir,"bmi_AC_oof_accuracy.csv")
if (file.exists(accpath)) {
  saved <- read.csv(accpath, stringsAsFactors=FALSE)
  if (!all(names(accuracy) %in% names(saved)) || anyDuplicated(saved$sample) ||
      !setequal(saved$sample,accuracy$sample)) stop("Wrong accuracy file.")
  saved <- saved[match(accuracy$sample,saved$sample),]
  for (v in setdiff(names(accuracy),"sample"))
    if (!isTRUE(all.equal(accuracy[[v]], saved[[v]], tolerance=1e-7, check.attributes=FALSE)))
      stop("Saved and reconstructed performance disagree on ",v,". Check the run folder.")
}
accuracy$R2_change <- accuracy$R2_C-accuracy$R2_A
accuracy$MSE_reduction_pct <- 100*accuracy$mse_reduction_A_to_C/accuracy$rmse_A^2
verify_run(p)
out_dir <- new_report_folder("manuscript_adverse_NHWhite_highSES")
message("Writing ",out_dir)
image_dir <- file.path(out_dir, "High_resolution")
image_formats <- c(if (write_pngs) "png", if (write_jpegs) "jpg")
if (length(image_formats)) {
  if (!dir.exists(image_dir) && !dir.create(image_dir))
    stop("Cannot create ", image_dir)
  if (write_pngs && !capabilities("png")) stop("PNG support unavailable. Set write_pngs to FALSE.")
  if (write_jpegs && !capabilities("jpeg")) stop("JPEG support unavailable. Set write_jpegs to FALSE.")
}
caption_file <- file.path(out_dir, "Figure_captions.txt")
writeLines("Manuscript figure captions and notes", caption_file)
save_table <- function(x,name) write.csv(x,file.path(out_dir,name),na="",row.names=FALSE)
save_table(accuracy,"Predictive_performance.csv")
# Adverse projection, using only the C checkpoints for the completed run.
# Inference in base R reproduces the two ReLU layers and selected linear age
# head of BMI_AC_01_train_weights.R in evaluation mode (dropout disabled).
# Check every seed's observed probe and the saved observed C predictions.
# The previous standardized scores are never used in the new contrasts.
project_adverse <- function(p) {
  root <- dirname(run_dir)
  csv <- if (is.null(prepared_csv)) file.path(dirname(root),"age_embedded_model_input.csv") else prepared_csv
  if (!file.exists(csv)) stop("Set prepared_csv to the original age_embedded_model_input.csv path.")
  wd <- checkpoint_directory
  if (is.null(wd)) {
    src <- file.path(run_dir,"checkpoint_source.txt")
    if (!file.exists(src)) src <- file.path(run_dir,"completed_run.txt")
    lines <- if (file.exists(src)) readLines(src,warn=FALSE) else character()
    hit <- grep("^(Weights|Checkpoints:)[[:space:]]+",lines,value=TRUE)
    if (!length(hit)) stop("Set checkpoint_directory to this run's folder containing manifest.rds.")
    wd <- trimws(sub("^(Weights|Checkpoints:)[[:space:]]+","",hit[1L]))
    if (!file.exists(file.path(wd,"manifest.rds")))
      wd <- file.path(root,"AC_weights",basename(chartr("\\","/",wd)))
  }
  manifest_file <- file.path(wd,"manifest.rds")
  if (!file.exists(manifest_file))
    stop("Matching weights not found. Set checkpoint_directory to the saved set containing manifest.rds.")
  manifest <- readRDS(manifest_file)
  cfg <- manifest$config
  if (!identical(cfg$input_md5,unname(tools::md5sum(csv))) ||
      cfg$rows!=nrow(p) || cfg$folds!=5L || length(manifest$plans)!=cfg$folds ||
      !length(cfg$seeds) || anyDuplicated(cfg$seeds) || any(p$n_seeds!=length(cfg$seeds)))
    stop("Prepared CSV, fold count or seeds do not match this run.")
  raw <- read.csv(csv,check.names=FALSE,stringsAsFactors=FALSE,colClasses=c(id="character"))
  if (!"row_id" %in% names(raw)) raw$row_id <- seq_len(nrow(raw))
  for (v in unique(c("row_id","target_wave","target_residual","lgcm_pred",cfg$body,cfg$extra)))
    raw[[v]] <- as.numeric(raw[[v]])
  raw <- raw[complete.cases(raw[c("id","target_residual","lgcm_pred","target_wave","target_age")]),,drop=FALSE]
  stopifnot(nrow(raw)==nrow(p),!anyDuplicated(raw$row_id),
            all(raw$row_id==p$row_id), all(raw$id==p$id),
            all(raw$target_age==p$target_age), all(raw$target_wave==p$target_wave),
            all(abs(raw$target_residual-p$obs_target_residual)<1e-7))
  # These codes are on the prepared input scale, BEFORE fold scaling.
  # Sadness and depressive symptoms were reversed in Stata. Zero is the
  # adverse category for both. The binary respect measure changes across
  # waves (school prejudice vs. experiences of disrespect).
  current <- c(ses_inc=1,ses_ed=0,sa_sad=0,sa_dep=0,sa_happy=0,
               sa_opt=0,sa_respect=0,sa_hlth=5)
  jobs <- c(ses_dem_ft=0,ses_dem_high=0,ses_cog_ft=0,ses_cog_high=0,
            ses_ctl_ft=0,ses_ctl_high=0)
  values <- c(unlist(lapply(names(current),function(v)
    setNames(rep(unname(current[v]),4L),paste0(v,c("","_lag2","_lag3","_cum_mean")))),
    use.names=TRUE),ses_ed_highest=0,jobs)
  origin <- c("black","hispanic","others","pinc","fed")
  spec <- read.csv(file.path(run_dir,"bmi_AC_oof_features.csv"),stringsAsFactors=FALSE)
  stopifnot(identical(spec$feature,cfg$features),length(values)==39L,
            !anyDuplicated(names(values)),all(names(values) %in% cfg$extra),
            setequal(names(values),spec$feature[spec$standardize_if_available]),
            !length(intersect(names(values),c(origin,cfg$body))),
            all(origin %in% cfg$extra))
  # C fixed only. This is the modal observed pair among non-Hispanic White
  # high-SES respondents in the prepared Add Health sample. Keep the same
  # raw reference in all folds and age groups. Do not reuse the old donor.
  origin_ref <- c(black=0, hispanic=0, others=0, pinc=11, fed=5)
  stopifnot(identical(names(origin_ref),origin))
  thresholds <- c(pinc=median(raw$pinc,na.rm=TRUE),fed=median(raw$fed,na.rm=TRUE))
  if (!isTRUE(all(origin_ref[names(thresholds)]>thresholds)))
    stop("Both parental inputs in the Figure 3 reference must exceed the pooled medians.")
  matches_ref <- complete.cases(raw[origin]) &
    rowSums(sweep(as.matrix(raw[origin]),2L,origin_ref,"=="),na.rm=TRUE)==length(origin)
  if (!any(matches_ref)) stop("The requested NH White, high-SES origin profile is absent from this input.")
  all_ref <- c(values,origin_ref)
  n_avail <- vapply(names(all_ref),function(v) sum(is.finite(raw[[v]])),numeric(1))
  n_same <- vapply(names(all_ref),function(v) sum(raw[[v]]==all_ref[v],na.rm=TRUE),numeric(1))
  if (any(n_same==0)) stop("Reference category absent from original data for ",
                            paste(names(all_ref)[n_same==0],collapse=", "))
  audit <- data.frame(variable=names(all_ref),reference_value=unname(all_ref),
       in_C_standardized=names(all_ref) %in% names(values),in_C_fixed=TRUE,
       available_only=names(all_ref) %in% names(values),available_rows=n_avail,exact_matches=n_same)
  support <- function(vars,label) {
    x <- as.matrix(raw[,vars,drop=FALSE])
    ok <- rowSums(is.finite(x))==ncol(x)
    same <- rowSums(sweep(x,2L,values[vars],"=="),na.rm=TRUE)==ncol(x)
    data.frame(block=label,n_complete=sum(ok),n_matching=sum(ok & same))
  }
  counts <- bind_rows(support(names(current),"Current values excluding occupation"),
                     support(names(jobs),"Occupational indicators"),
                     support(c(names(current),names(jobs)),"Current values including occupation"),
                     support(names(values),"All available history fields required (39)"))
  encode <- function(x,sc) {
    z <- as.matrix(x[,sc$vars,drop=FALSE])
    for (j in seq_along(sc$vars)) {
      z[is.na(z[,j]),j] <- sc$fill[j]
      z[,j] <- (z[,j]-sc$mu[j])/sc$sd[j]
    }
    z[!is.finite(z)] <- 0
    z
  }
  forward <- function(cp,X,heads) {
    w <- cp$weights
    dense <- function(z,name) {
      W <- w[[paste0(name,".weight")]]
      b <- as.numeric(w[[paste0(name,".bias")]])
      stopifnot(is.matrix(W),nrow(W)==length(b),ncol(W)==ncol(z))
      pmax(sweep(tcrossprod(z,W),2L,b,"+"),0)
    }
    h <- dense(dense(X,"b1"),"b2")
    hn <- grep("^heads[.][0-9]+[.]weight$",names(w),value=TRUE)
    idx <- as.integer(sub("^heads[.]([0-9]+)[.]weight$","\\1",hn))
    if (length(hn)!=cfg$n_heads || anyDuplicated(idx) ||
        !(setequal(idx,seq_len(cfg$n_heads)) || setequal(idx,seq_len(cfg$n_heads)-1L)))
      stop("Unrecognized age-head names in the saved C network.")
    hn <- hn[order(idx)]
    result <- numeric(nrow(h))
    for (j in seq_along(hn)) {
      take <- which(heads==j)
      if (!length(take)) next
      W <- w[[hn[j]]]
      b <- as.numeric(w[[sub("weight$","bias",hn[j])]])
      stopifnot(length(b)==1L,length(W)==ncol(h))
      result[take] <- drop(h[take,,drop=FALSE] %*% as.numeric(W))+b
    }
    stopifnot(all(is.finite(result)))
    result
  }
  predictions <- matrix(NA_real_,nrow(p),2L)
  seen <- integer(nrow(p))
  validation <- vector("list",cfg$folds)
  for (k in seq_len(cfg$folds)) {
    plan <- manifest$plans[[k]]
    test <- plan$test
    n <- length(test)
    heads <- plan$age$layer[test]
    stopifnot(n>0,!anyDuplicated(test),setequal(test,which(p$oof_fold==k)),
              all(heads %in% seq_len(cfg$n_heads)),identical(plan$body$vars,cfg$body),
              identical(plan$social$vars,cfg$extra),!any(raw$id[test] %in% raw$id[c(plan$tr,plan$va)]))
    seen[test] <- seen[test]+1L
    x <- raw[test,,drop=FALSE]
    wave <- matrix(0,n,length(cfg$waves),dimnames=list(NULL,paste0("wave_",cfg$waves)))
    wave[cbind(seq_len(n),match(x$target_wave,cfg$waves))] <- 1
    obs <- cbind(encode(x,plan$body),encode(x,plan$social),wave)
    stopifnot(identical(colnames(obs),cfg$features),all(rowSums(wave)==1L))
    # Keep originally unavailable measurements at their imputed encodings.
    vals <- names(values)
    eligible <- is.finite(as.matrix(x[,vals,drop=FALSE]))
    coded <- function(v) {
      j <- match(names(v),plan$social$vars)
      z <- (unname(v)-plan$social$mu[j])/plan$social$sd[j]
      stopifnot(all(is.finite(z)))
      matrix(rep(z,each=n),nrow=n,dimnames=list(NULL,names(v)))
    }
    block <- obs[,vals,drop=FALSE]
    refvals <- coded(values)
    block[eligible] <- refvals[eligible]
    std <- obs
    std[,vals] <- block
    fixed <- std
    fixed[,origin] <- coded(origin_ref)
    keep <- setdiff(cfg$features,vals)
    both <- setdiff(cfg$features,origin)
    stopifnot(all(std[,keep]==obs[,keep]),all(std[,both]==fixed[,both]),
              all(std[,vals][!eligible]==obs[,vals][!eligible]),
              all(std[,vals][eligible]==refvals[eligible]),all(fixed[,origin]==coded(origin_ref)))
    design <- rbind(obs,std,fixed)
    probe <- unique(as.integer(round(seq(1,n,length.out=min(16L,n)))))
    total <- matrix(0,n,3L)
    max_probe <- 0
    for (seed in cfg$seeds) {
      path <- file.path(wd,sprintf("fold%02d_seed%02d_C.rds",k,seed))
      if (!file.exists(path)) stop("Missing saved C checkpoint: ",path)
      cp <- readRDS(path)
      stopifnot(identical(cp$set_id,manifest$set_id),identical(cp$model,"C"),cp$fold==k,
                cp$seed==seed,identical(cp$features,colnames(obs)))
      y <- matrix(forward(cp,design,rep(heads,3L)),nrow=n,ncol=3L)
      if (length(cp$probe)!=length(probe) ||
          !isTRUE(all(abs(y[probe,1]-cp$probe)<=1e-4*(1+abs(cp$probe)))))
        stop("C checkpoint probe failed: ",basename(path))
      max_probe <- max(max_probe,abs(y[probe,1]-cp$probe))
      total <- total+y
    }
    mean_y <- total/length(cfg$seeds)
    error <- abs(mean_y[,1]-p$C_observed[test])
    if (!isTRUE(all(error<=1e-4*(1+abs(p$C_observed[test])))))
      stop("Observed C predictions differ from the source run in fold ",k,". Check weights.")
    # Anchor to saved float32 observed scores. Differences are evaluated in
    # one precision so unchanged inputs produce exact zeros.
    predictions[test,1L] <- p$C_observed[test]+(mean_y[,2L]-mean_y[,1L])
    predictions[test,2L] <- predictions[test,1L]+(mean_y[,3L]-mean_y[,2L])
    validation[[k]] <- data.frame(fold=k,rows=n,seeds=length(cfg$seeds),
        max_abs_probe_error=max_probe,max_abs_observed_error=max(error),
        available_cells=sum(eligible),missing_cells_preserved=sum(!eligible),
        wave_and_timing_preserved=TRUE,body_history_preserved=TRUE)
    message("Verified and projected Model C for fold ",k," of ",cfg$folds)
  }
  stopifnot(all(seen==1L),all(is.finite(predictions)))
  p$C_standardized <- predictions[,1L]
  p$C_fixed <- predictions[,2L]
  p$observed_minus_standardized <- p$C_observed-p$C_standardized
  # Figures 2 and 3 share the adverse profile with each person's own social origins.
  p$fixed_minus_standardized <- p$C_fixed-p$C_standardized
  # At identical origins, both C projections must give the same prediction.
  stopifnot(all(abs(p$fixed_minus_standardized[matches_ref])<1e-8))
  p$observed_minus_fixed <- p$C_observed-p$C_fixed
  p$standardized_minus_A <- p$C_standardized-p$A
  p$fixed_minus_A <- p$C_fixed-p$A
  stopifnot(all(abs(p$observed_minus_standardized-p$fixed_minus_standardized-p$observed_minus_fixed)<1e-8))
  save_table(audit,"Adverse_reference.csv")
  save_table(counts,"Adverse_joint_support.csv")
  save_table(bind_rows(validation),"Adverse_projection_checks.csv")
  writeLines(c("Extreme adverse scenario, common across ages and groups.",
    paste("Saved Model C set",manifest$set_id),paste("Input MD5",cfg$input_md5),
    "Income = 1, education and highest education = 0, all six occupation indicators = 0.",
    "Self-rated health = 5. Sadness, depression, happiness, optimism and respect = 0.",
    "Current, lagged and cumulative values are replaced only where available.",
    "The occupational zero category includes some records coded zero for unavailable information.",
    "Observed C and the initial model are unchanged. The observed-input history-by-race diagnostic is unchanged.",
    "Figure 2 subtracts adverse circumstances from observed circumstances with original origins retained.",
    "Figure 3 = C fixed minus C standardized. Both use the same adverse circumstances. C fixed assigns non-Hispanic White, high-SES origins.",
    "Both figures subtract C standardized. Positive values indicate higher predicted residual BMI relative to this shared baseline.",
    paste("Pooled parental income and education medians:",thresholds[1],thresholds[2]),
    paste("Exact origin profile matches:",sum(matches_ref),"person-waves from",length(unique(raw$id[matches_ref])),"respondents."),
    "Only the exact five-value match is guaranteed a zero contrast. Panels retain the original groups.",
    paste("Social-origin references:",paste(names(origin_ref),origin_ref,sep="=",collapse=", ")),
    "Joint matches for current values including occupation:",
    paste(counts$n_matching[3],"of",counts$n_complete[3],"complete person-waves."),
    "Interpret unsupported combinations as extrapolations. Neither contrast estimates a causal effect."),
    file.path(out_dir,"Adverse_scenario.txt"))
  if (counts$n_matching[3]==0L) message("The combined adverse setting is an extrapolation. See Adverse_joint_support.csv.")
  p
}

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
get_group_levels <- function(grouping = c("SES", "Race")) {
  grouping <- match.arg(grouping)
  if (grouping == "SES") {
    c("Low SES", "Middle SES", "High SES")
  } else {
    c("NH White", "NH Black", "Hispanic", "Other race/ethnicity")
  }
}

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
      prior_bmi = wide$body_n_bmi_obs[keep] > 0,
      no_wave_support = wide$n_train_at_observed_wave[keep] == 0,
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
      n_with_prior_bmi = sum(prior_bmi, na.rm = TRUE),
      n_no_wave_support = sum(no_wave_support),
      mean_value = mean(value), sd_value = sd(value), mean_abs = mean(abs(value)),
      pct_positive = 100 * mean(value > 0), pct_negative = 100 * mean(value < 0),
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

# Summaries are calculated after averaging SIGNED contrasts across seeds.
# Each race contrast is computed on every eligible person's input profile,
# including people in both reference and comparison groups.
report_history_race <- function(wide, age_levels) {
  path <- file.path(run_dir, "bmi_AC_oof_history_race.rds")
  if (!file.exists(path)) stop("Missing diagnostic in this run: ", basename(path))
  z <- readRDS(path)
  if (!identical(z$pooled_md5, unname(tools::md5sum(file.path(run_dir, prediction_name))))) {
    stop("The history-race diagnostic and pooled predictions are from different runs.")
  }
  d <- z$data
  stopifnot(nrow(d) == nrow(wide), !anyDuplicated(d$row_id),
            all(d$row_id == wide$row_id), all(d$oof_fold == wide$oof_fold))
  groups <- get_group_levels("Race")
  strata <- data.frame(id = wide$id, sex = wide$sex_label,
                       actual_group = wide$race_group, age_bin = wide$age5_label)
  ok <- d$ni_status == "eligible"
  known <- complete.cases(wide[c("black","hispanic","others")]) &
           strata$actual_group %in% groups & strata$sex %in% sex_values
  coverage <- strata %>%
    mutate(status = ifelse(!known, "incomplete_group_or_sex", d$ni_status)) %>%
    group_by(sex, actual_group, age_bin, status) %>%
    summarise(n_rows = n(), n_ids = n_distinct(id), .groups = "drop")
  save_table(coverage, "history_race_coverage.csv")
  if (!any(ok & known)) {
    warning("No eligible history-race profiles. See history_race_coverage.csv.")
    return(invisible(NULL))
  }
  # Columns are differences relative to NH White. The zero in column 1
  # encodes that basis only, never a zero assigned to NH White respondents.
  D <- cbind(0, d$I_black, d$I_hispanic, d$I_others)
  N <- as.matrix(d[c("train_white","train_black","train_hispanic","train_others")])
  stopifnot(all(is.finite(D[ok, , drop = FALSE])), all(N >= 0))
  pairs <- combn(1:4, 2L, simplify = FALSE)
  pieces <- lapply(pairs, function(pair) {
    r <- pair[2L]
    b <- pair[1L]
    # Exclude unsupported comparisons from this diagnostic only. Positive
    # category counts are a limited overlap check, not evidence of full support.
    keep <- ok & known & N[,r] > 0 & N[,b] > 0
    if (!any(keep)) return(NULL)
    q <- strata[keep, , drop = FALSE]
    q$contrast <- paste(groups[r], "minus", groups[b])
    q$value <- D[keep,r] - D[keep,b]
    q$n_min <- pmin(N[keep,r], N[keep,b])
    q
  })
  raw <- bind_rows(pieces)
  overlap <- bind_rows(lapply(pairs, function(pair) {
    j <- which(ok & known)
    q <- strata[j, , drop = FALSE]
    q$contrast <- paste(groups[pair[2L]], "minus", groups[pair[1L]])
    q$supported <- N[j,pair[1L]] > 0 & N[j,pair[2L]] > 0
    q
  })) %>% group_by(contrast, sex, actual_group, age_bin) %>%
    summarise(n_eligible = n(), n_used = sum(supported), n_excluded = sum(!supported),
              .groups = "drop")
  save_table(overlap, "history_race_overlap.csv")
  if (!nrow(raw)) {
    warning("No history-race pairs with training support. See history_race_overlap.csv.")
    return(invisible(NULL))
  }
  stats <- raw %>% group_by(contrast, sex, actual_group, age_bin) %>%
    summarise(n_rows = n(), n_ids = n_distinct(id), min_training_count = min(n_min),
              median_I = median(value), iqr_I = IQR(value), mean_abs_I = mean(abs(value)),
              .groups = "drop") %>%
    mutate(low_support = n_rows < recommended_rows_per_age_bin |
                         n_ids < recommended_ids_per_age_bin)
  stopifnot(sum(stats$n_rows) == sum(overlap$n_used))
  save_table(stats, "history_race_metrics.csv")
  writeLines(c(
    "Model C body-history by race/ethnicity nonadditivity, in BMI units.",
    "I = (first category minus second at own history) - (same contrast at reference history).",
    "Age, sex, wave, SES, attainment and socio-affective inputs are identical across the four scores.",
    "Reference uses one observed history nearest the training medians in encoded history space,",
    "matched on completed age, sex and wave within the outer training fold.",
    "Requires earlier measured or reported BMI and a matched reference. Main analyses are unchanged.",
    "Actual group identifies the respondents being summarized. Contrast identifies model inputs varied.",
    "Pairwise summaries require both categories among training histories in the matching cell.",
    "See coverage and overlap tables for exclusions. Sample sizes can differ across contrasts.",
    "Signed contrasts are averaged across seeds before computing the three statistics.",
    "A nonzero contrast describes nonadditivity of predictions at these inputs, not a causal effect.",
    "Zero does not establish global additivity. Higher-order interactions can contribute.",
    "Open symbols mark cells with fewer than 30 rows or 15 respondents."
  ), file.path(out_dir, "history_race_notes.txt"))
  stopifnot(nrow(stats) > 0L, all(is.finite(stats$mean_abs_I)))
  # Each supported comparison is one PDF page and one separate image per format.
  metrics <- c("median_I", "iqr_I", "mean_abs_I")
  titles <- c("Median", "Interquartile range", "Mean absolute contrast")
  cols <- c("#1D476B", "#AD4224", "#007462", "#754691")
  contrasts <- vapply(pairs, function(pair) paste(groups[pair[2L]], "minus", groups[pair[1L]]),
                      character(1))
  contrasts <- contrasts[contrasts %in% stats$contrast]
  ages <- seq_along(age_levels)
  draw_contrast <- function(name) {
    graphics::par(mfrow = c(3,2), oma = c(2.2,1,2.6,0.8), mar = c(2.7,5.9,2,0.6),
                  mgp = c(4.55,0.8,0), las = 1, cex = 0.88)
    for (k in seq_along(metrics)) {
      v <- metrics[k]
      lim <- max(0.001, max(abs(stats[[v]]))) * 1.08
      for (sx in sex_values) {
        part <- stats[stats$contrast == name & stats$sex == sx, , drop = FALSE]
        graphics::plot(ages, rep(0, length(ages)), type = "n", xaxt = "n", xlab = "",
                       ylab = "BMI units", ylim = c(if (k == 1L) -lim else 0, lim),
                       main = paste(sx, titles[k], sep = "   /   "))
        graphics::axis(1, at = ages, labels = age_levels)
        graphics::abline(h = 0, lty = 2, col = "grey65")
        if (!nrow(part)) graphics::text(mean(ages), lim/2, "No supported observations")
        for (g in seq_along(groups)) {
          q <- part[part$actual_group == groups[g], , drop = FALSE]
          if (!nrow(q)) next
          idx <- match(age_levels, as.character(q$age_bin))
          y <- q[[v]][idx]
          graphics::lines(ages, y, col = cols[g], lwd = 1.7, lty = g)
          graphics::points(ages, y, col = cols[g], pch = ifelse(q$low_support[idx], 1, 16))
        }
      }
    }
    for (g in seq_along(groups)) {
      graphics::mtext(groups[g], side = 3, outer = TRUE, line = 0.8,
                      at = (g - 0.5)/4, col = cols[g], font = 2, cex = 0.9)
    }
    graphics::mtext("Age in years", side = 1, outer = TRUE, line = 0.5, cex = 0.85)
  }
  if (write_pdf) render("history_race", 11, 9, function() {
    for (name in contrasts) draw_contrast(name)
  }, pointsize = 12)
  for (i in seq_along(contrasts)) {
    name <- contrasts[i]
    stem <- sprintf("history_race_%02d_%s", i, gsub("[^A-Za-z0-9]+", "_", name))
    render_images(stem, 11, 9, function() draw_contrast(name), pointsize = 12)
    cat("\nHistory by race/ethnicity, page ", i, ": ", name,
        "\nColors indicate actual respondent groups. Open circles indicate low support.\n",
        sep = "", file = caption_file, append = TRUE)
  }
  invisible(stats)
}


# Equal person-wave weighting. Compute SES medians before exclusions.
p <- project_adverse(p)
wide_all <- p %>% add_sex_groups() %>% add_race_groups() %>% add_ses_groups() %>%
  add_age_bins(age_column="target_age",width=age_bin_width)
wide <- wide_all %>% filter(sex_label %in% sex_values, !is.na(age5_label))
if (!nrow(wide)) stop("No usable age and sex groups.")
age_levels <- levels(wide$age5_label)
if(length(age_levels)<2L) stop("Need at least two age groups for Table 2.")
races <- get_group_levels("Race")
classes <- get_group_levels("SES")
groups <- c(races,classes)
series <- c("obs_target_residual","A","observed_minus_standardized","fixed_minus_standardized")
if (include_supplement) series <- c(series,"C_observed","C_standardized","C_fixed","observed_minus_A")
rows <- setNames(lapply(series,function(v) prediction_rows(wide,v,"ses_group")),series)
profiles <- lapply(rows, summarize_predictions)
kcols <- c("grouping","sex","group_value","age_bin","n_rows","n_ids")
for (z in profiles) stopifnot(identical(z[kcols],profiles$A[kcols]))
save_table(profiles$observed_minus_standardized,"Figure_2_observed_minus_standardized.csv")
save_table(profiles$fixed_minus_standardized,"Figure_3_fixed_minus_standardized.csv")
levels_table <- as.data.frame(profiles$A[c(kcols,"n_with_prior_bmi","support")])
for (column in c("p25","median","p75","iqr")) {
  levels_table[[paste0("observed_",column)]] <- profiles$obs_target_residual[[column]]
  levels_table[[paste0("A_",column)]] <- profiles$A[[column]]
}
order_cells <- function(z) order(match(z$sex,sex_values),match(z$group_value,groups),as.integer(z$age_bin))
save_table(levels_table[order_cells(levels_table),],"Table_2_age_levels.csv")

# Vector graphics in page coordinates measured in inches. Identical layouts for Figures 1-3.
ink <- "#162F41"
muted <- "#445D6A"
grid_col <- "#D9E3E7"
blue <- "#195981"
bluefill <- "#D7EAF4"
rust <- "#9A4126"
rustfill <- "#F6E0D4"
teal <- "#106C68"
small_note <- "Open circles indicate fewer than 30 observations or 15 respondents."
page <- function(w,h) {
  par(mar=rep(0,4),oma=rep(0,4),xaxs="i",yaxs="i",family="sans",
      fg=ink, col=ink, lend="round", xpd=NA, cex=1)
  plot.new()
  plot.window(c(0,w),c(0,h))
}
txt <- function(x,y,label,size=10,col=ink,bold=FALSE,align=0) {
  n <- max(length(x),length(y),length(label))
  text(rep_len(x,n),rep_len(y,n),labels=label,adj=c(align,0.5),cex=size/10,
       col=col,font=if(bold) 2 else 1)
}
# One graphics device at a time. The tables continue to use PDF only.
render <- function(name,w,h,draw,format="pdf",pointsize=10) {
  directory <- if (format=="pdf") out_dir else image_dir
  path <- file.path(directory, paste0(name, ".", format))
  # Escape literal percent signs for R graphics-device filename formatting.
  device_path <- gsub("%", "%%", path, fixed=TRUE)
  switch(format,
    pdf=grDevices::pdf(device_path, width=w, height=h, pointsize=pointsize,
                      family="Helvetica", useDingbats=FALSE, onefile=TRUE, bg="white"),
    png=grDevices::png(device_path, width=w, height=h, units="in", res=image_dpi,
                      bg="white", pointsize=pointsize),
    jpg=grDevices::jpeg(device_path, width=w, height=h, units="in", res=image_dpi,
                        quality=100, bg="white", pointsize=pointsize),
    stop("Unknown image format: ", format))
  device <- grDevices::dev.cur()
  tryCatch(draw(), finally=grDevices::dev.off(device))
  if (!file.exists(path) || !isTRUE(file.size(path)>0)) stop("Failed to write ", path)
  invisible(path)
}
render_images <- function(name,w,h,draw,pointsize=10) {
  for (format in image_formats) render(name,w,h,draw,format,pointsize)
  invisible(NULL)
}
fig <- function(key,number,title,subtitle,stem,difference=FALSE,colour=blue,fill=bluefill,
                overlay=FALSE) {
  z <- profiles[[key]]
  # kcols were checked for identical ordering across targets above.
  if (overlay) {
    stopifnot(!difference, key=="obs_target_residual",
              identical(z[kcols],profiles$A[kcols]))
    for (nm in c("median","p25","p75","support"))
      z[[paste0("A_",nm)]] <- profiles$A[[nm]]
  }
  scale_y <- bmi_axis(difference, key)
  ticks <- scale_y$major
  cap_note <- scale_y$note
  w <- 11.5
  h <- 14.95
  draw <- function() {
    page(w,h)
    model_col <- "#AB4318"
    whisker <- function(x,lo,hi) {
      segments(x,lo,x,hi,col="#C46D40",lwd=1.1)
      for (v in list(lo,hi))
        segments(x-.042,v,x+.042,v,col="#C46D40",lwd=1.3)
    }
    # Center the entire legend using text widths measured on the output device.
    entries <- if (overlay) c("Observed median and interquartile range",
                              "Neural-network-predicted median and interquartile range") else
                              c("Median", "Interquartile range")
    text_width <- strwidth(entries, units="user", cex=1.08)
    key_width <- .54
    pad <- .13
    spacing <- .55
    left_key <- (w - sum(text_width) - 2*(key_width+pad) - spacing)/2
    xkey <- c(left_key, left_key + key_width + pad + text_width[1] + spacing)
    y <- h-.27
    for (i in 1:2) {
      a <- xkey[i]
      b <- a+key_width
      mid <- (a+b)/2
      if (overlay && i==2L) {
        segments(a,y,b,y,col=model_col,lwd=1.9,lty="43")
        whisker(mid,y-.097,y+.097)
        points(mid,y,pch=23,bg=model_col,col=model_col,cex=1.05)
      } else {
        if (overlay || i==2L) rect(a,y-.097,b,y+.097,col=fill,border=NA)
        if (overlay || i==1L) {
          segments(a,y,b,y,col=colour,lwd=if(overlay) 1.9 else 1.6)
          points(mid,y,pch=21,bg=colour,col=colour,cex=.86)
        } else segments(mid,y-.097,mid,y+.097,col=colour,lwd=.65)
      }
      txt(b+pad,y,entries[i],10.8,ink)
    }
    block <- function(names_in_block,top,tag) {
      txt(.45,top,tag,11,ink,TRUE)
      left <- .95
      span <- w-left-.4
      gap <- .24
      width <- (span-gap*(length(names_in_block)-1))/length(names_in_block)
      for (r in 1:2) {
        yt <- top-.54-(r-1)*3.13
        yb <- yt-2.66
        sy <- function(v) yb+(scale_y$cap(v)-min(ticks))/diff(range(ticks))*(yt-yb)
        txt(.42,yt+.15,c("Men","Women")[r],9.3,muted,TRUE)
        for (j in seq_along(names_in_block)) {
          group <- names_in_block[j]
          x0 <- left+(j-1)*(width+gap)
          x1 <- x0+width
          x <- seq(x0+.115,x1-.115,length.out=length(age_levels))
          g <- z[z$sex==sex_values[r] & z$group_value==group,,drop=FALSE]
          g <- g[match(age_levels,as.character(g$age_bin)),,drop=FALSE]
          if (r==1L) txt((x0+x1)/2,yt+.17,group,10.5,ink,TRUE,.5)
          segments(x0,sy(ticks),x1,sy(ticks),col="#DFE7EC",lwd=.55)
          segments(x0,sy(ticks),x0+.047,sy(ticks),col="#8395A2",lwd=.68)
          if(j==1L) txt(x0-.060,sy(ticks),scale_y$labels,if(length(ticks)>21L) 7 else 8,muted,FALSE,1)
          valid <- which(is.finite(g$median))
          if(length(valid)) {
            for(idx in split(valid,cumsum(c(TRUE,diff(valid)>1)))) {
              if(length(idx)>1L) polygon(c(x[idx],rev(x[idx])),
                  c(sy(g$p25[idx]),rev(sy(g$p75[idx]))),col=fill,border=NA)
            }
            if (!overlay) segments(x[valid],sy(g$p25[valid]),x[valid],sy(g$p75[valid]),col=colour,lwd=.65)
          }
          segments(x0,sy(0),x1,sy(0),col="#647984",lty=2,lwd=.9)
          if(length(valid)) {
            if (overlay) {
              a <- which(is.finite(g$A_median))
              stopifnot(identical(a,valid))
              whisker(x[a],sy(g$A_p25[a]),sy(g$A_p75[a]))
            }
            lines(x,sy(g$median),lwd=if (overlay) 1.9 else 1.6,col=colour)
            if (overlay) lines(x,sy(g$A_median),col=model_col,lty="43",lwd=1.9)
            points(x[valid],sy(g$median[valid]),pch=21,cex=.86,lwd=1,col=colour,
                   bg=ifelse(g$support[valid]=="ADEQUATE",colour,"white"))
            if (overlay) points(x[a],sy(g$A_median[a]),pch=23,cex=1.05,
                                col=model_col,lwd=1.2,
                                bg=ifelse(g$A_support[a]=="ADEQUATE",model_col,"white"))
          } else txt((x0+x1)/2,sy(0)+.12,"No data",8,muted,FALSE,.5)
          if (r==2L) txt(x,yb-.17,age_levels,if(length(x)<=6) 8.1 else 7,muted,FALSE,.5)
        }
      }
    }
    block(races,h-.70,"A    Race and ethnicity")
    block(classes,h-7.79,"B    Childhood socioeconomic status")
    txt(w/2,.23,"Age in years",10,ink,TRUE,.5)
  }
  if (write_pdf) render(stem,w,h,draw)
  render_images(stem,w,h,draw)
  support_note <- if (overlay) sub("circles","symbols",small_note) else small_note
  cat("\nFigure ", number, ". ", title, "\n", subtitle, "\n",
      if (overlay) "Shading and whiskers span the 25th to 75th percentiles." else
                  "Line and points show the median. Shading spans the 25th to 75th percentiles.",
      "\n", cap_note, " ", support_note, " NH = non-Hispanic.\n",
      sep="",file=caption_file,append=TRUE)
}
fig("obs_target_residual","1","Observed and predicted residual BMI by age",
    "The initial model uses age, sex and prior BMI history. Predictions are out of fold by respondent.",
    "Figure_1_observed_vs_A",overlay=TRUE)
fig("observed_minus_standardized","2","Predicted residual BMI under observed and adverse circumstances",
    "Observed minus adverse circumstances in the augmented model. Each respondent retains their social origins.",
    "Figure_2_observed_minus_standardized",TRUE,rust,rustfill)
fig("fixed_minus_standardized","3","Predicted differences by social origins under adverse circumstances",
    "Non-Hispanic White, high-SES origins minus individual origins. Both projections use the same adverse circumstances.",
    "Figure_3_fixed_minus_standardized",TRUE,rust,rustfill)
if(include_supplement) {
  fig("C_observed","S1","Residual BMI predicted with observed inputs",
      "The augmented model uses observed inputs after training-fold preprocessing.",
      "Figure_S1_C_observed")
  fig("C_standardized","S2","Predicted residual BMI under adverse circumstances",
      "The augmented model retains social origins, age, sex, BMI history, wave and measurement timing.",
      "Figure_S2_C_standardized")
  fig("C_fixed","S3","Adverse circumstances and NH White, high-SES origins",
      "Age, sex, BMI history, wave and measurement timing remain individualized. Groups use original labels.",
      "Figure_S3_C_fixed")
  fig("observed_minus_A","S4","Difference between the augmented and initial models",
      "Augmented model with observed inputs minus the initial model for each person-wave.",
      "Figure_S4_C_minus_A",TRUE,rust,rustfill)
  fig("obs_target_residual","S5","Observed residual BMI by age",
      "Observed BMI minus the group-conditioned expectation from the latent growth curve model.",
      "Figure_S5_observed_residuals")
  fig("A","S6","Residual BMI predicted from bodily history",
      "The initial model uses age, sex and prior BMI history. Predictions are out of fold by respondent.",
      "Figure_S6_model_A")
}

# Table of predictive performance, kept separate from the three figures.
fmt <- function(x,d=2L) ifelse(is.finite(x),formatC(round(x,d)+0,format="f",digits=d),"--")
render("Predictive_performance",11,5.5,function(){
  page(11,5.5)
  txt(.45,5.1,"Out-of-fold predictive performance",17,ink,TRUE)
  txt(.45,4.73,"Observed LGCM residuals are the target. Both networks use the same held-out respondents.",10,muted)
  colx <- c(.45,1.8,2.72,3.74,4.60,5.58,6.44,7.36,8.22,9.19,10.45)
  titles <- c("Sample","Rows","People","RMSE A","RMSE C","MAE A","MAE C","R2 A","R2 C","R2 gain","MSE drop")
  for(j in seq_along(titles)) txt(colx[j],4.17,titles[j],9.6,ink,TRUE,as.numeric(j>1))
  segments(.45,3.95,10.55,3.95,col=ink)
  for(i in seq_len(nrow(accuracy))) {
    q <- accuracy[i,]
    y <- 3.71-(i-1)*.415
    if(i==1) rect(.4,y-.19,10.6,y+.19,col=bluefill,border=NA)
    vals <- c(if(i==1) "Pooled" else paste("Fold",i-1L),q$n_rows,q$n_ids,
              fmt(c(q$rmse_A,q$rmse_C,q$mae_A,q$mae_C),3L),
              fmt(c(q$R2_A,q$R2_C,q$R2_change,q$mse_reduction_A_to_C),4L))
    for(j in seq_along(vals)) txt(colx[j],y,vals[j],10,ink,i==1,as.numeric(j>1))
  }
  segments(.45,1.34,10.55,1.34,col=grid_col)
  txt(.45,1.02,"R2 gain is C minus A. MSE drop is A minus C. Positive values indicate improvement for C.",9.4,muted)
  txt(.45,.73,"RMSE and MAE are in BMI units. R2 uses the mean of the evaluated sample. Pooled scores use all person-waves.",9.4,muted)
  txt(.45,.44,"C uses observed inputs. The LGCM targets were computed before neural cross-fitting.",9.4,muted)
})
# The manuscript table keeps the first age level and successive changes.
# Align both series on the same respondent order, groups, and bootstrap seeds.
stopifnot(identical(rows$A[c("id","age_bin","sex","group_value")],
                    rows$obs_target_residual[c("id","age_bin","sex","group_value")]))
table_part <- function(key) {
  message("Table 2: ",key,", ",B_draws," respondent bootstrap draws per group.")
  ch <- as.data.frame(make_adjacent_age_table(rows[[key]], profiles[[key]],
                                             age_levels, B_draws, bootstrap_seed))
  idcols <- c("grouping","sex","group_value")
  first <- ch[ch$earlier_age_bin==age_levels[1L],,drop=FALSE]
  base <- data.frame(first[idcols],row_type="Initial level",
                     age=as.character(first$earlier_age_bin),
                     median=first$earlier_median,median_lo=first$earlier_median_ci_lower,
                     median_hi=first$earlier_median_ci_upper,iqr=first$earlier_iqr,
                     iqr_lo=first$earlier_iqr_ci_lower,iqr_hi=first$earlier_iqr_ci_upper,
                     median_status=first$earlier_ci_status,iqr_status=first$earlier_ci_status,
                     draws=first$earlier_bootstrap_draws,stringsAsFactors=FALSE)
  changes <- data.frame(ch[idcols],row_type="Change",
                     age=paste(ch$earlier_age_bin,"to",ch$later_age_bin),
                     median=ch$median_change,median_lo=ch$median_ci_lower,
                     median_hi=ch$median_ci_upper,iqr=ch$iqr_change,
                     iqr_lo=ch$iqr_ci_lower,iqr_hi=ch$iqr_ci_upper,
                     median_status=ch$median_status,iqr_status=ch$iqr_status,
                     draws=ch$group_bootstrap_draws,stringsAsFactors=FALSE)
  combined <- rbind(base,changes)
  age_order <- c(age_levels[1],paste(head(age_levels,-1),"to",tail(age_levels,-1)))
  combined <- combined[order(match(combined$sex,sex_values),match(combined$group_value,groups),
                             match(combined$age,age_order)),,drop=FALSE]
  rownames(combined) <- NULL
  combined
}
obs2 <- table_part("obs_target_residual")
a2 <- table_part("A")
key2 <- c("grouping","sex","group_value","row_type","age")
stopifnot(identical(obs2[key2],a2[key2]))
prefix_columns <- function(x,prefix) {
  vals <- x[setdiff(names(x),key2)]
  names(vals) <- paste0(prefix,names(vals))
  vals
}
tab2 <- cbind(obs2[key2],prefix_columns(obs2,"observed_"),prefix_columns(a2,"A_"))
save_table(tab2,"Table_2_initial_and_adjacent_changes.csv")
ci <- function(x,y) if(is.finite(x) && is.finite(y)) paste0("(",fmt(x),", ",fmt(y),")") else "--"
print_table_page <- function(sx) {
  h <- max(12.2,3.75+length(groups)*(length(age_levels)+1.23)*.197)
  page(11.7,h)
  txt(.37,h-.32,paste("TABLE 2    /   ",if(sx=="Male") "MEN" else "WOMEN"),10,blue,TRUE)
  txt(.37,h-.68,"Residual BMI by age, race and childhood socioeconomic status",15,ink,TRUE)
  txt(.37,h-.98,"Initial values and changes between consecutive age groups, in BMI units",10,muted)
  txt(4.25,h-1.32,"Observed residual BMI",10.6,blue,TRUE,.5)
  txt(8.99,h-1.32,"Initial model predictions",10.6,teal,TRUE,.5)
  segments(c(1.93,6.67),h-1.46,c(6.57,11.31),h-1.46,col=c(blue,teal),lwd=1.15)
  pos <- c(2.3,3.5,4.65,5.82)
  txt(.39,h-1.62,"Age in years",9.2,ink,TRUE)
  for (offset in c(0,4.74))
    txt(pos+offset,h-1.62,c("Median","95% CI","IQR","95% CI"),9.2,ink,TRUE,.5)
  y <- h-1.88
  unit <- (h-3.22)/(length(groups)*(length(age_levels)+1.32))
  for (g in groups) {
    part <- tab2[tab2$sex==sx & tab2$group_value==g,,drop=FALSE]
    rect(.35,y-.48*unit,11.35,y+.56*unit,col="#E7F0F4",border=NA)
    txt(.44,y,g,9.25,ink,TRUE)
    y <- y-1.12*unit
    if(!nrow(part)) {
      txt(.45,y,"No observations",9,muted)
    } else {
      for (i in seq_len(nrow(part))) {
        q <- part[i,,drop=FALSE]
        yy <- y-(i-1)*unit
        txt(.45,yy,q$age,9,ink,i==1L)
        for (prefix in c("observed_","A_")) {
          x <- pos + if(prefix=="A_") 4.74 else 0
          val <- function(name) q[[paste0(prefix,name)]]
          values <- c(fmt(val("median")),ci(val("median_lo"),val("median_hi")),
                      fmt(val("iqr")),ci(val("iqr_lo"),val("iqr_hi")))
          txt(x,yy,values,8.9,ink,FALSE,.5)
        }
      }
    }
    y <- y-(length(age_levels)+.20)*unit
  }
  segments(.35,1.22,11.35,1.22,col=grid_col)
  txt(.39,1.02,"Each first row reports a level. Later rows show the later age group minus the preceding group. IQR = 75th minus 25th percentile.",8.8,muted)
  txt(.39,.803,paste0("95% CIs use ",B_draws," respondent bootstrap draws. Initial intervals are pointwise. Change intervals are simultaneous across eligible"),8.8,muted)
  txt(.39,.586,"age transitions and both statistics within each group, sex and series. Estimates condition on the fitted models. A dash indicates unavailable data or CI.",8.8,muted)
  txt(.39,.369,"NH = non-Hispanic. SES = childhood socioeconomic status. Each person-wave is equally weighted. Changes compare age groups.",8.8,muted)
}
render("Table_2",11.7,max(12.2,3.75+length(groups)*(length(age_levels)+1.23)*.197),
       function() for(sx in sex_values) print_table_page(sx))
writeLines(c(
  "Manuscript outputs",
  paste("Prediction file:",file.path(run_dir,prediction_name)),
  paste("Eligible person-waves:",nrow(p)," Respondents:",length(unique(p$id))),
  paste("Seeds:",unique(p$n_seeds)," Folds:",length(unique(p$oof_fold))),
  paste("Performance verified against saved accuracy CSV:",file.exists(accpath)),
  "Both panels use the same respondents where eligible. Never sum panels.",
  "Groups use original labels even when social origins are standardized.",
  "SES uses pooled person-wave medians of parental income and education, as in the age profiles.",
  paste("Income median:",median(p$pinc,na.rm=TRUE)," Education median:",median(p$fed,na.rm=TRUE)),
  "Both below = Low SES. Both above = High SES. Mixed, tied or incomplete inputs = Middle SES.",
  paste("Rows with missing parental input:",sum(!complete.cases(p[c("pinc","fed")]))),
  paste("Excluded unknown sex rows:",sum(wide_all$sex_label=="Unknown sex")),
  paste("Unknown race rows excluded from race panels among known-sex rows:",sum(wide$race_group=="Unknown")),
  "The observed target is observed BMI minus the fixed LGCM expectation.",
  "Figure 1 overlays observed residual BMI and individual predictions from the initial model.",
  "Figure 2 = C observed minus C standardized. Negative means lower predicted residual BMI under observed circumstances.",
  "Figure 3 = C fixed minus C standardized. Negative values indicate lower predicted residual BMI with non-Hispanic White, high-SES origins.",
  "Both terms in Figure 3 use the adverse profile. See Adverse_reference.csv and Adverse_joint_support.csv.",
  "The paired change in prediction is distinct from a difference between group medians.",
  "The social-origin contrast compares residual predictions. The original LGCM expectation remains unchanged.",
  "Shading spans the middle 50%. Levels span -5 to +5. Figure 3 spans -3 to +3 in 0.25-unit steps. Other paired revisions span -2 to +2. Values outside these limits appear at the boundary. Tables are uncapped.",
  "Table 2 compares age-bin summaries. Its changes are not individual longitudinal changes.",
  "Table_2_age_levels.csv contains uncapped Q1, median, Q3, IQR and row and respondent counts.",
  paste("Bootstrap draws:",B_draws," Base seed:",bootstrap_seed),
  "Table 2 resamples respondents within sex and social group, retaining all their rows and holding fitted predictions fixed.",
  "Intervals require 30 rows and 15 respondents per contributing age bin and at least 95% complete bootstrap draws.",
  "Initial intervals are percentile CIs. Change CIs use the bootstrap maximum absolute standardized deviation",
  "across both statistics and eligible adjacent transitions per group, sex and series. See CSV status fields.",
  "C observed, standardized and fixed use the same fitted C within each seed and fold.",
  "C standardized retains individual origins and assigns the adverse profile wherever a value is available.",
  "C fixed assigns non-Hispanic White origins, parental income code 11 and parental education code 5.",
  "Both preserve wave, all ses_t fields, measurement timing, counts and imputed encodings of unavailable social-history values.",
  "Projections and interaction contrasts are descriptive. They do not identify causal effects."
),file.path(out_dir,"Notes.txt"))
if (include_supplement && include_history_race) {
  if (file.exists(file.path(run_dir,"bmi_AC_oof_history_race.rds"))) {
    # Recheck the pairing between the fresh diagnostic and the prediction file.
    report_history_race(wide_all,age_levels)
  } else stop("Missing history-race diagnostic from this fit.")
}
expected <- c("Figure_1_observed_vs_A.pdf","Figure_2_observed_minus_standardized.pdf","Figure_3_fixed_minus_standardized.pdf",
              "Figure_2_observed_minus_standardized.csv","Figure_3_fixed_minus_standardized.csv",
              "Predictive_performance.csv","Predictive_performance.pdf","Table_2.pdf",
              "Table_2_age_levels.csv","Table_2_initial_and_adjacent_changes.csv")
if (include_supplement) expected <- c(expected,"Figure_S1_C_observed.pdf",
  "Figure_S2_C_standardized.pdf","Figure_S3_C_fixed.pdf",
  "Figure_S4_C_minus_A.pdf","Figure_S5_observed_residuals.pdf","Figure_S6_model_A.pdf")
if (!write_pdf) expected <- expected[!startsWith(expected,"Figure_") | !endsWith(expected,".pdf")]
expected <- c(expected, "Figure_captions.txt")
if (!all(file.exists(file.path(out_dir,expected)) & file.size(file.path(out_dir,expected))>0))
  stop("One or more manuscript files are missing in ",out_dir)
if (length(image_formats)) message(image_dpi, "-dpi graph copies saved in ",image_dir)
message("Manuscript figures and tables saved in ",out_dir)
invisible(out_dir)
})
