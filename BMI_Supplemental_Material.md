# Supplemental Material

## Technical Notes

This supplement describes how we constructed individual histories, trained two neural networks to predict residual body mass index (BMI), and generated the projections used in Figures 1–3. Both networks predict the same outcome. The initial model learns from age, sex, and prior bodily histories. The augmented model incorporates additional information about social origins, individual circumstances, survey wave, and measurement timing. Predictive adjustments are calculated by varying selected inputs to the fitted augmented model.

The analysis requires restricted-use data from the National Longitudinal Study of Adolescent to Adult Health (Add Health), which are subject to an approved data-use agreement and unavailable for unrestricted use or redistribution. Researchers must request data access directly from Add Health and, once access is approved, obtain the code for preparing the source variables from the authors. The accompanying code covers estimation of the latent growth curve model (LGCM), construction of individual histories, neural-network training, and preparation of the reported predictions and distributional summaries.

The accompanying code is available at <https://anonymous.4open.science/r/bmi-1DB9/>.

### Learning Target and Temporal Ordering

For each eligible respondent-wave observation, the learning target is observed BMI minus the fixed expectation from LGCM Model 1, expressed in BMI units. As detailed in the main text, this expectation incorporates baseline age, sex, race/ethnicity, parental income and education, and the wave-specific adjustment for measurement timing (Equation 3). The same expectation defines the learning target throughout training and projection.

Wave I contributes to the estimation of BMI trajectories and supplies baseline information for individual histories. Neural-network targets come from Waves II through V. The data-building procedure groups eligible observations within respondents into one-year age intervals. When more than one target falls within the same interval, the observation at the latest age is retained, with ties resolved in favor of the later wave. Each respondent-wave observation is referred to as a row. An eligible row requires a respondent identifier, target age and wave, observed residual BMI, and the corresponding LGCM expectation. Missing predictor values alone do not exclude an otherwise eligible row.

### Inputs to the Initial and Augmented Models

The initial model (Model A) receives sex, chronological age at the target occasion, the three most recent available BMI observations from earlier waves, the cumulative mean and number of prior BMI observations, and elapsed years since the most recent observation. The corresponding inputs are `female`, `target_age`, `body_last_bmi`, `body_bmi_lag2`, `body_bmi_lag3`, `body_cum_mean_bmi`, `body_n_bmi_obs`, and `body_years_since_last_bmi`. BMI at the target occasion is excluded from the predictors. Where no prior BMI is available, the observation count records the absence of prior measurements, and the remaining history fields follow the missing-value procedure described below.

The augmented model (Model C) receives the same inputs as Model A, together with indicators for race/ethnicity, parental income and education, socioeconomic attainment, socio-affective experiences, survey wave, and measurement timing. Both networks are trained independently. Model C receives neither predictions nor fitted parameters from Model A.

For income, education, sadness, depressive symptoms, happiness, optimism, perceived respect, and self-rated health, histories include observations available at or before the target occasion. Each history includes the most recent available value, the second and third most recent observations when available, the cumulative mean, the observation count, and elapsed time since the most recent observation. Education also includes the highest level attained. Six indicators represent occupational physical demands, cognitive demands, and autonomy. The augmented model retains the measurement-timing history and survey wave in every projection.

### Respondent-Level Cross-Fitting and Preprocessing

We use respondent-level cross-fitting to obtain predictions from models fitted and selected independently of the respondents receiving those predictions. Training rows are used to estimate model parameters, validation rows to select the architecture and training epoch retained for prediction, and held-out rows to evaluate predictive performance and conduct distributional assessments.

Five outer folds are formed by randomly ordering eligible respondent identifiers using split seed 123 and allocating them across approximately equal-sized folds. All eligible rows from one respondent remain in the same outer fold. Each fold in turn supplies the held-out respondents. Within the remaining respondents, 20% are selected for validation, rounding the count upward, using split seed 123 plus the fold number. The remainder supply training rows. The resulting proportions are approximately 64% training, 16% validation, and 20% held out in each outer-fold fit.

Within each outer fold, binary predictors are identified from observed training values. Missing binary values are replaced by the corresponding training proportion, and binary predictors retain their original scale. Other numeric predictors are imputed with their training means and standardized using training means and standard deviations. Undefined means are replaced by zero and zero or undefined standard deviations by one. Remaining nonfinite entries in the input matrices are set to zero. The same training-derived transformations are applied to validation and held-out observations. Observation counts and elapsed times supply additional information about the availability of individual histories.

The LGCM expectations and residual targets are computed before cross-fitting. The outer-fold procedure refits the neural networks while retaining the previously estimated LGCM reference. Thus, held-out respondents contribute no observations to neural-network training or model selection for their fold. Out-of-fold predictive performance remains conditional on the precomputed LGCM reference.

### Architecture and Age-Specific Output Heads

Both models are multilayer perceptrons (MLPs) with two hidden layers. For each model, fold, and random seed, we evaluate two candidate architectures. One has 24 units in the first hidden layer and 16 in the second. The other has 48 and 24 units, respectively. Both hidden layers use rectified linear unit (ReLU) activation, with dropout of 0.20 following the first activation. Seven linear output heads translate the shared representation into age-specific predictions of residual BMI.

Chronological age enters continuously and also determines which output head supplies a row’s prediction. Within each outer fold, seven equal-width modeling intervals span the minimum and maximum ages among training observations. Validation and held-out ages outside the training range are assigned to the corresponding extreme head. Where an interval contains no training observations, the nearest populated head supplies the prediction.

These modeling intervals are distinct from the one-year intervals used to prepare target observations and the six age categories subsequently used for distributional assessment.

### Loss and Checkpoint Selection

Both models use Adam optimization with a learning rate of 0.0005 and weight decay of 0.0005. At each epoch, training rows are shuffled without replacement and divided into minibatches of up to 256 rows. Each row receives a weight inversely proportional to the training frequency of its assigned age head, with weights normalized to a mean of one. Within each minibatch, the loss is the sum of weighted squared prediction errors divided by the sum of weights. No additional wave-specific weighting is applied.

Each candidate architecture trains for a maximum of 120 epochs. Training stops after 15 consecutive epochs without improvement in unweighted validation mean squared error (MSE). For each candidate, the network weights and biases from the epoch with the lowest validation MSE are retained. This parameter state constitutes the model’s checkpoint. The candidate architecture with the lower minimum validation MSE supplies the held-out predictions for that model, fold, and seed.

### Pooling of Folds and Predictive Performance

Within each fold, ten seeds (1–10) vary model initialization, dropout, and training order while keeping respondent partitions fixed. For a given fold and seed, the two models use the same shuffled training order at each shared epoch.

Selected checkpoints are evaluated with dropout disabled. Predictions are averaged across the ten seeds separately for each model and projection. Pooling the five held-out folds supplies one seed-averaged out-of-fold prediction per eligible row for each specification. The script verifies unique row identifiers, complete eligible-row coverage, and agreement between respondent identifiers and outer-fold assignments.

Both models are evaluated on the same eligible person-wave observations, using observed inputs for Model C. Predictive R² equals one minus the sum of squared prediction errors divided by the sum of squared deviations of observed residual BMI from its pooled mean. Predictive R² can be negative and is distinct from the squared correlation between observed and predicted values. Root mean squared error (RMSE) is the square root of mean squared prediction error, and mean absolute error (MAE) is the average absolute difference between predicted and observed residual BMI. Both error measures are expressed in BMI units.

Performance statistics are calculated after averaging predictions across seeds. Each eligible person-wave observation contributes equally, with respondents contributing more observations where more target occasions are available. Training loss weights are excluded from these pooled performance statistics.

### Predictive Comparisons

Figure 1 compares the distributions of observed residual BMI and predictions generated by Model A. Figures 2 and 3 draw on three projections generated by Model C. Within each fold and seed, the same selected model parameters generate all three projections for each held-out observation.

1. **Observed projection.** Respondents retain their observed social origins, socioeconomic attainment, and socio-affective experiences.

2. **Common reference projection.** Respondents retain their observed social origins but are assigned a common profile of adverse socioeconomic and socio-affective circumstances.

3. **Common social origins projection.** Respondents are assigned non-Hispanic White and high-SES origins alongside the same adverse socioeconomic and socio-affective circumstances employed in the common reference projection.

Across all three projections, respondents retain their individual BMI histories, chronological age, sex, survey wave, measurement timing, observation counts, and elapsed times. The adverse profile provides a common reference for examining how the circumstances conventionally invoked to explain BMI inequalities register in predictions across social groups.

#### Specification of the Adverse Reference Profile

The following values are assigned on the original input scale before applying the preprocessing rules of each training fold.

- Income = 1
- Education and highest educational attainment = 0
- All six occupational indicators = 0
- Self-rated health = 5 (poor)
- Sadness and depressive symptoms, reverse-coded = 0 (most or all of the time)
- Happiness = 0 (never or rarely)
- Optimism = 0
- Perceived respect = 0

The assigned values replace available current, lagged, and cumulative-mean entries. Unavailable entries retain their fold-specific imputed values. Some occupational records with unavailable information were already coded zero. No complete person-wave observation in the prepared data matched the full combination of current values and occupational indicators. Projections under this joint profile therefore involve extrapolation.

For the common social origins projection, we additionally assign non-Hispanic White origins, parental income category 11, and parental education category 5. This pair occurs most frequently among person-wave observations of non-Hispanic White respondents classified as high SES. Respondents retain their original racial/ethnic and childhood-SES classifications for subsequent distributional assessment.

#### Calculation of Predictive Adjustments

For each person-wave observation, two adjustments are calculated from the three projections generated by Model C.

- **Adjustments by individual circumstances (Figure 2).** We subtract the common reference prediction from the observed projection. Negative values indicate lower predicted residual BMI under observed circumstances relative to the adverse reference profile.

- **Adjustments by social origins (Figure 3).** We subtract the common reference prediction from the common social origins projection. Positive values indicate higher predicted residual BMI under the assigned social origins relative to respondents’ observed social origins.

Zero indicates no difference between the paired predictions. Each adjustment is calculated at the person-wave level before summarizing its distribution within social groups. Consequently, the median adjustment may differ from the difference between the medians of the two predictive distributions. The difference between the observed-input predictions of Models A and C constitutes a separate quantity.

## Distributional Assessment

### Grouping and Age Profiles

Pooled out-of-fold predictions and adjustments are described separately for women and men within four racial/ethnic groups and, in a separate set of comparisons, three childhood-SES groups. Across pooled prediction rows, the median parental income category was 9 and the median parental education category was 4. Respondents with both values below their respective medians are classified as low SES, those with both above as high SES, and those with remaining complete combinations, including ties, as middle SES.

The six reporting age categories are 10–14, 15–19, 20–24, 25–29, 30–34, and 35 or older. Collapsing the oldest reporting categories does not change model fitting or output-head assignment. Each category contains up to 14 sex-by-social-group distributions per series. Racial/ethnic and childhood-SES comparisons are conducted separately. Each eligible person-wave observation contributes to its reporting age category, allowing a respondent to contribute to multiple age categories or more than once within a category.

For each distribution, we report the median and the 25th and 75th percentiles. The difference between these percentiles constitutes the interquartile range (IQR). The shaded bands and vertical bars represent the middle half of the distribution. For observed and predicted residual BMI, zero corresponds to the LGCM expectation. For predictive adjustments, zero indicates no departure from the common reference prediction.

The graphical display limits for Figures 1, 2, and 3 are ±5, ±2, and ±3 BMI units, respectively. All numerical summaries, predictive performance statistics, and bootstrap calculations use uncapped values. The displayed bands and quartile bars describe dispersion across observations and should be distinguished from confidence intervals.

### Within-Group Changes Across Age

For observed residual BMI and Model A predictions, within-group distributional changes are described through the sequence of changes in median location and IQR between consecutive reporting age categories. Each contrast subtracts the earlier category’s statistic from the later category’s statistic. The sequence identifies where distributions move upward or downward, widen or narrow, and whether those movements continue or reverse. The median and IQR at ages 10–14 provide the initial location and dispersion. These adjacent-age contrasts describe pooled age profiles. They do not directly estimate within-person changes or test differences between social groups.

A respondent-clustered bootstrap uses 1,999 draws. Respondents are sampled with replacement within each sex-by-social-group distribution, and each sampled respondent’s multiplicity applies to all their observations across age categories. Quartiles, medians, IQRs, and adjacent-age contrasts are recalculated in each draw. This retains dependence among repeated observations from the same respondent. An age contrast is eligible for interval estimation when both categories contain at least 30 observations and 15 distinct respondents. Empty or insufficiently supported categories are never skipped to construct a nonconsecutive contrast.

Initial median and IQR estimates receive pointwise 95% percentile intervals using the 2.5th and 97.5th percentiles of their bootstrap distributions. Consecutive-age contrasts receive simultaneous 95% intervals covering eligible median and IQR contrasts jointly within each sex-by-social-group distribution, separately for observed residuals and Model A predictions. The code centers bootstrap contrasts at their observed values, divides by bootstrap standard errors, and obtains a common critical value from the 95th percentile of the maximum absolute standardized contrast. Each interval extends above and below its observed contrast by this critical value multiplied by its bootstrap standard error. A corresponding joint test uses the same maximum-statistic distribution. The simultaneous family is defined separately within each group and series.

At least 95% of the requested bootstrap draws must supply complete values for the relevant interval or contrast family. Zero-variance contrasts and estimates with insufficient support are flagged. These intervals quantify sampling uncertainty conditional on the fitted models, predictions, folds, and grouping definitions. They do not incorporate uncertainty from refitting the LGCM or neural networks.

## Technical Limits of the Estimates

Predictions from Model A represent the component of departures from socially conditioned BMI expectations recoverable from age, sex, and available prior bodily histories under the fitted specification. Predictive adjustments describe how Model C revises predictions for the same observations when selected inputs are reassigned. Because social origins also enter the LGCM expectations underlying residual BMI, adjustments associated with social origins may partly reflect distinctions already represented in the learning target.

Earlier socioeconomic and socio-affective experiences may already register in prior bodily histories. Small predictive adjustments associated with these circumstances therefore leave open how consequential those experiences were to the formation of the observed patterns. Neither predictive comparison identifies the separate causal effects of individual inputs or decomposes all experiences contributing to bodily development.

Missing target BMI and unequal follow-up limit which histories contribute to the pooled age profiles. Respondent-clustered resampling preserves dependence among repeated observations, while selective attrition and assumptions concerning missing inputs remain relevant to interpretation. All predictive performance statistics and distributional summaries are unweighted and conditional on the eligible observations, fitted models, and stated grouping definitions.

## Table S1. Descriptive Statistics for Inputs Before Calculation of Change Variables, Imputation, and Masking

| Variable | Average (mean) | Median | Minimum | Maximum | N |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Wave I BMI | 22.345 | 21.454 | 11.251 | 54.226 | 10,120 |
| Wave II BMI | 22.698 | 21.698 | 9.151 | 54.812 | 7,575 |
| Wave III BMI | 25.737 | 24.408 | 13.753 | 59.718 | 7,729 |
| Wave IV BMI | 28.803 | 27.400 | 14.400 | 79.400 | 8,242 |
| Wave V BMI | 30.205 | 28.600 | 16.500 | 79.600 | 2,979 |
| Wave I Age | 0.013 | 0.083 | -4.583 | 5.333 | 10,344 |
| Wave II Time Lag | -0.061 | 0.000 | -0.583 | 1.500 | 10,344 |
| Wave III Time Lag | 0.285 | 0.250 | -0.417 | 2.000 | 10,344 |
| Wave IV Time Lag | 0.708 | 0.750 | -0.417 | 3.000 | 10,344 |
| Wave V Time Lag | 0.605 | 0.167 | -0.583 | 2.500 | 10,344 |
| Female | 0.491 | 0.000 | 0.000 | 1.000 | 10,344 |
| Parental Income | 8.902 | 9.000 | 1.000 | 13.000 | 10,344 |
| Parental Ed | 3.608 | 4.000 | 1.000 | 5.000 | 10,344 |
| NH Black | 0.150 | 0.000 | 0.000 | 1.000 | 10,344 |
| Hispanic | 0.143 | 0.000 | 0.000 | 1.000 | 10,344 |
| "Others" | 0.116 | 0.000 | 0.000 | 1.000 | 10,344 |
| Wave I Sad | 2.443 | 3.000 | 0.000 | 3.000 | 10,344 |
| Wave I Depressed | 2.498 | 3.000 | 0.000 | 3.000 | 10,344 |
| Wave I Happy | 2.128 | 2.000 | 0.000 | 3.000 | 10,344 |
| Wave I Optimistic | 0.296 | 0.000 | 0.000 | 1.000 | 10,344 |
| Wave I Respected | 0.320 | 0.000 | 0.000 | 1.000 | 10,344 |
| Wave I Self-rated health | 2.010 | 2.000 | 1.000 | 5.000 | 10,344 |
| Wave I Income | 1.000 | 1.000 | 1.000 | 1.000 | 10,344 |
| Wave I Education | 0.000 | 0.000 | 0.000 | 0.000 | 10,344 |
| Wave II Sad | 2.445 | 3.000 | 0.000 | 3.000 | 8,482 |
| Wave II Depressed | 2.503 | 3.000 | 0.000 | 3.000 | 8,481 |
| Wave II Happy | 2.134 | 2.000 | 0.000 | 3.000 | 8,843 |
| Wave II Optimistic | 0.305 | 0.000 | 0.000 | 1.000 | 8,470 |
| Wave II Respected | 0.296 | 0.000 | 0.000 | 1.000 | 7,999 |
| Wave II Self-rated health | 2.072 | 2.000 | 1.000 | 5.000 | 8,487 |
| Wave II Income | 1.602 | 1.000 | 1.000 | 10.000 | 8,453 |
| Wave II Education | 0.970 | 1.000 | 0.000 | 1.000 | 8,515 |
| Wave III Sad | 2.481 | 3.000 | 0.000 | 3.000 | 8.482 |
| Wave III Depressed | 2.629 | 3.000 | 0.000 | 3.000 | 8,739 |
| Wave III Happy | 2.134 | 2.000 | 0.000 | 3.000 | 8,843 |
| Wave III Optimistic | 0.305 | 0.000 | 0.000 | 1.000 | 8,470 |
| Wave III Respected | 0.296 | 0.000 | 0.000 | 1.000 | 7,999 |
| Wave III Self-rated health | 2.003 | 2.000 | 1.000 | 5.000 | 8,746 |
| Wave III Income | 2.877 | 2.000 | 1.000 | 13.000 | 8,614 |
| Wave III Education | 1.517 | 1.000 | 0.000 | 4.000 | 8,500 |
| Wave III Autonomy | 0.740 | 1.000 | 0.000 | 2.000 | 7,518 |
| Wave III Physical Demands | 0.856 | 1.000 | 0.000 | 2.000 | 7,518 |
| Wave III Cognitive Demands | 0.740 | 1.000 | 0.000 | 2.000 | 7,518 |
| Wave IV Sad | 2.452 | 3.000 | 0.000 | 3.000 | 8,741 |
| Wave IV Depressed | 2.622 | 3.000 | 0.000 | 3.000 | 9,003 |
| Wave IV Happy | 2.160 | 2.000 | 0.000 | 3.000 | 9,002 |
| Wave IV Optimistic | 0.197 | 0.000 | 0.000 | 1.000 | 8,986 |
| Wave IV Respected | 0.314 | 0.000 | 0.000 | 1.000 | 9,002 |
| Wave IV Self-rated health | 2.153 | 2.000 | 1.000 | 5.000 | 9,003 |
| Wave IV Income | 5.503 | 6.000 | 1.000 | 13.000 | 8,500 |
| Wave IV Education | 2.065 | 2.000 | 0.000 | 5.000 | 8,742 |
| Wave IV Autonomy | 1.101 | 1.000 | 0.000 | 2.000 | 8,771 |
| Wave IV Physical Demands | 1.148 | 1.000 | 0.000 | 2.000 | 8,771 |
| Wave IV Cognitive Demands | 1.042 | 1.000 | 0.000 | 2.000 | 8,771 |
| Wave V Sad | 2.438 | 3.000 | 0.000 | 3.000 | 7,125 |
| Wave V Depressed | 2.607 | 3.000 | 0.000 | 3.000 | 7,142 |
| Wave V Happy | 2.081 | 2.000 | 0.000 | 3.000 | 7,120 |
| Wave V Optimistic | 0.258 | 0.000 | 0.000 | 1.000 | 7,045 |
| Wave V Respected | 0.294 | 0.000 | 0.000 | 1.000 | 7,012 |
| Wave V Self-rated health | 2.366 | 2.000 | 1.000 | 5.000 | 7,153 |
| Wave V Income | 6.473 | 7.000 | 1.000 | 13.000 | 7,063 |
| Wave V Education | 2.227 | 2.000 | 0.000 | 5.000 | 7,160 |
| Wave V Autonomy | 1.310 | 1.000 | 0.000 | 2.000 | 5,928 |
| Wave V Physical Demands | 1.431 | 1.000 | 0.000 | 2.000 | 5,928 |
| Wave V Cognitive Demands | 1.594 | 1.000 | 0.000 | 2.000 | 5,928 |

**Notes.** Respondent income ranged from 1 to 13, educational attainment from 0 to 5, and occupational attributes from 0 to 2. Self-rated health ranged from excellent (1) to poor (5). Sadness and depressive symptoms were reverse-coded from most or all of the time (0) to never or rarely (3), while happiness ranged from never or rarely (0) to most or all of the time (3). Optimism and perceived respect were coded dichotomously (0–1), with higher values indicating more favorable circumstances. Wave III happiness, optimism, and perceived-respect values were carried forward from Wave II because these measures were unavailable at Wave III. N denotes the number of available coded values and does not necessarily indicate the number of respondents providing a contemporaneous measurement at that wave.

## Table S2. Coefficients Predicting Wave-Specific BMI based on Latent Growth Curve Models 1 and 2

### BMI at Wave II

| Predictor | Model 1 B (SE) | Model 1 *p* | Model 2 B (SE) | Model 2 *p* |
| :--- | ---: | ---: | ---: | ---: |
| Time lag | 0.329 (0.149) | 0.027 | 0.430 (0.156) | 0.006 |
| Sad | — | — | 0.114 (0.044) | 0.010 |
| Depressed | — | — | -0.036 (0.042) | — |
| Happy | — | — | 0.010 (0.042) | — |
| Optimistic | — | — | -0.041 (0.052) | — |
| Respected | — | — | 0.085 (0.058) | — |
| Self-rated health | — | — | 0.101 (0.026) | <0.001 |
| Income | — | — | -0.073 (0.018) | <0.001 |
| Education | — | — | -0.033 (0.102) | — |

### BMI at Wave III

| Predictor | Model 1 B (SE) | Model 1 *p* | Model 2 B (SE) | Model 2 *p* |
| :--- | ---: | ---: | ---: | ---: |
| Sad | — | — | 0.011 (0.068) | — |
| Depressed | — | — | 0.199 (0.073) | 0.007 |
| Happy | — | — | 0.140 (0.059) | 0.018 |
| Optimistic | — | — | -0.014 (0.074) | — |
| Respected | — | — | 0.027 (0.090) | — |
| Self-rated health | — | — | 0.320 (0.042) | <0.001 |
| Income | — | — | -0.002 (0.013) | — |
| Education | — | — | -0.084 (0.040) | 0.037 |
| Autonomy | — | — | -0.017 (0.017) | — |
| Physical Demands | — | — | 0.032 (0.017) | — |
| Cognitive Demands | — | — | -0.006 (0.008) | — |

### BMI at Wave IV

| Predictor | Model 1 B (SE) | Model 1 *p* | Model 2 B (SE) | Model 2 *p* |
| :--- | ---: | ---: | ---: | ---: |
| Time lag | -0.552 (0.134) | <0.001 | -0.071 (0.148) | — |
| Sad | — | — | 0.072 (0.088) | — |
| Depressed | — | — | 0.056 (0.090) | — |
| Happy | — | — | 0.180 (0.068) | 0.008 |
| Optimistic | — | — | 0.117 (0.117) | — |
| Respected | — | — | 0.092 (0.095) | — |
| Self-rated health | — | — | -0.858 (0.057) | <0.001 |
| Income | — | — | -0.023 (0.016) | — |
| Education | — | — | -0.070 (0.046) | — |
| Autonomy | — | — | -0.008 (0.008) | — |
| Physical Demands | — | — | -0.027 (0.007) | <0.001 |
| Cognitive Demands | — | — | 0.006 (0.007) | — |

### BMI at Wave V

| Predictor | Model 1 B (SE) | Model 1 *p* | Model 2 B (SE) | Model 2 *p* |
| :--- | ---: | ---: | ---: | ---: |
| Time lag | 0.448 (0.118) | <0.001 | 0.125 (0.120) | — |
| Sad | — | — | 0.317 (0.154) | 0.039 |
| Depressed | — | — | 0.209 (0.163) | — |
| Happy | — | — | 0.054 (0.123) | — |
| Optimistic | — | — | -0.010 (0.171) | — |
| Respected | — | — | 0.005 (0.164) | — |
| Self-rated health | — | — | -1.161 (0.091) | <0.001 |
| Income | — | — | 0.011 (0.026) | — |
| Education | — | — | -0.110 (0.075) | — |
| Autonomy | — | — | 0.028 (0.016) | — |
| Physical Demands | — | — | -0.008 (0.016) | — |
| Cognitive Demands | — | — | -0.011 (0.012) | — |

**Notes.** Coefficients describe associations with wave-specific BMI after accounting for the latent trajectory. Change variables are calculated as later minus earlier measurements; positive values indicate increases in the coded measure. For the occupation measures, change values are calculated for those in Waves IV and V. Unavailable changes are assigned zero for estimation, without establishing that no change occurred. Time lag measures the deviation, in years, from the scheduled measurement interval. Model 1 expectations, rather than Model 2 estimates, were used to calculate residual BMI for neural-network modeling in Stage 2.

## Table S3. Observed and predicted residual BMI by age

### A. Race and ethnicity, men

Initial values at ages 10–14 and changes between successive age groups, in BMI points.

#### Non-Hispanic White

| Age (years), level or change | Observed median [95% CI] | Predicted median [95% CI] | Observed IQR [95% CI] | Predicted IQR [95% CI] |
| :--- | ---: | ---: | ---: | ---: |
| 10–14 | −0.70 [−1.33, −0.19] | −1.00 [−1.52, −0.77] | 4.81 [4.09, 5.88] | 3.46 [2.85, 4.03] |
| 10–14 to 15–19 | −0.13 [−0.94, 0.69] | 0.65 [0.08, 1.22] | −0.12 [−1.49, 1.24] | −0.75 [−1.74, 0.23] |
| 15–19 to 20–24 | 0.10 [−0.28, 0.49] | −1.03 [−1.28, −0.78] | 1.39 [0.83, 1.95] | 1.54 [1.09, 1.98] |
| 20–24 to 25–29 | −0.24 [−0.69, 0.21] | 0.20 [−0.15, 0.55] | 1.11 [0.43, 1.80] | 1.84 [1.23, 2.45] |
| 25–29 to 30–34 | 0.07 [−0.63, 0.77] | −0.26 [−0.84, 0.33] | 0.02 [−0.90, 0.94] | −0.35 [−1.24, 0.55] |
| 30–34 to 35+ | −0.13 [−0.95, 0.69] | 0.29 [−0.42, 1.00] | 0.26 [−0.64, 1.15] | 1.01 [−0.03, 2.05] |

#### Non-Hispanic Black

| Age (years), level or change | Observed median [95% CI] | Predicted median [95% CI] | Observed IQR [95% CI] | Predicted IQR [95% CI] |
| :--- | ---: | ---: | ---: | ---: |
| 10–14 | −1.76 [−2.46, −0.80] | −0.63 [−1.56, 0.05] | 3.90 [2.61, 5.69] | 3.19 [2.36, 4.15] |
| 10–14 to 15–19 | 0.39 [−0.95, 1.73] | 0.27 [−1.12, 1.66] | 0.70 [−1.77, 3.17] | −0.29 [−1.87, 1.29] |
| 15–19 to 20–24 | −0.15 [−0.98, 0.69] | −0.49 [−1.08, 0.10] | 1.91 [0.72, 3.10] | 1.53 [0.52, 2.54] |
| 20–24 to 25–29 | −1.02 [−2.32, 0.27] | −0.45 [−1.36, 0.46] | 2.34 [0.49, 4.18] | 1.32 [−0.23, 2.88] |
| 25–29 to 30–34 | 0.19 [−1.65, 2.02] | 0.05 [−1.29, 1.38] | −0.29 [−3.03, 2.46] | −0.31 [−2.64, 2.01] |
| 30–34 to 35+ | −0.18 [−2.04, 1.68] | −0.36 [−1.98, 1.27] | −0.68 [−3.46, 2.09] | 1.33 [−1.06, 3.72] |

#### Hispanic

| Age (years), level or change | Observed median [95% CI] | Predicted median [95% CI] | Observed IQR [95% CI] | Predicted IQR [95% CI] |
| :--- | ---: | ---: | ---: | ---: |
| 10–14 | 0.35 [−1.49, 1.70] | 1.03 [−0.52, 2.33] | 7.09 [4.58, 9.47] | 5.68 [4.30, 8.98] |
| 10–14 to 15–19 | −1.64 [−3.91, 0.64] | −1.22 [−3.56, 1.12] | −1.84 [−5.41, 1.72] | −2.36 [−5.95, 1.24] |
| 15–19 to 20–24 | 0.46 [−0.38, 1.31] | −0.30 [−0.92, 0.31] | 0.93 [−0.46, 2.32] | 1.82 [0.82, 2.82] |
| 20–24 to 25–29 | 0.20 [−1.03, 1.42] | 0.69 [−0.22, 1.61] | 1.18 [−0.29, 2.66] | 1.43 [0.00, 2.86] |
| 25–29 to 30–34 | −0.74 [−2.40, 0.93] | −0.22 [−1.80, 1.36] | 0.50 [−1.73, 2.73] | −0.43 [−2.68, 1.81] |
| 30–34 to 35+ | 0.57 [−1.48, 2.62] | 0.54 [−1.30, 2.39] | 0.73 [−2.59, 4.04] | 0.64 [−2.19, 3.46] |

#### Other race/ethnicity

| Age (years), level or change | Observed median [95% CI] | Predicted median [95% CI] | Observed IQR [95% CI] | Predicted IQR [95% CI] |
| :--- | ---: | ---: | ---: | ---: |
| 10–14 | −1.13 [−1.90, −0.41] | −0.95 [−1.74, −0.01] | 3.03 [1.81, 5.04] | 3.23 [2.04, 4.02] |
| 10–14 to 15–19 | 0.09 [−1.36, 1.53] | 0.60 [−0.87, 2.07] | 1.77 [−0.80, 4.35] | −0.60 [−2.28, 1.09] |
| 15–19 to 20–24 | 0.44 [−0.34, 1.22] | −0.81 [−1.39, −0.22] | 1.00 [−0.22, 2.22] | 2.05 [0.87, 3.23] |
| 20–24 to 25–29 | −0.51 [−1.41, 0.39] | −0.16 [−0.99, 0.66] | 0.69 [−0.84, 2.23] | 0.75 [−0.71, 2.21] |
| 25–29 to 30–34 | 0.32 [−1.83, 2.48] | −0.33 [−1.75, 1.10] | 1.07 [−1.33, 3.47] | 0.80 [−1.40, 3.00] |
| 30–34 to 35+ | −0.28 [−3.03, 2.47] | 0.10 [−1.56, 1.76] | 0.85 [−2.03, 3.73] | 0.92 [−2.50, 4.34] |

**Notes.** Predictions come from the initial neural network using age, sex, and prior BMI. Changes equal the later age group’s statistic minus the earlier group’s statistic. Brackets give 95% confidence intervals from 1,999 respondent-level bootstrap draws, conditional on the fitted models. Intervals are pointwise for initial values and simultaneous across age transitions and both statistics within each group and sex, separately for observed and predicted residuals.

### B. Race and ethnicity, women

Initial values at ages 10–14 and changes between successive age groups, in BMI points.

#### Non-Hispanic White

| Age (years), level or change | Observed median [95% CI] | Predicted median [95% CI] | Observed IQR [95% CI] | Predicted IQR [95% CI] |
| :--- | ---: | ---: | ---: | ---: |
| 10–14 | −0.71 [−1.27, −0.35] | −1.06 [−1.50, −0.73] | 4.71 [3.77, 5.26] | 3.74 [3.17, 4.63] |
| 10–14 to 15–19 | −0.36 [−1.03, 0.31] | 0.28 [−0.43, 0.99] | −0.39 [−1.52, 0.75] | −0.54 [−1.71, 0.63] |
| 15–19 to 20–24 | −0.61 [−0.94, −0.28] | −1.09 [−1.44, −0.74] | 1.71 [1.10, 2.32] | 1.17 [0.79, 1.55] |
| 20–24 to 25–29 | −0.21 [−0.70, 0.28] | −0.13 [−0.50, 0.25] | 2.66 [1.65, 3.67] | 2.49 [1.68, 3.31] |
| 25–29 to 30–34 | 0.17 [−0.81, 1.16] | 0.21 [−0.64, 1.06] | 0.53 [−1.10, 2.17] | 0.69 [−0.58, 1.96] |
| 30–34 to 35+ | 0.10 [−0.90, 1.11] | −0.11 [−1.01, 0.80] | 0.48 [−1.12, 2.07] | 1.13 [−0.22, 2.48] |

#### Non-Hispanic Black

| Age (years), level or change | Observed median [95% CI] | Predicted median [95% CI] | Observed IQR [95% CI] | Predicted IQR [95% CI] |
| :--- | ---: | ---: | ---: | ---: |
| 10–14 | −0.04 [−0.95, 0.68] | 0.14 [−0.26, 1.01] | 4.29 [3.30, 6.21] | 4.72 [3.13, 5.55] |
| 10–14 to 15–19 | −0.93 [−2.29, 0.44] | 0.25 [−0.86, 1.35] | 1.79 [−0.53, 4.10] | −0.75 [−2.84, 1.34] |
| 15–19 to 20–24 | 0.18 [−0.65, 1.01] | −0.75 [−1.51, 0.01] | 2.04 [0.60, 3.48] | 2.08 [0.79, 3.37] |
| 20–24 to 25–29 | 0.29 [−1.00, 1.58] | 0.62 [−0.63, 1.87] | 3.47 [1.69, 5.25] | 2.77 [1.42, 4.12] |
| 25–29 to 30–34 | −0.04 [−2.27, 2.18] | −0.07 [−2.05, 1.90] | −0.59 [−3.46, 2.29] | 1.14 [−1.78, 4.06] |
| 30–34 to 35+ | 1.68 [−1.17, 4.52] | 1.72 [−0.54, 3.99] | 0.46 [−2.94, 3.86] | 0.80 [−2.47, 4.07] |

#### Hispanic

| Age (years), level or change | Observed median [95% CI] | Predicted median [95% CI] | Observed IQR [95% CI] | Predicted IQR [95% CI] |
| :--- | ---: | ---: | ---: | ---: |
| 10–14 | 0.04 [−1.77, 0.89] | 0.72 [−0.52, 1.25] | 5.51 [4.00, 7.61] | 4.12 [2.82, 5.72] |
| 10–14 to 15–19 | −1.37 [−3.70, 0.96] | −0.33 [−1.58, 0.91] | −0.68 [−3.53, 2.17] | −0.94 [−3.27, 1.40] |
| 15–19 to 20–24 | 0.00 [−0.91, 0.92] | −0.99 [−1.78, −0.19] | 2.33 [1.05, 3.60] | 1.75 [0.84, 2.66] |
| 20–24 to 25–29 | −0.64 [−1.91, 0.64] | 0.03 [−0.96, 1.02] | 2.44 [0.63, 4.26] | 2.68 [1.25, 4.12] |
| 25–29 to 30–34 | 0.45 [−1.56, 2.46] | −0.24 [−2.52, 2.03] | −0.15 [−3.82, 3.52] | 0.52 [−1.62, 2.67] |
| 30–34 to 35+ | 0.23 [−2.33, 2.79] | 1.45 [−1.26, 4.17] | 0.98 [−2.99, 4.94] | 0.87 [−2.08, 3.82] |

#### Other race/ethnicity

| Age (years), level or change | Observed median [95% CI] | Predicted median [95% CI] | Observed IQR [95% CI] | Predicted IQR [95% CI] |
| :--- | ---: | ---: | ---: | ---: |
| 10–14 | −1.07 [−2.46, 0.26] | −1.16 [−2.32, −0.59] | 4.89 [3.33, 6.96] | 3.45 [2.10, 5.41] |
| 10–14 to 15–19 | −0.44 [−2.55, 1.67] | 0.60 [−0.91, 2.11] | −0.27 [−2.97, 2.44] | −0.14 [−2.52, 2.24] |
| 15–19 to 20–24 | −0.88 [−1.64, −0.13] | −1.62 [−2.38, −0.87] | 1.58 [−0.35, 3.52] | 0.80 [−0.07, 1.67] |
| 20–24 to 25–29 | −0.13 [−1.31, 1.05] | 0.00 [−0.91, 0.91] | 1.77 [−0.43, 3.97] | 2.68 [0.87, 4.49] |
| 25–29 to 30–34 | 1.02 [−1.05, 3.10] | 1.04 [−0.98, 3.06] | −0.74 [−5.44, 3.97] | 1.08 [−2.19, 4.34] |
| 30–34 to 35+ | −1.22 [−3.39, 0.95] | −0.68 [−3.90, 2.53] | 0.51 [−5.40, 6.42] | −0.32 [−3.92, 3.29] |

**Notes.** Predictions come from the initial neural network using age, sex, and prior BMI. Changes equal the later age group’s statistic minus the earlier group’s statistic. Brackets give 95% confidence intervals from 1,999 respondent-level bootstrap draws, conditional on the fitted models. Intervals are pointwise for initial values and simultaneous across age transitions and both statistics within each group and sex, separately for observed and predicted residuals.

### C. Childhood socioeconomic status, men

Initial values at ages 10–14 and changes between successive age groups, in BMI points.

#### Low SES

| Age (years), level or change | Observed median [95% CI] | Predicted median [95% CI] | Observed IQR [95% CI] | Predicted IQR [95% CI] |
| :--- | ---: | ---: | ---: | ---: |
| 10–14 | −1.41 [−2.29, −0.17] | −0.20 [−0.83, 0.49] | 5.76 [4.10, 7.22] | 4.18 [3.08, 5.90] |
| 10–14 to 15–19 | −0.08 [−1.83, 1.66] | −0.08 [−0.98, 0.82] | −0.35 [−2.80, 2.10] | −1.08 [−3.27, 1.11] |
| 15–19 to 20–24 | −0.12 [−0.78, 0.55] | −0.46 [−1.06, 0.15] | 1.13 [−0.02, 2.28] | 1.82 [1.04, 2.60] |
| 20–24 to 25–29 | −0.13 [−0.88, 0.63] | 0.06 [−0.69, 0.82] | 1.52 [0.03, 3.00] | 1.85 [0.90, 2.81] |
| 25–29 to 30–34 | −0.67 [−2.09, 0.75] | −0.36 [−1.63, 0.92] | 0.41 [−1.65, 2.47] | 0.12 [−1.63, 1.87] |
| 30–34 to 35+ | 0.49 [−1.56, 2.54] | 0.48 [−1.17, 2.14] | 0.35 [−2.97, 3.66] | 0.86 [−1.57, 3.29] |

#### Middle SES

| Age (years), level or change | Observed median [95% CI] | Predicted median [95% CI] | Observed IQR [95% CI] | Predicted IQR [95% CI] |
| :--- | ---: | ---: | ---: | ---: |
| 10–14 | −0.72 [−1.40, −0.34] | −0.93 [−1.31, −0.65] | 4.92 [4.15, 6.02] | 3.73 [3.06, 4.69] |
| 10–14 to 15–19 | −0.16 [−0.88, 0.56] | 0.58 [0.11, 1.04] | −0.15 [−1.56, 1.27] | −0.83 [−2.00, 0.35] |
| 15–19 to 20–24 | 0.30 [−0.15, 0.74] | −0.79 [−1.05, −0.52] | 1.56 [1.01, 2.11] | 1.66 [1.13, 2.19] |
| 20–24 to 25–29 | −0.19 [−0.74, 0.36] | 0.24 [−0.18, 0.65] | 1.30 [0.52, 2.08] | 1.59 [1.01, 2.18] |
| 25–29 to 30–34 | 0.05 [−0.69, 0.79] | −0.17 [−0.84, 0.49] | −0.48 [−1.59, 0.64] | −0.24 [−1.13, 0.66] |
| 30–34 to 35+ | 0.00 [−0.96, 0.96] | 0.34 [−0.50, 1.18] | 0.71 [−0.42, 1.84] | 0.52 [−0.54, 1.58] |

#### High SES

| Age (years), level or change | Observed median [95% CI] | Predicted median [95% CI] | Observed IQR [95% CI] | Predicted IQR [95% CI] |
| :--- | ---: | ---: | ---: | ---: |
| 10–14 | −0.86 [−1.38, 0.14] | −1.27 [−1.74, −0.43] | 3.76 [3.04, 4.89] | 3.16 [2.37, 3.88] |
| 10–14 to 15–19 | −0.09 [−1.34, 1.15] | 0.71 [−0.29, 1.72] | 0.51 [−0.95, 1.98] | −0.82 [−1.96, 0.31] |
| 15–19 to 20–24 | 0.26 [−0.23, 0.75] | −1.09 [−1.54, −0.65] | 0.98 [0.16, 1.81] | 1.55 [0.85, 2.24] |
| 20–24 to 25–29 | −0.49 [−1.17, 0.19] | −0.16 [−0.59, 0.28] | 0.90 [−0.13, 1.93] | 0.94 [0.00, 1.87] |
| 25–29 to 30–34 | −0.06 [−1.55, 1.43] | −0.09 [−0.95, 0.77] | 0.79 [−0.70, 2.29] | 0.12 [−1.39, 1.63] |
| 30–34 to 35+ | −0.37 [−1.83, 1.09] | −0.42 [−1.56, 0.72] | −0.01 [−1.72, 1.69] | 1.68 [0.04, 3.32] |

**Notes.** Predictions come from the initial neural network using age, sex, and prior BMI. Changes equal the later age group’s statistic minus the earlier group’s statistic. Brackets give 95% confidence intervals from 1,999 respondent-level bootstrap draws, conditional on the fitted models. Intervals are pointwise for initial values and simultaneous across age transitions and both statistics within each group and sex, separately for observed and predicted residuals.

### D. Childhood socioeconomic status, women

Initial values at ages 10–14 and changes between successive age groups, in BMI points.

#### Low SES

| Age (years), level or change | Observed median [95% CI] | Predicted median [95% CI] | Observed IQR [95% CI] | Predicted IQR [95% CI] |
| :--- | ---: | ---: | ---: | ---: |
| 10–14 | −0.29 [−1.34, 0.48] | 0.21 [−0.22, 1.05] | 5.10 [3.83, 8.42] | 4.59 [3.19, 6.08] |
| 10–14 to 15–19 | −1.07 [−2.39, 0.25] | 0.18 [−0.93, 1.29] | 0.60 [−2.99, 4.19] | −0.51 [−2.69, 1.68] |
| 15–19 to 20–24 | −0.41 [−1.23, 0.41] | −1.07 [−1.70, −0.45] | 2.93 [1.61, 4.25] | 2.04 [0.98, 3.10] |
| 20–24 to 25–29 | 0.69 [−0.47, 1.85] | 0.25 [−0.49, 0.99] | 2.30 [0.58, 4.03] | 2.95 [1.71, 4.20] |
| 25–29 to 30–34 | −0.44 [−2.18, 1.30] | −0.69 [−2.18, 0.80] | −0.81 [−3.28, 1.65] | −0.25 [−2.49, 2.00] |
| 30–34 to 35+ | 0.65 [−1.37, 2.67] | 1.88 [−0.06, 3.82] | 0.44 [−2.84, 3.71] | 0.76 [−1.65, 3.17] |

#### Middle SES

| Age (years), level or change | Observed median [95% CI] | Predicted median [95% CI] | Observed IQR [95% CI] | Predicted IQR [95% CI] |
| :--- | ---: | ---: | ---: | ---: |
| 10–14 | −0.66 [−1.31, −0.15] | −0.80 [−1.24, −0.18] | 4.93 [4.19, 5.75] | 4.09 [3.54, 4.83] |
| 10–14 to 15–19 | −0.33 [−1.12, 0.45] | 0.51 [−0.35, 1.38] | −0.19 [−1.32, 0.95] | −1.00 [−1.90, −0.09] |
| 15–19 to 20–24 | −0.31 [−0.69, 0.07] | −1.19 [−1.56, −0.82] | 1.87 [1.21, 2.53] | 1.57 [1.10, 2.04] |
| 20–24 to 25–29 | −0.05 [−0.57, 0.48] | 0.25 [−0.17, 0.67] | 2.98 [1.97, 4.00] | 2.85 [2.19, 3.51] |
| 25–29 to 30–34 | 0.27 [−0.75, 1.28] | 0.47 [−0.51, 1.46] | 0.45 [−1.31, 2.22] | 0.38 [−0.65, 1.41] |
| 30–34 to 35+ | 0.19 [−0.94, 1.33] | 0.40 [−0.70, 1.50] | 0.35 [−1.30, 2.00] | 1.42 [0.08, 2.77] |

#### High SES

| Age (years), level or change | Observed median [95% CI] | Predicted median [95% CI] | Observed IQR [95% CI] | Predicted IQR [95% CI] |
| :--- | ---: | ---: | ---: | ---: |
| 10–14 | −0.73 [−1.42, −0.25] | −1.50 [−2.02, −0.92] | 4.00 [2.91, 4.71] | 2.97 [2.30, 3.84] |
| 10–14 to 15–19 | −0.44 [−1.46, 0.58] | 0.04 [−0.85, 0.93] | −0.36 [−1.83, 1.10] | 0.49 [−0.72, 1.69] |
| 15–19 to 20–24 | −0.97 [−1.38, −0.55] | −0.87 [−1.21, −0.53] | 0.88 [0.24, 1.53] | −0.01 [−0.55, 0.54] |
| 20–24 to 25–29 | −0.93 [−1.60, −0.25] | −0.87 [−1.37, −0.38] | 2.41 [1.23, 3.58] | 1.60 [0.79, 2.40] |
| 25–29 to 30–34 | 0.66 [−0.72, 2.04] | 0.45 [−0.60, 1.50] | 0.74 [−1.45, 2.93] | 0.94 [−0.89, 2.76] |
| 30–34 to 35+ | −0.52 [−1.94, 0.90] | −0.75 [−1.93, 0.43] | 1.16 [−1.49, 3.82] | 0.63 [−1.44, 2.69] |

**Notes.** Predictions come from the initial neural network using age, sex, and prior BMI. Changes equal the later age group’s statistic minus the earlier group’s statistic. Brackets give 95% confidence intervals from 1,999 respondent-level bootstrap draws, conditional on the fitted models. Intervals are pointwise for initial values and simultaneous across age transitions and both statistics within each group and sex, separately for observed and predicted residuals.

## Figure S1. Age-Specific Distributions of Predicted Residual BMI under Common Social Origins and Adverse Individual Circumstances

![Figure S1. Age-Specific Distributions of Predicted Residual BMI under Common Social Origins and Adverse Individual Circumstances](Figure_S1.jpeg)

**Legend.** Solid lines with circles indicate medians. Shaded areas indicate interquartile ranges (25th–75th percentiles). Horizontal dashed lines indicate zero departures from LGCM expectations.

**Notes.** Predictions were generated by the augmented neural network with all respondents assigned non-Hispanic White and high-SES origins and a common profile of adverse socioeconomic and socio-affective circumstances. Individual bodily histories, age, sex, survey wave, and measurement timing remained unchanged during projection. Predictions are grouped according to respondents’ observed race/ethnicity (Panel A) and childhood socioeconomic status (Panel B), separately for men and women. Residual BMI is expressed in kg/m². The vertical axis is truncated at ±5 BMI units for display purposes. NH = non-Hispanic. SES = socioeconomic status. LGCM = latent growth curve model.
