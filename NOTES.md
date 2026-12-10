# Project notes

Design decisions, one-line reasons, and limitations, recorded phase by phase.

## Setup

**What was built:** a Python 3.13 venv (`.venv`), `requirements.txt`, `config.py`, and the folders `src/`, `results/`, `figures/`, `data/` (downloaded and processed data) and `models/` (trained models).

**Decisions:**
- **Versions are pinned in `requirements.txt`:** reruns use exactly the library versions that produced the results.
- **`tqdm` was added to the requirements:** Phase 3 asks for a progress bar.
- **`config.py` sits at the project root and scripts run as `python -m src.<module>` from the root:** this lets every module `import config` with no path tricks.
- **One seed (`config.SEED = 0`) is used for the split, the subsample and LightGBM:** a single number to report and change.
- **folktables downloaded without problems,** so no fallback to the GitHub version was needed.

## Hypotheses from the proposal (recorded before any transfer results)

Quoted from proposal Q3 so the results can be checked against them later:

> "Demographic parity uses only predictions, so its change can be measured on unlabeled target data and should track covariate shift within each group; equalized odds needs labels, so I expect it to track base-rate shift and to be least predictable under Y | X shift."

How these map onto the Phase 4 correlations:
- **H1:** delta_dp vs cov_shift should be strong. cov_shift is measured within each sex group, which matches "within each group".
- **H2:** delta_eo vs base_rate_shift should be strong.
- **H3:** delta_eo vs yx_shift is the "least predictable" case. The proposal sentence leaves its exact meaning open, so it should be stated precisely in the report.

The proposal also gives the success rule used in Phase 4: rho ≥ 0.5 and a bootstrap CI over states that excludes 0.

## Differences between the proposal and the implementation

- **Reweighing:** proposal Q6 lists AIF360 for reweighing. The project spec says to implement it by hand, so Phase 2 uses the Kamiran & Calders (2012) weights P(A)P(Y)/P(A,Y) written out directly. The method is the same; only the implementation differs.
- **Shift measures:** proposal Q5 says "use more than one measure for each kind of shift where I can". The current spec has one measure per shift type. This is an open question for the student.
- **Robustness checks:** proposal Q7 plans robustness checks with race as the protected attribute and a temporal shift. These are not in the current spec. Right now `SEX` is hard-coded as the protected attribute in `src/data.py`.
- **Model family:** gradient-boosted trees (LightGBM). The proposal feedback on Q6 asked which models would be studied.

## Phase 1: Data and baseline

**What was built:**
- `src/data.py`:
  - `load_state` downloads a state through folktables, applies `ACSIncome.df_to_pandas`, and caches the result as `data/processed/<state>.pkl`.
  - `get_split` makes the stratified 80/20 split and subsamples 20,000 training rows.
- `src/models.py`:
  - `make_lgbm` holds the one LightGBM configuration.
  - The baseline trainer saves models to `models/` with joblib.
  - `evaluate` returns accuracy, the DP gap and the EO gap.
- `src/checks.py`: `python -m src.checks phase1` trains on CA and evaluates on CA, TX, FL, NY and PA. It writes `results/phase1_sanity.csv`.

**Decisions:**
- **The split is stratified on the label only, not on label × SEX:** the spec says "stratified", and the label is the usual meaning. Every state has thousands of test rows per sex, so the group proportions barely move anyway.
- **The 20,000-row subsample is drawn without replacement with `numpy.random.default_rng(SEED)`:** it is simple and reproducible, and every source state trains on the same amount of data.
- **The test split is used in full:** as specified, to get the most precise target-side estimates.
- **SEX stays a model feature,** as specified. `a = SEX` is read from the same column.
- **LightGBM is `LGBMClassifier(n_estimators=100, random_state=SEED, verbose=-1)`:**
  - The spec asks for defaults.
  - `random_state` fixes the seed.
  - `verbose=-1` only hides log messages and does not change the model.
- **The coded categorical features stay numeric:** these are COW, SCHL, MAR, OCCP, POBP, RELP and RAC1P. This is LightGBM's default behaviour, and it is what "default settings" implies.
- **DP gap** is fairlearn's `demographic_parity_difference`, |P(ŷ=1 | male) − P(ŷ=1 | female)|.
- **EO gap** is fairlearn's `equalized_odds_difference` with its default `agg="worst_case"`, i.e. max(TPR gap, FPR gap). This is the fairlearn default and matches what `EqualizedOdds()` constrains.
- **Predictions are hard 0/1 from `model.predict`,** which uses a 0.5 threshold on the probability. Both gaps are defined on hard predictions.
- **Model cache files are named `<state>_<model>_n<N_TRAIN>_s<SEED>.joblib`:** changing N_TRAIN or SEED retrains automatically. Changing anything else, such as the LightGBM settings, requires deleting `models/` by hand.
- **The sanity-check targets are TX, FL, NY and PA,** the next four largest states after CA. They are set in `config.SANITY_TARGETS`.
- **`src/checks.py` was added beyond the requested layout:** it keeps the per-phase checks out of the main pipeline scripts.

**Checks:**
- CA → CA accuracy is 0.818, consistent with the ~80% expected.
- Deleting the models and retraining reproduces `phase1_sanity.csv` byte for byte.
- A cached rerun takes about 2 s.

**Limitations worth reporting:**
- **ACS survey weights (PWGTP) are not used:** all accuracies and gaps are unweighted sample statistics, not population estimates.
- **SEX is binary as recorded in the ACS,** so the analysis cannot speak to other gender identities.
- **The ACSIncome task applies folktables' fixed filters:** age > 16, PINCP > 100, WKHP > 0, PWGTP ≥ 1. The population is therefore employed adults with some income.
- **Large states use only a small part of their training data:** CA trains on 20,000 of its ~156,500 training rows (about 13%). This keeps sources comparable, but each model is weaker than it could be.
- **Only one split seed is used,** so seed-to-seed variance in the gaps is not measured.

## Phase 2: Fairness fixes

**What was built:**
- `src/models.py` now has four trainers. All of them wrap the same `make_lgbm()`:
  - `baseline`
  - `reweigh`: pre-processing.
  - `expgrad`: in-training.
  - `threshold`: post-processing.
- `python -m src.checks phase2` trains all four on CA and compares the gaps on CA's test split. It writes `results/phase2_fixes.csv`.

**Decisions:**
- **Reweighing is written by hand** as w(a,y) = P(A=a)P(Y=y)/P(A=a,Y=y), as specified. The weights come from the source state's 20,000 training rows only. They are passed to LightGBM as `sample_weight`. The CA weights are:
  - men with y=0: 1.095
  - men with y=1: 0.889
  - women with y=0: 0.911
  - women with y=1: 1.164

  High-income women are up-weighted, as expected.
- **expgrad uses fairlearn's defaults** (`eps=0.01`, `max_iter=50`): the spec gives no other values, and changing them would count as tuning. Note that `eps` limits how far each group's rate may sit from the overall rate. The gap between the two groups can therefore reach about 2 × eps = 0.02.
- **ThresholdOptimizer is fit on the same 20,000 source training rows the baseline was trained on:** the spec names no separate data for this, and holding out more source data would change the design.
- **The threshold model reuses the cached baseline** (`prefit=True`): post-processing is supposed to adjust an already-trained model, and reuse also keeps it consistent with the baseline.
- **expgrad and threshold produce randomized predictions.** Both are called with `random_state=SEED` at predict time, so the same input always gives the same output across reruns.
- **The threshold model needs each person's SEX at prediction time,** because it applies a separate threshold per group. This is not an extra requirement here, since SEX is already a model feature.

**Check (CA test split, n = 39,133):**

| model | accuracy | dp_gap | eo_gap |
|---|---|---|---|
| baseline | 0.818 | 0.128 | 0.062 |
| reweigh | 0.818 | **0.067** | 0.014 |
| expgrad | 0.818 | 0.097 | **0.031** |
| threshold | 0.817 | 0.081 | **0.017** |

- **Each fix reduces the gap it targets:** reweigh the DP gap, expgrad and threshold the EO gap. No tuning was needed.
- **On the training rows the targets are nearly met:** expgrad's EO gap is 0.018 and threshold's is 0.003. Both grow on the test split, which is normal train-to-test slippage.
- **Deleting all CA models and retraining reproduces the table exactly.**

**Observations worth reporting:**
- **None of the fixes costs measurable accuracy in CA** (0.817–0.818).
- **reweigh also cuts the EO gap,** to 0.014, even though it targets DP. In CA it does better on EO than expgrad.
- **expgrad's test EO gap is the largest of the three fixes,** because its constraint is only enforced on the training data.

**Limitations worth reporting:**
- **Fairness slips before any shift:** each fix satisfies its constraint on training data, and the gap already grows on same-state test data. This is why Phase 3 measures change relative to the source state's *test* gap, not its training gap. That way delta isolates the effect of moving to another state.
- **The thresholds were picked on rows the baseline was trained on,** where its probabilities are over-confident (train accuracy 0.853 against test 0.818). A held-out calibration set would be cleaner but would reduce the training data.
- **expgrad is only checked at fairlearn's default eps,** so the results say nothing about stricter or looser constraints.

## Between Phase 2 and Phase 3: changes the student requested

The student asked for two changes after Phase 2:
- keep the race robustness check from the proposal possible;
- use more than one measure per kind of shift where possible.

**Protected attribute is now a setting:**
- **`config.PROTECTED` defaults to `"SEX"`.** `PROTECTED=RAC1P python -m ...` runs the race version without editing any file.
- **Race is reduced to two groups: White (RAC1P = 1) vs everyone else (all other codes).** The pipeline compares exactly two groups, and this split keeps every person in the data. It is still to be confirmed by the student; see the open questions below.
- **Race results go to `results/rac1p/` and `figures/rac1p/`,** so they never overwrite the main SEX results.
- **Model cache files now include the attribute in their name.** The CA models were retrained after the rename, and the Phase 1 and 2 tables came out identical.
- **The split is still stratified on the label only,** so SEX and race runs use exactly the same train/test rows.

**Second shift measures** (the first measure in each pair is the main one from the spec):

| kind of shift | main measure | second measure | why this second measure |
|---|---|---|---|
| covariate | `cov_shift`: domain-classifier AUC within each group | `cov_shift_tvd`: mean per-feature total variation distance within each group | It uses no model and looks at one feature at a time. If both agree, the result does not depend on the classifier. If they disagree, combinations of features are what differ. |
| base rate | `base_rate_shift`: change in the *gap* between the groups' P(Y=1) | `label_shift`: mean change in each group's own P(Y=1) | This is the label shift used by Gardner et al. (2023), which proposal Q8 says will be compared. A state can shift both groups' rates without changing the gap. |
| Y\|X | `yx_shift`: mean \|p_s(x) − p_t(x)\| | `yx_disagree`: share of target people whose 0/1 decision differs between the two models | Both gaps are computed on 0/1 decisions, not probabilities. A large probability change that does not cross 0.5 does not move a gap. |

**Effect on Phase 4:** it will now have 4 models × 2 gaps × 6 measures = 48 correlations, not 24. The 24 using the spec's main measures stay the primary analysis. The other 24 are a robustness check. All 48 are exploratory, with no correction for multiple tests.

## Phase 3: Transfer matrix and shift measures

**What was built:**
- `src/run_transfer.py` makes the transfer matrix and the outcome file:
  - For each source state it trains (or loads) the 4 models and evaluates them on all 15 test splits.
  - It appends each source's rows to `results/transfer.csv` (900 rows) and skips sources already in the file.
  - It shows a tqdm progress bar and prints the time per source, about 20 s each and about 5 min in total.
  - It then writes `results/deltas.csv` (840 rows = 210 ordered pairs × 4 models), with delta = target gap − source's own test gap.
- `src/shift.py` writes `results/shift.csv` (210 ordered pairs) with the 6 shift measures plus diagnostics: the per-group AUCs and the sample size used. It takes about 7 min.
- `python -m src.checks phase3` prints group sizes, noise levels, summary statistics and warnings.

**Decisions:**
- **Both covariate measures are computed once per unordered pair and copied to both directions:** they are symmetric by definition, and this halves the compute.
- **Each pair's random sample comes from `default_rng([SEED, i, j])`:** every pair gets its own reproducible draw, independent of run order.
- **The domain classifier is `make_lgbm()`:** it is the same LightGBM as everywhere else, and the spec says "LGBM". The classifier sees all 10 features. Within one sex group SEX is constant and therefore harmless.
- **`cov_shift_tvd` uses one fixed sample size, 3,119 rows per group per state** (the smallest group in any test split, AZ women). Total variation distance is inflated in small samples, especially for features with hundreds of codes like OCCP and POBP. With an equal n, that inflation is the same for every pair.
- **TVD skips features that are constant in both samples** (e.g. SEX inside a sex group): they would add a 0 to every pair and only dilute the average.
- **Base rates are computed on each state's test split,** as specified.
- **`yx_disagree` thresholds probabilities at 0.5,** the same rule `model.predict` uses for the gaps.
- **`deltas.csv` is a separate file instead of extra columns in transfer.csv:** that keeps transfer.csv exactly in the spec's format.
- **`shift.csv` is recomputed in full on each run (about 7 min)** instead of appending: there is no crash risk worth the extra code.

**Results summary:**
- **Groups are large enough everywhere.** The smallest (sex, label) test cell is AZ women with income > $50K, n = 828. No state is below the 500 warning level.
- **Fairness gaps change in both directions after transfer.** Mean delta is close to 0 for every model. The EO gap gets worse in:
  - 68% of pairs for baseline;
  - 70% for threshold;
  - 55% for both expgrad and reweigh.

  The median delta_eo is +0.011 for baseline and threshold, and +0.003 for expgrad and reweigh.
- **Deltas range from about −0.08 to +0.08.** Their spread across pairs (sd) is 0.026–0.030 for delta_dp and 0.018–0.025 for delta_eo.

**Problems found (raised with the student, not fixed):**
1. **`cov_shift` is dominated by place of birth (POBP).** AUCs run 0.83–0.98, so states are almost perfectly separable. In 4 checked pairs, POBP carried 70–88% of the classifier's gain, because 31–74% of residents were born in their own state. Without POBP the same pairs score 0.53–0.67. As implemented, cov_shift mostly measures "who was born here", and it sits near its ceiling. POBP affects `cov_shift_tvd` too.
2. **The deltas are close to the noise level.** A conservative standard error of one delta is about 0.013 for DP and 0.022 for EO. That is about half the spread of delta_dp and roughly equal to the spread of delta_eo. Much of the pair-to-pair variation in delta_eo may be test-set sampling noise. This weakens every Phase 4 correlation towards 0, as proposal Q5 anticipated. The SE uses the worst-case variance of 0.25, so the true noise is somewhat smaller.
3. **`yx_shift` has a noise floor of about 0.053.** Two CA baselines trained on different 20,000-row CA samples differ by 0.053 on CA test, with 5.8% of decisions flipping. Observed values are 0.058–0.151, so the bottom of the range is mostly training noise.
4. **The second Y|X measure is redundant:** `yx_shift` and `yx_disagree` correlate at rho = 0.98. `yx_shift` also correlates with `label_shift` (0.75). This is expected, because a model trained in a state with a different base rate predicts differently on the same people. Y|X shift and label shift are therefore not cleanly separable with these measures.
5. **`cov_shift` and `cov_shift_tvd` agree only moderately (0.65).** `base_rate_shift` is nearly unrelated to the other measures (|rho| ≤ 0.24), which is useful: it measures something distinct.

**Limitations worth reporting:**
- **138 of 210 pairs used fewer than 5,000 rows per group for `cov_shift`** (minimum 3,119), because smaller states have fewer test rows. A cross-validated AUC is not biased by n, only noisier.
- **Pairs are not independent.** Every pair that shares a source shares that source's noisy own-test gap. Phase 4's state-level bootstrap is designed for this.
- **Y|X shift and label shift overlap,** as described in problem 4.

## Phase 3 revision: the student's decisions on the problems above

**1. Place of birth: compute both versions and report both (student's choice).**
- Two measures were added: `cov_shift_nopobp` and `cov_shift_tvd_nopobp`. They are the same covariate measures with POBP removed, computed on exactly the same random samples so that POBP is the only difference.
- POBP stays a feature of every income model, because the spec keeps all 10 ACSIncome features. It is only dropped inside these two shift measures.
- There are now 8 shift measures, so Phase 4 has 4 models × 2 gaps × 8 measures = 64 correlations. The 24 using the spec's main measures (`cov_shift`, `base_rate_shift`, `yx_shift`) remain the primary analysis. The rest are robustness checks. All are exploratory, with no multiple-testing correction.

**2. Larger test sets (approved by the student).**
- `config.TEST_ON_UNUSED_TRAIN = True`: the test set is now the 20% test split plus the train-split rows not drawn into the 20,000-row training sample. No model ever sees those rows.
- The training rows are unchanged. A model retrained on the new split gave identical predictions to the cached one, so the cached models are still valid.
- **Effect on test size:** CA went from 39,133 to 175,665 rows and AZ from 6,656 to 13,277. Large states gain the most.
- **Phase 1 and 2 on the new test sets:**
  - CA baseline accuracy is 0.819.
  - reweigh still cuts DP, from 0.129 to 0.066.
  - expgrad still cuts EO, from 0.064 to 0.024.
  - threshold still cuts EO, from 0.064 to 0.011.

  This is the same picture as before, and the fixes look slightly better on EO with less noise.
- **Caveat for the report:** the extra rows are a random part of the original 80% train split, which was itself stratified on the label. The enlarged test set is therefore still a random, representative sample of the state.
- The earlier Phase 3 outputs (small test sets) were moved out of `results/` and regenerated. The Phase 3 numbers in the previous section describe the old test sets.

**3. Race grouping: White vs non-White (student said "whichever works better").** This was decided on group sizes in the enlarged test sets:
- **White vs Black:** high-earning Black residents number only 132 in AZ, 172 in WA, 327 in MA and 459 in MI. The EO gap's standard error would be about ±0.04, which is larger than the typical delta (about 0.02). The race check would be mostly noise.
- **White vs non-White:** every (group, label) cell has at least 665 people, and non-White people have the lower high-income rate in all 15 states.
- **Limitation:** "non-White" mixes groups with very different incomes. Its make-up varies by state; for example, the Asian share of non-White residents is 12% in NC and 44% in CA. Some of the measured race-related shift is therefore a change in *who* is in the non-White group.

**Phase 3 results after the revision.** These replace the earlier Phase 3 numbers. The run took about 6 min for the transfer matrix and about 20 min for the shift measures.
- **Noise is roughly halved.** The typical standard error of one delta fell from 0.013 to 0.008 for DP and from 0.022 to 0.012 for EO. The delta_dp warning is gone.
- **The delta_eo warning remains, but it is weaker.** Its spread (sd 0.017–0.023) is now 1.4–1.9× the noise, where before it was about 1×. EO correlations will still be weakened by noise.
- **Every pair now reaches the full 5,000 rows per group for the covariate measures,** and TVD uses n = 5,000 everywhere.
- **The no-POBP measures behave as intended:**
  - The AUC without POBP ranges 0.54–0.76 (sd 0.041), against 0.84–0.98 with POBP.
  - The classifier and TVD versions without POBP agree strongly (rho = 0.90).
  - With POBP, the classifier version barely tracks its own no-POBP version (rho = 0.23).

  So `cov_shift` as specified mostly measures birthplace, while the two no-POBP measures agree with each other.
- **Outcomes have the same pattern as before.** The EO gap gets worse in:
  - 66% of pairs for baseline;
  - 77% for threshold;
  - 60% for reweigh;
  - 56% for expgrad.

  The median delta_eo is 0.006 for baseline, 0.010 for threshold, 0.005 for reweigh and 0.002 for expgrad. Median delta_dp is about 0 for all models.
- **The Y|X conclusions are unchanged:**
  - `yx_shift` and `yx_disagree` are still redundant (rho = 0.98).
  - `yx_shift` still overlaps with `label_shift` (rho = 0.75).
  - The `yx_shift` noise floor of about 0.053 (from the earlier CA check) still applies.

## Phase 4: Analysis

**What was built:** `src/analyze.py` writes `results/correlations.csv` (64 rows) and prints readable tables. It runs in about 10 s.
- For each model × {delta_dp, delta_eo} × shift measure it computes the Spearman rho over the 210 ordered pairs. That is 4 × 2 × 8 = 64 correlations.
  - **Primary, 24 correlations:** the spec's three measures (`cov_shift`, `base_rate_shift`, `yx_shift`).
  - **Secondary, 40 correlations:** the five robustness measures.
- **95% CI:** a state-level bootstrap with 1,000 rounds, seeded. Each round:
  1. Draw 15 states with replacement.
  2. Keep every pair whose source and target were both drawn. A pair is repeated count(source) × count(target) times.
  3. Recompute rho.

  The CI is the 2.5th–97.5th percentile of the 1,000 rhos.
- **"Predictive"** means rho ≥ 0.5 and a CI that excludes 0. The analysis is labelled exploratory: 64 tests with no multiple-comparison correction.

**Decisions:**
- **All 64 combinations use the same 1,000 state resamples:** CIs are then comparable across combinations, and the run is faster.
- **Pairs where a state is paired with itself never appear:** they are not in the data (delta is only defined for source ≠ target). A state drawn twice therefore does not create self-pairs.
- **Ties from duplicated rows are handled by scipy's average ranks.** All 1,000 rounds gave a valid rho for every combination.
- **No p-values are reported:** the usual Spearman p-value assumes the 210 pairs are independent, and they are not. The state bootstrap CI is the uncertainty measure.
- **The CSV has an extra `ci_excludes_0` column,** so weaker but non-zero associations are visible as well. They are marked "+" in the printed tables.

**Results:**
- **0 of 64 combinations are predictive (0 of 24 primary).** No shift measure reaches rho ≥ 0.5.
- **delta_dp:** every rho lies between −0.01 and +0.10, and every CI includes 0. This holds for all models and all measures.
- **delta_eo, baseline:** the weak positive associations have CIs that exclude 0:
  - `yx_shift`: +0.36 [+0.12, +0.55]
  - `yx_disagree`: +0.37
  - `label_shift`: +0.29
  - `cov_shift_nopobp`: +0.27
  - `cov_shift_tvd`: +0.26
  - `cov_shift_tvd_nopobp`: +0.25
- **delta_eo, the three fixes:** every CI includes 0. reweigh ranges from −0.10 to +0.02, expgrad from +0.01 to +0.17, and threshold from −0.02 to +0.21.

  This weakly suggests the answer depends on the method: shift relates to the EO change for the unfixed model, not for the fixed ones.
- **Against the proposal's hypotheses:**
  - **H1** (delta_dp tracks covariate shift): not supported. rho is +0.03 for `cov_shift` and at most +0.09 without POBP.
  - **H2** (delta_eo tracks base-rate shift): not supported. rho is between −0.06 and +0.08.
  - **H3** (delta_eo is least predictable under Y|X shift): for the baseline, `yx_shift` is actually the *strongest* EO association (+0.36). For the fixes it is near 0.

**Diagnostic finding: why DP shows nothing.** This was run after seeing the results, with code kept outside the pipeline.
- **The gap changes are largely directional.**
  - Additive "which source" + "which target" effects explain 92–93% of the variance in delta_dp for every model.
  - delta_dp(s→t) correlates about −0.85 with delta_dp(t→s).
  - For delta_eo this is weaker: R² is 0.52 for baseline, 0.63 for threshold, 0.73 for expgrad and 0.85 for reweigh.
- **The spec's shift measures are symmetric (distances).** `cov_shift` and `base_rate_shift` give s→t and t→s exactly the same value, and `yx_shift` nearly so (r = 0.91).

  A symmetric predictor cannot track an outcome that flips sign when the direction reverses. The DP null result is at least partly structural.
- **A signed base-rate shift**, (p_t,1 − p_t,2) − (p_s,1 − p_s,2), i.e. `base_rate_shift` without the absolute value, gives:
  - rho ≈ +0.79 to +0.86 with delta_dp for all four models;
  - rho = +0.49 (reweigh), +0.46 (expgrad), +0.25 (threshold) and +0.13 (baseline) with delta_eo.

  Moving to a state whose male–female income gap is larger raises the model's DP gap, even for the fixed models. This was **not** part of the pre-specified design, and it was found *after* looking at the results. If it is reported, it must be labelled post-hoc. No bootstrap CIs have been computed for it yet. Whether to add it to the formal analysis is the student's decision.
- **Taking absolute values of delta** (does the gap *change* more, in either direction?) does not help: rho is between −0.05 and +0.16 for `base_rate_shift` and `yx_shift`.

**Limitations worth reporting:**
- **The primary shift measures cannot capture direction,** so for DP they answer a slightly different question from "does fairness get worse".
- **The EO outcomes are still noisy** (spread is 1.4–1.9× the conservative noise). Some associations may be attenuated, though a noise ceiling of about 0.8 means rho ≥ 0.5 was still reachable.
- **The analysis is exploratory, with 64 tests and no correction.** With that many tests, a few CIs would exclude 0 by chance. All six such cases are for baseline × delta_eo and point the same way, which makes chance a less likely explanation.

## Phase 4 addendum: the post-hoc signed measure (student approved: "Add it and continue")

- **`signed_base_rate_shift` = (p_t,1 − p_t,2) − (p_s,1 − p_s,2)** was added to `src/shift.py`. In `src/analyze.py` it is a third measure set, `measure_set = "posthoc"`. The code and both docstrings say it was added after the results were seen.
- **Recomputing `shift.csv` reproduced all existing columns exactly,** which doubles as a reproducibility check of Phase 3.
- **`correlations.csv` now has 72 rows** (64 + 8). The `primary` column was replaced by `measure_set` ∈ {primary, secondary, posthoc}.
- **Results with state-bootstrap CIs:**
  - **delta_dp — predictive for all four models:**
    - baseline: +0.86 [0.66, 0.94]
    - reweigh: +0.79 [0.48, 0.92]
    - expgrad: +0.84 [0.57, 0.94]
    - threshold: +0.84 [0.58, 0.94]
  - **delta_eo — CI excludes 0 for two models, but rho < 0.5:**
    - reweigh: +0.49 [0.16, 0.73]
    - expgrad: +0.46 [0.17, 0.72]
  - **delta_eo — CI includes 0:**
    - baseline: +0.13 [−0.28, 0.48]
    - threshold: +0.25 [−0.04, 0.53]
- **Totals:** 4 of 72 combinations are predictive. All 4 are post-hoc; 0 of the 24 primary combinations are predictive.
- **Interpretation caution:** a classifier's DP gap tends to follow the true income gap between the groups in whatever state it is evaluated in. The strength of this link is therefore partly expected and not a surprising discovery. What it shows is that none of the fixes, including reweigh, which equalises base rates in the *source* training data, stops the DP gap from following the *target* state's base rates.

## Phase 5: Figures

**What was built:** `src/figures.py`, run as `python -m src.figures` (about 5 s). It writes each figure as a PNG (300 dpi) and a PDF (vector, for LaTeX) to `figures/`. All figures are 3.4 in wide, the single-column width of a two-column paper, with 6–7 pt fonts.
- **`heatmap_delta_eo_baseline`:** a 15 × 15 grid with the source (trained) state as rows and the target (deployed) state as columns. Colour shows the baseline's delta_eo.
  - The diverging scale runs blue (gap shrank) → grey (0) → red (gap grew) and is symmetric around 0.
  - The diagonal (no delta) is hatched.
- **`scatter_shifts`:** baseline only, with 2 rows (Δ DP, Δ EO) × 4 columns. Each panel shows its Spearman rho; a * marks a CI that excludes 0.
- **`correlations`:** rho with 95% state-bootstrap CIs, grouped by fix. There is one panel per gap, plus a dashed line at the 0.5 threshold and a solid line at 0.

**Decisions:**
- **The figures show the 3 primary measures plus the post-hoc one, not all 9 measures:** 9 measures would be unreadable at single-column width. The 5 secondary measures are in `results/correlations.csv` and the printed tables. They can go in a table or appendix.
- **The scatter grid has 4 columns instead of the spec's 3,** because the post-hoc measure was added. Without it, the figure could not show why DP has no association with the primary measures.
- **The post-hoc measure is drawn in neutral grey with an open marker,** so readers can see it was not part of the original design.
- **Colours** are blue, orange and aqua from a validated categorical palette. They were checked with a colour-blindness validator: every pair passes both the colour-blind separation check and the normal-vision check.
  - The first choice, with yellow, failed (yellow and orange were too close), so the post-hoc measure was moved to grey.
  - Each measure also has its own marker shape (circle, square, triangle, diamond), so the figures still work in greyscale print.
- **The heatmap uses a two-hue diverging map with a grey midpoint, not a rainbow:** the sign of the change is what matters, and grey reads as "no change".
- **The heatmap cells carry no numbers:** 210 numbers would be illegible at this size. The exact values are in `results/deltas.csv`.
- **Rho values are read from `correlations.csv`, not recomputed,** so the figures always match the table.

**Limitations worth reporting:**
- **The scatter plot shows the baseline only,** as specified. The fixed models' patterns are visible only in the correlation figure.

## Phase 6: Confirmatory checks (specified Dec 8, before running)

These checks were written down and committed **before** any of them was run, so they are confirmatory rather than further exploration. They run from a separate script, `src/confirm.py`, and write only to `results/confirm/`; the original pipeline and results are unchanged.

**C1. Out-of-sample test of `signed_base_rate_shift`.** The measure was found post hoc on the 2018 data for the 15 largest states. It is re-tested on pairs it has never seen:
- **C1a:** ACS **2019**, same 15 states, seed 0 (210 new ordered pairs).
- **C1b:** ACS 2018, the **next 10 most populous states** (TN, IN, MO, MD, WI, CO, MN, SC, AL, LA), seed 0 (90 new ordered pairs, all within the new states).
- **Success rule (each of C1a, C1b):** Spearman rho with delta_dp ≥ 0.5 and the 95% state-bootstrap CI excludes 0, for **at least 3 of the 4 models**.

**C2. Seed robustness.** Rerun the 2018 15-state pipeline with seeds 0–4 (seed changes the train/test split, the 20,000-row subsample, LightGBM, and the randomized predictions of ExpGrad and Threshold). Seed 0 must reproduce the original `deltas.csv` exactly.
- Deltas and the seed-dependent shift measures (`base_rate_shift`, `signed_base_rate_shift`, `yx_shift`) are recomputed per seed and averaged over seeds. `cov_shift` is a property of the two states' populations, not of the models, and is the most expensive measure, so the seed-0 values are reused.
- **Success rule:** in the seed-averaged data, 0 of the 24 primary correlations are predictive, and `signed_base_rate_shift` is predictive for delta_dp for at least 3 of 4 models. Also reported: the same counts for each seed separately, and the mean and SD of delta_eo per model across seeds.

**C3. A label-free measure for EO.** Revised from the first plan: the DP gap needs only predictions and group membership, so delta_dp can already be **measured** on unlabelled target data. A label-free *predictor* of delta_dp would be circular. EO needs labels, so the useful question is whether a label-free measure predicts delta_eo.
- **`pred_base_rate_shift`** = (signed M−F gap in the source baseline's mean predicted probability on the target test set) − (the same on the source test set). It needs no target labels.
- **Success rule:** rho with delta_eo ≥ 0.5, CI excludes 0, for at least 3 of 4 models (2018, 15 states, seed 0). Expectation: likely to fail, since even the labelled signed measure reaches only 0.13–0.49 for delta_eo. Its rho with delta_dp is reported for reference only.

**C4. Temporal transfer (the check dropped from the proposal).** The seed-0 2018 models for the 15 states are evaluated on the **same state's 2019 data** (all 2019 rows are new people). delta_time = gap on 2019 data − gap on the 2018 home test set.
- **Expectation (from Ding et al. 2021):** temporal changes are smaller than cross-state changes.
- **Success rule:** median |delta| for temporal transfer is below the median |delta| for cross-state transfer (2018, seed 0), for both DP and EO, for at least 3 of 4 models.

**Deviation found while running (no change to any success rule):** from 2019 the ACS replaced the relationship variable `RELP` (codes 0–17) with `RELSHIPP` (codes 20–38), and folktables' ACSIncome still expects `RELP`. The first 2019 run therefore failed. `src/data.py` now maps `RELSHIPP` back to `RELP` using the 2018 and 2019 PUMS data dictionaries; the only information lost is that 2019 merges "roomer or boarder" with "housemate or roommate" (mapped to `RELP` 12). 2018 data is unaffected, and seed 0 still reproduces the original `deltas.csv` and `shift.csv` exactly.

**Added Dec 8, 8:50pm, after seeing C1b and C3 but before seeing the results below:**

**C5. Out-of-sample test of the label-free measure for EO.** C3 (2018, 15 states) gave `pred_base_rate_shift` rho with delta_eo of 0.39–0.68 (predictive for 2 of 4 models). Because that pattern was seen before C5 was written, C5 is a replication check, not an independent test. It uses the same measure on data it was not developed on: C1a (2019, 15 states), C1b (2018, next 10 states) and the seed-averaged 2018 data (C2).
- **Success rule (each data set):** rho with delta_eo ≥ 0.5 and the CI excludes 0, for at least 3 of 4 models.

**C6. How much of the base-rate change reaches the DP gap (descriptive, no success rule).** For each model, an OLS slope of delta_dp on `signed_base_rate_shift` over the 210 pairs (2018 seed 0, and seed-averaged), with the same state-bootstrap 95% CI. A slope of 1 means the model's DP gap changes one-for-one with the destination's change in the true M−F income gap; 0 means it is insulated. This turns the "partly mechanical" caveat into a number and compares the four models.

### Phase 6 results (run Dec 8; full output in `results/confirm/`)

**Reproduction:** seed 0 reproduced the original `deltas.csv` (840 rows) and the seed-dependent shift columns exactly (max difference 0).

| Check | Success rule | Result | Verdict |
|---|---|---|---|
| **C1a** signed measure, 2019, 15 states | rho ≥ 0.5, CI excl. 0, ≥3/4 models (Δ DP) | +0.87, +0.79, +0.83, +0.84; all CIs exclude 0 (4/4) | **Met** |
| **C1b** signed measure, 2018, next 10 states | same | Baseline +0.70 ★, Reweigh +0.52 [−0.01, 0.81], ExpGrad +0.55 [−0.00, 0.84], Threshold +0.61 ★ (2/4) | **Not met** (all four ≥ 0.5, but two CIs touch 0; only 10 states) |
| **C2** seeds 0–4, seed-averaged | 0/24 primary predictive; signed ≥3/4 | 0/24 primary; signed +0.84 to +0.90 (4/4). Same pattern in **every** seed separately | **Met** |
| **C3** label-free `pred_base_rate_shift` vs Δ EO (2018 s0) | ≥3/4 | +0.39, +0.54 ★, +0.68 ★, +0.48 (2/4) | **Not met** |
| **C5** label-free vs Δ EO, replication | ≥3/4 in each data set | 2019: 1/4 (ExpGrad +0.67); next 10: 0/4 (+0.07 to +0.42); seed-mean: 2/4 (Reweigh +0.53, ExpGrad +0.60) | **Not met** |
| **C4** temporal vs cross-state | median \|Δ\| smaller, DP and EO, ≥3/4 | DP 0.003–0.006 vs 0.016–0.019; EO 0.004–0.006 vs 0.011–0.015 (4/4 for both) | **Met** |

**C2 extra:** mean Δ per model is stable across seeds (SD over seeds ≤ 0.0011 for Δ DP and ≤ 0.0023 for Δ EO). Seed-averaged mean Δ EO: Baseline 0.0105, Reweigh 0.0034, ExpGrad 0.0070, Threshold 0.0125. Threshold still loses the most EO fairness.

**C4 extra:** temporal transfer costs about 0.6 accuracy points (cross-state about 1.6), and the mean temporal Δ is close to zero for both gaps (−0.004 to +0.001).

**C6 (descriptive) pass-through slope of Δ DP on the signed base-rate shift:**

| Model | 2018 seed 0 | Seed-averaged | R² (seed-avg) |
|---|---|---|---|
| Baseline | 0.95 [0.67, 1.17] | 0.88 [0.69, 1.04] | 0.82 |
| Reweigh | 0.71 [0.47, 0.88] | 0.69 [0.53, 0.81] | 0.73 |
| ExpGrad | 0.77 [0.53, 0.94] | 0.75 [0.58, 0.87] | 0.78 |
| Threshold | 0.82 [0.60, 0.99] | 0.78 [0.60, 0.90] | 0.79 |

The baseline's DP gap moves almost one-for-one with the destination's change in the true M−F income gap. The interventions pass through less (about 0.7–0.8), Reweigh least, but the intervals overlap with the baseline's, so the difference between models is suggestive, not established.

**What changes in the conclusions:**
1. **The signed base-rate finding is now confirmed out of sample in time** (2019, 4/4 models, rho nearly identical to 2018) **and robust to seed** (every seed). On 10 smaller states it holds in direction and size but misses the CI rule for 2 models. Report it as post hoc, confirmed on 2019 data, partially confirmed on new states.
2. **The 0/24 primary result is robust:** it holds in all five seeds.
3. **No label-free predictor of Δ EO meets the rule** in any data set, although the label-free measure is positively associated with Δ EO in every data set (rho +0.07 to +0.68). EO change remains the open problem.
4. **Temporal transfer is 3–5× gentler than cross-state transfer,** replicating Ding et al. This closes the "temporal check not done" gap from the proposal.
5. **Δ DP is directly measurable on unlabelled data** (it needs no labels), so the practical claim should be "DP change can be audited without labels, and is largely explained by the change in the true income gap"; EO is the case that would need prediction.

### Post-hoc follow-up (Dec 8, descriptive): is delta EO real or noise?

Written after all Phase 6 results were seen; it tests no predictor, so it was not pre-registered. Question: is the unpredictable delta EO mostly measurement noise, or a stable pattern that no measure captures? If a pair's delta is noise, it should not repeat across seeds or across years.

`python -m src.confirm reliability` → `results/confirm/repeatability.csv`. Spearman correlation of each pair's delta between runs:

| Model | Δ DP seed-to-seed | Δ DP 2018 vs 2019 | Δ EO seed-to-seed (range) | Δ EO 2018 vs 2019 |
|---|---|---|---|---|
| Baseline | 0.92 | 0.86 | 0.71 (0.53–0.83) | 0.64 |
| Reweigh | 0.93 | 0.83 | 0.78 (0.74–0.83) | 0.79 |
| ExpGrad | 0.92 | 0.84 | 0.73 (0.62–0.85) | 0.76 |
| Threshold | 0.91 | 0.87 | 0.54 (0.38–0.67) | 0.44 |

**Reading:** delta EO is clearly repeatable, including across years, which involve entirely different people. It is therefore mostly a real, stable property of the state pair, not noise. The earlier caution that "delta EO is only 1.4–1.9× its measurement noise, so there may be little to predict" does not hold: most of the variation is real. Together with the state-effects R² of 52–85%, this means delta EO is driven by which states are involved, in a way none of the tested measures capture. Threshold is the least repeatable (0.44–0.54), consistent with its thresholds being fitted on over-confident training scores.

## Phase 7: Label-free EO estimators (specified Dec 8, 11:30pm, before running)

**Motivation:** delta EO is repeatable (a real property of the state pair) but no shift *distance* predicts it. A useful predictor cannot use individual target labels, since with labels one would simply measure EO. Two estimators follow from theory; both are fixed here before any is computed.

For model m trained in S, let ŷ be its decisions and p the **source baseline's** predicted probabilities, computed on a test set. Treating p as a stand-in for the unknown labels, the estimated rates for group g are TPR̂_g = Σ p·ŷ / Σ p and FPR̂_g = Σ (1−p)·ŷ / Σ (1−p), and EÔ = max(|TPR̂_M − TPR̂_F|, |FPR̂_M − FPR̂_F|).

- **E1 `eo_est_shift` (label-free):** EÔ on T's test set − EÔ on S's test set. It is exact if P(Y|X) is the same in both states (pure covariate shift) and p is calibrated.
- **E2 `eo_est_shift_br` (aggregate statistics only):** as E1, but within each group p is first shifted on the logit scale so that its mean equals that group's true base rate in the state concerned (T, or S for the source term). It also corrects for label shift and needs only each sex's income rate, a published aggregate, not individual labels.

**Data sets:**
- **H1 (fresh, never examined):** ACS 2019, the next 10 states, seed 0 (90 pairs). The run is created for this phase.
- **H2:** ACS 2019, the 15 main states, seed 0. Its delta EO values were seen in Phase 6, but these measures have never been computed on it.
- **Also reported:** 2018 main (seed 0) and 2018 next 10.

**Success rule (separately for E1 and E2):** rho with delta_eo ≥ 0.5 and the 95% state-bootstrap CI excludes 0, for at least 3 of 4 models, in **both** H1 and H2. Rho with delta_dp is reported for reference only.

### Phase 7 results (run Dec 8, 11:45pm; `results/confirm/eo_estimator_correlations.csv`)

Spearman rho with **delta_eo** (★ = predictive):

| Data | Measure | Baseline | Reweigh | ExpGrad | Threshold | Predictive |
|---|---|---|---|---|---|---|
| **H1** 2019 next 10 (fresh) | E1 label-free | +0.56 ★ | +0.84 ★ | +0.51 ★ | +0.26 | 3/4 |
| | E2 base-rate adjusted | +0.71 ★ | +0.83 ★ | +0.72 ★ | +0.50 (CI excl. 0, rho just under 0.5) | 3/4 |
| **H2** 2019 main 15 | E1 | +0.62 ★ | +0.62 ★ | +0.69 ★ | +0.59 ★ | 4/4 |
| | E2 | +0.86 ★ | +0.80 ★ | +0.85 ★ | +0.76 ★ | 4/4 |
| 2018 main 15 | E1 | +0.61 ★ | +0.66 ★ | +0.79 ★ | +0.65 ★ | 4/4 |
| | E2 | +0.80 ★ | +0.82 ★ | +0.86 ★ | +0.80 ★ | 4/4 |
| 2018 next 10 | E1 | +0.49 | +0.47 | +0.57 ★ | +0.35 | 1/4 |
| | E2 | +0.86 ★ | +0.72 ★ | +0.78 ★ | +0.76 ★ | 4/4 |

**Verdict:** both E1 and E2 **meet the pre-registered rule** (at least 3/4 in both H1 and H2). E2 is the stronger and more consistent one: rho 0.71–0.86 in every data set for Baseline, Reweigh and ExpGrad, and 0.50–0.80 for Threshold.

**Reading:**
- The EO change can be anticipated **without individual target labels**, by combining the target's unlabelled features with each group's aggregate income rate.
- The distance measures failed because EO change depends on how a *specific model's* decisions meet the new population, not on how different the populations are overall.
- Adding the base-rate correction (E2) improves on E1 in almost every cell, so label shift matters for EO as well as covariate shift.
- Threshold is the hardest to anticipate, consistent with its lower repeatability.
- E2 is near the repeatability ceiling: the 2018 vs 2019 rho of delta EO itself is 0.44–0.79.

**Caveat:** E1 and E2 are model-based plug-in estimates, not properties of the two populations alone. They need the deployed model, the source baseline and (for E2) published group base rates.

## Phase 8: E2 with last year's base rates (specified Dec 9, 8:45pm ET, before running)

**Why:** in Phase 7, E2 took each target state's group base rates from the same 2019 test labels that delta EO is scored on. A real auditor would not have those; they would use the most recent published figures. This check replaces them with last year's.

**Measure `eo_est_shift_br_lag` (E2-lag):** identical to E2, except that for each *target* state the group base rates come from that state's full **2018** ACS sample. The source term keeps the source's own 2019 test rates, which the model owner has. Code: `python -m src.eo_estimate --lagged`.

**Data sets:** the same as Phase 7's H1 (2019, next 10 states) and H2 (2019, 15 main states), seed 0.

**Success rule:** the Phase 7 rule. rho with delta_eo ≥ 0.5 and the 95% state-bootstrap CI excludes 0, for at least 3 of 4 models, in **both** H1 and H2. If it fails, the report must say that E2's performance depends on current-year base rates.

### Phase 8 results (run Dec 9 on the student's machine; `results/confirm/eo_estimator_lag_correlations.csv`)
2018 group rates differ from 2019 by 2.46 pp on average (max 3.28) in the main states and 2.74 pp (max 4.47) in the next 10.

| Data | Baseline | Reweigh | ExpGrad | Threshold | Predictive |
|---|---|---|---|---|---|
| H1 2019 next 10 (fresh) | +0.71 ★ | +0.85 ★ | +0.70 ★ | +0.503 ★ | 4/4 |
| H2 2019 main 15 | +0.86 ★ | +0.81 ★ | +0.84 ★ | +0.77 ★ | 4/4 |

**Verdict:** passes. E2 works as well with last year's base rates as with the current sample's, so it needs only figures an auditor could look up.

## Post hoc, exploratory: size of the change (`python -m src.abs_delta`)
Does a distance predict |delta|? `base_rate_shift` = |b_T − b_S| predicts |delta_dp| for all four models (rho +0.64 [0.26, 0.83], +0.55 [0.13, 0.77], +0.63 [0.27, 0.82], +0.61 [0.17, 0.81]; Baseline/Reweigh/ExpGrad/Threshold). Covariate and Y|X distances do not (rho ≤ 0.16), and no distance predicts |delta_eo| (rho −0.05 to +0.21). Reading: for DP the distance captures the size of the change; only the direction is lost.
