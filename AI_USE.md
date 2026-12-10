# AI use log

AI assistant: Claude Code (model: Claude Opus 5.5, Anthropic). The student wrote the research question and the original design (from the graded proposal). The assistant wrote code to that design, ran it, and reported results back at each phase's stop point. From Phase 4 on, at the student's request, the assistant also proposed analyses: the post-hoc diagnostics (including the signed base-rate measure), the confirmatory checks (Phase 6) and the label-free EO estimators (Phase 7). Each phase below says who proposed what.

## Setup + Phase 1
- The assistant created the venv, `requirements.txt` (versions pinned after install) and `config.py`.
- It tested the folktables download on CA, which worked on the first try.
- It wrote:
  - `src/data.py`: loading, caching and the split.
  - `src/models.py`: the baseline LightGBM, model caching and the metrics.
  - `src/checks.py`: the Phase 1 sanity check.
- It ran the sanity check (CA → CA, TX, FL, NY, PA). It confirmed that results are identical after retraining and that cached reruns are fast.
- It wrote first drafts of `NOTES.md` (decisions and limitations) and `README.md` (how to reproduce).

## Proposal cross-check (after Phase 1)
- The student shared their graded proposal. The assistant compared it with the project spec.
- It copied the proposal's hypotheses (verbatim quote) and the differences between proposal and spec into `NOTES.md`.
- No code or design was changed.

## Phase 2
- The assistant added the three fairness fixes to `src/models.py`:
  - hand-written reweighing;
  - fairlearn ExponentiatedGradient with EqualizedOdds;
  - fairlearn ThresholdOptimizer on the cached baseline.
- It checked the installed fairlearn API signatures before writing the code.
- It added `phase2` to `src/checks.py` and ran it on CA. All three fixes reduced their target gap without tuning.
- It compared train-set gaps with test-set gaps to explain why expgrad's test EO gap was higher than expected. It confirmed that retraining gives identical results.
- It updated `NOTES.md` and `README.md`.

## Between Phase 2 and Phase 3 (requested by the student)
- The assistant made the protected attribute a setting (`config.PROTECTED`, with the env-var override `PROTECTED=RAC1P`). Race is coded as White vs non-White, pending the student's confirmation. Race outputs go to separate folders.
- It added a second measure for each shift type: `cov_shift_tvd`, `label_shift` and `yx_disagree`. Their definitions are in NOTES.md.
- It confirmed that the Phase 1 and Phase 2 results did not change after the refactor.

## Phase 3
- The assistant wrote:
  - `src/run_transfer.py`: the transfer matrix, appending per source and resumable, plus deltas.
  - `src/shift.py`: the 6 shift measures.
  - `phase3` in `src/checks.py`: summary statistics and warnings.
- It downloaded the 15 states (1.5 GB) and ran everything: about 5 min for the transfer matrix and 7 min for the shift measures.
- It ran two follow-up diagnostics outside the pipeline after the warnings appeared:
  - feature importance and AUC without POBP for the domain classifier;
  - the noise floor of `yx_shift`, from two CA models trained on different samples.
- It recorded the results, problems and limitations in NOTES.md and stopped for the student's decisions.

## Phase 3 revision (following the student's decisions)
- The assistant added the no-POBP covariate measures (`cov_shift_nopobp`, `cov_shift_tvd_nopobp`).
- It enlarged the test sets with the unused train rows (`config.TEST_ON_UNUSED_TRAIN`) and verified that the training rows, and therefore the cached models, were unchanged.
- It compared the White-vs-Black and White-vs-non-White race groupings on group sizes and chose White vs non-White. The student had delegated this choice; the reasons are in NOTES.md.
- It reran the Phase 1 and 2 checks, then the full transfer matrix and the shift measures, and updated NOTES.md.

## Phase 4
- The assistant wrote `src/analyze.py`: Spearman correlations, the state-level bootstrap CIs (1,000 rounds, seeded), the "predictive" flag, `results/correlations.csv` and the printed tables.
- It ran the analysis. 0 of 64 combinations were predictive.
- It ran post-hoc diagnostics outside the pipeline:
  - how directional the gap changes are (correlation with the reverse direction, and additive source/target R²);
  - a signed base-rate shift;
  - absolute deltas.

  These showed that the null DP result is largely structural. A signed base-rate shift was not added to the formal analysis; that decision was left to the student.
- It updated `NOTES.md` and `README.md`.

## Phase 4 addendum + Phase 5
- The assistant added `signed_base_rate_shift` (post-hoc, approved by the student) to `src/shift.py` and `src/analyze.py`. It recomputed the shift measures, which reproduced every existing column exactly, and reran the analysis.
- It wrote `src/figures.py`, producing the three figures as PNG and PDF.
- It checked the colours with a colour-blindness palette validator; the first palette failed and was replaced.
- It looked at the rendered figures and fixed crowded ticks, labels overlapping the data, and a legend overlapping the plot.
- It updated `NOTES.md` and `README.md`.

## Publishing the code (Dec 8)
- At the student's request, the assistant created the public GitHub repository `Malshalab/ece750-fairness-transfer` and pushed the code, results and figures to it.
- Data and trained models are excluded by `.gitignore` because of their size.
- Before pushing, it scanned the files for personal information and secrets.
- It added a "What is in this repository" section to the README.

## Phase 6: Confirmatory checks (Dec 8)
- At the student's request, the assistant (Claude) proposed four confirmatory checks (C1–C4) and, later, two more (C5–C6). It wrote each check and its success rule into NOTES.md and committed it **before** running it.
- It revised C3 before running, because a label-free predictor of Δ DP would be circular (the DP gap needs no labels).
- It wrote `src/confirm.py`, which reuses the existing pipeline with other years, states and seeds and writes only to `results/confirm/`.
- It found that 2019 ACS data replaced `RELP` with `RELSHIPP`. It checked both PUMS data dictionaries, added the code mapping to `src/data.py`, and recorded the deviation.
- It made data and model caches year-aware without changing any 2018 file names.
- It ran all checks, confirmed that seed 0 reproduces the original results exactly, and recorded the outcomes and verdicts in NOTES.md.

## Phase 7: Repeatability and EO estimators (Dec 8)
- At the student's request to investigate the unresolved EO result, the assistant measured how repeatable delta is across seeds and years (`python -m src.confirm reliability`), showing that delta EO is a stable property of the state pair rather than noise.
- At the student's request to resolve it, the assistant proposed two label-free EO estimators from theory and wrote them and their success rule into NOTES.md before computing them. It created a fresh hold-out set (2019, next 10 states), wrote `src/eo_estimate.py`, ran it, and recorded the results: both estimators met the rule.

## Report audit (Dec 9)
- At the student's request, the assistant audited the final report against the rubric and fixed the issues it found.
- It wrote `src/abs_delta.py` (post hoc, exploratory): whether the distance measures predict the *size* of the change.
- It wrote and pre-registered Phase 8 (E2 with last year's base rates, `python -m src.eo_estimate --lagged`). The Census data host was blocked in its cloud environment, so at the student's request it ran the check through Remote Control on the student's machine, and recorded the results in NOTES.md.
