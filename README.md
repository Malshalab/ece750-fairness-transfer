# Fairness under cross-state distribution shift (ACSIncome)

ECE 750T individual research project. A fair income classifier is trained in one US state and deployed in another. The project asks which kind of distribution shift predicts the fairness gap getting worse, and whether the answer depends on the fairness method used.

## What is in this repository

| Path | Contents |
|---|---|
| `config.py` | All settings: seed, state list, train size, protected attribute |
| `src/` | One file per step: `data`, `models`, `run_transfer`, `shift`, `analyze`, `figures`, plus `checks` (sanity checks) |
| `results/` | All result tables (CSV), so results can be checked without rerunning |
| `figures/` | The paper figures (PNG and PDF) |
| `NOTES.md` | Every design decision with its reason, results by phase, and limitations |
| `AI_USE.md` | Log of AI assistance (Claude Code) by phase |

The ACS data (`data/`) and trained models (`models/`) are not included because of their size. The commands below re-create them.

## Reproduce from scratch

Requires Python 3.13 (tested on 3.13.2, macOS arm64) and an internet connection for the first data download.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Phase 1: baseline sanity check (train on CA, test on CA + 4 states)
python -m src.checks phase1        # -> results/phase1_sanity.csv

# Phase 2: train the 4 models on CA, check each fix shrinks its gap
python -m src.checks phase2        # -> results/phase2_fixes.csv

# Phase 3: transfer matrix, shift measures, summary + warnings
python -m src.run_transfer         # -> results/transfer.csv, results/deltas.csv  (~6 min)
python -m src.shift                # -> results/shift.csv  (~20 min)
python -m src.checks phase3        # prints summary statistics and warnings

# Phase 4: Spearman correlations with state-bootstrap CIs
python -m src.analyze              # -> results/correlations.csv

# Phase 5: figures (PNG + PDF)
python -m src.figures              # -> figures/*.png, figures/*.pdf
```

# Phase 6: confirmatory checks (pre-registered in NOTES.md; outputs in results/confirm/)
```bash
python -m src.confirm run --year 2018 --states main --seed 0     # must reproduce results/deltas.csv
python -m src.confirm run --year 2019 --states main --seed 0     # C1a (downloads 2019 data)
python -m src.confirm temporal                                   # C4
python -m src.confirm run --year 2018 --states next10 --seed 0   # C1b
for s in 1 2 3 4; do python -m src.confirm run --year 2018 --states main --seed $s; done   # C2
python -m src.confirm summarize                                  # all tables, C3, C5, C6
```
Phase 7 (label-free EO estimators, pre-registered in NOTES.md):
```bash
python -m src.confirm run --year 2019 --states next10 --seed 0   # fresh hold-out set
for a in "2019 next10" "2019 main" "2018 main" "2018 next10"; do set -- $a; python -m src.eo_estimate --year $1 --states $2; done
python -m src.eo_estimate --summary
python -m src.confirm reliability                                 # repeatability of delta (descriptive)
```
Phase 8 (E2 with last year's published-style base rates, pre-registered in NOTES.md):
```bash
python -m src.eo_estimate --lagged    # needs the 2018 and 2019 runs above
```
Post hoc, exploratory (size of the change):
```bash
python -m src.abs_delta               # -> results/abs_delta_correlations.csv
```
Each run takes about 13 minutes on a 2-core machine (about 1.5 hours in total). 2019 data uses `RELSHIPP`, which `src/data.py` maps back to `RELP` (see NOTES.md).

**Race robustness run:** put `PROTECTED=RAC1P` in front of any command above, for example `PROTECTED=RAC1P python -m src.run_transfer`. Its results go to `results/rac1p/` and never overwrite the main SEX results.

`run_transfer` writes each source state's rows as soon as that state finishes. If it is interrupted, rerunning it skips the states already in `transfer.csv`.

Run every command from the project root.

The first run downloads the 2018 ACS 1-Year person files into `data/`, about 1.5 GB for all 15 states. Processed tables are cached in `data/processed/` and trained models in `models/`, so later runs are fast. To start completely fresh, delete `data/`, `models/` and `results/`.

All settings are in `config.py`: the seed, the state list, the train size and the folders.

