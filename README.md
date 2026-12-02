# Hour Detective — Project Effort Predictor

A machine learning pipeline (or just data pipeline) that predicts the approved Hackatime hours (`hours_spent`) for Hack Club projects based on their Git history, codebase structure, media assets, documentation, and live deployment metadata. (their contain in haggle public dataset we don't crawl your project)

More detail about requirement check out this [haggle](https://haggle.hackclub.com/competitions/hour-detective/)

## How It Works

Because the evaluation metric is **RMSLE** (Root Mean Squared Logarithmic Error), the model trains directly on the log-transformed target `log1p(hours_spent)` using a **5-Fold Stratified Cross-Validation** scheme (stratified by `hours_bucket`) and maps predictions back via `expm1`, clipped to `[0.1, 140.7]`.

### Key Engineered Features
To separate genuine iterative development from inflated timers or bulk initial uploads, the pipeline extracts domain-specific signals:
- **Iterative Effort vs. Bulk Upload:** Incremental lines of code excluding the first commit (`lines_of_code * (1 - pct_code_in_first_commit)`), meaningful non-generic commits, code retention ratio (`lines_of_code / lines_added_total`), and commit density per active day.
- **Non-Code & Media Effort:** Total media asset count (images, audio, 3D models, fonts) to account for game and design-heavy builds.
- **Project Polish & Documentation:** Composite polish score (tests, CI/CD, Docker, backend, database, custom domain, responsiveness, license, docs) and README richness score. (which almost every project will have)
- **Missingness Signals:** Explicit flags for missing Git history, dead demo links, and missing READMEs alongside native `NaN` and categorical handling in **XGBoost**.

## Repository Structure

- `prediction.py` — End-to-end training and inference script. Reads `train.csv` and `test.csv` from the working directory and outputs `predictions.csv`.
- `built_test.py` — Local helper script that samples 20 random rows from `train.csv` to simulate `test.csv` for offline verification.

## How to Run

### 1. Local Testing (Deverlopment)
Place `train.csv` in the repository root, generate a sample test split, and run inference:

```bash
python built_test.py
python prediction.py