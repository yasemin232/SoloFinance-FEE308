# SoloFinance | FEE308
Data Mining Final Project – Loan Approval Prediction

[Watch the presentation on YouTube](https://youtu.be/TGgeuAxxu4I)

Yasemin Özkan (24040102010) · Individual classification project, Fall 2026  
https://github.com/yasemin232/SoloFinance-FEE308

Can pre-decision financial history identify simulated approvals?
The primary metric is average precision. See the report for interpretation.

## Reproduce
1. Extract the archive. Open a terminal in the directory containing Loan.csv.
2. Use Python 3.15 and run `python -m pip install -r requirements.txt`. Select that interpreter in VS Code with the Jupyter extension or an existing Jupyter installation.
3. Open the only notebook (suffix _1.ipynb), restart its kernel and run all cells in order. It calls the adjacent _1.py module. Alternatively run `python YaseminOzkan_24040102010_SoloFinance_FEE308_1.py` for just the modelling experiment. These are alternatives, not consecutive steps.
4. results.csv contains settings, thresholds, training AP, CV means and sample SD, holdout metrics and elapsed seconds including tuning and out-of-fold prediction. audit.csv stores holdout decisions and importance.csv contains the winning weights. These outputs are replaced on rerun. Timing depends on hardware. The notebook also regenerates dictionary.csv, training.png and quartiles.png.

## Data and attribution
L. Zoppelletto, Financial Risk for Loan Approval, Kaggle, 2024, CC0. https://www.kaggle.com/datasets/lorenzozoppelletto/financial-risk-for-loan-approval
Loan.csv is included. To replace it, extract the original CSV from the Kaggle archive beside the notebook. Do not run the sample generator to recreate it. Row order matters. Seed 42 is stored in the module. No external service is used during training.

The archived proposal predates the expanded modelling criteria. The final experiment compares both full and ANOVA-selected paths. Use results only for synthetic classification.


## Report figures 3–6
The notebook regenerates correlation.png (training rows only), comparison.png (mean CV AP and sample SD), confusion.png (fixed holdout predictions) and coefficients.png (signed logistic weights). See report pages 12–13.
