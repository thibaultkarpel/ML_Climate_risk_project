"""Flood hazard in the Seine basin: code behind analysis.ipynb.

Modules, in the order the notebook uses them:
    environment  first cell: installs the pinned packages if the kernel lacks them
    config    paths, constants, colours, predictor sets, model grids
    style     matplotlib theme and table display
    data      loading, inventory and discharge-quality audit (Section 0)
    kriging   variogram, ordinary kriging, cross-validation (Section 1.5)
    upstream  upstream discharge from Hub'Eau and the upstream index (Section 1.6)
    features  model panel, leakage test, splits (Sections 2.1–2.2)
    metrics   regression and classification scores, episodes, block bootstrap
    models    Part 1 regressors: selection, ablation, back-transform, rolling origin, lead time (Sections 2.3–2.9)
    explain   SHAP values of the XGBoost regressor (Section 2.10)
    classify  Part 2 classifiers, daily and episode scores, year bootstrap, F1 vs F2 cut-offs (Sections 3.1–3.5, 3.7)
    rebalance SMOTE, undersampling and class weights (Section 3.6)
    quality   lower-quality discharge values as extra training data (Section 3.8)
    summary   the Section 4 summary table
    exposure  Part 3: PHEC envelope overlay, exposure tables and map, Paris 13e (Section 5)
    flood1910 Part 3: the frozen base model on the 1910 flood at Paris-Austerlitz (Section 5.5)
    plots     every numbered figure, saved to results/figures/
    results   read / write results/ (tables, fitted models)
"""
