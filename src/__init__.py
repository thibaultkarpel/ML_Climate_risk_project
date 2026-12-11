"""Flood hazard in the Seine basin: code behind analysis.ipynb.

Modules, in the order the notebook uses them:
    config    paths, constants, colours, feature groups, grids
    style     matplotlib theme and table display
    data      loading, inventory and discharge-quality audit (Section 0)
    kriging   variogram, ordinary kriging, cross-validation (Section 1.6)
    upstream  upstream discharge from Hub'Eau and the upstream index (Section 1.7)
    features  model panel, leakage test, splits (Section 2.1–2.2)
    metrics   regression and classification scores, episodes, block bootstrap
    models    Part 1 regressors: selection, refits, sensitivity runs, importance (Sections 2.3–2.10)
    selection forward feature selection for the HGB regressor and classifier (Sections 2.11, 3.8)
    targets   target scale and loss: log(1 + Q/median) vs Q/median, squared / absolute / Poisson (Section 2.12)
    classify  Part 2 classifiers, scores, bootstraps, declustered events (Sections 3.1–3.6 and 3.10)
    rebalance SMOTE variants, undersampling, class weights and prior correction (Section 3.9)
    augment   lower-quality discharge values added to the training set (Section 3.11)
    extremes  annual maxima and GEV return levels (Section 3.7)
    summary   the Section 4 summary table
    exposure  Part 3: PHEC envelope overlay, exposure tables and map, Paris 13e (Section 5)
    plots     every numbered figure
    pipeline  model inputs of Sections 0–2.5 in one call, for companion notebooks
"""
