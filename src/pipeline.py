"""Shortcut to the model inputs of analysis.ipynb Sections 0–2.5, for companion notebooks."""
from types import SimpleNamespace

import numpy as np

from . import data, features, kriging, models, upstream
from .config import ABLATION_SETS, ALL, SITE_ORDER


def model_inputs():
    """Data, kriged rainfall, model panel (frozen thresholds and labels), evaluable splits and the predictor set
    selected on validation — the same steps and results as analysis.ipynb, without tables or figures."""
    d, wx = data.load_inputs(), data.load_weather()
    net = kriging.rain_network(wx, d.rain)
    variogram = kriging.Variogram(net.XY, net.R.loc[net.split_days.eq("train")].to_numpy())
    _, _, vario = kriging.fit_variograms(variogram.binned())
    site_pts, _ = data.gauge_points(d)
    gauge_xy = np.c_[site_pts.geometry.x[SITE_ORDER], site_pts.geometry.y[SITE_ORDER]] / 1000
    rain_krig = kriging.krige_gauges(net, vario, gauge_xy)
    thresholds, q_med = data.train_thresholds(d.q)
    up_idx = upstream.upstream_index(upstream.load_upstream())
    panel = features.add_model_columns(features.build_panel(d.q, d.rain, d.links, rain_krig, up_idx), q_med, thresholds)
    tr, va, te = features.split_frames(panel)
    _, best_hgb, hgb_params = models.hgb_grid_search(tr, va)
    spec = models.ModelSpec(feats=ALL, hgb_params=hgb_params, target=best_hgb["target"])
    _, best_set, _ = models.rain_ablation(tr, va, spec)
    spec.feats = ABLATION_SETS[best_set]
    return SimpleNamespace(d=d, rain_krig=rain_krig, up_idx=up_idx, thresholds=thresholds, q_med=q_med, panel=panel,
                           tr=tr, va=va, te=te, spec=spec, best_set=best_set, feats=spec.feats)
