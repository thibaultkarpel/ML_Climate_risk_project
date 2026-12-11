"""Rainfall interpolation (Section 1.6): experimental variogram, model fit, ordinary kriging and cross-validation."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.spatial.distance import cdist

from .config import MIN_N, NEIGH_KM, SITE_ORDER, SITE_SHORT, SPLITS, VARIO_BINS_KM
from .data import split_of

DAYS = pd.date_range("1995-01-01", "2024-12-31")
BINS = np.arange(*VARIO_BINS_KM)


def rain_network(wx, rain):
    """Daily rain matrix (days × all departmental gauges), checked against the supplied extract, and the
    network size per period (Table 1.3)."""
    XY = np.c_[wx.stn_pts.x, wx.stn_pts.y] / 1000                     # Lambert-93, km
    R = wx.w.pivot(index="date", columns="NUM_POSTE", values="rr").reindex(index=DAYS, columns=wx.stn.index)
    chk = rain.pivot(index="date", columns="num_poste", values="rr_mm").reindex(DAYS)
    a_, b_ = chk.to_numpy(), R[chk.columns].to_numpy()
    assert (np.isnan(a_) == np.isnan(b_)).all() and np.allclose(a_[~np.isnan(a_)], b_[~np.isnan(b_)]), "Mismatch with rainfall_daily.csv"
    split_days = pd.Series(split_of(DAYS), index=DAYS)
    act = pd.DataFrame({sp: R.loc[split_days.eq(sp)].notna().mean() for sp in SPLITS})
    summary = pd.DataFrame({
        "period": ["train 1995–2014", "validation 2015–2019", "test 2020–2024"],
        "stations with ≥ 50 % valid days": [(act[sp] >= 0.5).sum() for sp in SPLITS],
        "median stations reporting per day": [int(R.loc[split_days.eq(sp)].notna().sum(axis=1).median()) for sp in SPLITS],
    })
    return SimpleNamespace(XY=XY, R=R, split_days=split_days, act=act, summary=summary)


# ------------------------------------------------------------------ variogram
class Variogram:
    """Pooled experimental variogram of rain standardised by each day's spatial s.d. (wet training days only)."""

    def __init__(self, XY, R_train, min_gauges=20, min_mean_mm=1.0):
        iu, ju = np.triu_indices(len(XY), 1)
        dxy = XY[iu] - XY[ju]
        self.dist = np.hypot(dxy[:, 0], dxy[:, 1])
        self.angle = np.degrees(np.arctan2(dxy[:, 1], dxy[:, 0])) % 180
        n_av, mu_d, sd_d = (~np.isnan(R_train)).sum(1), np.nanmean(R_train, 1), np.nanstd(R_train, 1)
        wet = (n_av >= min_gauges) & (mu_d >= min_mean_mm) & (sd_d > 0)
        Zs = R_train[wet] / sd_d[wet, None]
        G = 0.5 * (Zs[:, iu] - Zs[:, ju]) ** 2                       # wet days × station pairs
        self.g_sum, self.g_cnt = np.nansum(G, 0), (~np.isnan(G)).sum(0)
        self.n_wet = int(wet.sum())
        self._bin = np.digitize(self.dist, BINS) - 1

    def binned(self, mask=None, min_pairs=30):
        """Semi-variance per distance bin (pair-count weighted), optionally on a subset of pairs."""
        m = np.ones_like(self.dist, bool) if mask is None else mask
        rows = []
        for b in range(len(BINS) - 1):
            sel = m & (self._bin == b)
            n = self.g_cnt[sel].sum()
            if n >= min_pairs:
                rows.append(dict(h=np.average(self.dist[sel], weights=self.g_cnt[sel]) if self.g_cnt[sel].sum() else np.nan,
                                 gamma=self.g_sum[sel].sum() / n, pairs=n))
        return pd.DataFrame(rows)

    def directional(self, azimuth, tol=22.5):
        diff = np.abs(((self.angle - azimuth) + 90) % 180 - 90)
        return self.binned(diff <= tol)


def sph(h, nug, sill, a):
    h = np.asarray(h, float); r = np.minimum(h / a, 1)
    return np.where(h > 0, nug + (sill - nug) * (1.5 * r - 0.5 * r ** 3), 0.0)


def expo(h, nug, sill, a):
    h = np.asarray(h, float)
    return np.where(h > 0, nug + (sill - nug) * (1 - np.exp(-3 * h / a)), 0.0)    # a = practical range


def gaus(h, nug, sill, a):
    h = np.asarray(h, float)
    return np.where(h > 0, nug + (sill - nug) * (1 - np.exp(-3 * (h / a) ** 2)), 0.0)


VARIO_MODELS = {"Spherical": sph, "Exponential": expo, "Gaussian": gaus}


def fit_variograms(vg):
    """Least-squares fit of the three models on the binned variogram, best (lowest SSE) first."""
    fits = []
    for name, f in VARIO_MODELS.items():
        p, _ = curve_fit(f, vg.h, vg.gamma, p0=[0.1, 1.0, 30.0], bounds=([0, 0.05, 1], [2, 5, 500]), maxfev=20000)
        fits.append(dict(model=name, nugget=p[0], sill=p[1], range_km=p[2], SSE=float(((f(vg.h, *p) - vg.gamma) ** 2).sum()),
                         nugget_share=p[0] / p[1], params=p))
    fits = pd.DataFrame(fits).sort_values("SSE")
    best = fits.iloc[0]
    return fits, best, (lambda h: VARIO_MODELS[best.model](h, *best.params))


# ------------------------------------------------------------------ interpolation
def ok_weights(vario, xy_obs, xy0):
    """Ordinary-kriging weights and (standardised) kriging variance for one target."""
    n = len(xy_obs)
    A = np.ones((n + 1, n + 1)); A[:n, :n] = vario(cdist(xy_obs, xy_obs)); np.fill_diagonal(A[:n, :n], 0.0); A[n, n] = 0.0
    b = np.ones(n + 1); b[:n] = vario(np.hypot(*(xy_obs - xy0).T))
    sol = np.linalg.solve(A, b)
    return sol[:n], float(sol[:n] @ b[:n] + sol[n])


def interpolate(Rmat, XY, targets_xy, vario, exclude=None, methods=("NN", "IDW", "OK"), neigh_km=NEIGH_KM, min_n=MIN_N):
    """Rmat: days × stations array; targets_xy: (k, 2) km; exclude[j] = station index left out for target j.
    Every gauge reporting within `neigh_km` is used (at least `min_n`); kriging weights are cached per set of gauges."""
    out = {m_: np.full((Rmat.shape[0], len(targets_xy)), np.nan) for m_ in methods}
    out["n"] = np.zeros((Rmat.shape[0], len(targets_xy)), int)
    d_all = cdist(targets_xy, XY)
    near = d_all <= neigh_km
    if exclude is not None:
        near[np.arange(len(targets_xy)), exclude] = False
    idw_w = 1 / np.maximum(d_all, 0.1) ** 2
    avail_all = ~np.isnan(Rmat)
    cache = {}
    for t_ in range(Rmat.shape[0]):
        avail = avail_all[t_]
        for j in range(len(targets_xy)):
            idx = np.flatnonzero(avail & near[j])
            if len(idx) < min_n:
                continue
            z = Rmat[t_, idx]
            out["n"][t_, j] = len(idx)
            if "NN" in methods:
                out["NN"][t_, j] = z[np.argmin(d_all[j, idx])]
            if "IDW" in methods:
                wts = idw_w[j, idx]
                out["IDW"][t_, j] = wts @ z / wts.sum()
            if "OK" in methods:
                key = (j, idx.tobytes())
                if key not in cache:
                    cache[key] = ok_weights(vario, XY[idx], targets_xy[j])[0]
                out["OK"][t_, j] = max(cache[key] @ z, 0.0)
    return out


def cross_validate(net, vario):
    """Table 1.5: leave-one-station-out comparison of NN, IDW and OK on the validation period."""
    val_mask = net.split_days.eq("validation").to_numpy()
    Rv = net.R.to_numpy()[val_mask]
    targets = np.flatnonzero(net.act["validation"].to_numpy() >= 0.5)          # stations active in validation
    cv = interpolate(Rv, net.XY, net.XY[targets], vario, exclude=targets)
    obs = Rv[:, targets]
    rows = []
    for m_, label in [("NN", "Nearest neighbour"), ("IDW", "Inverse distance (p = 2)"), ("OK", "Ordinary kriging")]:
        pred = cv[m_]
        ok_ = ~np.isnan(obs) & ~np.isnan(pred)
        e = pred[ok_] - obs[ok_]
        heavy = obs[ok_] >= 10
        rows.append({"method": label, "station-days": int(ok_.sum()), "MAE (mm)": np.abs(e).mean(),
                     "RMSE (mm)": np.sqrt((e ** 2).mean()), "bias (mm)": e.mean(),
                     "correlation": np.corrcoef(pred[ok_], obs[ok_])[0, 1],
                     "MAE on days ≥ 10 mm": np.abs(e[heavy]).mean(), "bias on days ≥ 10 mm": e[heavy].mean(),
                     "bias on days interpolated ≥ 10 mm": e[pred[ok_] >= 10].mean()})
    return pd.DataFrame(rows), len(targets)


def krige_gauges(net, vario, gauge_xy):
    """Kriged daily rain at the five river gauges (long table code_site × date)."""
    kr = interpolate(net.R.to_numpy(), net.XY, gauge_xy, vario, methods=("OK",))
    rain_krig = pd.DataFrame({
        "code_site": np.repeat(SITE_ORDER, len(DAYS)), "date": np.tile(DAYS, len(SITE_ORDER)),
        "rr_krig": kr["OK"].T.ravel(), "n_stations": kr["n"].T.ravel()})
    assert not rain_krig.duplicated(["code_site", "date"]).any()
    return rain_krig


def kriging_coverage(rain_krig, net, site_station):
    """Table 1.6: share of days with a rain value, station proxy vs kriging, and their correlation."""
    rows = []
    for s in SITE_ORDER:
        g = rain_krig.loc[rain_krig.code_site.eq(s)].set_index("date")
        rk, rs = g.rr_krig, net.R[site_station[s]]
        for sp in SPLITS:
            msk = net.split_days.eq(sp)
            both_ = rk[msk].notna() & rs[msk].notna()
            rows.append(dict(site=SITE_SHORT[s], period=sp, station_proxy=rs[msk].notna().mean(), kriged=rk[msk].notna().mean(),
                             median_stations_used=int(g.n_stations[msk].median()),
                             corr_with_proxy=np.corrcoef(rk[msk][both_], rs[msk][both_])[0, 1] if both_.sum() > 30 else np.nan))
    return pd.DataFrame(rows)
