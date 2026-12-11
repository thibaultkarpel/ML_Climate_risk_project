"""Annual maxima and GEV return levels (Section 3.7), with a fast exact likelihood and a parallel bootstrap."""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import special as sc
from scipy import stats
from scipy.optimize import minimize

from .config import SITE_ORDER, SITE_SHORT

MIN_YEARS = 10
T_LIST = np.array([2, 5, 10, 20, 50, 100])
_XMIN = np.finfo(float).tiny
_BETALN = sc.betaln(6.0, 9.0)


def hydro_annual_maxima(q, first=1996, last=2024, min_valid=330):
    """Hydrological-year (Sept–Aug, labelled by its end year) maxima of valid discharge. A year is unusable when it
    has fewer than `min_valid` valid days or when a rejected reported value exceeds its valid maximum (censored)."""
    qa = q.assign(hy=q.date.dt.year + (q.date.dt.month >= 9).astype(int),
                  rej=q.q_reported_m3s.where(q.q_m3s.isna()))
    g = (qa.loc[qa.hy.between(first, last)].groupby(["code_site", "hy"])
           .agg(n_valid=("q_m3s", "count"), amax=("q_m3s", "max"), rejected_max=("rej", "max")))
    amx = g.reindex(SITE_ORDER, level=0).reset_index()
    amx["censored"] = amx.rejected_max.notna() & (amx.amax.isna() | (amx.rejected_max > amx.amax))
    amx["usable"] = (amx.n_valid >= min_valid) & ~amx.censored
    return amx


def gev_nll(theta, x):
    """Negative generalised log-likelihood (Martins & Stedinger, 2000): GEV log-density + Beta(6, 9) prior on the
    shape, |ξ| < 0.5. scipy's parameterisation (c = −ξ). Written out with the same operations as
    scipy.stats.genextreme.logpdf / beta.logpdf, so the values are bit-identical but ~15× faster."""
    c, loc, log_scale = theta
    if not -0.5 < c < 0.5:
        return np.inf
    scale = np.exp(log_scale)
    y = (x - loc) / scale
    if (c > 0 and not (y < 1.0 / max(c, _XMIN)).all()) or (c < 0 and not (y > 1.0 / min(c, -_XMIN)).all()):
        return np.inf                                               # an observation outside the support
    if c == 0:
        lp = -np.exp(-y) - y
    else:
        lpex2 = sc.log1p(-c * y) / c
        lp = -np.exp(lpex2) + lpex2 - sc.log1p(-(c * y))
    u = c + 0.5
    prior = sc.xlog1py(8.0, -u) + sc.xlogy(5.0, u)
    prior -= _BETALN
    v = -((lp - np.log(scale)).sum() + prior)
    return v if np.isfinite(v) else np.inf


def gev_fit(x):
    """GML estimate (c, loc, scale) by Nelder–Mead from moment-based starting values."""
    x = np.asarray(x, float)
    m, sd = x.mean(), x.std(ddof=1)
    r = minimize(gev_nll, [-0.1, m - 0.45 * sd, np.log(0.78 * sd)], args=(x,), method="Nelder-Mead",
                 options=dict(maxiter=5000, xatol=1e-7, fatol=1e-9))
    c, loc, log_scale = r.x
    return c, loc, np.exp(log_scale)


def _fit_many(samples):
    return [gev_fit(s) for s in samples]


def gev_table(amx, thresholds, rng, n_boot=500, n_jobs=-1):
    """Table 3.7: GEV fits on training annual maxima (hydrological years ≤ 2014) with bootstrap intervals.
    Resamples are drawn sequentially from `rng` (site by site), then fitted in parallel."""
    rows, fits, todo = [], {}, {}
    for s in SITE_ORDER:
        a = amx.loc[amx.code_site.eq(s)]
        x = a.loc[a.usable & a.hy.le(2014), "amax"].to_numpy()
        excluded = a.loc[a.hy.le(2014) & ~a.usable]
        later = a.loc[a.hy.ge(2015) & a.amax.notna()].nlargest(1, "amax").iloc[0]
        rows.append({"site": SITE_SHORT[s], "years used": len(x),
                     "excluded (incomplete / censored)": f"{(excluded.n_valid < 330).sum()} / {(excluded.censored & (excluded.n_valid >= 330)).sum()}",
                     "daily u99": thresholds.u99[s],
                     "largest annual max 2015–2024": f"{later.amax:,.1f} ({int(later.hy) - 1}/{str(int(later.hy))[-2:]})",
                     "_later": later.amax})
        if len(x) >= MIN_YEARS:
            todo[s] = x, [rng.choice(x, len(x), replace=True) for _ in range(n_boot)]
    jobs = [(s, i) for s in todo for i in range(0, n_boot, 50)]
    out = Parallel(n_jobs=n_jobs)(delayed(_fit_many)(todo[s][1][i:i + 50]) for s, i in jobs)
    boot = {s: np.array([p for (s_, _), chunk in zip(jobs, out) if s_ == s for p in chunk]) for s in todo}
    for row, s in zip(rows, SITE_ORDER):
        later = row.pop("_later")
        if s not in todo:
            row.update({"ξ (shape)": np.nan, "Q10 [90% CI]": "not fitted", "Q100 [90% CI]": f"not fitted (< {MIN_YEARS} usable years)",
                        "T of u99 as annual max (yr)": np.nan, "its implied T (yr)": "–"})
            continue
        x, _ = todo[s]
        c, loc, scale = gev_fit(x)
        bp = boot[s]
        boots = stats.genextreme.isf(1 / T_LIST[None, :], bp[:, :1], bp[:, 1:2], bp[:, 2:3])
        rl = stats.genextreme.isf(1 / T_LIST, c, loc, scale)
        lo, hi = np.percentile(boots, 5, axis=0), np.percentile(boots, 95, axis=0)
        fits[s] = dict(params=(c, loc, scale), x=x, boot_params=bp)
        sf_u99 = stats.genextreme.sf(thresholds.u99[s], c, loc, scale)
        sf_later = stats.genextreme.sf(later, c, loc, scale)
        row.update({"ξ (shape)": -c, "Q10 [90% CI]": f"{rl[2]:,.0f} [{lo[2]:,.0f}–{hi[2]:,.0f}]",
                    "Q100 [90% CI]": f"{rl[5]:,.0f} [{lo[5]:,.0f}–{hi[5]:,.0f}]",
                    "T of u99 as annual max (yr)": 1 / sf_u99,
                    "its implied T (yr)": f"{1 / sf_later:,.0f}" if sf_later > 1e-3 else "> 1,000 (beyond any credible extrapolation)"})
    tab = pd.DataFrame(rows)[["site", "years used", "excluded (incomplete / censored)", "ξ (shape)", "Q10 [90% CI]", "Q100 [90% CI]",
                              "daily u99", "T of u99 as annual max (yr)", "largest annual max 2015–2024", "its implied T (yr)"]]
    return tab, fits
