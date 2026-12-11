"""All notebook figures. Each function draws one numbered figure ("Figure x.y" in its title) and shows it."""
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy import stats
from sklearn.metrics import precision_recall_curve

from .config import (BLUES, CLS_MODELS, FEATURE_GROUP, FLOW_CLASSES, GROUP_COLOR, MODEL_COLOR, MODELS, REBAL_VARIANTS,
                     SITE_COLOR, SITE_ORDER, SITE_SHORT, SK_MODELS, SPLIT_SHADE, TEXT, TEXT2, THRESHOLDS)
from .kriging import VARIO_MODELS
from .metrics import LEAD_CATS, alarm_metrics, lead_category

LEAD_COLORS = ["#0e3d7e", "#2370cd", "#84b9f3", "#cce3fd", "#e3e3e3"]
SITE_NAMES = [SITE_SHORT[s] for s in SITE_ORDER]


def _suptitle(fig, text):
    fig.suptitle(text, x=0.01, ha="left", fontsize=10.5, weight="bold")


def _log_ticks(ax, ticks):
    ax.yaxis.set_major_locator(mpl.ticker.FixedLocator(ticks))
    ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())


def scalebar(ax, km, loc=(0.05, 0.05)):
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
    x, y = x0 + (x1 - x0) * loc[0], y0 + (y1 - y0) * loc[1]
    ax.plot([x, x + km * 1000], [y, y], color=TEXT, lw=2, solid_capstyle="butt")
    ax.text(x + km * 500, y + (y1 - y0) * 0.012, f"{km} km", ha="center", va="bottom", fontsize=8, color=TEXT)


def _stacked_shares(ax, i, share, cats, colors, height, light_from, lw):
    """One horizontal 100 % bar with in-bar labels for shares ≥ 8 %."""
    left = 0
    for c_, col in zip(cats, colors):
        ax.barh(i, share[c_] * 100, left=left, color=col, height=height, edgecolor="white", linewidth=lw)
        if share[c_] >= 0.08:
            ax.text(left + share[c_] * 50, i, f"{share[c_]:.0%}", ha="center", va="center", fontsize=7.5,
                    color="white" if col in colors[:light_from] else TEXT)
        left += share[c_] * 100


# ------------------------------------------------------------------ Section 0
def rejection_by_class(rej_wide):
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    x = np.arange(len(FLOW_CLASSES))
    for s in SITE_ORDER:
        ax.plot(x, rej_wide.loc[s] * 100, marker="o", ms=6, color=SITE_COLOR[s], label=SITE_SHORT[s],
                markeredgecolor="white", markeredgewidth=1.5)
    ax.set_xticks(x, FLOW_CLASSES)
    ax.set_ylabel("Days rejected (%)")
    ax.set_xlabel("Reported discharge class (relative to frozen training thresholds)")
    ax.set_title("Figure 0.1 — Are high flows rejected more often than ordinary days?")
    ax.legend(ncol=1, loc="upper left", bbox_to_anchor=(1.01, 1))
    ax.set_ylim(0, None)
    plt.show()


def _missing_heatmap(ax, valid_share, labels, title):
    miss = 1 - valid_share
    im = ax.imshow(miss.values, aspect="auto", cmap=BLUES, vmin=0, vmax=1, interpolation="nearest")
    ax.set_yticks(range(len(miss)), labels)
    years = miss.columns.to_numpy()
    ax.set_xticks(range(0, len(years), 5), years[::5])
    ax.set_xticks(np.arange(-0.5, len(years)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(miss)), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.grid(False, which="major")
    ax.tick_params(which="minor", length=0)
    for side in ["left", "bottom"]:
        ax.spines[side].set_visible(False)
    vals = miss.to_numpy()
    for i, j in zip(*np.nonzero(vals >= 0.15)):
        v = vals[i, j]
        ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=6.5, color="white" if v > 0.45 else TEXT)
    for j, y in enumerate(years):
        if y in (2015, 2020):
            ax.axvline(j - 0.5, color=TEXT, lw=1)
    ax.set_title(title)
    return im


def missingness(q_share, r_share, station_name):
    fig, axes = plt.subplots(2, 1, figsize=(10, 4.8), height_ratios=[5, 4])
    im = _missing_heatmap(axes[0], q_share, SITE_NAMES,
                          "Figure 0.2 — Share of days without usable discharge (top) and rainfall (bottom), by year")
    _missing_heatmap(axes[1], r_share, [f"{station_name[p]} ({p})" for p in r_share.index], "")
    cb = fig.colorbar(im, ax=axes, shrink=0.8, pad=0.01)
    cb.set_label("Share of days missing"); cb.outline.set_visible(False)
    plt.show()


# ------------------------------------------------------------------ Section 1
def site_map(c77, outline, site_pts, sta_pts, links, krig_only, station_name):
    fig, ax = plt.subplots(figsize=(8.2, 8.4))
    c77.plot(ax=ax, facecolor="#f5f5f5", edgecolor="#dedede", linewidth=0.4)
    outline.plot(ax=ax, color="#a6a6a6", linewidth=0.9)
    dist_offset = {"F7000001": (0, 1500, "center"), "F4390001": (1800, 0, "left"), "F6550001": (0, -2600, "center"),
                   "F4740001": (0, 1500, "center"), "F4380002": (-1800, 0, "right")}
    for l in links.itertuples():
        a, b = site_pts.geometry[l.code_site], sta_pts.geometry[l.num_poste]
        ax.plot([a.x, b.x], [a.y, b.y], color="#8c8c8c", lw=1, zorder=2)
        dx, dy, ha = dist_offset[l.code_site]
        ax.text((a.x + b.x) / 2 + dx, (a.y + b.y) / 2 + dy, f"{l.distance_km:.0f} km", fontsize=7, color=TEXT2, ha=ha, zorder=6)
    ax.scatter(krig_only.x, krig_only.y, marker="^", s=20, color="#b5b5b5", edgecolor="white", linewidth=0.5, zorder=3)
    ax.scatter(sta_pts.geometry.x, sta_pts.geometry.y, marker="^", s=80, color="#4d4d4d", edgecolor="white", linewidth=1.5, zorder=4)
    for s in SITE_ORDER:
        p = site_pts.geometry[s]
        ax.scatter(p.x, p.y, s=110, color=SITE_COLOR[s], edgecolor="white", linewidth=2, zorder=5)
    label_offset = {"F7000001": (-2500, 3000, "right"), "F4390001": (2500, 2500, "left"), "F6550001": (2500, 2500, "left"),
                    "F4740001": (-2500, 2000, "right"), "F4380002": (-2500, 1500, "right")}
    for s, (dx, dy, ha) in label_offset.items():
        p = site_pts.geometry[s]
        ax.text(p.x + dx, p.y + dy, SITE_SHORT[s], fontsize=8.5, color=TEXT, ha=ha, weight="bold", zorder=7)
    for p_, g in zip(sta_pts.index, sta_pts.geometry):
        ax.text(g.x + 2000, g.y - 3500, station_name[p_], fontsize=7.5, color=TEXT2, zorder=7)
    xmin, ymin, xmax, ymax = c77.total_bounds
    ax.set_xlim(min(xmin, site_pts.geometry.x.min()) - 12000, xmax + 3000)
    ax.set_ylim(ymin - 3000, ymax + 3000)
    ax.set_aspect("equal"); ax.set_axis_off()
    scalebar(ax, 20, loc=(0.06, 0.04))
    ax.legend(handles=[
        Line2D([], [], marker="o", ls="", ms=9, color="#9c9c9c", markeredgecolor="white", label="River gauge (colour = site)"),
        Line2D([], [], marker="^", ls="", ms=9, color="#4d4d4d", markeredgecolor="white", label="Rain gauge (local proxy)"),
        Line2D([], [], marker="^", ls="", ms=5, color="#b5b5b5", markeredgecolor="white", label=f"Other rain gauges, used for kriging ({len(krig_only)})"),
        Line2D([], [], color="#8c8c8c", lw=1, label="Gauge ↔ rain-proxy pairing")], loc="upper left")
    ax.set_title("Figure 1.1 — Pilot gauges and rain gauges (local proxies and all others used for kriging), Seine-et-Marne, EPSG:2154")
    plt.show()


def monthly_regime(q, q_med):
    qs = q.loc[q.q_m3s.notna()].join(q_med, on="code_site")
    qs["rel"] = qs.q_m3s / qs.q_med
    qs["month"] = qs.date.dt.month
    clim = qs.groupby(["code_site", "month"]).rel.quantile([0.1, 0.5, 0.9]).unstack()
    fig, axes = plt.subplots(1, 5, figsize=(12, 3), sharey=True)
    for ax, s in zip(axes, SITE_ORDER):
        c = clim.loc[s]
        ax.fill_between(c.index, c[0.1], c[0.9], color=SITE_COLOR[s], alpha=0.15, lw=0)
        ax.plot(c.index, c[0.5], color=SITE_COLOR[s])
        ax.set_yscale("log"); ax.axhline(1, color="#bdbdbd", lw=0.8)
        ax.set_xticks([1, 4, 7, 10], ["Jan", "Apr", "Jul", "Oct"])
        ax.set_title(SITE_SHORT[s], fontsize=9.5)
    axes[0].set_ylabel("Q / training median (log)")
    _suptitle(fig, "Figure 1.2 — Monthly median (line) and 10–90 % range (band) of discharge relative to each site's median, 1995–2024")
    plt.show()


def distributions(q):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
    valid = q.loc[q.q_m3s.notna()]
    bins_lin = np.linspace(0, valid.q_m3s.max(), 80)
    bins_log = np.logspace(np.log10(valid.q_m3s.min()), np.log10(valid.q_m3s.max()), 80)
    by_site = dict(tuple(valid.groupby("code_site").q_m3s))
    for s in SITE_ORDER:
        v = by_site[s]
        axes[0].hist(v, bins=bins_lin, histtype="step", lw=1.6, color=SITE_COLOR[s], label=SITE_SHORT[s], density=True)
        axes[1].hist(v, bins=bins_log, histtype="step", lw=1.6, color=SITE_COLOR[s], density=False)
    axes[0].set_yscale("log"); axes[0].set_xlabel("Discharge (m³/s), linear bins"); axes[0].set_ylabel("Density (log)")
    axes[0].set_title("Figure 1.3a — Linear scale: one basin dominates, tails are long")
    axes[1].set_xscale("log"); axes[1].set_xlabel("Discharge (m³/s), log bins"); axes[1].set_ylabel("Days")
    axes[1].set_title("Figure 1.3b — Log scale: each basin is roughly log-normal")
    axes[0].legend(loc="upper right")
    plt.show()


def flood_episodes(qq, rain_cal):
    episodes = {"May–June 2016": ("2016-05-10", "2016-07-10"), "January–February 2018": ("2017-12-15", "2018-03-01")}
    fig, axes = plt.subplots(2, 2, figsize=(12, 6), height_ratios=[3, 1.3], sharex="col")
    for j, (name, (a, b)) in enumerate(episodes.items()):
        ax = axes[0, j]
        win = qq.loc[qq.date.between(a, b)]
        for s in SITE_ORDER:
            g = win.loc[win.code_site.eq(s)].set_index("date")
            rel, rel_rep = g.q_m3s / g.u95, g.q_reported_m3s / g.u95
            near_rej = g.rejected | g.rejected.shift(1, fill_value=False) | g.rejected.shift(-1, fill_value=False)
            ax.plot(rel_rep.index, rel_rep.where(near_rej), color="#9c9c9c", lw=1.2, ls=":")
            ax.plot(rel.index, rel, color=SITE_COLOR[s], label=SITE_SHORT[s], lw=1.8)
        ax.axhline(1, color=TEXT, lw=0.8); ax.text(pd.Timestamp(a), 1.04, " u95", fontsize=7.5, color=TEXT2, va="bottom")
        ax.set_yscale("log"); ax.set_title(f"Figure 1.4{'ab'[j]} — {name}: discharge / u95")
        _log_ticks(ax, [0.1, 0.2, 0.5, 1, 2, 5, 10])
        g = rain_cal.loc[rain_cal.date.between(a, b)].groupby("date").rr_mm.mean()
        axes[1, j].bar(g.index, g.to_numpy(), width=0.8, color="#6a6a6a")
        axes[1, j].set_ylabel("Rain, mm/day\n(4-station mean)")
    axes[0, 0].set_ylabel("Q / u95 (log)")
    axes[0, 1].legend(handles=[Line2D([], [], color=SITE_COLOR[s], label=SITE_SHORT[s]) for s in SITE_ORDER]
                      + [Line2D([], [], color="#9c9c9c", ls=":", label="Reported, rejected")], loc="upper left", bbox_to_anchor=(1.01, 1))
    for ax in axes[1]:
        ax.xaxis.set_major_formatter(mpl.dates.DateFormatter("%d %b"))
    plt.show()


def annual_maxima(am, thresholds):
    fig, axes = plt.subplots(5, 1, figsize=(11, 8.5), sharex=True)
    for ax, s in zip(axes, SITE_ORDER):
        g = am.loc[am.code_site.eq(s)]
        ax.axvspan(2014.5, 2019.5, color=SPLIT_SHADE["validation"], lw=0, zorder=0)
        ax.axvspan(2019.5, 2024.5, color=SPLIT_SHADE["test"], lw=0, zorder=0)
        ax.plot(g.year, g.qmax, color=SITE_COLOR[s], lw=1.4, zorder=2)
        full = g.valid >= 0.8
        ax.scatter(g.year[full], g.qmax[full], s=36, color=SITE_COLOR[s], edgecolor="white", lw=1.5, zorder=3)
        ax.scatter(g.year[~full], g.qmax[~full], s=36, facecolor="white", edgecolor=SITE_COLOR[s], lw=1.5, zorder=3)
        ax.axhline(thresholds.u99[s], color=TEXT2, lw=0.8, ls="--")
        ax.text(1994.6, thresholds.u99[s], "u99", fontsize=7, color=TEXT2, va="bottom")
        for r in g.nlargest(2, "qmax").itertuples():
            ax.text(r.year, r.qmax, f" {int(r.year)}", fontsize=7.5, color=TEXT, va="bottom")
        ax.set_title(SITE_SHORT[s], fontsize=9.5, loc="left", pad=2)
        ax.set_ylabel("m³/s")
        ax.set_ylim(0, g.qmax.max() * 1.25)
    axes[-1].set_xlim(1994.5, 2024.5)
    _suptitle(fig, "Figure 1.5 — Annual maximum of valid daily discharge, 1995–2024 (dashed: training u99)")
    plt.show()


def network_by_period(c77, outline, net, site_pts):
    fig, axes = plt.subplots(1, 3, figsize=(13, 5))
    xmin, ymin, xmax, ymax = c77.total_bounds
    for ax, sp, title in zip(axes, ["train", "validation", "test"], ["1995–2014 (train)", "2015–2019 (validation)", "2020–2024 (test)"]):
        c77.plot(ax=ax, facecolor="#f5f5f5", edgecolor="#e3e3e3", linewidth=0.3)
        outline.plot(ax=ax, color="#a6a6a6", linewidth=0.8)
        on = (net.act[sp] >= 0.5).to_numpy()
        ax.scatter(net.XY[~on, 0] * 1000, net.XY[~on, 1] * 1000, s=14, facecolor="white", edgecolor="#9c9c9c", lw=0.8, zorder=3)
        ax.scatter(net.XY[on, 0] * 1000, net.XY[on, 1] * 1000, s=22, color="#4d4d4d", edgecolor="white", lw=1, zorder=4)
        for s in SITE_ORDER:
            p = site_pts.geometry[s]
            ax.scatter(p.x, p.y, s=70, color=SITE_COLOR[s], edgecolor="white", linewidth=1.8, zorder=5)
        ax.set_title(f"{title}: {on.sum()} active gauges", fontsize=9.5)
        ax.set_aspect("equal"); ax.set_axis_off()
        ax.set_xlim(min(xmin, site_pts.geometry.x.min()) - 5000, xmax + 2000); ax.set_ylim(ymin - 2000, ymax + 2000)
    fig.legend(handles=[Line2D([], [], marker="o", ls="", ms=6, color="#4d4d4d", label="Rain gauge, ≥ 50 % valid days"),
                        Line2D([], [], marker="o", ls="", ms=5, markerfacecolor="white", markeredgecolor="#9c9c9c", label="Rain gauge, < 50 %"),
                        Line2D([], [], marker="o", ls="", ms=8, color="#9c9c9c", markeredgecolor="white", label="River gauge (colour = site)")],
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.04))
    _suptitle(fig, "Figure 1.6 — All Météo-France daily rain gauges in Seine-et-Marne, by period")
    plt.show()


def variograms(vg, fits, best_v, variogram):
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    ax = axes[0]
    ax.scatter(vg.h, vg.gamma, s=40, color=TEXT, edgecolor="white", lw=1.5, zorder=4, label="Experimental (pooled wet days)")
    hh = np.linspace(0.01, 62, 300)
    params = fits.set_index("model").params
    for (name, f), col in zip(VARIO_MODELS.items(), ["#257de0", "#f47230", "#00b894"]):
        best = name == best_v.model
        ax.plot(hh, f(hh, *params[name]), color=col, lw=2 if best else 1.4, ls="-" if best else "--", label=name)
    ax.set_xlabel("Distance between gauges (km)"); ax.set_ylabel("Standardised semi-variance γ(h)")
    ax.set_ylim(0, None); ax.set_xlim(0, 62)
    ax.set_title("Figure 1.7a — Experimental and fitted variograms")
    ax.legend(loc="lower right")
    ax = axes[1]
    for (d0, lab), col in zip([(0, "E–W (0°)"), (45, "SW–NE (45°)"), (90, "N–S (90°)"), (135, "NW–SE (135°)")],
                              ["#257de0", "#f47230", "#00b894", "#f2a600"]):
        vd = variogram.directional(d0)
        ax.plot(vd.h, vd.gamma, marker="o", ms=5, color=col, markeredgecolor="white", markeredgewidth=1.2, lw=1.6, label=lab)
    ax.set_xlabel("Distance between gauges (km)"); ax.set_ylim(0, None); ax.set_xlim(0, 62)
    ax.set_title("Figure 1.7b — Directional variograms (±22.5°): anisotropy check")
    ax.legend(loc="lower right")
    plt.show()


# ------------------------------------------------------------------ Section 2
def ablation(abl, best_set):
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.33 * len(abl) + 1.0), sharey=True)
    yy = np.arange(len(abl))
    for ax, col, title in zip(axes, ["skill_all", "skill_high"], ["all days", "high-flow days (Q > u95)"]):
        v = abl[col] * 100
        ax.barh(yy, v, height=0.55, color=[MODEL_COLOR["HGB"] if f == best_set else "#f9b28f" for f in abl.feature_set])
        for yb, val in zip(yy, v):
            ax.text(val + (0.5 if val >= 0 else -0.5), yb, f"{val:+.1f}%", va="center", ha="left" if val >= 0 else "right", fontsize=8, color=TEXT)
        ax.axvline(0, color=TEXT2, lw=0.8)
        ax.set_xlim(min(v.min() - 8, -2), max(v.max() + 8, 2))
        ax.set_title(f"Figure 2.1{'ab'[col == 'skill_high']} — HGB ablation, {title} (validation)")
        ax.set_xlabel("MAE skill vs persistence (%)")
    axes[0].set_yticks(yy, abl.feature_set); axes[0].invert_yaxis()
    plt.show()


def rolling_origin(ro):
    fig, ax = plt.subplots(figsize=(6.5, 3))
    for n in SK_MODELS:
        ax.plot(ro.year, ro[n] * 100, marker="o", ms=7, color=MODEL_COLOR[n], markeredgecolor="white", markeredgewidth=1.5)
    ax.axhline(0, color=TEXT2, lw=0.8)
    ax.set_xticks(ro.year); ax.set_xlim(2014.7, 2019.3)
    ax.set_ylabel("MAE skill vs persistence (%)")
    ax.set_title("Figure 2.2 — Rolling-origin skill (pooled, equal site weights)")
    ax.legend(handles=[Line2D([], [], color=MODEL_COLOR[n], marker="o", label=n) for n in SK_MODELS], loc="lower left")
    plt.show()


def test_skill(skill):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    ypos, h = np.arange(len(SITE_ORDER)), 0.27
    for ax, metric, title in zip(axes, ["MAE", "MAE_high"], ["All test days", "High-flow test days (Q > u95)"]):
        d = skill.loc[skill.metric.eq(metric)].set_index("code_site").reindex(SITE_ORDER)
        for k, n in enumerate(SK_MODELS):
            vals = d[n] * 100
            ax.barh(ypos + (k - 1) * h, vals, height=h * 0.92, color=MODEL_COLOR[n], label=n)
            for yb, v in zip(ypos + (k - 1) * h, vals):
                if np.isfinite(v):
                    ax.text(v + (1 if v >= 0 else -1), yb, f"{v:.0f}%", va="center", ha="left" if v >= 0 else "right", fontsize=7.5, color=TEXT)
        ax.axvline(0, color=TEXT2, lw=0.8)
        ax.set_title(f"Figure 2.3{'ab'[metric == 'MAE_high']} — MAE skill vs persistence: {title}")
        ax.set_xlabel("1 − MAE(model) / MAE(persistence), %")
        lo, hi_ = np.nanmin(d[SK_MODELS].to_numpy()) * 100, np.nanmax(d[SK_MODELS].to_numpy()) * 100
        ax.set_xlim(min(lo - 12, -5), max(hi_ + 12, 5))
    axes[0].set_yticks(ypos, SITE_NAMES); axes[0].invert_yaxis()
    axes[1].legend(loc="lower right")
    plt.show()


def forecast_scatter(te):
    fig, axes = plt.subplots(1, 5, figsize=(13, 3))
    for ax, s in zip(axes, SITE_ORDER):
        g = te.loc[te.code_site.eq(s)]
        ax.scatter(g.q_m3s, g.pred_hgb, s=6, color=SITE_COLOR[s], alpha=0.35, lw=0)
        lim = [max(g.q_m3s.min(), 1e-3) * 0.8, max(g.q_m3s.max(), g.pred_hgb.max()) * 1.2]
        ax.plot(lim, lim, color=TEXT, lw=0.8)
        ax.axvline(g.u95.iloc[0], color=TEXT2, lw=0.8, ls="--")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
        ax.set_title(SITE_SHORT[s], fontsize=9.5); ax.set_xlabel("Observed (m³/s)")
    axes[0].set_ylabel("HGB forecast (m³/s)")
    _suptitle(fig, "Figure 2.4 — HGB test forecasts vs observations (log–log; dashed: u95; line: 1:1)")
    plt.show()


def _group_legend(ax, features, loc="lower right"):
    groups = {FEATURE_GROUP[f] for f in features}
    ax.legend(handles=[Patch(color=c, label=g) for g, c in GROUP_COLOR.items() if g in groups], loc=loc)


def rf_importance(rf_imp):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, col, title in zip(axes, ["MDI", "MDA share"], ["MDI (training)", "MDA (validation)"]):
        ax.barh(rf_imp.feature, rf_imp[col], color=[GROUP_COLOR[FEATURE_GROUP[f]] for f in rf_imp.feature], height=0.6)
        ax.set_title(f"Figure 2.6{'ab'[col != 'MDI']} — RF importance: {title}", fontsize=9.5)
        ax.set_xlabel("Share of total importance")
    _group_legend(axes[1], rf_imp.feature)
    plt.show()


def lead_time(info_res):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
    lead_res = info_res.loc[info_res.variant.ne("Publication delay (1 day)")]
    delay_res = info_res.loc[info_res.variant.eq("Publication delay (1 day)")]
    for ax, col, title in zip(axes, ["nMAE", "nMAE_high"], ["all days (error / median)", "high-flow days (error / u95)"]):
        for n in MODELS:
            d = lead_res.loc[lead_res.model.eq(n)].sort_values("lead_days")
            ax.plot(d.lead_days, d[col] * 100, marker="o", ms=7, color=MODEL_COLOR[n], markeredgecolor="white",
                    markeredgewidth=1.5, ls="--" if n == "Persistence" else "-")
            ax.scatter([1.1], delay_res.loc[delay_res.model.eq(n), col] * 100, marker="D", s=34, facecolor="white",
                       edgecolor=MODEL_COLOR[n], lw=1.5, zorder=4)
        ax.set_xticks([1, 2, 3], ["1 day (baseline)", "2 days", "3 days"]); ax.set_xlim(0.8, 3.2)
        ax.set_ylabel("Pooled nMAE (%)"); ax.set_ylim(0, None)
        ax.set_title(f"Figure 2.7{'ab'[col == 'nMAE_high']} — Test error vs lead time, {title}")
    axes[0].legend(handles=[Line2D([], [], color=MODEL_COLOR[n], marker="o", ls="--" if n == "Persistence" else "-", label=n) for n in MODELS]
                   + [Line2D([], [], marker="D", ls="", markerfacecolor="white", markeredgecolor=TEXT2, label="1-day publication delay")],
                   loc="lower right", ncol=2)
    plt.show()


def spatial_transfer(holdout):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True)
    ypos, h = np.arange(len(SITE_ORDER)), 0.2
    style = [("HGB, site seen", "HGB", 1.0), ("HGB, site held out", "HGB", 0.35),
             ("Random forest, site seen", "Random forest", 1.0), ("Random forest, site held out", "Random forest", 0.35)]
    for ax, col, title in zip(axes, ["skill", "skill_high"], ["all test days", "high-flow test days (Q > u95)"]):
        d = holdout.pivot(index="site", columns="model", values=col).reindex(SITE_NAMES)
        for j, (n, c_, a_) in enumerate(style):
            ax.barh(ypos + (j - 1.5) * h, d[n] * 100, height=h * 0.9, color=MODEL_COLOR[c_], alpha=a_, label=n)
        ax.axvline(0, color=TEXT2, lw=0.8)
        ax.set_xlabel("MAE skill vs persistence (%)")
        ax.set_title(f"Figure 2.8{'ab'[col == 'skill_high']} — Spatial transfer, {title}")
    axes[0].set_yticks(ypos, SITE_NAMES); axes[0].invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=4, frameon=False)
    plt.show()


# ------------------------------------------------------------------ Section 3
def pr_curves(te, r):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, k in zip(axes, THRESHOLDS):
        y = te[f"y{k}"].astype(int).to_numpy()
        for name in CLS_MODELS:
            prec, rec, _ = precision_recall_curve(y, r.scores[(k, name, "test")])
            ax.plot(rec, prec, color=MODEL_COLOR[name], lw=1.8 if name != "Persistence" else 1.4,
                    ls="--" if name == "Persistence" else "-", label=name, drawstyle="steps-post")
            pr_, rc_, _ = alarm_metrics(y, r.alarms[(k, name, "test")])
            ax.scatter([rc_], [pr_], s=60, color=MODEL_COLOR[name], edgecolor="white", lw=2, zorder=5)
        ax.axhline(y.mean(), color=TEXT2, lw=0.8)
        ax.text(0.99, y.mean(), f"prevalence {y.mean():.1%}", ha="right", va="bottom", fontsize=7.5, color=TEXT2)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
        ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
        ax.set_title(f"Figure 3.1{'ab'[k == 99]} — Precision–recall, Y{k} (test; dots = frozen cut-off)")
    axes[1].legend(loc="lower left")
    plt.show()


def reliability(te, r):
    bins = np.array([0, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.7, 1.0])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, k in zip(axes, THRESHOLDS):
        y = te[f"y{k}"].astype(int).to_numpy()
        for name in CLS_MODELS[1:]:
            p = r.probs[(k, name, "test")]
            dfc = (pd.DataFrame({"b": np.digitize(p, bins[1:-1]), "p": p, "y": y}).groupby("b")
                     .agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size")))
            dfc = dfc.loc[dfc.n >= 10]
            ax.plot(dfc.p, dfc.y, color=MODEL_COLOR[name], marker="o", ms=6, markeredgecolor="white", markeredgewidth=1.5, label=name)
        ax.plot([0, 1], [0, 1], color=TEXT, lw=0.8)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_xlabel("Mean forecast probability (bin)"); ax.set_ylabel("Observed frequency")
        ax.set_title(f"Figure 3.2{'ab'[k == 99]} — Reliability, Y{k} (test; bins with ≥ 10 days)")
    axes[0].legend(loc="upper left")
    plt.show()


def first_alarm_timing(ev_store):
    fig, axes = plt.subplots(1, 2, figsize=(12, 2.8), sharey=True)
    for ax, k in zip(axes, THRESHOLDS):
        for i, name in enumerate(CLS_MODELS):
            share = pd.Series(lead_category(ev_store[(k, name)])).value_counts(normalize=True).reindex(LEAD_CATS).fillna(0)
            _stacked_shares(ax, i, share, LEAD_CATS, LEAD_COLORS, height=0.6, light_from=2, lw=2)
        ax.set_xlim(0, 100); ax.set_xlabel(f"% of {len(ev_store[(k, 'Persistence')])} test episodes")
        ax.set_title(f"Figure 3.3{'ab'[k == 99]} — Timing of the first alarm, Y{k}")
        ax.grid(False, axis="y")
    axes[0].set_yticks(range(len(CLS_MODELS)), CLS_MODELS); axes[0].invert_yaxis()
    fig.legend(handles=[Patch(color=c, label=l) for l, c in zip(LEAD_CATS, LEAD_COLORS)], loc="lower center", ncol=5,
               bbox_to_anchor=(0.5, -0.12))
    plt.show()


def pr_auc_intervals(boot, cls_test):
    fig, axes = plt.subplots(1, 2, figsize=(11, 2.8), sharey=True)
    for ax, k in zip(axes, THRESHOLDS):
        d = boot.loc[boot.threshold.eq(f"Y{k}")].set_index("model").reindex(CLS_MODELS)
        for i, name in enumerate(CLS_MODELS):
            ax.plot([d.PR_AUC_lo[name], d.PR_AUC_hi[name]], [i, i], color=MODEL_COLOR[name], lw=2)
            ax.scatter(d.PR_AUC[name], i, s=70, color=MODEL_COLOR[name], edgecolor="white", lw=2, zorder=3)
            ax.text(d.PR_AUC_hi[name] + 0.02, i, f"{d.PR_AUC[name]:.2f}", va="center", fontsize=8, color=TEXT)
        prev = cls_test.loc[cls_test.threshold.eq(f"Y{k}"), "prevalence"].iloc[0]
        ax.axvline(prev, color=TEXT2, lw=0.8, ls="--"); ax.text(prev + 0.01, 0.5, "prevalence", fontsize=7.5, color=TEXT2, va="center")
        ax.set_xlim(0, 1.05); ax.set_xlabel("PR-AUC (test), 90 % year-block interval")
        ax.set_title(f"Figure 3.4{'ab'[k == 99]} — PR-AUC with bootstrap interval, Y{k}")
    axes[0].set_yticks(range(len(CLS_MODELS)), CLS_MODELS); axes[0].invert_yaxis()
    plt.show()


def return_levels(gev, amx, thresholds):
    fitted = [s for s in SITE_ORDER if s in gev]
    fig, axes = plt.subplots(1, len(fitted), figsize=(4.2 * len(fitted), 3.5))
    Tgrid = np.logspace(np.log10(1.05), np.log10(500), 200)
    for ax, s in zip(np.atleast_1d(axes), fitted):
        c, loc, scale = gev[s]["params"]
        bp = gev[s]["boot_params"]
        bc = stats.genextreme.isf(1 / Tgrid[None, :], bp[:, :1], bp[:, 1:2], bp[:, 2:3])
        band_lo, band_hi = np.percentile(bc, 5, axis=0), np.percentile(bc, 95, axis=0)
        ax.fill_between(Tgrid, band_lo, band_hi, color=SITE_COLOR[s], alpha=0.15, lw=0)
        ax.plot(Tgrid, stats.genextreme.isf(1 / Tgrid, c, loc, scale), color=SITE_COLOR[s])
        xs = np.sort(gev[s]["x"]); n = len(xs)
        T_emp = 1 / (1 - (np.arange(1, n + 1) - 0.44) / (n + 0.12))          # Gringorten plotting positions
        ax.scatter(T_emp, xs, s=32, color=SITE_COLOR[s], edgecolor="white", lw=1.5, zorder=3)
        later = amx.loc[amx.code_site.eq(s) & amx.hy.ge(2015) & amx.amax.notna()].nlargest(1, "amax")
        for r in later.itertuples():
            ax.axhline(r.amax, color=TEXT2, lw=0.8, ls=":")
            ax.text(1.07, r.amax, f"largest 2015–2024 max ({int(r.hy) - 1}/{str(int(r.hy))[-2:]})", fontsize=7, color=TEXT2, va="bottom")
        ax.axhline(thresholds.u99[s], color=TEXT2, lw=0.8, ls="--")
        ax.text(450, thresholds.u99[s], "daily u99", fontsize=7, color=TEXT2, va="bottom", ha="right")
        ax.set_xscale("log"); ax.set_xticks([2, 10, 100], ["2", "10", "100"]); ax.set_xlim(1.05, 500)
        ax.set_title(SITE_SHORT[s], fontsize=9.5); ax.set_xlabel("Return period (years)")
        ax.set_ylim(0, max(band_hi[Tgrid <= 200].max(), later.amax.max()) * 1.08)
    np.atleast_1d(axes)[0].set_ylabel("Annual max daily Q (m³/s)")
    _suptitle(fig, "Figure 3.5 — GEV return levels from training annual maxima (band: 90 % bootstrap; dots: training maxima; dotted: largest 2015–2024 maximum)")
    plt.show()


# ------------------------------------------------------------------ Sections 2.11 and 3.8 (forward selection)
def forward_path(path, col, best, title, secondary=None, from_step=0, ax=None):
    """Figures 2.9 and 3.6: validation score after each forward-selection step, coloured by predictor group.
    `secondary` (column, label) is drawn as a second line; steps before `from_step` are left out of the plot."""
    pct = col.endswith("nMAE")
    path = path.loc[path.step >= from_step]
    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=(10, 4.2))
    x = path.step.to_numpy()
    lines = [(col, "#9c9c9c", "-")] + ([(secondary[0], "#cfcfcf", "--")] if secondary else [])
    for c_, color, ls in lines:
        ax.plot(x, path[c_] * (100 if pct else 1), color=color, lw=1.4, ls=ls, zorder=1)
    for xi, v, g in zip(x, path[col], path.group):
        ax.scatter(xi, v * (100 if pct else 1), s=50, color=GROUP_COLOR.get(g, "#9c9c9c"), edgecolor="white", lw=1.5, zorder=3)
    if secondary:
        ax.text(x[-1] + 0.2, path[secondary[0]].iloc[-1] * (100 if pct else 1), secondary[1], va="center", fontsize=7.5, color=TEXT2)
        ax.text(x[-1] + 0.2, path[col].iloc[-1] * (100 if pct else 1), "all days" if pct else "", va="center", fontsize=7.5, color=TEXT2)
    ax.axvline(best, color=TEXT, lw=0.8, ls="--")
    ax.text(best + 0.15, ax.get_ylim()[1], " best on validation", va="top", fontsize=7.5, color=TEXT2)
    labels = ["site only" if s == 0 else a for s, a in zip(path.step, path.added)]
    ax.set_xticks(x, labels, rotation=55, ha="right", fontsize=8)
    ax.set_xlim(x[0] - 0.5, x[-1] + (2.2 if secondary else 0.5))
    ax.set_ylabel("validation nMAE (%)" if pct else "validation PR-AUC")
    ax.set_title(title)
    ax.legend(handles=[Patch(color=c, label=g) for g, c in GROUP_COLOR.items() if g in set(path.group)],
              loc="upper right" if pct else "lower right", title="Group of the added predictor", title_fontsize=7.5)
    if standalone:
        plt.show()


# ------------------------------------------------------------------ Section 3.9 (rebalancing)
REBAL_COLOR = dict(zip(REBAL_VARIANTS, ["#191919", "#257de0", "#00b894", "#f47230", "#ee7fac", "#f2a600"]))


def rebalancing(reb, probs, te):
    """Figure 3.7: (a) test PR-AUC per variant and threshold, (b) reliability of raw vs prior-corrected SMOTE, Y95."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), width_ratios=[1.25, 1])
    ax = axes[0]
    raw = reb.loc[reb.probabilities.eq("raw")]
    for j, k in enumerate(THRESHOLDS):
        d = raw.loc[raw.threshold.eq(f"Y{k}")].set_index("variant").reindex(REBAL_VARIANTS)
        for i, name in enumerate(REBAL_VARIANTS):
            ax.scatter(d.test_PR_AUC[name], i + (j - 0.5) * 0.28, s=60, marker="o" if k == 95 else "D",
                       color=REBAL_COLOR[name], edgecolor="white", lw=1.5, zorder=3)
            ax.text(d.test_PR_AUC[name] + 0.008, i + (j - 0.5) * 0.28, f"Y{k} {d.test_PR_AUC[name]:.2f}", va="center",
                    fontsize=7, color=TEXT2)
        ref = d.test_PR_AUC["No rebalancing"]
        ax.axvline(ref, color=TEXT2, lw=0.7, ls=":" if k == 95 else "--")
    ax.set_yticks(range(len(REBAL_VARIANTS)), REBAL_VARIANTS); ax.invert_yaxis()
    lo, hi = raw.test_PR_AUC.min(), raw.test_PR_AUC.max()
    ax.set_xlim(lo - 0.01, hi + 0.035)
    ax.set_xlabel("Test PR-AUC (circles: Y95, diamonds: Y99; vertical lines: no rebalancing)")
    ax.set_title("Figure 3.7a — Test PR-AUC by rebalancing variant (raw probabilities)")
    ax = axes[1]
    y = te["y95"].astype(int).to_numpy()
    bins = np.array([0, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.7, 1.0])
    for (name, corr), ls, lab in [(("No rebalancing", False), "-", "No rebalancing"),
                                  (("SMOTE 1:1", False), "--", "SMOTE 1:1, raw"),
                                  (("SMOTE 1:1", True), "-", "SMOTE 1:1, prior-corrected")]:
        p = probs[(95, name, corr)]
        dfc = (pd.DataFrame({"b": np.digitize(p, bins[1:-1]), "p": p, "y": y}).groupby("b")
                 .agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size")))
        dfc = dfc.loc[dfc.n >= 10]
        ax.plot(dfc.p, dfc.y, ls=ls, color=REBAL_COLOR[name], marker="o", ms=5, markeredgecolor="white", label=lab)
    ax.plot([0, 1], [0, 1], color=TEXT, lw=0.8)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xlabel("Mean forecast probability (bin)"); ax.set_ylabel("Observed frequency")
    ax.set_title("Figure 3.7b — Reliability, Y95 (test)")
    ax.legend(loc="upper left")
    plt.show()


# ------------------------------------------------------------------ Section 3.10 (declustered events)
def declustered(dec):
    """Figure 3.8: event recall and share of episodes alarmed by onset, all episodes vs declustered episodes."""
    models_ = dec.model.unique().tolist()
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.9), sharey=True)
    h = 0.2
    for ax, k in zip(axes, THRESHOLDS):
        d = dec.loc[dec.threshold.eq(f"Y{k}")].set_index("model").reindex(models_)
        yy = np.arange(len(models_))
        for off, col, color, lab in [(-1.5, "recall_all", "#cce3fd", "event recall, all episodes"),
                                     (-0.5, "recall_declustered", "#2370cd", "event recall, declustered"),
                                     (0.5, "by_onset_all", "#fde0c8", "alarmed by onset, all episodes"),
                                     (1.5, "by_onset_declustered", "#f47230", "alarmed by onset, declustered")]:
            ax.barh(yy + off * h, d[col] * 100, height=h * 0.95, color=color, label=lab)
        ax.set_xlim(0, 100); ax.set_xlabel("% of test episodes")
        n_all, n_d = int(d.episodes_all.iloc[0]), int(d.episodes_declustered.iloc[0])
        ax.set_title(f"Figure 3.8{'ab'[k == 99]} — Y{k}: {n_all} episodes, {n_d} after declustering")
        ax.grid(False, axis="y")
    axes[0].set_yticks(np.arange(len(models_)), models_); axes[0].invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=4, frameon=False)
    plt.show()


# ------------------------------------------------------------------ Section 2.12 (target scale)
def target_scale(tab):
    """Figure 2.10: validation (hollow) and test (filled) pooled nMAE of every target variant, all days and high-flow days."""
    tab = tab.reset_index(drop=True)
    labels = [f"{m_} · {t_}" for m_, t_ in zip(tab.model, tab.target)]
    yy = np.arange(len(tab))
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.42 * len(tab) + 1.4), sharey=True)
    for ax, col, title in [(axes[0], "nMAE", "all days (/ site median)"), (axes[1], "nMAE_high", "high-flow days (/ u95)")]:
        for i, r in tab.iterrows():
            color = MODEL_COLOR["HGB" if r.model == "HGB" else "Random forest"]
            v, t = r[f"val_{col}"] * 100, r[f"test_{col}"] * 100
            ax.plot([v, t], [i, i], color="#cfcfcf", lw=1.2, zorder=1)
            ax.scatter(v, i, s=46, facecolor="white", edgecolor=color, lw=1.6, zorder=3)
            ax.scatter(t, i, s=46, color=color, edgecolor="white", lw=1.2, zorder=3)
            if r["best_val_all_days" if col == "nMAE" else "best_val_high_flow"]:
                ax.text(max(v, t) + 0.15, i, "best on validation", va="center", fontsize=7, color=TEXT2)
        ax.set_xlabel(f"nMAE, {title} (%)")
        ax.set_title(f"Figure 2.10{'ab'[col == 'nMAE_high']} — Target scale, {title.split(' (')[0]}")
        ax.grid(False, axis="y")
    axes[0].set_yticks(yy, labels, fontsize=8); axes[0].invert_yaxis()
    axes[1].legend(handles=[Line2D([], [], marker="o", ls="", ms=7, markerfacecolor="white", markeredgecolor=TEXT2, label="validation"),
                            Line2D([], [], marker="o", ls="", ms=7, color=TEXT2, label="test")], loc="lower right")
    plt.show()


# ------------------------------------------------------------------ Section 2.8 (SHAP values)
SHAP_CMAP = mpl.colors.LinearSegmentedColormap.from_list("low_high", ["#257de0", "#c8c8c8", "#f47230"])


def _beeswarm(ax, phi, X, groups, max_display, rng):
    order = phi.abs().mean().sort_values(ascending=False).index[:max_display]
    for i, f in enumerate(order):
        v = phi[f].to_numpy()
        hist, edges = np.histogram(v, bins=80)
        dens = hist[np.clip(np.digitize(v, edges) - 1, 0, len(hist) - 1)] / hist.max()
        y = i + rng.uniform(-1, 1, len(v)) * 0.4 * np.sqrt(dens)
        x = X[f]
        if isinstance(x.dtype, pd.CategoricalDtype):
            c = np.array([mpl.colors.to_rgba("#9c9c9c")] * len(v))
        else:
            pct = x.rank(pct=True).to_numpy()
            c = SHAP_CMAP(np.nan_to_num(pct, nan=0.5))
            c[np.isnan(pct)] = mpl.colors.to_rgba("#e3e3e3")
        ax.scatter(v, y, c=c, s=2.5, lw=0, alpha=0.7, rasterized=True)
    ax.axvline(0, color=TEXT2, lw=0.8)
    ax.set_yticks(range(len(order)), order)
    ax.tick_params(axis="y", pad=12)
    tr = mpl.transforms.blended_transform_factory(ax.transAxes, ax.transData)
    ax.scatter(np.full(len(order), -0.012), range(len(order)), transform=tr, marker="s", s=22, clip_on=False,
               color=[GROUP_COLOR.get(groups.get(f, "Flow"), "#9c9c9c") for f in order])
    ax.set_ylim(len(order) - 0.4, -0.6)
    ax.grid(False, axis="y")
    return order


def shap_beeswarm(panels, title, max_display=21):
    """Figure 2.5: SHAP beeswarm per model. `panels` = list of (phi, X, panel title, x label). One dot per
    validation day; colour = the predictor's value (percentile: blue low, grey median, orange high; light grey missing,
    grey for the site indicator); square = predictor group."""
    rng = np.random.default_rng(0)
    n = max(min(max_display, p[0].shape[1]) for p in panels)
    fig, axes = plt.subplots(1, len(panels), figsize=(6.4 * len(panels), 0.32 * n + 1.6))
    used = set()
    for ax, (phi, X, sub, xlab) in zip(np.atleast_1d(axes), panels):
        order = _beeswarm(ax, phi, X, FEATURE_GROUP, max_display, rng)
        used |= {FEATURE_GROUP.get(f, "Flow") for f in order}
        ax.set_title(sub, fontsize=9.5)
        ax.set_xlabel(xlab)
    sm = mpl.cm.ScalarMappable(cmap=SHAP_CMAP, norm=mpl.colors.Normalize(0, 100))
    cb = fig.colorbar(sm, ax=np.atleast_1d(axes)[-1], shrink=0.5, aspect=25, pad=0.02)
    cb.set_label("predictor value (percentile)", fontsize=8)
    cb.outline.set_visible(False)
    fig.legend(handles=[Patch(color=c, label=g) for g, c in GROUP_COLOR.items() if g in used], loc="outside lower center",
               ncol=len(used), title="Predictor group (square next to the name)", title_fontsize=7.5)
    _suptitle(fig, title)
    plt.show()


# ------------------------------------------------------------------ Sections 2.13 and 3.12 (other models)
FAMILY_COLOR = {"Baseline": "#9c9c9c", "Linear": "#257de0", "Neighbours": "#0b6e4f", "Kernel": "#4b2991",
                "Trees": "#f47230"}


def _zoo_panel(ax, tab, col, scale, xlab, title, ref=None):
    names = tab.model.tolist()
    for i, r in enumerate(tab.itertuples()):
        c = FAMILY_COLOR[r.family]
        v, t = getattr(r, f"val_{col}") * scale, getattr(r, f"test_{col}") * scale
        ax.plot([v, t], [i, i], color="#cfcfcf", lw=1.2, zorder=1)
        ax.scatter(v, i, s=46, facecolor="white", edgecolor=c, lw=1.6, zorder=3)
        ax.scatter(t, i, s=46, color=c, edgecolor="white", lw=1.2, zorder=3)
    if ref is not None:
        ax.axvline(ref * scale, color=TEXT2, lw=0.8, ls="--")
    ax.set_yticks(range(len(names)), names)
    ax.set_ylim(len(names) - 0.5, -0.5)
    ax.set_xlabel(xlab)
    ax.set_title(title, fontsize=9.5)
    ax.grid(False, axis="y")


def _zoo_legend(fig, families):
    h = [Patch(color=FAMILY_COLOR[f], label=f) for f in FAMILY_COLOR if f in families]
    h += [Line2D([], [], marker="o", ls="", ms=7, markerfacecolor="white", markeredgecolor=TEXT2, label="validation"),
          Line2D([], [], marker="o", ls="", ms=7, color=TEXT2, label="test")]
    fig.legend(handles=h, loc="outside lower center", ncol=len(h))


def model_zoo_regression(tab):
    """Figure 2.11: pooled nMAE of every regressor, validation (hollow) and test (filled), coloured by family;
    dashed line = HGB on test."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 0.36 * len(tab) + 1.4), sharey=True)
    hgb = tab.set_index("model").loc["HGB"]
    _zoo_panel(axes[0], tab, "nMAE", 100, "nMAE (% of the site median)", "Figure 2.11a — All days", hgb.test_nMAE)
    _zoo_panel(axes[1], tab, "nMAE_high", 100, "nMAE (% of u95)", "Figure 2.11b — High-flow days", hgb.test_nMAE_high)
    _zoo_legend(fig, set(tab.family))
    _suptitle(fig, "Figure 2.11 — Other regression methods vs the main models (pooled, equal site weights; lower is better)")
    plt.show()


def model_zoo_classification(tab):
    """Figure 3.9: PR-AUC of every classifier, validation (hollow) and test (filled), Y95 and Y99."""
    n = tab.model.nunique()
    fig, axes = plt.subplots(1, 2, figsize=(12, 0.36 * n + 1.4), sharey=True)
    for j, (ax, k) in enumerate(zip(axes, THRESHOLDS)):
        t = tab.loc[tab.threshold.eq(f"Y{k}")]
        _zoo_panel(ax, t, "PR_AUC", 1, "PR-AUC", f"Figure 3.9{'ab'[j]} — Y{k}",
                   t.set_index("model").loc["HGB classifier"].test_PR_AUC)
    _zoo_legend(fig, set(tab.family))
    _suptitle(fig, "Figure 3.9 — Other classifiers vs the main models (higher is better; dashed line = HGB classifier on test)")
    plt.show()
