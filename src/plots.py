"""All notebook figures. Each function draws one numbered figure ("Figure x.y" in its title), saves it to
results/figures/fig_x_y.pdf and .png, and shows it."""
import re

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy import stats
from sklearn.metrics import precision_recall_curve

from .config import (BLUES, CLS_MODELS, FLOW_CLASSES, MODEL_COLOR, REBAL_VARIANTS, REG_MODELS, RESULTS, SITE_COLOR, SITE_ORDER,
                     SITE_SHORT, SPLIT_SHADE, TEXT, TEXT2, THRESHOLDS)
from .kriging import VARIO_MODELS
from .metrics import LEAD_CATS, alarm_metrics, lead_category

REPORT_WIDTH_IN = 7.5   # the report figure is drawn at about the A4 text width, so 9 pt text prints at ~8 pt
LEAD_COLORS = ["#0e3d7e", "#2370cd", "#84b9f3", "#cce3fd", "#e3e3e3"]
SITE_NAMES = [SITE_SHORT[s] for s in SITE_ORDER]


def _finish(fig, fig_id, report_width=None):
    """Save the figure as results/figures/fig_<id>.pdf / .png, then show it. The report version
    (fig_<id>_report.pdf) has no overall title and no "Figure x.y —" prefixes: LaTeX captions replace them."""
    out = RESULTS / "figures"
    out.mkdir(parents=True, exist_ok=True)
    stem = f"fig_{fig_id.replace('.', '_')}"
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{stem}.{ext}", bbox_inches="tight", dpi=150)
    strip = lambda t: re.sub(r"^Figure [\d.]+[a-z]? — ", "", t)
    sup = fig._suptitle.get_text() if fig._suptitle else ""
    saved = [(ax, ax.get_title(loc="left"), ax.get_title(loc="center")) for ax in fig.axes]
    single = sum(bool(tl or tc) for _, tl, tc in saved) == 1
    if sup:
        fig._suptitle.set_text("")
    for ax, tl, tc in saved:
        ax.set_title("" if single else strip(tl), loc="left"); ax.set_title("" if single else strip(tc), loc="center")
    size = fig.get_size_inches()
    fig.set_size_inches(size * min(1.0, (report_width or REPORT_WIDTH_IN) / size[0]))   # drawn at its printed width: fonts stay readable
    fig.savefig(out / f"{stem}_report.pdf", bbox_inches="tight")
    fig.set_size_inches(size)
    if sup:
        fig._suptitle.set_text(sup)
    for ax, tl, tc in saved:
        ax.set_title(tl, loc="left"); ax.set_title(tc, loc="center")
    plt.show()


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
    _finish(fig, "0.1")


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
    _finish(fig, "0.2")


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
    _finish(fig, "1.1", report_width=4.6)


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
    _finish(fig, "1.2")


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
    _finish(fig, "1.3")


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
    _finish(fig, "1.4")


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
    _finish(fig, "1.5")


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
    _finish(fig, "1.6")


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
    _finish(fig, "1.7")


# ------------------------------------------------------------------ Section 2
# ------------------------------------------------------------------ Part 1
LEARNED_REG = REG_MODELS[1:]
FS_STYLE = {"Base": dict(alpha=1.0, hatch=None), "Enriched": dict(alpha=0.45, hatch=None)}


def ablation(abl):
    """Figure 2.1: validation skill of XGBoost for nested predictor sets (the base set is the subject's)."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.4 * len(abl) + 1.0), sharey=True)
    yy = np.arange(len(abl))
    for ax, col, title in zip(axes, ["skill", "skill_high"], ["all days", "high-flow days (Q > u95)"]):
        v = abl[col] * 100
        colors = [MODEL_COLOR["XGBoost"] if f.startswith(("Base (", "Enriched")) else "#f9c3a6" for f in abl.feature_set]
        ax.barh(yy, v, height=0.55, color=colors)
        for yb, val in zip(yy, v):
            ax.text(val + 0.4, yb, f"{val:+.1f}%", va="center", ha="left", fontsize=8, color=TEXT)
        ax.axvline(0, color=TEXT2, lw=0.8)
        ax.set_xlim(min(v.min() - 3, 0), v.max() + 6)
        ax.set_title(f"Figure 2.1{'ab'[col == 'skill_high']} — {title}")
        ax.set_xlabel("Skill vs persistence, validation (%)")
    axes[0].set_yticks(yy, abl.feature_set); axes[0].invert_yaxis()
    _suptitle(fig, "Figure 2.1 — What each group of predictors adds (XGBoost, validation 2015–2019)")
    _finish(fig, "2.1")


def test_skill(per_site):
    """Figure 2.2: test skill vs persistence per site, base (solid) and enriched (light) predictors."""
    pers = per_site.loc[per_site.model.eq("Persistence")].set_index("code_site")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    ypos, h = np.arange(len(SITE_ORDER)), 0.13
    for ax, metric, title in zip(axes, ["MAE", "MAE_high"], ["all test days", "high-flow test days (Q > u95)"]):
        j = 0
        for n in LEARNED_REG:
            for fs in ("Base", "Enriched"):
                d = per_site.loc[per_site.model.eq(f"{n} ({fs.lower()})")].set_index("code_site").reindex(SITE_ORDER)
                v = (1 - d[metric] / pers[metric].reindex(SITE_ORDER)) * 100
                ax.barh(ypos + (j - 2.5) * h, v, height=h * 0.92, color=MODEL_COLOR[n], alpha=FS_STYLE[fs]["alpha"])
                j += 1
        ax.axvline(0, color=TEXT2, lw=0.8)
        ax.set_title(f"Figure 2.2{'ab'[metric == 'MAE_high']} — {title}")
        ax.set_xlabel("1 − MAE(model) / MAE(persistence), %")
    axes[0].set_yticks(ypos, SITE_NAMES); axes[0].invert_yaxis()
    handles = [Patch(color=MODEL_COLOR[n], label=n) for n in LEARNED_REG]
    handles += [Patch(color=TEXT2, alpha=a, label=f"{fs} predictors") for fs, a in [("Base", 1.0), ("Enriched", 0.45)]]
    fig.legend(handles=handles, loc="outside lower center", ncol=5)
    _suptitle(fig, "Figure 2.2 — Test skill vs persistence per site (2020–2024)")
    _finish(fig, "2.2")


def rolling_origin(ro):
    """Figure 2.3: skill of each model when trained on all years before Y and scored on Y (base predictors)."""
    fig, ax = plt.subplots(figsize=(6.5, 3))
    for n in LEARNED_REG:
        ax.plot(ro.year, ro[n] * 100, marker="o", ms=7, color=MODEL_COLOR[n], markeredgecolor="white", markeredgewidth=1.5, label=n)
    ax.axhline(0, color=TEXT2, lw=0.8)
    ax.set_xticks(ro.year); ax.set_xlim(2014.7, 2019.3)
    ax.set_ylabel("Skill vs persistence (%)")
    ax.set_title("Figure 2.3 — Rolling-origin skill, base predictors")
    ax.legend(loc="lower left")
    _finish(fig, "2.3")


def lead_time(info_res):
    """Figure 2.4: test error when the forecast is issued 1, 2 or 3 days ahead, or published one day late."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
    lead_res = info_res.loc[info_res.variant.ne("Publication delay (1 day)")]
    delay_res = info_res.loc[info_res.variant.eq("Publication delay (1 day)")]
    for ax, col, title in zip(axes, ["nMAE", "nMAE_high"], ["all days (error / median)", "high-flow days (error / u95)"]):
        for n in REG_MODELS:
            d = lead_res.loc[lead_res.model.eq(n)].sort_values("lead_days")
            ax.plot(d.lead_days, d[col] * 100, marker="o", ms=7, color=MODEL_COLOR[n], markeredgecolor="white",
                    markeredgewidth=1.5, ls="--" if n == "Persistence" else "-")
            ax.scatter([1.1], delay_res.loc[delay_res.model.eq(n), col] * 100, marker="D", s=34, facecolor="white",
                       edgecolor=MODEL_COLOR[n], lw=1.5, zorder=4)
        ax.set_xticks([1, 2, 3], ["1 day", "2 days", "3 days"]); ax.set_xlim(0.8, 3.2)
        ax.set_ylabel("Pooled nMAE (%)"); ax.set_ylim(0, None)
        ax.set_title(f"Figure 2.4{'ab'[col == 'nMAE_high']} — {title}")
    axes[0].legend(handles=[Line2D([], [], color=MODEL_COLOR[n], marker="o", ls="--" if n == "Persistence" else "-", label=n) for n in REG_MODELS]
                   + [Line2D([], [], marker="D", ls="", markerfacecolor="white", markeredgecolor=TEXT2, label="1-day publication delay")],
                   loc="lower right", ncol=2)
    _suptitle(fig, "Figure 2.4 — Test error vs lead time, base predictors")
    _finish(fig, "2.4")


# ------------------------------------------------------------------ Part 2
def _reliability_points(p, y, bins=np.array([0, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.7, 1.0]), min_n=10):
    d = (pd.DataFrame({"b": np.digitize(p, bins[1:-1]), "p": p, "y": y}).groupby("b")
         .agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size")))
    return d.loc[d.n >= min_n]


def pr_and_reliability(te, r):
    """Figure 3.1: precision–recall curves (dots: frozen alarm cut-off) and reliability, Y95 and Y99, one feature set."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for j, k in enumerate(THRESHOLDS):
        y = te[f"y{k}"].astype(int).to_numpy()
        ax = axes[0, j]
        for name in CLS_MODELS:
            prec, rec, _ = precision_recall_curve(y, r.scores[(k, name, "test")])
            ax.plot(rec, prec, color=MODEL_COLOR[name], lw=1.8, ls="--" if name == "Persistence" else "-", label=name, drawstyle="steps-post")
            pr_, rc_, _ = alarm_metrics(y, r.alarms[(k, name, "test")])
            ax.scatter([rc_], [pr_], s=60, color=MODEL_COLOR[name], edgecolor="white", lw=2, zorder=5)
        ax.axhline(y.mean(), color=TEXT2, lw=0.8)
        ax.text(0.99, y.mean(), f"prevalence {y.mean():.1%}", ha="right", va="bottom", fontsize=7.5, color=TEXT2)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.02); ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
        ax.set_title(f"Figure 3.1{'ab'[j]} — Precision–recall, Y{k}")
        ax = axes[1, j]
        for name in CLS_MODELS[1:]:
            d = _reliability_points(r.probs[(k, name, "test")], y)
            ax.plot(d.p, d.y, color=MODEL_COLOR[name], marker="o", ms=6, markeredgecolor="white", markeredgewidth=1.5, label=name)
        ax.plot([0, 1], [0, 1], color=TEXT, lw=0.8)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xlabel("Mean forecast probability (bin)"); ax.set_ylabel("Observed frequency")
        ax.set_title(f"Figure 3.1{'cd'[j]} — Reliability, Y{k} (bins with ≥ 10 days)")
    axes[0, 1].legend(loc="lower left"); axes[1, 0].legend(loc="upper left")
    _suptitle(fig, f"Figure 3.1 — Ranking and calibration on the test period, {r.label.lower()} predictors")
    _finish(fig, "3.1")


def first_alarm_timing(ev_store, rows):
    """Figure 3.2: timing of the first alarm relative to the onset of each (declustered) test episode.
    `rows`: list of (feature set, model) in display order."""
    labels = [n if fs == "–" else f"{n.replace('Logistic (elastic net)', 'Elastic net')} ({fs.lower()})" for fs, n in rows]
    fig, axes = plt.subplots(1, 2, figsize=(12, 0.42 * len(rows) + 1.4), sharey=True)
    for ax, k in zip(axes, THRESHOLDS):
        for i, (fs, n) in enumerate(rows):
            ev = ev_store[(fs, k, n)]
            share = pd.Series(lead_category(ev)).value_counts(normalize=True).reindex(LEAD_CATS).fillna(0)
            _stacked_shares(ax, i, share, LEAD_CATS, LEAD_COLORS, height=0.6, light_from=2, lw=2)
        ax.set_xlim(0, 100); ax.set_xlabel(f"% of {len(ev_store[(rows[0][0], k, rows[0][1])])} test episodes")
        ax.set_title(f"Figure 3.2{'ab'[k == 99]} — Y{k}")
        ax.grid(False, axis="y")
    axes[0].set_yticks(range(len(rows)), labels); axes[0].invert_yaxis()
    fig.legend(handles=[Patch(color=c, label=l) for l, c in zip(LEAD_CATS, LEAD_COLORS)], loc="outside lower center", ncol=5)
    _suptitle(fig, "Figure 3.2 — When does the first alarm come? (episodes less than 7 days apart merged)")
    _finish(fig, "3.2")


def pr_auc_intervals(boot, daily):
    """Figure 3.3: test PR-AUC with its 90 % year-block bootstrap interval."""
    labels = [n if fs == "–" else f"{n} ({fs.lower()})" for fs, n in zip(boot.features, boot.model)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.4 * len(boot) / 2 + 1.4), sharey=True)
    for ax, k in zip(axes, THRESHOLDS):
        b = boot.loc[boot.threshold.eq(f"Y{k}")].reset_index(drop=True)
        d = daily.loc[daily.threshold.eq(f"Y{k}")].reset_index(drop=True)
        for i, row in b.iterrows():
            c = MODEL_COLOR[row.model]
            ax.plot([row.PR_AUC_lo, row.PR_AUC_hi], [i, i], color=c, lw=2, alpha=1 if row.features != "Enriched" else 0.5)
            ax.scatter(d.PR_AUC[i], i, s=60, color=c, edgecolor="white", lw=2, zorder=3, alpha=1 if row.features != "Enriched" else 0.5)
            ax.text(row.PR_AUC_hi + 0.015, i, f"{d.PR_AUC[i]:.2f}", va="center", fontsize=8, color=TEXT)
        ax.set_xlim(0.4, 1.05); ax.set_xlabel("PR-AUC (test), 90 % interval over test years")
        ax.set_title(f"Figure 3.3{'ab'[k == 99]} — Y{k}")
    n = len(boot) // 2
    axes[0].set_yticks(range(n), labels[:n]); axes[0].invert_yaxis()
    _suptitle(fig, "Figure 3.3 — PR-AUC with year-block bootstrap interval")
    _finish(fig, "3.3")


def rebalancing(reb):
    """Figure 3.4: test PR-AUC of each rebalancing variant (raw probabilities), Y95 and Y99."""
    fig, ax = plt.subplots(figsize=(8, 3))
    raw = reb.loc[reb.probabilities.eq("raw")]
    for j, k in enumerate(THRESHOLDS):
        d = raw.loc[raw.threshold.eq(f"Y{k}")].set_index("variant").reindex(REBAL_VARIANTS)
        for i, name in enumerate(REBAL_VARIANTS):
            yb = i + (j - 0.5) * 0.3
            ax.scatter(d.test_PR_AUC[name], yb, s=55, marker="o" if k == 95 else "D", color=MODEL_COLOR["XGBoost"] if k == 95 else TEXT2,
                       edgecolor="white", lw=1.5, zorder=3)
            ax.text(d.test_PR_AUC[name] + 0.006, yb, f"Y{k} {d.test_PR_AUC[name]:.2f}", va="center", fontsize=7, color=TEXT2)
        ax.axvline(d.test_PR_AUC["No rebalancing"], color=TEXT2, lw=0.7, ls=":" if k == 95 else "--")
    ax.set_yticks(range(len(REBAL_VARIANTS)), REBAL_VARIANTS); ax.invert_yaxis()
    ax.set_xlim(raw.test_PR_AUC.min() - 0.01, raw.test_PR_AUC.max() + 0.04)
    ax.set_xlabel("Test PR-AUC (circles: Y95, diamonds: Y99; lines: no rebalancing)")
    ax.set_title("Figure 3.4 — Rebalancing the training set does not improve the ranking (XGBoost, base)")
    _finish(fig, "3.4")
