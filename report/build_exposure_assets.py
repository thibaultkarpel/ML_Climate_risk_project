"""Build the Part 3 exposure figure and tables (Paris 13e) used by report.tex, without re-running analysis.ipynb.

    python report/build_exposure_assets.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import exposure as ex  # noqa: E402
from src.plots import scalebar  # noqa: E402
from src.style import apply_style  # noqa: E402

REPORT = ROOT / "report"
ACTIVITY_EN = {"Café et Restaurant": "Cafés and restaurants", "Culture et loisirs": "Culture and leisure",
               "Alimentaire": "Food retail", "Service aux particuliers": "Personal services", "Santé-Beauté": "Health and beauty",
               "Agence": "Agencies", "Equipement de la personne": "Clothing and accessories",
               "Bricolage-Jardinage": "DIY and gardening", "Hôtel et Auberge de jeunesse": "Hotels and hostels",
               "Equipement de la maison": "Home furnishing"}


def tex(s):
    return str(s).replace("&", r"\&").replace("%", r"\%")


def num(n):
    return f"{n:,}".replace(",", r"\,")


def pct(x, d=1):
    return f"{100 * x:.{d}f}\\%"


def exposure_tex(t, note):
    rows = [r"\begin{tabular}{lrrr}", r"\toprule", r" & Exposed & Total & Share \\", r"\midrule"]
    for r in t.itertuples():
        depth = (len(r.item) - len(r.item.lstrip())) // 2
        label = r"\hspace{%.1fem}" % (depth * 0.8) + tex(r.item.strip()) if depth else tex(r.item)
        alt = "" if r.alt != r.alt or r.alt is None else f" ({int(r.alt)})"
        rows.append(f"{label} & {num(r.exposed)}{alt} & {num(r.total)} & {pct(r.share)} \\\\")
    rows += [r"\midrule", r"\multicolumn{4}{l}{" + tex(note).replace("Dwellings in exposed residential buildings: ≥ 3,119", r"Dwellings: $\geq$ 3\,119").replace(" buildings have no count", " residential buildings without count") + r"} \\",
             r"\bottomrule", r"\end{tabular}"]
    return "\n".join(rows)


def shops_tex(a, n_shops):
    rows = [r"\begin{tabular}{lrrr}", r"\toprule", r"Activity (BDCom group) & Exposed & \% exposed & \% of group \\",
            r"\midrule"]
    rows += [f"{tex(ACTIVITY_EN.get(r.activity, r.activity))} & {r.exposed} & {pct(r.share_of_exposed)} & {pct(r.share_of_group)} \\\\"
             for r in a.itertuples()]
    rows += [r"\midrule", f"Total & {a.exposed.sum()} & 100\\% & {pct(a.exposed.sum() / n_shops)} \\\\",
             r"\bottomrule", r"\end{tabular}"]
    return "\n".join(rows)


def main():
    apply_style()
    L = ex.flag_exposure(ex.load_layers("13"))
    t, note = ex.exposure_table(L)
    a = ex.shops_by_activity(L)
    t.to_csv(REPORT / "data" / "exposure_13.csv", index=False)
    a.to_csv(REPORT / "data" / "shops_13.csv", index=False)
    (REPORT / "tables" / "tab_exposure.tex").write_text(exposure_tex(t, note), encoding="utf-8")
    (REPORT / "tables" / "tab_shops.tex").write_text(shops_tex(a, len(L["shops"])), encoding="utf-8")
    plt.show = lambda: None
    ex.exposure_map(L)
    fig = plt.gcf()
    ax = fig.axes[0]
    ax.set_title("")
    x0, y0, x1, y1 = L["flood"].union_all().buffer(250).bounds      # crop to the flooded east of the arrondissement
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
    for a in ax.lines + ax.texts:                                      # scale bar drawn for the uncropped extent
        a.remove()
    scalebar(ax, 0.5, loc=(0.05, 0.04))
    leg = ax.get_legend()
    handles, labels = leg.legend_handles, [t.get_text() for t in leg.get_texts()]
    leg.remove()
    fig.legend(handles, labels, loc="outside lower center", ncol=2, fontsize=7, handlelength=1.2, columnspacing=1)
    fig.set_size_inches(4.2, 5.0)
    for ext, kw in (("pdf", {}), ("png", dict(dpi=170))):
        fig.savefig(REPORT / "figures" / f"fig_5_1.{ext}", bbox_inches="tight", pad_inches=0.02, **kw)


if __name__ == "__main__":
    main()
