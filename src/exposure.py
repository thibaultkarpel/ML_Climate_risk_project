"""Part 3: buildings, shops and public facilities inside the historical PHEC (1910) flood envelope (Section 5)."""
import geopandas as gpd
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from .config import RAW_DIR, TEXT, TEXT2
from .plots import _finish, scalebar

PARIS_DIR = RAW_DIR / "data_partie3_paris 2" / "par_arrondissement"
LAYERS = {"limit": "limite", "flood": "inondation_historique_PHEC", "res": "batiments_residentiels",
          "shops": "commerces_bdcom2023", "fac": "equipements_publics", "fac_bldg": "batiments_associes_equipements_publics"}
CRS = 2154               # Lambert-93: metric, for areas and buffers
BUFFER_M = 10            # sensitivity: shop/facility points geocoded on the street side of a facade
FLOOD_C, RES_C, FAC_C, SHOP_C, OTHER_C = "#84b9f3", "#f47230", "#b5179e", "#191919", "#dcdcdc"


def load_layers(arr="13"):
    """Read the arrondissement's six layers and reproject them to Lambert-93."""
    return {k: gpd.read_file(PARIS_DIR / arr / f"{f}.geojson").to_crs(CRS) for k, f in LAYERS.items()}


def flag_exposure(L):
    """Add exposure flags: buildings whose footprint intersects the envelope (main rule) or whose centroid lies in it;
    points inside the envelope (main rule) or within BUFFER_M metres of it."""
    env = L["flood"].union_all()
    for k in ("res", "fac_bldg"):
        L[k]["exposed"] = L[k].intersects(env)
        L[k]["exposed_centroid"] = L[k].centroid.within(env)
    for k in ("shops", "fac"):
        L[k]["exposed"] = L[k].within(env)
        L[k]["exposed_buffer"] = L[k].within(env.buffer(BUFFER_M))
    return L


def unique_buildings(L):
    """One row per BD TOPO building (cleabs) across the residential and facility layers, with its roles."""
    res, fb = L["res"].set_index("cleabs"), L["fac_bldg"].set_index("cleabs")
    b = pd.DataFrame(index=res.index.union(fb.index))
    b["residential"], b["facility"] = b.index.isin(res.index), b.index.isin(fb.index)
    for c in ("exposed", "exposed_centroid", "nombre_de_logements", "est_usage_commercial_bdtopo"):
        b[c] = res[c].combine_first(fb[c]).reindex(b.index)
    return b


def exposure_table(L):
    """Exposed counts, arrondissement totals and shares; each building is counted once (cleabs)."""
    b = unique_buildings(L)
    e, rows = b[b.exposed], []
    add = lambda item, n, tot, alt=None: rows.append(dict(item=item, exposed=n, total=tot, alt=alt))
    add("Buildings (unique BD TOPO objects)", len(e), len(b), int(b.exposed_centroid.sum()))
    add("  residential or mixed", int(e.residential.sum()), int(b.residential.sum()),
        int((b.residential & b.exposed_centroid).sum()))
    add("    also hosting a public facility", int((e.residential & e.facility).sum()),
        int((b.residential & b.facility).sum()))
    add("    with a commercial use (BD TOPO)", int((e.residential & e.est_usage_commercial_bdtopo.astype(bool)).sum()),
        int((b.residential & b.est_usage_commercial_bdtopo.astype(bool)).sum()))
    add("  public facility only", int((e.facility & ~e.residential).sum()),
        int((b.facility & ~b.residential).sum()), int((b.facility & ~b.residential & b.exposed_centroid).sum()))
    s, f = L["shops"], L["fac"]
    add("Shops and services (BDCom 2023)", int(s.exposed.sum()), len(s), int(s.exposed_buffer.sum()))
    add("  distinct address points", s.geometry[s.exposed].to_wkt().nunique(), s.geometry.to_wkt().nunique())
    add("Public facilities (points)", int(f.exposed.sum()), len(f), int(f.exposed_buffer.sum()))
    t = pd.DataFrame(rows)
    t["share"] = t.exposed / t.total
    dw = e.loc[e.residential, "nombre_de_logements"]
    note = f"Dwellings in exposed residential buildings: ≥ {dw.sum():,.0f} ({dw.isna().sum()} of {len(dw)} buildings have no count)"
    return t, note


def shops_by_activity(L, level="niv18_libelle"):
    """Exposed shops by BDCom activity group, with the group's share of the arrondissement's shops of that group."""
    s = L["shops"]
    t = s.groupby(level).agg(exposed=("exposed", "sum"), total=("exposed", "size"))
    t = t[t.exposed > 0].sort_values("exposed", ascending=False)
    t["share_of_exposed"], t["share_of_group"] = t.exposed / t.exposed.sum(), t.exposed / t.total
    return t.reset_index().rename(columns={level: "activity"})


def exposure_map(L):
    """Figure 5.1: envelope, exposed buildings by role, other buildings, exposed shops and public-facility points."""
    b = unique_buildings(L)
    geo = pd.concat([L["res"][["cleabs", "geometry"]], L["fac_bldg"][["cleabs", "geometry"]]]).drop_duplicates("cleabs")
    geo = geo.set_index("cleabs").join(b[["residential", "facility", "exposed"]])
    s, f = L["shops"], L["fac"]
    fig, ax = plt.subplots(figsize=(7.4, 6.4))
    L["flood"].plot(ax=ax, color=FLOOD_C, alpha=0.45, lw=0, zorder=0)
    L["limit"].boundary.plot(ax=ax, color=TEXT2, lw=0.9, zorder=1)
    geo[~geo.exposed].plot(ax=ax, color=OTHER_C, lw=0, zorder=2)
    geo[geo.exposed & ~geo.facility].plot(ax=ax, color=RES_C, lw=0, zorder=3)
    geo[geo.exposed & geo.facility].plot(ax=ax, color=FAC_C, lw=0, zorder=3)
    s[s.exposed].plot(ax=ax, color=SHOP_C, markersize=5, zorder=4)
    f[f.exposed].plot(ax=ax, color="white", edgecolor=FAC_C, marker="D", markersize=16, lw=1, zorder=5)
    ax.set_aspect("equal"); ax.set_axis_off()
    scalebar(ax, 1, loc=(0.04, 0.03))
    ax.legend(handles=[
        Patch(color=FLOOD_C, alpha=0.45, label="PHEC envelope (1910 flood)"),
        Patch(color=RES_C, label=f"Exposed residential building ({int((b.exposed & ~b.facility).sum())})"),
        Patch(color=FAC_C, label=f"Exposed public-facility building ({int((b.exposed & b.facility).sum())})"),
        Patch(color=OTHER_C, label="Other residential / facility building"),
        Line2D([], [], marker="o", ls="", ms=3.5, color=SHOP_C, label=f"Shop inside the envelope ({int(s.exposed.sum())})"),
        Line2D([], [], marker="D", ls="", ms=5, mfc="white", mec=FAC_C,
               label=f"Public facility inside the envelope ({int(f.exposed.sum())})")],
        loc="upper left", fontsize=8)
    ax.set_title("Figure 5.1 — Exposure inside the 1910 PHEC flood envelope, Paris 13e")
    _finish(ax.figure, "5.1")
