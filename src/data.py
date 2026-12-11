"""Loading the supplied tables and the departmental rain file; inventory, units and quality audit (Section 0)."""
import hashlib
import json
import urllib.request
from types import SimpleNamespace

import geopandas as gpd
import numpy as np
import pandas as pd

from .config import (DATA, FLOW_CLASSES, INFLUENCE_NOTE, RAW_DIR, REC_A, REC_B, REC_BASE, ROOT, SITE_ORDER, SITE_SHORT,
                     TEST_START, VAL_START)


def split_of(dates):
    """'train' (1995–2014), 'validation' (2015–2019) or 'test' (2020–2024) for each date."""
    return np.select([dates < VAL_START, dates < TEST_START], ["train", "validation"], default="test")


def load_inputs():
    """The supplied tables used by the analysis in one namespace (discharge gets a 'split' column).
    The Meaux TRI files (exposure_meaux.csv, tri_meaux/) belong to the former Part 3 and are not loaded."""
    d = SimpleNamespace(
        sites=pd.read_csv(DATA / "sites.csv", dtype={"code_site": str, "source_commune_codes": str}),
        links=pd.read_csv(DATA / "site_rainfall_links.csv", dtype={"code_site": str, "num_poste": str}),
        stations=pd.read_csv(DATA / "rainfall_stations.csv", dtype={"num_poste": str}),
        q=pd.read_csv(DATA / "discharge_daily.csv", dtype={"code_site": str}, parse_dates=["date"]),
        rain=pd.read_csv(DATA / "rainfall_daily.csv", dtype={"num_poste": str}, parse_dates=["date"]),
        catnat=pd.read_csv(DATA / "catnat_77.csv", dtype={"code_commune": str}),
        communes77=gpd.read_file(DATA / "communes_77.geojson"),
    )
    d.q["split"] = split_of(d.q.date)
    d.station_name = d.stations.set_index("num_poste").name.str.title().str.rstrip(".")
    d.site_station = d.links.set_index("code_site").num_poste
    return d


def load_weather():
    """Full Météo-France daily file for Seine-et-Marne (downloaded once, checked against manifest.json).
    Returns the 1995–2024 rows with the validated rain `rr`, the per-gauge summary and gauge points (EPSG:2154)."""
    manifest = json.loads((DATA / "manifest.json").read_text())
    url, sha = manifest["sources"]["weather_77.csv.gz"], manifest["sha256"]["weather_77.csv.gz"]
    path = RAW_DIR / "weather_77.csv.gz"
    if not path.exists():
        RAW_DIR.mkdir(exist_ok=True)
        urllib.request.urlretrieve(url, path)
    sha_ok = hashlib.sha256(path.read_bytes()).hexdigest() == sha
    w = pd.read_csv(path, sep=";", usecols=["NUM_POSTE", "NOM_USUEL", "LAT", "LON", "ALTI", "AAAAMMJJ", "RR", "QRR"],
                    dtype={"NUM_POSTE": str})
    w = w.loc[w.AAAAMMJJ.between(19950101, 20241231)].copy()
    w["date"] = pd.to_datetime(w.AAAAMMJJ.astype(str), format="%Y%m%d")
    w["rr"] = w.RR.where(w.QRR.eq(1) & w.RR.ge(0))                   # same rule as the supplied extract
    assert not w.duplicated(["NUM_POSTE", "date"]).any()
    stn = (w.groupby("NUM_POSTE").agg(name=("NOM_USUEL", "first"), lat=("LAT", "first"), lon=("LON", "first"),
                                      alt=("ALTI", "first"), valid_days=("rr", "count")).query("valid_days > 0"))
    stn_pts = gpd.GeoSeries(gpd.points_from_xy(stn.lon, stn.lat), crs=4326, index=stn.index).to_crs(2154)
    return SimpleNamespace(w=w, stn=stn, stn_pts=stn_pts, path=path.relative_to(ROOT), sha_ok=sha_ok)


def _period(s):
    return f"{s.min():%Y-%m-%d} → {s.max():%Y-%m-%d}"


def inventory(d):
    """Table 0.1: keys, duplicates, periods, units and vintage of every supplied table."""
    q, rain = d.q, d.rain
    return pd.DataFrame([
        dict(table="discharge_daily.csv", key="code_site × date", rows=len(q),
             duplicate_keys=int(q.duplicated(["code_site", "date"]).sum()), period=_period(q.date),
             main_variable="q_m3s: daily mean discharge, m³/s (API L/s ÷ 1000)",
             vintage=f"Hub'Eau obs_elab, produced {q.date_prod.min()[:10]} to {q.date_prod.max()[:10]}",
             used_for="Target, lagged predictors, thresholds"),
        dict(table="rainfall_daily.csv", key="num_poste × date", rows=len(rain),
             duplicate_keys=int(rain.duplicated(["num_poste", "date"]).sum()), period=_period(rain.date),
             main_variable="rr_mm: daily rainfall, mm (06:00 d → 06:00 d+1)",
             vintage="Météo-France base file 1950–2024 (manifest 2026-11-16)", used_for="Lagged rain predictors"),
        dict(table="sites.csv", key="code_site", rows=len(d.sites), duplicate_keys=int(d.sites.code_site.duplicated().sum()),
             period="–", main_variable="coordinates (WGS84), catchment km², regulation", vintage="Hub'Eau site referential",
             used_for="Maps, normalisation context"),
        dict(table="site_rainfall_links.csv", key="code_site (many → one station)", rows=len(d.links),
             duplicate_keys=int(d.links.code_site.duplicated().sum()), period="–",
             main_variable="num_poste, distance_km", vintage="supplied pairing", used_for="Join rain to sites"),
        dict(table="communes_77.geojson", key="code (INSEE, string)", rows=len(d.communes77),
             duplicate_keys=int(d.communes77.code.duplicated().sum()), period="–",
             main_variable=f"current boundaries, CRS {d.communes77.crs.to_string()}", vintage="geo.api.gouv.fr (current COG)",
             used_for="Background maps"),
        dict(table="catnat_77.csv", key="id_gaspar × code_commune × num_risque_jo", rows=len(d.catnat),
             duplicate_keys=int(d.catnat.duplicated(["id_gaspar", "code_commune", "num_risque_jo"]).sum()), period="–",
             main_variable="CatNat decrees, all perils", vintage="GASPAR archive 2026-11-02", used_for="Context only — not modelled"),
    ])


def units_tables(d):
    """Tables 0.2–0.3: valid discharge range per site (with specific discharge) and rainfall range per station."""
    units = d.q.groupby("code_site").q_m3s.agg(min="min", median="median", max="max").reindex(SITE_ORDER).reset_index()
    units.insert(1, "site", units.code_site.map(SITE_SHORT))
    units["catchment_km2"] = units.code_site.map(d.sites.set_index("code_site").catchment_km2)
    units["median_l_s_km2"] = units["median"] * 1000 / units.catchment_km2
    rain_units = (d.rain.groupby("num_poste").rr_mm.agg(max_mm="max", mean_mm="mean", share_dry=lambda s: (s == 0).mean())
                  .reset_index())
    rain_units.insert(1, "station", rain_units.num_poste.map(d.station_name))
    return units, rain_units


def quality_table(q):
    """Table 0.4: days per site by quality outcome of the Hub'Eau filter."""
    reason = np.select(
        [q.q_m3s.notna(), q.code_statut.eq(12), q.code_qualification.eq(12), q.code_qualification.eq(16)],
        ["usable", "pre-validated (status 12)", "validated, doubtful (qual. 12)", "validated, not qualified (qual. 16)"],
        default="other")
    quality = pd.crosstab(q.code_site, reason).reindex(SITE_ORDER).reset_index()
    quality.insert(1, "site", quality.code_site.map(SITE_SHORT))
    quality["usable_share"] = quality["usable"] / q.groupby("code_site").size().reindex(SITE_ORDER).to_numpy()
    return quality


def train_thresholds(q):
    """Frozen training (1995–2014) quantiles u95/u99 and median of `q.q_m3s`, per site."""
    trq = q.loc[q.split.eq("train")].groupby("code_site").q_m3s
    thr = trq.quantile([0.95, 0.99]).unstack().rename(columns={0.95: "u95", 0.99: "u99"}).reindex(SITE_ORDER)
    return thr, trq.median().reindex(SITE_ORDER).rename("q_med")


def rejection_bias(q, thresholds, q_med):
    """Table 0.5: rejection rate by reported-flow class. Returns the annotated discharge table `qq` too."""
    qq = q.join(thresholds, on="code_site").join(q_med, on="code_site")
    qq["rejected"] = qq.q_m3s.isna()
    qr = qq.q_reported_m3s
    qq["flow_class"] = np.select([qr > qq.u99, qr > qq.u95, qr > qq.q_med], FLOW_CLASSES[:0:-1], default=FLOW_CLASSES[0])
    rej = qq.groupby(["code_site", "flow_class"]).rejected.agg(["mean", "size"]).reset_index()
    rej_wide = rej.pivot(index="code_site", columns="flow_class", values="mean").reindex(index=SITE_ORDER, columns=FLOW_CLASSES)
    n_wide = rej.pivot(index="code_site", columns="flow_class", values="size").reindex(index=SITE_ORDER, columns=FLOW_CLASSES)
    bias = rej_wide.copy()
    bias.columns = [f"rejected {c}" for c in bias.columns]
    bias.insert(0, "rejected (all days)", qq.groupby("code_site").rejected.mean().reindex(SITE_ORDER))
    bias.insert(0, "site", [SITE_SHORT[s] for s in SITE_ORDER])
    bias["days reported > u99"] = n_wide["> u99"].fillna(0).astype(int)
    return qq, rej_wide, bias


def largest_values(qq):
    """Table 0.6: largest valid value vs largest rejected (reported) value per site."""
    rows = []
    for s in SITE_ORDER:
        g = qq.loc[qq.code_site.eq(s)]
        v = g.loc[g.q_m3s.idxmax()]
        r = g.loc[g.rejected]
        rr_ = r.loc[r.q_reported_m3s.idxmax()] if len(r) else None
        rows.append(dict(site=SITE_SHORT[s], max_valid_m3s=v.q_m3s, date_max_valid=v.date.date(),
                         max_rejected_reported_m3s=None if rr_ is None else rr_.q_reported_m3s,
                         date_max_rejected=None if rr_ is None else rr_.date.date(),
                         rejected_status=None if rr_ is None else f"{rr_.libelle_statut} / {rr_.libelle_qualification}"))
    return pd.DataFrame(rows)


def valid_shares(d):
    """Yearly share of days with a usable value: discharge per site and rainfall per supplied station.
    Also returns the rainfall table on the complete station × day calendar."""
    q_share = (d.q.assign(valid=d.q.q_m3s.notna(), year=d.q.date.dt.year)
                  .groupby(["code_site", "year"]).valid.mean().unstack().reindex(SITE_ORDER))
    cal = pd.MultiIndex.from_product([d.stations.num_poste, pd.date_range("1995-01-01", "2024-12-31")], names=["num_poste", "date"])
    rain_cal = d.rain.set_index(["num_poste", "date"]).reindex(cal).reset_index()
    r_share = (rain_cal.assign(valid=rain_cal.rr_mm.notna(), year=rain_cal.date.dt.year)
                       .groupby(["num_poste", "year"]).valid.mean().unstack())
    return q_share, r_share, rain_cal


def gauge_points(d):
    """River gauges (indexed by code_site) and supplied rain gauges (indexed by num_poste) in Lambert-93."""
    pts = lambda df, key: gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df.longitude, df.latitude), crs=4326).to_crs(2154).set_index(key)
    return pts(d.sites, "code_site"), pts(d.stations, "num_poste")


def site_table(d, thresholds, q_med):
    """Table 1.1: size, training flow statistics, rainfall proxy and regulation per site."""
    q, links = d.q, d.links.set_index("code_site")
    t = pd.DataFrame({
        "site": [SITE_SHORT[s] for s in SITE_ORDER],
        "code": SITE_ORDER,
        "catchment_km2": d.sites.set_index("code_site").catchment_km2.reindex(SITE_ORDER).to_numpy(),
        "median_m3s": q_med.to_numpy(),
        "u95_m3s": thresholds.u95.to_numpy(),
        "u99_m3s": thresholds.u99.to_numpy(),
    })
    t["mean_specific_l_s_km2"] = (q.loc[q.split.eq("train")].groupby("code_site").q_m3s.mean().reindex(SITE_ORDER).to_numpy()
                                  * 1000 / t.catchment_km2)
    t["u99 / median"] = t.u99_m3s / t.median_m3s
    t["rain proxy"] = [f"{d.station_name[d.site_station[s]]} ({links.distance_km[s]:.0f} km)" for s in SITE_ORDER]
    t["regulation (Hub'Eau local influence)"] = [INFLUENCE_NOTE[s] for s in SITE_ORDER]
    return t


def calendar_annual_maxima(q, thresholds):
    """Calendar-year maximum of valid discharge and share of valid days, per site (Figure 1.5)."""
    am = (q.assign(year=q.date.dt.year).groupby(["code_site", "year"])
            .agg(qmax=("q_m3s", "max"), valid=("q_m3s", lambda s: s.notna().mean())).reset_index())
    return am.join(thresholds, on="code_site")


def test_maxima(qq, am):
    """Table 1.2: largest valid daily discharge in the test period and its rank among the 30 annual maxima."""
    rows = []
    for s in SITE_ORDER:
        g = qq.loc[qq.code_site.eq(s)]
        t_ = g.loc[g.split.eq("test")]
        r = t_.loc[t_.q_m3s.idxmax()]
        rank = int((am.loc[am.code_site.eq(s), "qmax"] > r.q_m3s).sum()) + 1
        rows.append(dict(site=SITE_SHORT[s], date=r.date.date(), peak_m3s=r.q_m3s, peak_over_u99=r.q_m3s / r.u99,
                         rank_among_30_annual_maxima=rank, test_days_rejected=f"{t_.rejected.mean():.0%}"))
    return pd.DataFrame(rows)


def quality_records(q):
    """The three discharge records of Section 3.11 (baseline filter, record A, record B)."""
    rep = q.q_reported_m3s
    return {REC_BASE: q.q_m3s,
            REC_A: rep.where(rep.ge(0) & q.code_statut.eq(16)),
            REC_B: rep.where(rep.ge(0))}

