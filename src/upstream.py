"""Section 1.7: upstream discharge, a predictor of every model in Parts 1–2.

Daily mean discharge of one or two gauges upstream of each site, from the same source and with the same quality rule
as the supplied record (Hub'Eau hydrometry API, `obs_elab`, QmnJ; validated and good values only). For each site the
upstream index is U(t) = Σ Q_i(t) / Σ median_i over its available upstream gauges (training medians, 1995–2014), missing
only when no upstream gauge reports. The predictors use U(t−1) and U(t−2), known at 00:00 on t like the local flow of t−1. The Yerres at
Courtomer has no usable gauge upstream, so its upstream predictors are always missing (the models handle missing values).
"""
import gzip
import json
import time
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

from .config import RAW_DIR, SITE_ORDER, SITE_SHORT, TEST_START, VAL_START

HUBEAU = "https://hubeau.eaufrance.fr/api/v2/hydrometrie/obs_elab?"
UPSTREAM = {"F7000001": ["F4900001", "F6640001"], "F4390001": ["F4220002"], "F6550001": ["F6520001"],
            "F4380002": ["F4380001"], "F4740001": []}
UPSTREAM_INFO = {      # gauge: (name, catchment area km², downstream site, position)
    "F4900001": ("La Seine à Alfortville", 30800, "F7000001", "Seine upstream of the Marne confluence"),
    "F6640001": ("La Marne à Noisiel et à Gournay-sur-Marne", 12598, "F7000001", "Marne upstream of the confluence"),
    "F4220002": ("Le Loing à Châlette-sur-Loing", 2300, "F4390001", "about 60 km upstream"),
    "F6520001": ("Le Grand Morin à Meilleray", 336, "F6550001", "upper Grand Morin"),
    "F4380001": ("Le Lunain à Paley", 163, "F4380002", "upper Lunain"),
}
DAYS = pd.date_range("1995-01-01", "2024-12-31", freq="D")


def _get(url, attempts=5):
    for i in range(attempts):
        try:
            with urllib.request.urlopen(url, timeout=300) as r:
                return json.loads(r.read())
        except (OSError, TimeoutError):
            if i == attempts - 1:
                raise
            time.sleep(5 * 2 ** i)


def _pages(url):
    rows = []
    while url:
        p = _get(url)
        rows += p["data"]
        url = p.get("next")
    return rows


def load_upstream():
    """Daily discharge of the upstream gauges, 1995–2024 (downloaded once to data-raw/upstream/, gauge-level QmnJ).
    Values are kept only when validated (status 16) and good (qualification 20), as in the supplied record; otherwise
    missing. Long table code, date, q (m³/s)."""
    out = []
    folder = RAW_DIR / "upstream"
    folder.mkdir(parents=True, exist_ok=True)
    for code in UPSTREAM_INFO:
        path = folder / f"{code}.json.gz"
        if not path.exists():
            q = dict(code_entite=code, grandeur_hydro_elab="QmnJ", date_debut_obs_elab="1995-01-01",
                     date_fin_obs_elab="2024-12-31", size=20000)
            path.write_bytes(gzip.compress(json.dumps(_pages(HUBEAU + urllib.parse.urlencode(q))).encode()))
        rows = [r for r in json.loads(gzip.decompress(path.read_bytes())) if r["code_station"] is None]
        df = pd.DataFrame(rows)
        ok = df.code_statut.eq(16) & df.code_qualification.eq(20) & df.resultat_obs_elab.ge(0)
        out.append(pd.DataFrame({"code": code, "date": pd.to_datetime(df.date_obs_elab),
                                 "q": np.where(ok, df.resultat_obs_elab / 1000, np.nan)}))
    up = pd.concat(out, ignore_index=True)
    assert not up.duplicated(["code", "date"]).any()
    return up


def upstream_table(up):
    """Table 1.7: the upstream gauges, their share of days with a valid value and their training median."""
    rows = []
    for code, (name, km2, target, note) in UPSTREAM_INFO.items():
        g = up.loc[up.code.eq(code)].set_index("date").q.reindex(DAYS)
        g_tr = g[g.index < VAL_START]
        rows.append(dict(site=SITE_SHORT[target], upstream_gauge=f"{name} ({code})", catchment_km2=km2, position=note,
                         valid_train=g_tr.notna().mean(), valid_val=g[(g.index >= VAL_START) & (g.index < TEST_START)].notna().mean(),
                         valid_test=g[g.index >= TEST_START].notna().mean(), median_train_m3s=g_tr.median()))
    rows.append(dict(site=SITE_SHORT["F4740001"], upstream_gauge="none (no usable gauge upstream)", catchment_km2=np.nan,
                     position="–", valid_train=np.nan, valid_val=np.nan, valid_test=np.nan, median_train_m3s=np.nan))
    return pd.DataFrame(rows)


def upstream_index(up):
    """U(site, day) = Σ Q_i / Σ median_i over the site's available upstream gauges (training medians); missing only when
    no upstream gauge reports, and always missing for a site without upstream gauge. Long table code_site, date, up."""
    W = up.pivot(index="date", columns="code", values="q").reindex(DAYS)
    med = W.loc[W.index < VAL_START].median()
    parts = []
    for s in SITE_ORDER:
        codes = UPSTREAM[s]
        if codes:
            sub = W[codes]
            num = sub.sum(axis=1, min_count=1)
            den = sub.notna().mul(med[codes], axis=1).sum(axis=1).replace(0, np.nan)
            u = num / den
        else:
            u = pd.Series(np.nan, index=DAYS)
        parts.append(pd.DataFrame({"code_site": s, "date": DAYS, "up": u.to_numpy()}))
    return pd.concat(parts, ignore_index=True)
