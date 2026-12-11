"""Rebuild the teaching tables from official downloads; Python standard library only.

Run `python prepare_data.py` offline, or add --download to refresh the sources.
Downloads are current revised archives, not historical real-time data vintages.
"""
from pathlib import Path
import argparse
import csv
import datetime as dt
import gzip
import hashlib
import io
import json
import math
import struct
import time
import urllib.parse
import urllib.request
import zipfile

BASE = Path(__file__).resolve().parent
RAW, OUT = BASE / "data/raw", BASE / "data/processed"
START, END = "1995-01-01", "2024-12-31"
CODES = ["F7000001", "F4390001", "F6550001", "F4740001", "F4380002"]
HYDRO = "https://hubeau.eaufrance.fr/api/v2/hydrometrie/"
SOURCES = {
    "gaspar.zip": "https://files.georisques.fr/GASPAR/gaspar.zip",
    "weather_77.csv.gz": "https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/QUOT/Q_77_previous-1950-2024_RR-T-Vent.csv.gz",
    "weather_fields.csv": "https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/QUOT/Q_descriptif_champs_RR-T-Vent.csv",
    "communes_77.geojson": "https://geo.api.gouv.fr/departements/77/communes?format=geojson&geometry=contour",
    "tri_77.zip": "https://files.georisques.fr/di_2020/tri_2020_sig_di_77.zip",
}


def get(url):
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=120) as response:
                return response.read()
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def pages(url):
    rows, seen = [], set()
    while url:
        if url in seen:
            raise ValueError("Repeated pagination URL")
        seen.add(url)
        payload = json.loads(get(url))
        rows.extend(payload["data"])
        url = payload.get("next")
    return rows


def download():
    RAW.mkdir(parents=True, exist_ok=True)
    sites = []
    for code in CODES:
        sites.extend(pages(HYDRO + "referentiel/sites?" + urllib.parse.urlencode({"code_site": code})))
        params = dict(code_entite=code, grandeur_hydro_elab="QmnJ", date_debut_obs_elab=START,
                      date_fin_obs_elab=END, size=20000)
        rows = pages(HYDRO + "obs_elab?" + urllib.parse.urlencode(params))
        (RAW / f"{code}.json").write_text(json.dumps(rows), encoding="utf-8")
    (RAW / "sites.json").write_text(json.dumps(sites, ensure_ascii=False, indent=2), encoding="utf-8")
    for name, url in SOURCES.items():
        print("Downloading", name, flush=True)
        (RAW / name).write_bytes(get(url))


def write_csv(name, rows, fields=None):
    rows = list(rows)
    if fields is None:
        fields = list(rows[0]) if rows else []
    with (OUT / name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def distance(a, b, c, d):
    lat1, lat2 = math.radians(a), math.radians(c)
    delta = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(math.radians(d - b) / 2) ** 2
    return 6371 * 2 * math.asin(min(1, math.sqrt(delta)))


def dbf_records(data):
    """Read character/numeric fields needed for the original TRI commune lookup."""
    header, length = struct.unpack_from("<HH", data, 8)
    fields = []
    for offset in range(32, header - 1, 32):
        field = data[offset:offset + 32]
        fields.append((field[:11].split(b"\0")[0].decode("ascii"), field[16]))
    for offset in range(header, len(data) - length + 1, length):
        record = data[offset:offset + length]
        if record[:1] == b"*":
            continue
        pos, result = 1, {}
        for name, width in fields:
            result[name] = record[pos:pos + width].decode("cp1252").strip()
            pos += width
        yield result


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    sites = json.loads((RAW / "sites.json").read_text())
    counts, quality, discharge = {}, [], []
    for site in sites:
        code = site["code_site"]
        records = json.loads((RAW / f"{code}.json").read_text())
        # Null station means the producer's site-level series. Station rows overlap it.
        records = [r for r in records if r["code_station"] is None and r["grandeur_hydro_elab"] == "QmnJ"]
        keys = [(r["code_site"], r["date_obs_elab"]) for r in records]
        if len(keys) != len(set(keys)):
            raise ValueError(f"Ambiguous site series: {code}; inspect raw data")
        if not records:
            raise ValueError(f"No site-level series: {code}; choose a documented station explicitly")
        good = 0
        for r in sorted(records, key=lambda r: r["date_obs_elab"]):
            q = r["resultat_obs_elab"]
            # Conservative teaching filter: validated AND good; leave other days missing.
            accepted = r["code_statut"] == 16 and r["code_qualification"] == 20 and q is not None and q >= 0
            good += accepted
            discharge.append(dict(code_site=code, date=r["date_obs_elab"],
                                  q_m3s=q / 1000 if accepted else "",
                                  q_reported_m3s=q / 1000 if q is not None else "",
                                  usable=int(accepted), code_statut=r["code_statut"],
                                  code_qualification=r["code_qualification"],
                                  libelle_statut=r["libelle_statut"],
                                  libelle_qualification=r["libelle_qualification"], date_prod=r["date_prod"]))
        quality.append(dict(code_site=code, name=site["libelle_site"], n_reported=len(records),
                            n_usable=good, usable_fraction=round(good / len(records), 4)))
    counts["discharge_daily.csv"] = write_csv("discharge_daily.csv", discharge)
    write_csv("discharge_quality.csv", quality)
    write_csv("sites.csv", [dict(code_site=s["code_site"], name=s["libelle_site"],
                               latitude=s["latitude_site"], longitude=s["longitude_site"],
                               catchment_km2=s["surface_bv"], source_commune_codes="|".join(s["code_commune_site"]),
                               influence_code=s["influence_generale_site"],
                               influence_comment=s.get("commentaire_influence_generale_site", "")) for s in sites])

    weather, weather_meta = [], {}
    with gzip.open(RAW / "weather_77.csv.gz", "rt", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f, delimiter=";"):
            day = r["AAAAMMJJ"]
            if not "19950101" <= day <= "20241231":
                continue
            code = r["NUM_POSTE"]
            weather_meta.setdefault(code, dict(num_poste=code, name=r["NOM_USUEL"],
                                               latitude=float(r["LAT"]), longitude=float(r["LON"]),
                                               altitude_m=r["ALTI"], valid_rr=0, valid_rr_train=0))
            # Quality 1 = validated; no filling of missing rain with zero.
            rr = float(r["RR"]) if r["RR"].strip() else None
            accepted = r["QRR"].strip() == "1" and rr is not None and rr >= 0
            if accepted:
                weather_meta[code]["valid_rr"] += 1
                weather_meta[code]["valid_rr_train"] += int(day < "20150101")
            weather.append(dict(num_poste=code, date=f"{day[:4]}-{day[4:6]}-{day[6:]}",
                                rr_mm=rr if accepted else "", qrr=r["QRR"], rr_reported_mm=r["RR"]))
    # Choose local rain proxies from training coverage only; these are NOT catchment averages.
    eligible = [m for m in weather_meta.values() if m["valid_rr_train"] >= 0.90 * 7305]
    if not eligible:
        raise ValueError("No sufficiently complete training rain gauge")
    links = []
    for s in sites:
        nearest = min(eligible, key=lambda m: distance(s["latitude_site"], s["longitude_site"], m["latitude"], m["longitude"]))
        links.append(dict(code_site=s["code_site"], num_poste=nearest["num_poste"],
                          distance_km=round(distance(s["latitude_site"], s["longitude_site"], nearest["latitude"], nearest["longitude"]), 2),
                          role="local rainfall proxy; not an upstream catchment average"))
    selected = {r["num_poste"] for r in links}
    counts["rainfall_daily.csv"] = write_csv("rainfall_daily.csv", (r for r in weather if r["num_poste"] in selected))
    write_csv("rainfall_stations.csv", [weather_meta[k] for k in sorted(selected)])
    write_csv("site_rainfall_links.csv", links)

    with zipfile.ZipFile(RAW / "gaspar.zip") as z:
        member = next(n for n in z.namelist() if "catnat" in n.lower() and n.endswith(".csv"))
        all_catnat = list(csv.DictReader(io.StringIO(z.read(member).decode("utf-8-sig")), delimiter=";"))
    # Preserve ALL risk categories in the pilot extract; students audit the taxonomy first.
    catnat = [r for r in all_catnat if r["code_commune"].startswith("77") and r["date_debut"][:10] <= END and r["date_fin"][:10] >= START]
    counts["catnat_77.csv"] = write_csv("catnat_77.csv", catnat)
    write_csv("catnat_risk_codes.csv", [dict(code=k, label=v) for k, v in sorted({(r["num_risque_jo"], r["lib_risque_jo"]) for r in all_catnat})])

    tri_out = OUT / "tri_meaux"
    tri_out.mkdir(exist_ok=True)
    with zipfile.ZipFile(RAW / "tri_77.zip") as z:
        names = [n for n in z.namelist() if "/FRH_TRI_MEAUX/" in n]
        for name in names:
            if any(key in name for key in ["_commune_s_", "_inondable_", "_tri_s_", "_enjeu_rapport_"]):
                (tri_out / Path(name).name).write_bytes(z.read(name))
        commune_member = next(n for n in names if "_commune_s_" in n and n.endswith(".dbf"))
        lookup = {r["id_si_ext"]: r for r in dbf_records(z.read(commune_member))}
        exposure_member = next(n for n in names if n.endswith("enjeu_rapport_077.csv"))
        rows = list(csv.DictReader(io.StringIO(z.read(exposure_member).decode("utf-8-sig")), delimiter=";"))
    exposure = []
    for r in rows:
        commune = lookup.get(r["id"])
        exposure.append(dict(code_insee=commune["code_insee"] if commune else "",
                             commune=commune["nom_com"] if commune else "TRI TOTAL — do not add to commune rows",
                             cog_year=commune["annee_cog"] if commune else "",
                             row_level="commune" if commune else "TRI_total", scenario=r["scenario"],
                             exposed_residents=r["hab_perm"], exposed_jobs_min=r["emploi_min"],
                             exposed_jobs_max=r["emploi_max"], source_entry_date=r["datentree"],
                             tri_id=r["id_tri"], source_geometry_id=r["id"]))
    counts["exposure_meaux.csv"] = write_csv("exposure_meaux.csv", exposure)
    # Current contours are separate from the historical TRI geometry/COG vintage.
    (OUT / "communes_77.geojson").write_bytes((RAW / "communes_77.geojson").read_bytes())
    manifest = dict(prepared_at=dt.datetime.now(dt.timezone.utc).isoformat(), period=[START, END],
                    counts=counts, gaspar_member=member,
                    sources=SOURCES, site_codes=CODES,
                    quality_rule="Hydro: site-level, statut=16, qualification=20, nonnegative; rain: QRR=1, nonnegative",
                    sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(RAW.iterdir()) if p.is_file()})
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(dict(counts=counts, quality=quality, rainfall_links=links), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    if args.download:
        download()
    prepare()
