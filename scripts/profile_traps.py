"""Profile the trap candidates of spec section 4.4 on the real base files and write results/traps.json.

Each candidate gets counts from the data (sealed read-only connections to ``~/.cache/duckgym/db``) and the
publisher document that describes the field or rule: the page is fetched once into
``~/.cache/duckgym/raw/docs`` and every quoted sentence must occur in its text (whitespace collapsed). A
candidate is ``confirmed`` when the property is present in the data at the stated floor and the document was
fetched with every quote found; otherwise it is ``rejected`` with the reason. Confirmed traps are the only ones
a binding may declare (a test checks this), and the record names the families that use each one.

    uv run python scripts/profile_traps.py [--offline] [--out results/traps.json]

``--offline`` uses only cached documents (a candidate whose document is not cached cannot be confirmed).
"""

from __future__ import annotations

import argparse
import hashlib
import html
import io
import json
import re
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from datetime import date
from pathlib import Path

from duckgym import paths
from duckgym.tasks.generate import sealed_connect

ROOT = Path(__file__).resolve().parents[1]
USER_AGENT = "duckgym-fetch/0.1"
MIN_ROWS = 100  # floor for "present in the data"

FEC_PAS2_DOC = "https://www.fec.gov/campaign-finance-data/contributions-committees-candidates-file-description/"
FEC_CCL_DOC = "https://www.fec.gov/campaign-finance-data/candidate-committee-linkage-file-description/"
TLC_DICT = "https://www.nyc.gov/assets/tlc/downloads/pdf/data_dictionary_trip_records_yellow.pdf"
TLC_ZONES = "https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv"
FDC_ZIP = "https://fdc.nal.usda.gov/fdc-datasets/FoodData_Central_csv_2024-10-31.zip"
FDC_FIELDS = "FoodData_Central_csv_2024-10-31/Download API Field Descriptions.xlsx"
WB_COUNTRIES = "https://api.worldbank.org/v2/country?format=json&per_page=400"
GHCN_README = "https://www.ncei.noaa.gov/pub/data/ghcn/daily/readme.txt"

# id, db, the spec's wording, the count queries, the presence rule (name of the count and its floor), the
# document (url, kind, quotes), whether the document states a rule a query can follow, and the families using it.
CANDIDATES = [
    {"id": "fec.amended_filings", "db": "fec", "candidate": "FEC amended filings in pas2",
     "counts": {
         "rows_on_amended_reports": "SELECT count(*) FROM pas2 WHERE amndt_ind = 'A'",
         "transactions_in_two_or_more_filings_of_one_report_type":
             "SELECT count(*) FROM (SELECT cmte_id, tran_id, rpt_tp FROM pas2 WHERE tran_id IS NOT NULL "
             "GROUP BY ALL HAVING count(DISTINCT file_num) > 1)"},
     "present_if": "transactions_in_two_or_more_filings_of_one_report_type",
     "doc": {"url": FEC_PAS2_DOC, "kind": "html", "quotes": [
         "if committee, C1, files a Q3 New with transaction SA123 and then files 3 amendments to the Q3 transaction "
         "SA123 will be identified by transaction ID SA123 in all 4 filings."]},
     "rule_documented": True, "used_by": [],
     "absent_reason": "a transaction re-filed in an amendment would keep its TRAN_ID, but the bulk file carries "
                      "almost no transaction in two filings of one report type, so deduplicating by filing would "
                      "change almost no answer"},
    {"id": "fec.negative_amounts", "db": "fec", "candidate": "FEC negative amounts in pas2",
     "counts": {"negative_rows": "SELECT count(*) FROM pas2 WHERE transaction_amt < 0",
                "negative_rows_type_24K":
                    "SELECT count(*) FROM pas2 WHERE transaction_amt < 0 AND transaction_tp = '24K'",
                "zero_rows": "SELECT count(*) FROM pas2 WHERE transaction_amt = 0"},
     "present_if": "negative_rows",
     "doc": {"url": FEC_PAS2_DOC, "kind": "html", "quotes": ["TRANSACTION_AMT Transaction amount"]},
     "rule_documented": False, "used_by": [],
     "no_rule_reason": "present, but the file description states no rule for negative amounts (the field is "
                       "'Transaction amount'), so summing them is the literal reading and no lazy form is wrong"},
    {"id": "fec.text_dates", "db": "fec", "candidate": "FEC MMDDYYYY date strings",
     "counts": {"text_dates": "SELECT count(transaction_dt) FROM pas2",
                "missing_dates": "SELECT count(*) FROM pas2 WHERE transaction_dt IS NULL",
                "unparsable_dates": "SELECT count(*) FROM pas2 WHERE transaction_dt IS NOT NULL "
                                    "AND try_strptime(transaction_dt, '%m%d%Y') IS NULL"},
     "present_if": "text_dates",
     "doc": {"url": FEC_PAS2_DOC, "kind": "html", "quotes": ["TRANSACTION_DT Transaction date (MMDDYYYY)"]},
     "rule_documented": True, "used_by": ["F5"]},
    {"id": "fec.many_to_many_links", "db": "fec", "candidate": "FEC many-to-many candidate-committee links",
     "counts": {
         "candidates_with_two_or_more_links":
             "SELECT count(*) FROM (SELECT cand_id FROM ccl GROUP BY 1 HAVING count(*) > 1)",
         "committees_linked_to_two_or_more_candidates":
             "SELECT count(*) FROM (SELECT cmte_id FROM ccl GROUP BY 1 HAVING count(DISTINCT cand_id) > 1)",
         "pas2_rows_whose_candidate_has_two_or_more_links":
             "SELECT count(*) FROM pas2 WHERE cand_id IN (SELECT cand_id FROM ccl GROUP BY 1 HAVING count(*) > 1)"},
     "present_if": "pas2_rows_whose_candidate_has_two_or_more_links",
     "doc": {"url": FEC_CCL_DOC, "kind": "html", "quotes": ["Unique link ID", "J = Joint fundraiser"]},
     "rule_documented": True, "used_by": ["F6", "F8"]},
    {"id": "tlc.nonpositive_fares_distances", "db": "tlc", "candidate": "TLC non-positive fares and distances",
     "counts": {"fare_at_most_zero": "SELECT count(*) FROM trips WHERE fare_amount <= 0",
                "distance_at_most_zero": "SELECT count(*) FROM trips WHERE trip_distance <= 0"},
     "present_if": "fare_at_most_zero",
     "doc": {"url": TLC_DICT, "kind": "pdf", "quotes": ["The time-and-distance fare calculated by the meter."]},
     "rule_documented": False, "used_by": [],
     "no_rule_reason": "present, but the data dictionary states no rule that excludes them, so a filter on them "
                       "would be an assumption of this project rather than a property of the source"},
    {"id": "tlc.null_passenger_count", "db": "tlc", "candidate": "TLC null passenger counts",
     "counts": {"null_passenger_count": "SELECT count(*) FROM trips WHERE passenger_count IS NULL",
                "null_on_payment_type_0":
                    "SELECT count(*) FROM trips WHERE passenger_count IS NULL AND payment_type = 0",
                "payment_type_0_rows": "SELECT count(*) FROM trips WHERE payment_type = 0",
                "null_ratecodeid": "SELECT count(*) FROM trips WHERE ratecodeid IS NULL",
                "null_store_and_fwd_flag": "SELECT count(*) FROM trips WHERE store_and_fwd_flag IS NULL"},
     "present_if": "null_passenger_count",
     "doc": {"url": TLC_DICT, "kind": "pdf", "quotes": ["The number of passengers in the vehicle.",
                                                         "0 = Flex Fare trip"]},
     "rule_documented": True, "used_by": ["F7"],
     "note": "the dictionary defines the fields and the Flex Fare payment type; it does not say the fields are "
             "empty on those trips, which is what the counts show"},
    {"id": "tlc.unknown_zones", "db": "tlc", "candidate": "TLC unknown zone ids",
     "counts": {"pickups_in_264_or_265": "SELECT count(*) FROM trips WHERE pulocationid IN (264, 265)",
                "dropoffs_in_264_or_265": "SELECT count(*) FROM trips WHERE dolocationid IN (264, 265)",
                "pickup_ids_missing_from_lookup":
                    "SELECT count(*) FROM trips WHERE pulocationid NOT IN (SELECT locationid FROM zones)"},
     "present_if": "pickups_in_264_or_265",
     "doc": {"url": TLC_ZONES, "kind": "text", "quotes": ['264,"Unknown","N/A","N/A"',
                                                          '265,"N/A","Outside of NYC","N/A"']},
     "rule_documented": True, "used_by": []},
    {"id": "fdc.units_per_nutrient", "db": "fdc", "candidate": "FDC nutrient units that differ per nutrient",
     "counts": {"distinct_units_in_food_nutrient":
                    "SELECT count(DISTINCT n.unit_name) FROM food_nutrient f JOIN nutrient n ON f.nutrient_id = n.id",
                "rows_not_in_grams": "SELECT count(*) FROM food_nutrient f JOIN nutrient n ON f.nutrient_id = n.id "
                                     "WHERE n.unit_name <> 'G'"},
     "present_if": "rows_not_in_grams",
     "doc": {"url": FDC_ZIP + "#" + FDC_FIELDS, "kind": "fdc_xlsx", "quotes": [
         "Specified in unit defined in the nutrient table.",
         "The standard unit of measure for the nutrient (per 100g of food)"]},
     "rule_documented": True, "used_by": ["F2", "F3", "F4", "F9"]},
    {"id": "wdi.aggregate_rows", "db": "wdi", "candidate": "WDI aggregate rows mixed in with countries",
     "counts": {"country_rows_without_region": "SELECT count(*) FROM country WHERE region IS NULL",
                "wdi_data_rows_on_aggregates": "SELECT count(*) FROM wdi_data WHERE country_code IN "
                                               "(SELECT country_code FROM country WHERE region IS NULL)"},
     "present_if": "wdi_data_rows_on_aggregates",
     "doc": {"url": WB_COUNTRIES, "kind": "text", "quotes": ['"value":"Aggregates"']},
     "rule_documented": True, "used_by": ["F8"]},
    {"id": "wdi.missing_years", "db": "wdi", "candidate": "WDI missing years",
     "counts": {"country_series_pairs":
                    "SELECT count(*) FROM (SELECT DISTINCT country_code, series_code FROM wdi_data)",
                "pairs_with_fewer_than_24_years":
                    "SELECT count(*) FROM (SELECT country_code, series_code FROM wdi_data "
                    "GROUP BY ALL HAVING count(*) < 24)",
                "null_values": "SELECT count(*) FROM wdi_data WHERE value IS NULL"},
     "present_if": "pairs_with_fewer_than_24_years",
     "doc": None, "rule_documented": False, "used_by": [],
     "no_rule_reason": "present, but a missing year is an absent row in the long table (no NULL values), so every "
                       "aggregate already skips it and no lazy form gives another answer"},
    {"id": "ghcn.tenths", "db": "ghcn", "candidate": "GHCN values stored in tenths",
     "counts": {"rows_in_tenths": "SELECT count(*) FROM obs WHERE element IN ('TMAX', 'TMIN', 'PRCP')",
                "max_tmax_raw": "SELECT max(data_value) FROM obs WHERE element = 'TMAX'"},
     "present_if": "rows_in_tenths",
     "doc": {"url": GHCN_README, "kind": "text", "quotes": ["TMAX = Maximum temperature (tenths of degrees C)",
                                                            "TMIN = Minimum temperature (tenths of degrees C)",
                                                            "PRCP = Precipitation (tenths of mm)"]},
     "rule_documented": True, "used_by": ["F9"]},
    {"id": "ghcn.quality_flags", "db": "ghcn", "candidate": "GHCN non-null quality flags",
     "counts": {"rows_with_quality_flag": "SELECT count(*) FROM obs WHERE q_flag IS NOT NULL",
                "distinct_quality_flags": "SELECT count(DISTINCT q_flag) FROM obs"},
     "present_if": "rows_with_quality_flag",
     "doc": {"url": GHCN_README, "kind": "text", "quotes": ["Blank = did not fail any quality assurance check"]},
     "rule_documented": True, "used_by": []},
]


# ---------------------------------------------------------------- documents

def doc_dir() -> Path:
    return paths.cache_dir("raw") / "docs"


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def html_text(raw: bytes) -> str:
    t = raw.decode("utf-8", errors="replace")
    t = re.sub(r"<script.*?</script>|<style.*?</style>", " ", t, flags=re.S | re.I)
    return normalize(html.unescape(re.sub(r"<[^>]+>", " ", t)))


def pdf_text(path: Path) -> str | None:
    exe = shutil.which("pdftotext")
    if exe is None:
        return None
    out = subprocess.run([exe, "-layout", str(path), "-"], capture_output=True, check=True)
    return normalize(out.stdout.decode("utf-8", errors="replace"))


def xlsx_strings(raw: bytes) -> str:
    z = zipfile.ZipFile(io.BytesIO(raw))
    s = z.read("xl/sharedStrings.xml").decode("utf-8")
    return normalize(" ".join(html.unescape(x) for x in re.findall(r"<t[^>]*>(.*?)</t>", s, re.S)))


def fetch_doc(url: str, kind: str, offline: bool) -> tuple[bytes | None, str | None, str | None]:
    """(raw bytes, retrieval date, error). The FDC field descriptions come from the pinned data archive."""
    if kind == "fdc_xlsx":
        zpath = paths.cache_dir("raw") / "fdc" / FDC_ZIP.rsplit("/", 1)[1]
        if not zpath.exists():
            return None, None, "FDC archive not fetched (run duckgym fetch fdc)"
        return zipfile.ZipFile(zpath).read(FDC_FIELDS), None, None
    name = hashlib.sha1(url.encode()).hexdigest()[:16]
    body, meta = doc_dir() / name, doc_dir() / f"{name}.json"
    if not body.exists():
        if offline:
            return None, None, "not cached and --offline"
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
        except OSError as e:
            return None, None, f"fetch failed: {e}"
        doc_dir().mkdir(parents=True, exist_ok=True)
        body.write_bytes(data)
        meta.write_text(json.dumps({"url": url, "retrieved": date.today().isoformat()}) + "\n")
    return body.read_bytes(), json.loads(meta.read_text())["retrieved"], None


def doc_text(raw: bytes, kind: str) -> str | None:
    if kind == "html":
        return html_text(raw)
    if kind == "pdf":
        tmp = doc_dir() / "_extract.pdf"
        tmp.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_bytes(raw)
        try:
            return pdf_text(tmp)
        finally:
            tmp.unlink(missing_ok=True)
    if kind == "fdc_xlsx":
        return xlsx_strings(raw)
    return normalize(raw.decode("utf-8", errors="replace"))


def check_doc(doc: dict, offline: bool) -> dict:
    raw, retrieved, err = fetch_doc(doc["url"], doc["kind"], offline)
    out = {"url": doc["url"], "quote": doc["quotes"][0], "quotes": doc["quotes"], "retrieved": retrieved}
    if raw is None:
        return {**out, "fetched": False, "quotes_found": None, "error": err}
    text = doc_text(raw, doc["kind"])
    if text is None:
        return {**out, "fetched": True, "quotes_found": None, "error": "no text extractor (pdftotext missing)",
                "sha256": hashlib.sha256(raw).hexdigest()}
    found = [normalize(q) in text for q in doc["quotes"]]
    return {**out, "fetched": True, "quotes_found": all(found), "missing_quotes":
            [q for q, f in zip(doc["quotes"], found, strict=True) if not f], "sha256": hashlib.sha256(raw).hexdigest()}


def wdi_aggregates_match(offline: bool) -> dict:
    """Cross-check: the country rows without a region are exactly entries the World Bank API calls aggregates."""
    raw, _, err = fetch_doc(WB_COUNTRIES, "text", offline)
    if raw is None:
        return {"checked": False, "error": err}
    api = {r["id"] for r in json.loads(raw)[1] if r["region"]["value"] == "Aggregates"}
    with sealed_connect(paths.db_file("wdi")) as con:
        ours = {r[0] for r in con.execute("SELECT country_code FROM country WHERE region IS NULL").fetchall()}
        economies = {r[0] for r in con.execute("SELECT country_code FROM country WHERE region IS NOT NULL").fetchall()}
    return {"checked": True, "no_region_rows": len(ours), "of_them_api_aggregates": len(ours & api),
            "economies_that_api_calls_aggregates": len(economies & api)}


# ---------------------------------------------------------------- profiling

def profile(offline: bool = False) -> dict:
    out = []
    for c in CANDIDATES:
        with sealed_connect(paths.db_file(c["db"])) as con:
            counts = {k: con.execute(sql).fetchone()[0] for k, sql in c["counts"].items()}
        present = counts[c["present_if"]] >= MIN_ROWS
        doc = check_doc(c["doc"], offline) if c["doc"] else None
        rec = {"id": c["id"], "db": c["db"], "candidate": c["candidate"], "counts": counts,
               "presence": f"{c['present_if']} >= {MIN_ROWS}", "present": present, "doc": doc,
               "used_by": c["used_by"]}
        if c["id"] == "wdi.aggregate_rows":
            rec["api_cross_check"] = wdi_aggregates_match(offline)
        if c.get("note"):
            rec["note"] = c["note"]
        if not present:
            status, reason = "rejected", (f"{c['present_if']} = {counts[c['present_if']]} is under {MIN_ROWS}: "
                                          + c.get("absent_reason", "not present in the data"))
        elif not c["rule_documented"]:
            status, reason = "rejected", c["no_rule_reason"]
        elif not doc or not doc["quotes_found"]:
            status, reason = "rejected", f"document not confirmed: {(doc or {}).get('error') or 'quote missing'}"
        else:
            status, reason = "confirmed", (f"{c['present_if']} = {counts[c['present_if']]} and the publisher "
                                           f"document states it")
        rec["status"], rec["reason"] = status, reason
        out.append(rec)
    confirmed = [r for r in out if r["status"] == "confirmed"]
    fam_traps = {f: sorted(r["id"] for r in confirmed if f in r["used_by"]) for f in ("F6", "F7", "F8", "F9")}
    return {
        "generated_by": "scripts/profile_traps.py",
        "presence_floor_rows": MIN_ROWS,
        "candidates": out,
        "summary": {"candidates": len(out), "confirmed": len(confirmed),
                    "confirmed_databases": sorted({r["db"] for r in confirmed}),
                    "rejected": sorted(r["id"] for r in out if r["status"] == "rejected"),
                    "tier3_family_traps": fam_traps,
                    "families_removed": sorted(f for f, ts in fam_traps.items() if not ts)},
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "traps.json")
    args = ap.parse_args(argv)
    rep = profile(args.offline)
    for r in rep["candidates"]:
        counts = ", ".join(f"{k} {v}" for k, v in r["counts"].items())
        print(f"{r['status']:<9} {r['id']:<32} {counts}")
        print(f"          {r['reason']}")
    s = rep["summary"]
    print(f"confirmed {s['confirmed']} of {s['candidates']} across {len(s['confirmed_databases'])} databases "
          f"({', '.join(s['confirmed_databases'])}); tier 3 traps {s['tier3_family_traps']}; "
          f"families removed: {s['families_removed'] or 'none'}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n")
    print(f"wrote {args.out}")
    ok = s["confirmed"] >= 4 and len(s["confirmed_databases"]) >= 3
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
