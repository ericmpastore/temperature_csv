"""
Rochester, NY Historical Temperature Data — NCEI GHCND Pull
============================================================
Source  : NOAA NCEI Climate Data Online (CDO) API v2
Dataset : GHCND (Global Historical Climatology Network - Daily)
Station : GHCND:USW00014768  (Rochester Greater Rochester Intl Airport, NY)
Data    : TMAX, TMIN — pulled from earliest available date to yesterday

Requirements
------------
    pip install requests pandas

NCEI Token
----------
    Free token from: https://www.ncei.noaa.gov/cdo-web/token
    Set it in the NCEI_TOKEN constant below before running.

User-Agent : epas001@hotmail.com
"""

import os
import requests
import pandas as pd
import time
import sys
from datetime import datetime, timedelta

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

NCEI_BASE_URL = "https://www.ncei.noaa.gov/cdo-web/api/v2"
NCEI_STATION  = "GHCND:USW00014768"   # Rochester Greater Rochester Intl Airport
NCEI_DATASET  = "GHCND"

# ⚠ Replace with your free NCEI token: https://www.ncei.noaa.gov/cdo-web/token
NCEI_TOKEN    = os.environ.get("NCEI_TOKEN","")

HEADERS = {
    "token":      NCEI_TOKEN,
    "User-Agent": "epas001@hotmail.com"
}

# NCEI typically lags ~5–7 days; pull through 7 days ago to avoid empty tail pages
END_DATE   = (datetime.now() - timedelta(days=7)).strftime("%Y-%m-%d")

# Max records per NCEI request (hard API limit)
PAGE_LIMIT = 1000

# Output file
TIMESTAMP   = datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT_FILE = f"rochester_ny_temps_{TIMESTAMP}.csv"


# ─────────────────────────────────────────────────────────────────────────────
# UTILITIES
# ─────────────────────────────────────────────────────────────────────────────

def tenths_c_to_f(tenths_c):
    """NCEI stores temp as tenths of °C (e.g. 245 = 24.5°C). Convert to °F."""
    if tenths_c is None:
        return None
    celsius = tenths_c / 10.0
    return round((celsius * 9 / 5) + 32, 1)

def tenths_c_to_c(tenths_c):
    """Convert NCEI tenths-of-°C value to plain °C."""
    if tenths_c is None:
        return None
    return round(tenths_c / 10.0, 1)

def safe_get(url, params=None, retries=4, backoff=2):
    """
    GET request with retry + exponential backoff.
    Respects NCEI's 5 req/sec rate limit via a 0.25s inter-request sleep.
    """
    for attempt in range(1, retries + 1):
        try:
            resp = requests.get(url, headers=HEADERS, params=params, timeout=30)
            if resp.status_code == 200:
                return resp.json()
            elif resp.status_code == 429:
                wait = backoff ** attempt
                print(f"    [Rate limited] Waiting {wait}s… (attempt {attempt}/{retries})")
                time.sleep(wait)
            else:
                print(f"    [HTTP {resp.status_code}] {resp.text[:200]}")
                resp.raise_for_status()
        except requests.exceptions.RequestException as exc:
            print(f"    [Error] Attempt {attempt}/{retries}: {exc}")
            if attempt < retries:
                time.sleep(backoff ** attempt)
            else:
                raise
    return None


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 — DISCOVER STATION DATE RANGE
# ─────────────────────────────────────────────────────────────────────────────

def get_station_date_range():
    """
    Queries the NCEI stations endpoint for GHCND:USW00014768 to retrieve
    the officially recorded mindate (earliest observation) and maxdate.
    Returns (mindate_str, maxdate_str) as YYYY-MM-DD strings.
    """
    print("\n" + "="*62)
    print("  STEP 1 — Query Station Metadata")
    print("="*62)

    url  = f"{NCEI_BASE_URL}/stations/{NCEI_STATION}"
    data = safe_get(url)

    if not data:
        sys.exit("  ✘ Could not retrieve station metadata. Check token and connectivity.")

    mindate = data.get("mindate")
    maxdate = data.get("maxdate")
    name    = data.get("name", "Unknown")
    elev    = data.get("elevation", "N/A")
    lat     = data.get("latitude", "N/A")
    lon     = data.get("longitude", "N/A")

    print(f"  Station : {NCEI_STATION}")
    print(f"  Name    : {name}")
    print(f"  Coords  : {lat}°N, {lon}°W  |  Elevation: {elev}m")
    print(f"  Record  : {mindate}  →  {maxdate}")

    return mindate, maxdate


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 — YEAR-CHUNKED, PAGINATED FETCH OF ALL TMAX / TMIN
# ─────────────────────────────────────────────────────────────────────────────

def build_year_chunks(start_date_str, end_date_str):
    """
    NCEI CDO API enforces a hard 1-year maximum date range per request.
    Sending a wider window causes a 400 error.

    This generator yields (chunk_start, chunk_end) pairs as YYYY-MM-DD strings,
    each spanning at most Jan 1 – Dec 31 of a single calendar year,
    clipped to the overall [start_date_str, end_date_str] bounds.

    Example for 1948-06-01 → 2024-05-24:
        ('1948-06-01', '1948-12-31')
        ('1949-01-01', '1949-12-31')
        ...
        ('2024-01-01', '2024-05-24')
    """
    cursor = datetime.strptime(start_date_str, "%Y-%m-%d")
    end    = datetime.strptime(end_date_str,   "%Y-%m-%d")

    while cursor <= end:
        chunk_start = cursor
        # End of this chunk = Dec 31 of the current year, capped at overall end
        chunk_end = min(datetime(cursor.year, 12, 31), end)
        yield chunk_start.strftime("%Y-%m-%d"), chunk_end.strftime("%Y-%m-%d")
        # Advance to Jan 1 of the next year
        cursor = datetime(cursor.year + 1, 1, 1)


def fetch_year_chunk(chunk_start, chunk_end):
    """
    Fetches all TMAX/TMIN records within a single ≤1-year window,
    paginating with offset until the full chunk is retrieved.
    Returns a list of raw NCEI result dicts for this chunk.
    """
    url          = f"{NCEI_BASE_URL}/data"
    chunk_records = []
    offset        = 1
    total         = None

    while True:
        params = {
            "datasetid":       NCEI_DATASET,
            "stationid":       NCEI_STATION,
            "datatypeid":      "TMAX,TMIN",
            "startdate":       chunk_start,
            "enddate":         chunk_end,
            # EPastore, 05/31/2026
            # No "units" param — GHCND natively returns tenths-of-°C (e.g. 317 = 31.7°C).
            # Passing units="metric" causes NCEI to pre-convert to whole °C first,
            # which breaks the /10.0 step and compresses all output to 30-40°F.
            "limit":           PAGE_LIMIT,
            "offset":          offset,
            "includemetadata": "true"
        }

        data = safe_get(url, params=params)

        if not data:
            break

        if total is None:
            total = (
                data.get("metadata", {})
                    .get("resultset", {})
                    .get("count", 0)
            )

        results = data.get("results", [])
        if not results:
            break

        chunk_records.extend(results)

        if len(chunk_records) >= total:
            break

        offset += PAGE_LIMIT
        time.sleep(0.25)   # Stay under NCEI's 5 req/sec limit

    return chunk_records


def fetch_all_temperature(start_date, end_date):
    """
    Orchestrates the full historical pull by iterating year-by-year chunks.

    NCEI rejects any request whose date range exceeds 1 calendar year with a
    400 Bad Request. This function slices the full date span into annual
    windows, calls fetch_year_chunk() for each, and accumulates all results.

    Progress is printed per year so long-running pulls remain transparent.
    Returns a flat list of all raw NCEI result dicts across all years.
    """
    print("\n" + "="*62)
    print(f"  STEP 2 — Fetch TMAX / TMIN  ({start_date} → {end_date})")
    print(f"  Strategy: 1-year chunks (NCEI max date range limit)")
    print("="*62)

    chunks      = list(build_year_chunks(start_date, end_date))
    total_years = len(chunks)
    all_records = []

    for i, (chunk_start, chunk_end) in enumerate(chunks, start=1):
        print(f"  [{i:>3}/{total_years}]  {chunk_start}  →  {chunk_end} ... ",
              end="", flush=True)

        chunk_records = fetch_year_chunk(chunk_start, chunk_end)
        all_records.extend(chunk_records)

        print(f"{len(chunk_records):>4} records  "
              f"(running total: {len(all_records):,})")

        # Brief pause between years to be a good API citizen
        time.sleep(0.25)

    print(f"\n  ✔ Raw records collected: {len(all_records):,}  "
          f"across {total_years} annual chunks")
    return all_records


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — TRANSFORM TO DAILY DATAFRAME
# ─────────────────────────────────────────────────────────────────────────────

def build_daily_dataframe(raw_records):
    """
    Pivots the flat list of NCEI records (one row per datatype per day)
    into one row per day with columns: date, tmax_f, tmin_f, tmax_c, tmin_c.

    NCEI value units: tenths of °C
      e.g.  TMAX = 267  →  26.7°C  →  80.1°F
            TMIN = 114  →  11.4°C  →  52.5°F
    """
    print("\n" + "="*62)
    print("  STEP 3 — Transform & Build Daily DataFrame")
    print("="*62)

    if not raw_records:
        sys.exit("  ✘ No records to process.")

    raw_df = pd.DataFrame(raw_records)
    # Columns from NCEI: date, datatype, station, attributes, value

    raw_df["date"] = pd.to_datetime(raw_df["date"]).dt.normalize()

    # Pivot: one row per date, TMAX and TMIN as separate columns
    pivot = raw_df.pivot_table(
        index    = "date",
        columns  = "datatype",
        values   = "value",
        aggfunc  = "first"
    ).reset_index()

    # Rename to clear intermediate names before conversion
    pivot.rename(columns={"TMAX": "raw_tmax", "TMIN": "raw_tmin"}, inplace=True)

    # Convert tenths-of-°C → °C and °F
    pivot["tmax_c"] = pivot["raw_tmax"].apply(tenths_c_to_c)
    pivot["tmin_c"] = pivot["raw_tmin"].apply(tenths_c_to_c)
    pivot["tmax_f"] = pivot["raw_tmax"].apply(tenths_c_to_f)
    pivot["tmin_f"] = pivot["raw_tmin"].apply(tenths_c_to_f)

    # Add derived columns
    pivot["tavg_f"] = ((pivot["tmax_f"] + pivot["tmin_f"]) / 2).round(1)
    pivot["tavg_c"] = ((pivot["tmax_c"] + pivot["tmin_c"]) / 2).round(1)
    pivot["station"] = NCEI_STATION

    # Final column order
    final_cols = ["date", "tmax_f", "tmin_f", "tavg_f", "tmax_c", "tmin_c", "tavg_c", "station"]
    pivot = pivot[final_cols].sort_values("date").reset_index(drop=True)

    print(f"  ✔ Daily records built : {len(pivot):,}")
    print(f"  Date range            : {pivot['date'].min().date()} → {pivot['date'].max().date()}")
    missing = pivot[["tmax_f", "tmin_f"]].isna().sum()
    print(f"  Missing TMAX          : {missing['tmax_f']:,}")
    print(f"  Missing TMIN          : {missing['tmin_f']:,}")

    return pivot


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4 — EXPORT & SUMMARY
# ─────────────────────────────────────────────────────────────────────────────

def export_and_summarize(df):
    """Writes the final DataFrame to CSV and prints summary statistics."""
    print("\n" + "="*62)
    print("  STEP 4 — Export & Summary Statistics")
    print("="*62)

    df.to_csv(OUTPUT_FILE, index=False)
    print(f"\n  📄 Saved → {OUTPUT_FILE}")

    print(f"\n  {'─'*50}")
    print(f"  SUMMARY STATISTICS  (°F, all years)")
    print(f"  {'─'*50}")
    stats = df[["tmax_f", "tmin_f", "tavg_f"]].describe().round(1)
    print(stats.rename(columns={
        "tmax_f": "TMAX (°F)",
        "tmin_f": "TMIN (°F)",
        "tavg_f": "TAVG (°F)"
    }).to_string())

    # Record extremes
    hottest  = df.loc[df["tmax_f"].idxmax()]
    coldest  = df.loc[df["tmin_f"].idxmin()]
    print(f"\n  Hottest day : {hottest['date'].date()}  →  {hottest['tmax_f']}°F ({hottest['tmax_c']}°C)")
    print(f"  Coldest day : {coldest['date'].date()}  →  {coldest['tmin_f']}°F ({coldest['tmin_c']}°C)")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("\n" + "="*62)
    print("  Rochester, NY — NCEI Historical Temperature Pipeline")
    print(f"  Station  : {NCEI_STATION}")
    print(f"  Run time : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*62)

    if NCEI_TOKEN == "YOUR_NCEI_TOKEN_HERE":
        sys.exit(
            "\n  ✘ NCEI token not set.\n"
            "    Get your free token at: https://www.ncei.noaa.gov/cdo-web/token\n"
            "    Then set NCEI_TOKEN in this script and re-run.\n"
        )

    # Step 1: discover how far back the record goes
    station_start, station_end = get_station_date_range()

    # Use the station's own mindate as our start; cap end at 7 days ago
    start_date = station_start
    end_date   = min(station_end, END_DATE)

    # Step 2: paginated pull of all TMAX / TMIN
    raw_records = fetch_all_temperature(start_date, end_date)

    # Step 3: pivot and convert units
    daily_df = build_daily_dataframe(raw_records)

    # Step 4: export CSV + print stats
    export_and_summarize(daily_df)

    print("\n  ✅ Pipeline complete.\n")
    return daily_df


if __name__ == "__main__":
    main()
