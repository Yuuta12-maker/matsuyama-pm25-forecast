"""検証用の過去データを data/research/ に取得する(標準ライブラリのみ、取得済みは飛ばす)。

    python research/fetch.py nies      国立環境研究所の時間値(愛媛・山口・福岡・長崎、2011〜2024年度)
    python research/fetch.py weather   ERA5(2011年〜)と過去の気象予報(2022年〜)
    python research/fetch.py issued    1・2日前に発表された気象予報(2024年2月〜)
    python research/fetch.py cams      CAMS(2022年8月〜)
    python research/fetch.py recent    風上・周辺局の2026年分(そらまめくん)
"""
import json
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "data" / "research"
UA = {"User-Agent": "Mozilla/5.0 (pm25-forecast; personal use)"}
NIES = "https://tenbou.nies.go.jp/download/api/"
END = "2026-12-24"
# 松山、風上の対馬海峡、黄海
POINTS = {"matsuyama": (33.84, 132.77), "tsushima": (34.2, 129.3), "yellowsea": (35.5, 124.0)}
MET = "temperature_2m,relative_humidity_2m,precipitation,surface_pressure,wind_speed_10m,wind_direction_10m,wind_speed_100m,wind_direction_100m,boundary_layer_height,shortwave_radiation"


def request(url, data=None):
    body = urllib.parse.urlencode(data).encode() if data else None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, body, UA), timeout=100) as r:
                return r.read()
        except Exception as e:
            if attempt == 3:
                raise
            time.sleep(65 if getattr(e, "code", 0) == 429 else 3)


def nies():
    files = json.loads(request(NIES + "searchfile.php", {
        "type": "tj", "prefs": '["38","35","40","42"]',
        "years": json.dumps([str(y) for y in range(2011, 2025)]), "materials": "[]"}))["files"]

    def one(f):
        path = OUT / "nies" / f["name"]
        if path.exists() and path.stat().st_size == int(f["size"]):
            return
        content = request(NIES + "archivedownload.php", {"type": "tj", "file": f["name"]})
        assert len(content) == int(f["size"]), (f, len(content), content[:80])
        path.write_bytes(content)
        time.sleep(0.5)
    (OUT / "nies").mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(one, files))
    print("nies", len(files), "files")


def series(name, url, params, ranges):
    for start, end in ranges:
        path = OUT / f"{name}_{start}.json"
        if path.exists():
            continue
        content = request(url + "?" + urllib.parse.urlencode(
            {**params, "start_date": start, "end_date": end, "timezone": "Asia/Tokyo"}))
        assert "hourly" in json.loads(content)
        path.write_bytes(content)
        time.sleep(2)
    print(name, "ok", flush=True)


def years(first, last):
    return [(f"{y}-01-01", min(f"{y + 1}-12-31", END)) for y in range(first, last + 1, 2)]


def weather():
    for p in ("matsuyama", "tsushima"):
        where = {"latitude": POINTS[p][0], "longitude": POINTS[p][1], "hourly": MET, "wind_speed_unit": "ms"}
        series(f"era5_{p}", "https://archive-api.open-meteo.com/v1/archive", where, years(2011, 2026))
        series(f"fcst_{p}", "https://historical-forecast-api.open-meteo.com/v1/forecast", where, years(2022, 2026))


def issued():
    """1日前・2日前に発表された気象予報(2024年2月〜)。予報の外れを含めた検証用。"""
    names = [f"{v}_previous_day{d}" for d in (1, 2) for v in MET.split(",") if v != "boundary_layer_height"]
    for p in ("matsuyama", "tsushima"):
        series(f"prev_{p}", "https://previous-runs-api.open-meteo.com/v1/forecast", {
            "latitude": POINTS[p][0], "longitude": POINTS[p][1], "hourly": ",".join(names), "wind_speed_unit": "ms"},
            [("2024-02-01", "2025-04-02"), ("2026-01-01", END)])


def cams():
    for p, (lat, lon) in POINTS.items():
        series(f"cams_{p}", "https://air-quality-api.open-meteo.com/v1/air-quality", {
            "latitude": lat, "longitude": lon, "hourly": "pm2_5,pm10,dust,aerosol_optical_depth,sulphur_dioxide,carbon_monoxide"},
            [("2022-08-01", "2024-07-31"), ("2024-08-01", "2025-12-31"), ("2026-01-01", END)])


# 国環研で欠測が少なく、そらまめくんでも配信されている局
GROUPS = {"yamaguchi": ["35202020", "35208010", "35207090"],
          "fukuoka": ["40101020", "40106010", "40108510"],
          "nagasaki": ["42210010", "42202520", "42202160"],
          "near": ["38202100", "38401010", "38201530"]}


def recent():
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import collect
    first, last = date(2026, 1, 1), date.fromisoformat(END)

    def one(station):
        path = OUT / f"recent_{station}.json"
        if path.exists():
            return
        rows = []
        for a, b in collect.month_ranges(first, last):
            rows += collect.parse_soramame(collect.http_json(collect.SORAMAME_URL, {
                "Start_YM": a, "End_YM": b, "TDFKN_CD": station[:2], "SKT_CD": station, "REQUEST_DATA": "PM2_5"}))
            time.sleep(0.5)
        path.write_text(json.dumps(rows))
        print(station, len(rows), flush=True)
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(one, sum(GROUPS.values(), [])))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    {"nies": nies, "weather": weather, "cams": cams, "recent": recent, "issued": issued}[sys.argv[1]]()
