"""実測値(そらまめくん)と広域予報(Open-Meteo/CAMS)を取得し、SQLite に蓄積する。

時刻はすべて日本時間で、「その1時間の開始時刻」で保存する。
そらまめくんの SKT_TIME=01 は 0:00〜1:00 の平均なので、0時として扱う。
"""
import csv
import json
import sqlite3
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta

import boost

STATIONS = {  # 画面に並ぶ順。予測の計算には影響しない
    "38201530": "朝生田",
    "38201020": "富久町",
    "38201030": "和気",
    "38201080": "味生",
    "38201090": "垣生小学校",
}
LATITUDE, LONGITUDE = 33.84, 132.77  # 松山市中心部

SORAMAME_URL = "https://soramame.env.go.jp/soramame/api/data_search"
RECENT_URL = "https://soramame.env.go.jp/data/sokutei/NoudoTime/{}/7day.csv"  # 遅れ約1時間
CAMS_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
WEATHER_URL = "https://api.open-meteo.com/v1/forecast"
PLACES = {"matsuyama": (LATITUDE, LONGITUDE), "tsushima": (34.2, 129.3), "yellowsea": (35.5, 124.0)}
WEATHER_VARS = ("temperature_2m,relative_humidity_2m,precipitation,surface_pressure,"
                "shortwave_radiation,wind_speed_100m,wind_direction_100m")
CAMS_VARS = "pm2_5,pm10,dust,aerosol_optical_depth,sulphur_dioxide,carbon_monoxide"
USER_AGENT = "Mozilla/5.0 (pm25-forecast; personal use)"
BULK_EVERY = timedelta(days=7)  # 過去分を取り直す間隔(速報値の訂正を反映)
REQUEST_INTERVAL = 0.5  # 連続アクセスの間隔(秒)
FORECAST_DAYS = 3

SCHEMA = """
CREATE TABLE IF NOT EXISTS obs (
    station TEXT, ts TEXT, value REAL, PRIMARY KEY (station, ts));
CREATE TABLE IF NOT EXISTS cams (
    ts TEXT PRIMARY KEY, value REAL);
-- 発表時点の予報。後日「本当の予報」で検証・学習するために残す
CREATE TABLE IF NOT EXISTS cams_issued (
    issued_at TEXT, ts TEXT, value REAL, PRIMARY KEY (issued_at, ts));
CREATE TABLE IF NOT EXISTS predictions (
    issued_at TEXT, station TEXT, target_date TEXT, lead INTEGER,
    value REAL, lo REAL, hi REAL, method TEXT,
    PRIMARY KEY (issued_at, station, target_date));
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
"""


def open_db(path):
    db = sqlite3.connect(path)
    db.executescript(SCHEMA)
    return db


def iso(t):
    return t.strftime("%Y-%m-%dT%H:00")


def http_text(url, params=None, retries=2):
    if params:
        url += "?" + urllib.parse.urlencode(params)
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                return response.read().decode("utf-8-sig")
        except urllib.error.HTTPError as e:
            if e.code < 500 or attempt == retries:
                raise
        except (urllib.error.URLError, TimeoutError):
            if attempt == retries:
                raise
        time.sleep(2 * (attempt + 1))


def http_json(url, params):
    return json.loads(http_text(url, params))


# ---------- そらまめくん ----------

def month_ranges(start, end):
    """start〜end の月を、1回に指定できる3か月以内の区間に分ける。"""
    first, last = start.year * 12 + start.month - 1, end.year * 12 + end.month - 1
    ym = lambda m: f"{m // 12}{m % 12 + 1:02d}"
    return [(ym(m), ym(min(m + 2, last))) for m in range(first, last + 1, 3)]


def oldest_available(today):
    """公開は直近1年以内。11か月前の月初までなら指定できる。"""
    m = today.year * 12 + today.month - 1 - 11
    return date(m // 12, m % 12 + 1, 1)


def parse_soramame(rows):
    """[(時刻, 値)] を返す。欠測('-'や空欄)は除く。マイナス値は残す。"""
    result = []
    for row in rows:
        try:
            value = float(row["PM2_5"])
        except (TypeError, ValueError):
            continue
        t = datetime.strptime(row["SKT_DATE"], "%Y/%m/%d") + timedelta(hours=int(row["SKT_TIME"]) - 1)
        result.append((iso(t), value))
    return result


def parse_recent(text):
    """直近7日のCSVを parse_soramame と同じ形にする。"""
    return parse_soramame([
        {"SKT_DATE": f"{r['年']}/{r['月']}/{r['日']}", "SKT_TIME": r["時"], "PM2_5": r["PM2.5"]}
        for r in csv.DictReader(text.splitlines())])


def save_obs(db, station, parsed):
    db.executemany("INSERT OR REPLACE INTO obs VALUES (?,?,?)",
                   [(station, ts, v) for ts, v in parsed])
    return len(parsed)


def update_recent(db, station):
    count = save_obs(db, station, parse_recent(http_text(RECENT_URL.format(station))))
    db.commit()
    return count


def update_past(db, station, today):
    """過去分を取り込む。初回は約1年分、以後は BULK_EVERY ごとに前回の少し前から。"""
    key = f"past_fetched_{station}"
    row = db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
    start = oldest_available(today)
    if row:
        fetched = date.fromisoformat(row[0])
        if today - fetched < BULK_EVERY:
            return 0
        start = max(start, fetched - BULK_EVERY)
    count = 0
    for start_ym, end_ym in month_ranges(start, today):
        rows = http_json(SORAMAME_URL, {
            "Start_YM": start_ym, "End_YM": end_ym, "TDFKN_CD": station[:2],
            "SKT_CD": station, "REQUEST_DATA": "PM2_5"})
        if not isinstance(rows, list):
            raise RuntimeError(f"想定外の応答: {str(rows)[:120]}")
        count += save_obs(db, station, parse_soramame(rows))
        time.sleep(REQUEST_INTERVAL)
    db.execute("INSERT OR REPLACE INTO meta VALUES (?,?)", (key, today.isoformat()))
    db.commit()
    return count


def update_neighbors(db):
    """周辺・風上の局の直近7日分。数局の失敗は許容する(平均を使うため)。"""
    count, failed = 0, 0
    for station in [c for c in boost.NEIGHBORS if c not in STATIONS]:
        try:
            count += update_recent(db, station)
        except Exception:
            db.rollback()
            failed += 1
        time.sleep(REQUEST_INTERVAL)
    if failed > 4:
        raise RuntimeError(f"{failed}局が取得できません")
    return count


# ---------- 気象・CAMS(LightGBM 併用方式の入力) ----------

def fetch_inputs(path):
    """松山と風上の気象・CAMS予報を取得して path に保存する。"""
    raw = {}
    for place in ("matsuyama", "tsushima"):
        raw[f"weather_{place}"] = http_json(WEATHER_URL, {
            "latitude": PLACES[place][0], "longitude": PLACES[place][1], "hourly": WEATHER_VARS,
            "wind_speed_unit": "ms", "past_days": 2, "forecast_days": FORECAST_DAYS + 1, "timezone": "Asia/Tokyo"})["hourly"]
    for place, (lat, lon) in PLACES.items():
        raw[f"cams_{place}"] = http_json(CAMS_URL, {
            "latitude": lat, "longitude": lon, "hourly": CAMS_VARS,
            "past_days": 2, "forecast_days": FORECAST_DAYS + 1, "timezone": "Asia/Tokyo"})["hourly"]
    path.write_text(json.dumps(raw), encoding="utf-8")
    return sum(len(v["time"]) for v in raw.values())


def load_inputs(path):
    """{系列名: {変数: {時刻: 値}}}。まだ取得していなければ None。"""
    if not path.exists():
        return None
    result = {}
    for name, hourly in json.loads(path.read_text(encoding="utf-8")).items():
        times = [datetime.fromisoformat(t) for t in hourly["time"]]
        result[name] = {key: {t: v for t, v in zip(times, values) if v is not None}
                        for key, values in hourly.items() if key != "time"}
    return result


# ---------- CAMS(線形補正の入力) ----------

def update_cams(db, now):
    row = db.execute("SELECT value FROM meta WHERE key='cams_fetched'").fetchone()
    start = oldest_available(now.date())
    if row:  # 前回保存した予報部分を、確定に近い値で上書きする
        start = max(start, date.fromisoformat(row[0]) - timedelta(days=7))
    hourly = http_json(CAMS_URL, {
        "latitude": LATITUDE, "longitude": LONGITUDE, "hourly": "pm2_5",
        "start_date": start.isoformat(),
        "end_date": (now.date() + timedelta(days=FORECAST_DAYS)).isoformat(),
        "timezone": "Asia/Tokyo"})["hourly"]
    values = [(ts, v) for ts, v in zip(hourly["time"], hourly["pm2_5"]) if v is not None]
    if not values:
        raise RuntimeError("CAMSの値が空でした")
    db.executemany("INSERT OR REPLACE INTO cams VALUES (?,?)", values)
    db.executemany("INSERT OR REPLACE INTO cams_issued VALUES (?,?,?)",
                   [(iso(now), ts, v) for ts, v in values if ts >= iso(now)])
    db.execute("INSERT OR REPLACE INTO meta VALUES ('cams_fetched', ?)", (now.date().isoformat(),))
    db.commit()
    return len(values)


def update_all(db, now, inputs_path):
    """すべて更新する。一部が失敗しても続け、警告の一覧を返す。"""
    warnings = []
    jobs = []
    for code, name in STATIONS.items():
        jobs.append((f"{name}の過去の実測値", lambda c=code: update_past(db, c, now.date())))
        jobs.append((f"{name}の直近の実測値", lambda c=code: update_recent(db, c)))
    jobs.append(("周辺・風上の実測値", lambda: update_neighbors(db)))
    jobs.append(("CAMS予報", lambda: update_cams(db, now)))
    jobs.append(("気象予報", lambda: fetch_inputs(inputs_path)))
    for label, job in jobs:
        try:
            print(f"  {label}: {job()}件")
        except Exception as e:  # 通信・仕様変更など。保存済みデータで続行する
            db.rollback()
            warnings.append(f"{label}を更新できませんでした（保存済みの値を使用）")
            print(f"  {label}: 失敗 {type(e).__name__}: {e}")
    return warnings


def load_series(db):
    obs = {code: {} for code in [*STATIONS, *boost.NEIGHBORS]}
    for station, ts, value in db.execute("SELECT station, ts, value FROM obs"):
        if station in obs:
            obs[station][datetime.fromisoformat(ts)] = value
    cams = {datetime.fromisoformat(ts): v for ts, v in db.execute("SELECT ts, value FROM cams")}
    return obs, cams
