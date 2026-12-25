"""収集 → 予測 → 画面(web/index.html)の書き出し。

    python main.py            取得して予測する
    python main.py --offline  通信せず、保存済みデータだけで予測する
    python main.py --check    データが古くなっていれば異常終了する(自動実行の監視用)
"""
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import boost
import collect
import model

ROOT = Path(__file__).resolve().parent
JST = timezone(timedelta(hours=9))
INPUTS = ROOT / "data" / "inputs.json"
HISTORY_DAYS = 14
RECORD_DAYS = 400  # 体調の記録ページに載せる日平均の日数
PLACEHOLDER = "null/*DATA*/"


def track_record(db, station, daily):
    """実際に出した「明日」の予測の成績。1日に複数回出した場合は最後のもの。"""
    latest = {}
    for target, value in db.execute(
            "SELECT target_date, value FROM predictions WHERE station=? AND lead=1 ORDER BY issued_at",
            (station,)):
        latest[target] = value
    errors = [v - daily[d] for d, v in ((datetime.fromisoformat(t).date(), v) for t, v in latest.items())
              if d in daily]
    return {"days": len(errors), "rmse": round(model.rmse(errors), 1)} if errors else {"days": 0}


def build(db, now, warnings, inputs=None):
    obs, cams = collect.load_series(db)
    latest = [max(obs[code]) for code in collect.STATIONS if obs[code]]
    if not latest:
        raise SystemExit("実測値が1件もありません。通信できる状態で実行してください。")
    T, today = max(latest), now.date()
    if now - T > timedelta(hours=6):
        warnings.append(f"実測値が{T:%m/%d %H}時台までしかありません")

    stations, daily_by_name = [], {}
    for code, name in collect.STATIONS.items():
        series = obs[code]
        daily = model.daily_means(series)
        daily_by_name[name] = {d.isoformat(): round(v, 1) for d, v in sorted(daily.items())
                               if today - timedelta(days=RECORD_DAYS) <= d < today}
        forecast = []
        for lead in range(collect.FORECAST_DAYS):
            target = today + timedelta(days=lead)
            p = model.predict_day(series, cams, T, target, boost.predict(code, obs, inputs, T, target))
            if p:
                db.execute("INSERT OR REPLACE INTO predictions VALUES (?,?,?,?,?,?,?,?)",
                           (now.strftime("%Y-%m-%dT%H:%M"), code, target.isoformat(), lead,
                            p["value"], p["lo"], p["hi"], p["method"]))
                p = {k: round(v, 1) if isinstance(v, float) else v for k, v in p.items()}
                if "check" in p:
                    p["check"] = {k: round(v, 2) if k != "days" else v for k, v in p["check"].items()}
            forecast.append({"date": target.isoformat(), "prediction": p})
        history = []
        for back in range(HISTORY_DAYS, 0, -1):
            d = today - timedelta(days=back)
            history.append({"date": d.isoformat(), "value": round(daily[d], 1) if d in daily else None})
        last = max(series) if series else None
        stations.append({
            "code": code, "name": name, "history": history, "forecast": forecast,
            "last": {"time": last.isoformat(), "value": series[last]} if last else None,
            "track": track_record(db, code, daily)})
    db.commit()
    return {"generated": now.strftime("%Y-%m-%dT%H:%M"), "observed_until": T.isoformat(),
            "warnings": warnings, "stations": stations, "daily": daily_by_name}


def write_page(data):
    """データを埋め込んだ HTML にする(ファイルを直接開いても表示できる)。"""
    data = dict(data)
    daily = data.pop("daily")
    (ROOT / "data" / "latest.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")  # notify.py 用
    (ROOT / "web").mkdir(exist_ok=True)
    for template, name, content in (("template.html", "index.html", data), ("record_template.html", "record.html", daily)):
        text = json.dumps(content, ensure_ascii=False).replace("</", "<\\/")
        page = (ROOT / template).read_text(encoding="utf-8")
        assert PLACEHOLDER in page
        (ROOT / "web" / name).write_text(page.replace(PLACEHOLDER, text), encoding="utf-8")


def check(db, now):
    """自動実行でデータが止まっていないか。問題の一覧を返す。"""
    problems = []
    last = db.execute("SELECT MAX(ts) FROM obs").fetchone()[0]
    if not last or now - datetime.fromisoformat(last) > timedelta(hours=24):
        problems.append(f"実測値が24時間以上更新されていません（最新: {last}）")
    fetched = db.execute("SELECT value FROM meta WHERE key='cams_fetched'").fetchone()
    if not fetched or fetched[0] != now.date().isoformat():
        problems.append("今日のCAMS予報を取得できていません")
    return problems


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    now = datetime.now(JST).replace(tzinfo=None)
    (ROOT / "data").mkdir(exist_ok=True)
    db = collect.open_db(ROOT / "data" / "pm25.sqlite")
    if "--check" in sys.argv:
        problems = check(db, now)
        raise SystemExit("\n".join(problems) if problems else 0)
    warnings = []
    if "--offline" not in sys.argv:
        print("データを取得しています…")
        warnings = collect.update_all(db, now, INPUTS)
    print("予測しています…")
    data = build(db, now, warnings, collect.load_inputs(INPUTS))
    db.close()
    write_page(data)
    for s in data["stations"]:
        cells = [f"{f['date'][5:]} " + (f"{f['prediction']['value']:.1f} ({f['prediction']['lo']:.0f}〜{f['prediction']['hi']:.0f}, {f['prediction']['method']})"
                                        if f["prediction"] else "予測不可") for f in s["forecast"]]
        print(f"  {s['name']}: " + " / ".join(cells))
    for w in data["warnings"]:
        print("  注意: " + w)


if __name__ == "__main__":
    main()
