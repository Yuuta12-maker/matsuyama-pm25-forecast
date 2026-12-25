import json
import random
import tempfile
import unittest
from datetime import date, datetime, timedelta
from pathlib import Path
from unittest import mock

import boost
import collect
import main
import model
import store

H, D = timedelta(hours=1), timedelta(days=1)


def synthetic(days=200, end=datetime(2026, 12, 24, 20)):
    """実測 = 0.5*CAMS + 2 + ノイズ となる系列。CAMS は3日先まである。"""
    rnd, obs, cams = random.Random(1), {}, {}
    level, t = 10.0, end - days * D
    while t <= end + 4 * D:
        if t.hour == 0:
            level = rnd.uniform(5, 30)
        cams[t] = level
        if t <= end:
            obs[t] = 0.5 * level + 2 + rnd.gauss(0, 1)
        t += H
    return obs, cams, end


class Collect(unittest.TestCase):
    def test_parse_hours_and_missing(self):
        row = lambda h, v: {"SKT_DATE": "2026/12/31", "SKT_TIME": h, "PM2_5": v}
        self.assertEqual(collect.parse_soramame([row("01", "5"), row("24", "-3"), row("02", "-"), row("03", ""), row("04", None)]),
                         [("2026-12-31T00:00", 5.0), ("2026-12-31T23:00", -3.0)])

    def test_parse_recent_csv(self):
        text = "年,月,日,時,SO2,PM2.5,WD\n2026,12,25,01,0.001,7,東\n2026,12,25,02,0,-,東\n"
        self.assertEqual(collect.parse_recent(text), [("2026-12-25T00:00", 7.0)])

    def test_month_ranges_cross_year_within_three_months(self):
        self.assertEqual(collect.month_ranges(date(2026, 11, 5), date(2027, 3, 1)),
                         [("202611", "202701"), ("202702", "202703")])
        self.assertEqual(collect.oldest_available(date(2026, 12, 25)), date(2026, 1, 1))
        self.assertEqual(collect.oldest_available(date(2027, 1, 3)), date(2026, 2, 1))

    def test_failure_becomes_warning_and_keeps_data(self):
        db = collect.open_db(":memory:")
        db.execute("INSERT INTO obs VALUES ('38201020','2026-12-24T00:00',5)")
        db.commit()
        with mock.patch.object(collect, "http_text", side_effect=OSError("offline")), mock.patch("builtins.print"), mock.patch("time.sleep"):
            warnings = collect.update_all(db, datetime(2026, 12, 25, 9), Path("unused"))
        self.assertEqual(len(warnings), 11)
        self.assertEqual(db.execute("SELECT COUNT(*) FROM obs").fetchone()[0], 1)


class Model(unittest.TestCase):
    def test_fit_recovers_coefficients(self):
        rnd = random.Random(0)
        X = [[1, rnd.random(), rnd.random()] for _ in range(50)]
        for got, want in zip(model.fit(X, [2 + 3 * a - b for _, a, b in X]), [2, 3, -1]):
            self.assertAlmostEqual(got, want, places=3)

    def test_target_hours_only_after_base_time(self):
        T = datetime(2026, 12, 25, 12)
        self.assertEqual(model.target_hours(T, 0)[0], datetime(2026, 12, 25, 13))
        self.assertEqual(len(model.target_hours(T, 0)), 11)
        self.assertEqual(len(model.target_hours(T, 1)), 24)

    def test_prediction_learns_correction(self):
        obs, cams, T = synthetic()
        target = T.date() + D
        p = model.predict_day(obs, cams, T, target)
        truth = 0.5 * cams[datetime.combine(target, datetime.min.time())] + 2
        self.assertEqual(p["method"], "補正")
        self.assertAlmostEqual(p["value"], truth, delta=1)
        self.assertLess(p["check"]["model"], p["check"]["persistence"])

    def test_samples_never_use_unfinished_days(self):
        obs, cams, T = synthetic()
        for offset in (0, 1, 2):
            for t, _, _ in model.samples(obs, cams, T, offset, True):
                self.assertLessEqual(model.target_hours(t, offset)[-1], T)

    def test_backtest_does_not_train_on_future(self):
        """途中から関係を変えても、変化前の予測は変わらない。"""
        obs, cams, T = synthetic()
        data = model.samples(obs, cams, T, 2, True)
        changed = data[:120] + [(t, x, y + 100) for t, x, y in data[120:]]
        a, b = model.backtest(data, 2), model.backtest(changed, 2)
        n = 118 - model.MIN_TRAIN  # 118 番目の学習し直しまでは影響を受けない
        self.assertEqual([p for p, _, _ in a[:n]], [p for p, _, _ in b[:n]])

    def test_falls_back_to_cams_when_recent_obs_missing(self):
        obs, cams, T = synthetic()
        for i in range(20):
            obs.pop(T - i * H)
        self.assertEqual(model.predict_day(obs, cams, T, T.date() + D)["method"], "CAMSのみ")

    def test_today_uses_observed_hours(self):
        obs, cams, T = synthetic()
        for h in range(21):  # 0〜20時が 50 なら、残り3時間が低くても日平均は高い
            obs[datetime(2026, 12, 24, h)] = 50.0
        self.assertGreater(model.predict_day(obs, cams, T, T.date())["value"], 43)

    def test_no_prediction_without_data(self):
        self.assertIsNone(model.predict_day({}, {}, datetime(2026, 12, 24, 20), date(2026, 12, 25)))


class Boost(unittest.TestCase):
    def test_same_result_as_training_library(self):
        """学習時に LightGBM 本体で計算した見本と一致する。"""
        samples = json.loads((boost.MODELS / "samples.json").read_text(encoding="utf-8"))
        self.assertEqual(len(samples), 6)
        for name, rows in samples.items():
            content = json.loads((boost.MODELS / name).read_text(encoding="utf-8"))
            for row in rows:
                self.assertAlmostEqual(boost.calculate(content, row["code"], row["x"]), row["value"], places=6)

    def test_falls_back_when_hour_or_inputs_do_not_match(self):
        self.assertIsNone(boost.load_model(datetime(2026, 12, 25, 10), 1))
        self.assertIsNotNone(boost.load_model(datetime(2026, 12, 25, 4), 1))
        self.assertIsNone(boost.predict("38201020", {}, None, datetime(2026, 12, 25, 5), date(2026, 12, 26)))

    def test_missing_cams_forecast_is_not_used(self):
        T = datetime(2026, 12, 24, 15)
        times = [T + i * H for i in range(-48, 72)]
        flat = lambda names, until=72: {n: {t: 5.0 for t in times[:48 + until]} for n in names}
        weather, cams = collect.WEATHER_VARS.split(","), collect.CAMS_VARS.split(",")
        obs = {c: {T - i * H: 8.0 for i in range(800)} for c in [*collect.STATIONS, *boost.NEIGHBORS]}
        inputs = {"stations": list(collect.STATIONS), "weather_matsuyama": flat(weather), "weather_tsushima": flat(weather),
                  **{f"cams_{p}": flat(cams) for p in collect.PLACES}}
        target = date(2026, 12, 25)
        good = boost.predict("38201020", obs, inputs, T, target)
        self.assertTrue(good["lo"] < good["value"] < good["hi"])
        combined = model.predict_day(obs["38201020"], {}, T, target, good)
        self.assertEqual((combined["method"], combined["value"]), ("LightGBM併用", max(0.0, good["value"])))
        inputs["cams_matsuyama"] = flat(cams, until=20)  # 対象日の途中で切れている
        self.assertIsNone(boost.predict("38201020", obs, inputs, T, target))


class Build(unittest.TestCase):
    def test_build_and_track_record(self):
        obs, cams, T = synthetic()
        db = collect.open_db(":memory:")
        for code in list(collect.STATIONS)[:3]:  # 4局目は実測なし
            db.executemany("INSERT INTO obs VALUES (?,?,?)", [(code, collect.iso(t), v) for t, v in obs.items()])
        db.executemany("INSERT INTO cams VALUES (?,?)", [(collect.iso(t), v) for t, v in cams.items()])
        db.execute("INSERT INTO predictions VALUES ('2026-12-22T09:00','38201020','2026-12-23',1,0,0,0,'補正')")
        data = main.build(db, datetime(2026, 12, 24, 21, 30), [])
        self.assertEqual(data["warnings"], [])
        self.assertEqual(data["stations"][0]["track"]["days"], 1)
        self.assertTrue(all(f["prediction"] for f in data["stations"][0]["forecast"]))
        self.assertTrue(all(f["prediction"] is None for f in data["stations"][3]["forecast"]))


class Store(unittest.TestCase):
    def test_round_trip(self):
        a, b = collect.open_db(":memory:"), collect.open_db(":memory:")
        a.execute("INSERT INTO obs VALUES ('38201020','2026-12-31T23:00',-3.0)")
        a.execute("INSERT INTO obs VALUES ('38201020','2027-01-01T00:00',7.0)")
        a.execute("INSERT INTO cams VALUES ('2027-01-01T00:00',8.25)")
        a.execute("INSERT INTO cams_issued VALUES ('2026-12-31T06:00','2027-01-01T00:00',8.25)")
        a.execute("INSERT INTO predictions VALUES ('2026-12-31T06:17','38201020','2027-01-01',1,5.123,2.0,9.0,'補正')")
        a.execute("INSERT INTO meta VALUES ('cams_fetched','2026-12-31')")
        with tempfile.TemporaryDirectory() as d:
            store.dump(a, Path(d))
            self.assertEqual(len(list((Path(d) / "obs").iterdir())), 2)
            self.assertEqual(store.load(b, Path(d)), 6)
        for table in store.TABLES:
            self.assertEqual(a.execute(f"SELECT * FROM {table}").fetchall(), b.execute(f"SELECT * FROM {table}").fetchall())

    def test_check_detects_stale_data(self):
        db, now = collect.open_db(":memory:"), datetime(2026, 12, 25, 6)
        self.assertEqual(len(main.check(db, now)), 2)
        db.execute("INSERT INTO obs VALUES ('38201020','2026-12-25T04:00',5)")
        db.execute("INSERT INTO meta VALUES ('cams_fetched','2026-12-25')")
        self.assertEqual(main.check(db, now), [])


if __name__ == "__main__":
    unittest.main()
