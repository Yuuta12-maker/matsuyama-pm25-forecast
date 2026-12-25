"""公開版(boost.features)と学習側(evaluate.dataset)の説明変数が一致するかを実データで照合する。"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "research")]
import boost
import collect
from evaluate import LIVE, OUT, dataset

obs, met = pd.read_pickle(OUT / "obs.pkl"), pd.read_pickle(OUT / "met.pkl")
days = pd.to_datetime(["2026-03-10", "2026-07-22", "2026-11-05", "2026-12-20"])
worst, count = 0.0, 0
for H, offset in ((5, 0), (5, 2), (15, 0), (15, 1)):
    want = dataset(H, offset, "fcst", LIVE).set_index(["day", "code"])
    for day in days:
        T = day + pd.Timedelta(hours=H)
        o = obs.loc[T - pd.Timedelta(days=31):T]
        o = {c: {t.to_pydatetime(): v for t, v in o[c].dropna().items()} for c in LIVE + boost.NEIGHBORS}
        inputs = {"stations": list(collect.STATIONS)}
        for name, source in (("weather_matsuyama", "fcst_matsuyama"), ("weather_tsushima", "fcst_tsushima"),
                             *((f"cams_{p}", f"cams_{p}") for p in collect.PLACES)):
            m = met[source].loc[day - pd.Timedelta(days=2):day + pd.Timedelta(days=4)]
            inputs[name] = {c: {t.to_pydatetime(): v for t, v in m[c].dropna().items()} for c in m}
        for i, code in enumerate(LIVE):
            if (day, code) not in want.index:
                continue
            got = boost.features(code, i, o, inputs, T.to_pydatetime(), (day + pd.Timedelta(days=offset)).date())
            row = want.loc[(day, code)]
            for name in [c for c in want.columns if c != "y"]:
                a, b = got[name], row[name]
                assert (a is None) == bool(pd.isna(b)), (H, offset, day, code, name, a, b)
                if a is not None:
                    worst, count = max(worst, abs(a - b)), count + 1
print(f"{count}個の変数を照合、最大の差 {worst:.2e}")
assert count > 1000 and worst < 1e-6
