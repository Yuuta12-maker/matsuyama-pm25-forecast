"""予測方式の比較。過去だけで学習して先を予測することを繰り返す(ウォークフォワード)。

    python research/evaluate.py cams H OFFSET   CAMSのある期間(2022年8月〜)。毎月学習し直す
    python research/evaluate.py long H OFFSET   CAMSなしの長期(2012年〜)。年度ごとに学習し直す
    python research/evaluate.py issued H OFFSET [_asoda]
                                                採用候補を、本当に前日・前々日に出た気象予報で検証する
    python research/evaluate.py report          結果の集計

H は予測の基準にする最新の実測時刻(5=朝の更新、15=夕方の更新)、OFFSET は何日後か。
気象とCAMSの対象日の値には保存済みの値を使うため、どの方式の誤差も実運用より小さめに出る。
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build import read_series
from fetch import GROUPS, OUT

CITY = ["38201020", "38201030", "38201080", "38201090"]  # 「市内平均」の変数に使う局
ASODA = "38201530"  # 朝生田(後から追加)
# 学習に使う局の組。並び順はモデル内の局番号になる
SETS = {"": CITY, "_asoda": CITY + [ASODA]}
TASKS = [(5, 0), (5, 1), (15, 1), (15, 2)]
SELECT, CONFIRM = ("2023-08-01", "2025-03-31"), ("2026-01-01", "2026-12-31")
CURRENT = ["o24", "c24", "c_target"]  # 公開中の方式と同じ変数
PARAMS = dict(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=40, subsample=0.8,
              subsample_freq=1, colsample_bytree=0.6, reg_lambda=5, random_state=0, n_jobs=1, verbose=-1)


def dataset(H, offset, source, stations, issued=None):
    """1行 = 発表日×測定局。基準時刻 T より後の実測は説明変数に入れない。"""
    obs, met = pd.read_pickle(OUT / "obs.pkl"), pd.read_pickle(OUT / "met.pkl")
    days = pd.date_range("2012-04-01", "2026-12-24")
    at = days + pd.Timedelta(hours=H)
    first = H + 1 if offset == 0 else 0

    def recent(df, k):  # T までの k 時間の平均
        return df.rolling(k, min_periods=k // 2).mean().reindex(at).set_axis(days)

    def target(df, need=0.0):  # 対象日のうち T より後の平均
        part = df[df.index.hour >= first]
        g = part.groupby(part.index.normalize())
        out = g.mean().where(g.count() >= need * (24 - first))
        return out.reindex(days + pd.Timedelta(days=offset)).set_axis(days)

    common = pd.DataFrame(index=days)
    for name, codes in GROUPS.items():
        g = obs[codes].mean(axis=1)
        common[f"{name}6"], common[f"{name}24"] = recent(g, 6), recent(g, 24)
    city = obs[CITY].mean(axis=1)
    common["city6"], common["city24"] = recent(city, 6), recent(city, 24)
    for p in ("matsuyama", "tsushima"):
        w = met[f"{source}_{p}"]
        if issued:  # 気象の変数を、issued 日前に発表された予報で置き換える
            w = read_series(f"prev_{p}").filter(like=f"_day{issued}")
            w.columns = [c.replace(f"_previous_day{issued}", "") for c in w.columns]
        v = pd.DataFrame({"temp": w["temperature_2m"], "hum": w["relative_humidity_2m"], "rain": w["precipitation"],
                          "press": w["surface_pressure"], "sun": w["shortwave_radiation"], "ws": w["wind_speed_100m"]})
        rad = np.deg2rad(w["wind_direction_100m"])
        v["u"], v["v"] = -w["wind_speed_100m"] * np.sin(rad), -w["wind_speed_100m"] * np.cos(rad)
        if p == "tsushima":
            v = v[["u", "v", "rain", "press"]]
        common = common.join(target(v).add_prefix(f"{p}_t_")).join(recent(v, 24).add_prefix(f"{p}_r_"))
    doy = (days + pd.Timedelta(days=offset)).day_of_year
    common["sin"], common["cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    if source == "fcst":
        c = met["cams_matsuyama"]
        common["c24"], common["c_target"] = recent(c[["pm2_5"]], 24)["pm2_5"], target(c[["pm2_5"]], 1)["pm2_5"]
        for name in ("dust", "pm10", "aerosol_optical_depth", "sulphur_dioxide", "carbon_monoxide"):
            common[f"c_{name}"] = target(c[[name]])[name]
        for p in ("tsushima", "yellowsea"):
            common[f"c_{p}"], common[f"c_{p}_r"] = target(met[f"cams_{p}"][["pm2_5"]])["pm2_5"], recent(met[f"cams_{p}"][["pm2_5"]], 24)["pm2_5"]
    y = target(obs[stations], 0.75)
    parts = []
    for i, s in enumerate(stations):
        d = common.copy()
        for k in (6, 24, 72, 720):
            d[f"o{k}"] = recent(obs[s], k)
        d["o24"] = d["o24"].where(obs[s].rolling(24).count().reindex(at).set_axis(days) >= 12)
        d["station"], d["code"], d["y"], d["day"] = i, s, y[s], days
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    return df[df["y"].notna() & df["o24"].notna()].sort_values(["day", "station"]).reset_index(drop=True)


def ridge(train, test, cols, target="y", alpha=1.0):
    """局ごとの線形回帰。alpha>0 なら標準化してリッジ。"""
    out = pd.Series(np.nan, test.index)
    for s in test["station"].unique():
        a, b = train[train["station"] == s], test[test["station"] == s]
        mid, mu, sd = a[cols].median(), a[cols].mean(), a[cols].std().replace(0, 1)
        X = ((a[cols].fillna(mid) - mu) / sd).to_numpy()
        m = a[target].mean()
        w = np.linalg.solve(X.T @ X + (alpha + 1e-6) * np.eye(len(cols)), X.T @ (a[target] - m))
        out[b.index] = ((b[cols].fillna(mid) - mu) / sd).to_numpy() @ w + m
    return out


def lgbm(train, test, cols, target="y", classify=False, **extra):
    import lightgbm as lgb
    kind = lgb.LGBMClassifier if classify else lgb.LGBMRegressor
    model = kind(**{**PARAMS, **extra}).fit(train[cols], train[target], categorical_feature=["station"])
    return pd.Series(model.predict_proba(test[cols])[:, 1] if classify else model.predict(test[cols]), test.index)


def lgbm_many(train, tests, cols):
    """1回の学習で複数の入力を予測する。"""
    import lightgbm as lgb
    model = lgb.LGBMRegressor(**PARAMS).fit(train[cols], train["y"], categorical_feature=["station"])
    return [pd.Series(model.predict(t[cols]), t.index) for t in tests]


def run_cams(H, offset):
    df = dataset(H, offset, "fcst", CITY)
    df = df[df["c24"].notna() & df["c_target"].notna()].reset_index(drop=True)
    skip = ("y", "day", "code")
    full = [c for c in df if c not in skip]
    linear = [c for c in full if c != "station"]
    no_met = [c for c in linear if not c.startswith(("matsuyama_", "tsushima_"))]
    result = []
    for start in pd.date_range("2023-08-01", "2026-12-01", freq="MS"):
        test = df[(df["day"] >= start) & (df["day"] < start + pd.offsets.MonthBegin())]
        train = df[df["day"] < start - pd.Timedelta(days=offset)].copy()
        if test.empty:
            continue
        r = test[["day", "code", "y"]].copy()
        r["直近24時間の平均"] = test["o24"]
        year = train[train["day"] >= start - pd.Timedelta(days=365)]
        if year.groupby("station").size().min() >= 90:
            r["現行(1年で学習)"] = ridge(year, test, CURRENT, alpha=0)
        r["現行(全期間で学習)"] = ridge(train, test, CURRENT, alpha=0)
        r["線形+風上実測+広域CAMS"] = ridge(train, test, no_met, alpha=30)
        r["線形+全変数"] = ridge(train, test, linear, alpha=30)
        r["LightGBM"] = lgbm(train, test, full)
        train["res"] = train["y"] - ridge(train, train, CURRENT, alpha=0)
        r["現行+LightGBM補正"] = r["現行(全期間で学習)"] + lgbm(train, test, full, "res")
        r["平均(線形全変数+LightGBM)"] = (r["線形+全変数"] + r["LightGBM"]) / 2
        result.append(r)
    pd.concat(result).to_pickle(OUT / f"pred_cams_{H}_{offset}.pkl")


def run_issued(H, offset, group=""):
    """学習は保存値、予測の入力だけ発表時点の気象予報にする(公開版と同じ状況)。"""
    df = dataset(H, offset, "fcst", SETS[group])
    df = df[df["c24"].notna() & df["c_target"].notna()].reset_index(drop=True)
    real = dataset(H, offset, "fcst", SETS[group], issued=max(1, offset))
    met = [c for c in df if c.startswith(("matsuyama_t_", "tsushima_t_"))]
    swap = df[["day", "station"]].merge(real[["day", "station"] + met], on=["day", "station"], how="left")
    full = [c for c in df if c not in ("y", "day", "code")]
    linear = [c for c in full if c != "station"]
    result = []
    for start in [*pd.date_range("2024-03-01", "2025-03-01", freq="MS"), *pd.date_range("2026-01-01", "2026-12-01", freq="MS")]:
        rows = (df["day"] >= start) & (df["day"] < start + pd.offsets.MonthBegin()) & swap[met].notna().all(axis=1)
        test, train = df[rows], df[df["day"] < start - pd.Timedelta(days=offset)]
        if test.empty:
            continue
        actual = test.copy()
        actual[met] = swap.loc[rows, met]
        r = test[["day", "code", "y"]].copy()
        r["現行(全期間で学習)"] = ridge(train, test, CURRENT, alpha=0)
        for label, t, b in zip(("保存値の気象", "発表時点の気象"), (test, actual), lgbm_many(train, (test, actual), full)):
            r[f"平均・{label}"], r[f"LightGBM・{label}"] = (ridge(train, t, linear, alpha=30) + b) / 2, b
        frozen = pd.Timestamp("2025-04-01")
        if start < frozen:
            r["平均・発表時点・学習は2025/3まで"] = r["平均・発表時点の気象"]
        else:
            old = df[df["day"] < frozen - pd.Timedelta(days=offset)]
            r["平均・発表時点・学習は2025/3まで"] = (ridge(old, actual, linear, alpha=30) + lgbm(old, actual, full)) / 2
        year = train[train["day"] >= start - pd.Timedelta(days=365)]
        if year.groupby("station").size().min() >= 90:
            r["現行(1年で学習)"] = ridge(year, test, CURRENT, alpha=0)
        result.append(r)
    pd.concat(result).to_pickle(OUT / f"pred_issued{group}_{H}_{offset}.pkl")


def run_long(H, offset):
    df = dataset(H, offset, "era5", SETS["_asoda"])
    df["high"] = (df["y"] > 35).astype(int)
    full = [c for c in df if c not in ("y", "day", "code", "high")]
    linear = [c for c in full if c != "station"]
    result = []
    for fy in range(2015, 2027):
        start, end = pd.Timestamp(fy, 4, 1), pd.Timestamp(fy + 1, 4, 1)
        test, train = df[(df["day"] >= start) & (df["day"] < end)], df[df["day"] < start - pd.Timedelta(days=offset)]
        if test.empty:
            continue
        near = train[train["day"] >= start - pd.DateOffset(years=4)]
        r = test[["day", "code", "y"]].copy()
        r["直近24時間の平均"] = test["o24"]
        r["線形(直近4年)"] = ridge(near, test, linear, alpha=30) if near.groupby("station").size().min() > 200 else np.nan
        r["線形(全期間)"] = ridge(train, test, linear, alpha=30)
        r["LightGBM(直近4年)"] = lgbm(near, test, full)
        r["LightGBM(全期間)"] = lgbm(train, test, full)
        r["35超の確率"] = lgbm(train, test, full, "high", classify=True)
        result.append(r)
    pd.concat(result).to_pickle(OUT / f"pred_long_{H}_{offset}.pkl")


def rmse(e):
    return float(np.sqrt(np.mean(np.square(e))))


def interval(df, a, b, rounds=2000):
    """RMSE の差 a-b の95%区間。日ごとの相関を考え、連続する7日単位で再抽出する。"""
    week = ((df["day"] - df["day"].min()).dt.days // 7).to_numpy()
    g = pd.DataFrame({"w": week, "a": (df[a] - df["y"]) ** 2, "b": (df[b] - df["y"]) ** 2, "n": 1}).groupby("w").sum().to_numpy()
    pick = np.random.default_rng(0).integers(0, len(g), (rounds, len(g)))
    s = g[pick].sum(axis=1)
    d = np.sqrt(s[:, 0] / s[:, 2]) - np.sqrt(s[:, 1] / s[:, 2])
    return np.quantile(d, [0.025, 0.975])


def report(kind="cams"):
    base = "現行(全期間で学習)"
    for H, offset in TASKS:
        path = OUT / f"pred_{kind}_{H}_{offset}.pkl"
        if not path.exists():
            continue
        p = pd.read_pickle(path)
        print(f"\n=== {H}時基準・{offset}日後")
        for label, (a, b) in (("選定 2023/8-2025/3", SELECT), ("確認 2026", CONFIRM)):
            d = p[(p["day"] >= a) & (p["day"] <= b)]
            print(f"-- {label}  n={len(d)}")
            for m in [c for c in p if c not in ("day", "code", "y")]:
                e = d[d[m].notna()]
                lo, hi = interval(e, m, base)
                each = " ".join(f"{rmse(g[m] - g['y']):.2f}" for _, g in e.groupby("code"))
                print(f"  {m:<24} RMSE {rmse(e[m] - e['y']):.2f} 差 {rmse(e[m] - e['y']) - rmse(e[base] - e['y']):+.2f} [{lo:+.2f},{hi:+.2f}] 偏り {(e[m] - e['y']).mean():+.2f} | {each} | n={len(e)}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1] == "report":
        report(*sys.argv[2:])
    else:
        {"cams": run_cams, "long": run_long, "issued": run_issued}[sys.argv[1]](int(sys.argv[2]), int(sys.argv[3]), *sys.argv[4:])
