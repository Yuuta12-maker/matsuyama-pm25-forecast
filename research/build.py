"""取得した過去データを、時間×測定局の表(obs.pkl)と気象・CAMSの表(met.pkl)にまとめる。"""
import io
import json
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data" / "research"


def read_nies(path):
    """PM2.5 のファイルだけ読む。01時の値は 0時台として扱う。"""
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if n.endswith("_12.txt") or n.endswith("_12.csv")]
        if not names:  # その年度は PM2.5 を測っていない
            print("PM2.5なし:", path.name)
            return None
        assert len(names) == 1, (path, names)
        text = z.read(names[0]).decode("cp932")
    hours = [f"h{i}" for i in range(24)]
    df = pd.read_csv(io.StringIO(text), header=None, dtype=str, skipinitialspace=True)
    if not df.iloc[0, 0].strip().isdigit():
        df = df.iloc[1:]
    assert df.shape[1] >= 31, df.shape
    df = df.iloc[:, :31]
    df.columns = ["fy", "station", "city", "item", "unit", "month", "day"] + hours
    month = df["month"].astype(int)
    df["date"] = pd.to_datetime(dict(year=df["fy"].astype(int) + (month < 4), month=month, day=df["day"].astype(int)), errors="coerce")
    df = df[df["date"].notna()]
    long = df.melt(["station", "item", "date"], hours, "hour", "value")
    long["value"] = pd.to_numeric(long["value"], errors="coerce")
    long.loc[long["value"] >= 9997, "value"] = np.nan
    long["ts"] = long["date"] + pd.to_timedelta(long["hour"].str[1:].astype(int), unit="h")
    return long.dropna(subset=["value"])[["station", "item", "ts", "value"]]


def read_series(prefix):
    parts = [pd.DataFrame(json.loads(p.read_text())["hourly"]) for p in sorted(DATA.glob(prefix + "_20*.json"))]
    df = pd.concat(parts)
    df["time"] = pd.to_datetime(df["time"])
    return df.drop_duplicates("time").set_index("time").astype(float)


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        long = pd.concat(pool.map(read_nies, sorted((DATA / "nies").glob("*.zip"))))
    print(long["item"].str.strip().value_counts().to_dict())
    long["station"] = long["station"].str.strip().str.zfill(8)
    dup = long.duplicated(["station", "ts"]).sum()
    print("rows", len(long), "dup", dup)
    obs = long.drop_duplicates(["station", "ts"]).pivot(index="ts", columns="station", values="value")
    obs = obs.reindex(pd.date_range("2011-04-01", "2026-12-24 23:00", freq="h"))
    for f in sorted((DATA.parent.parent / "records" / "obs").glob("*.csv")):  # 2026年
        r = pd.read_csv(f, dtype={"station": str}, parse_dates=["ts"]).pivot(index="ts", columns="station", values="value")
        r = r.reindex(r.index.intersection(obs.index))
        for c in r:
            obs.loc[r.index, c] = r[c]
    for f in sorted(DATA.glob("recent_*.json")):
        r = pd.DataFrame(json.loads(f.read_text()), columns=["ts", "value"])
        r = r.set_index(pd.to_datetime(r["ts"]))["value"]
        r = r[r.index.isin(obs.index)]
        obs.loc[r.index, f.stem[-8:]] = r
    obs.to_pickle(DATA / "obs.pkl")
    met = pd.concat({n: read_series(n) for n in
                     [f"{k}_{p}" for k in ("era5", "fcst") for p in ("matsuyama", "tsushima")]
                     + [f"cams_{p}" for p in ("matsuyama", "tsushima", "yellowsea")]}, axis=1)
    met.to_pickle(DATA / "met.pkl")
    print("obs", obs.shape, "met", met.shape)
