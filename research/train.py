"""採用した方式(線形全変数と LightGBM の平均)を全データで学習し、models/ に書き出す。

先に evaluate.py issued を全条件で実行しておくこと(予測の幅と誤差の表示に使う)。
"""
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import LIVE, OUT, PARAMS, dataset

MODELS = Path(__file__).resolve().parent.parent / "models"
ALPHA = 30


def pack(node):
    """木を [変数番号, しきい値, 欠測は左か, 左, 右] の入れ子にする。葉は数値。"""
    if "leaf_value" in node:
        return node["leaf_value"]
    if node["decision_type"] == "==":  # 測定局の番号
        cut, left = [int(v) for v in node["threshold"].split("||")], False
    else:
        cut = node["threshold"]
        left = node["default_left"] if node["missing_type"] == "NaN" else bool(0 <= cut)
    return [node["split_feature"], cut, left, pack(node["left_child"]), pack(node["right_child"])]


def main():
    MODELS.mkdir(exist_ok=True)
    samples = {}
    for H in (5, 15):
        for offset in (0, 1, 2):
            df = dataset(H, offset, "fcst", LIVE)
            df = df[df["c24"].notna() & df["c_target"].notna()].reset_index(drop=True)
            full = [c for c in df if c not in ("y", "day", "code")]
            cols = [c for c in full if c != "station"]
            linear = {}
            for code, a in df.groupby("code"):
                mid, mu, sd = a[cols].median(), a[cols].mean(), a[cols].std().replace(0, 1)
                X = ((a[cols].fillna(mid) - mu) / sd).to_numpy()
                m = a["y"].mean()
                w = np.linalg.solve(X.T @ X + (ALPHA + 1e-6) * np.eye(len(cols)), X.T @ (a["y"] - m)) / sd
                linear[code] = {"base": float(m - w @ mu), "coef": w.tolist(), "fill": mid.tolist()}
            model = lgb.LGBMRegressor(**PARAMS).fit(df[full], df["y"], categorical_feature=["station"])
            trees = [pack(t["tree_structure"]) for t in model.booster_.dump_model()["tree_info"]]
            p = pd.read_pickle(OUT / f"pred_issued_{H}_{offset}.pkl")
            check = {}
            for code, g in p.groupby("code"):
                e = g["y"] - g["平均・発表時点の気象"]
                old = g["y"] - g["現行(全期間で学習)"]
                check[code] = {"days": len(g), "model": float(np.sqrt((e ** 2).mean())), "linear": float(np.sqrt((old ** 2).mean())),
                               "lo": float(e.quantile(0.1)), "hi": float(e.quantile(0.9))}
            content = {"hour": H, "offset": offset, "trained_until": str(df["day"].max().date()), "stations": LIVE,
                       "features": full, "linear": linear, "trees": trees, "check": check}
            path = MODELS / f"h{H}_d{offset}.json"
            path.write_text(json.dumps(content, separators=(",", ":")), encoding="utf-8")
            sample = df.groupby("code").tail(15)  # 公開版の計算と照合するための見本
            both = []
            for (_, row), tree in zip(sample.iterrows(), model.predict(sample[full])):
                l = linear[row["code"]]
                line = l["base"] + sum(c * (f if pd.isna(v) else v) for c, v, f in zip(l["coef"], row[cols], l["fill"]))
                both.append({"code": row["code"], "day": str(row["day"].date()), "value": (tree + line) / 2,
                             "x": [None if pd.isna(v) else float(v) for v in row[full]]})
            samples[path.name] = both[::12]
            print(path.name, path.stat().st_size // 1024, "KB", len(df), "rows", {k: round(v["model"], 2) for k, v in check.items()})

    (MODELS / "samples.json").write_text(json.dumps(samples), encoding="utf-8")


if __name__ == "__main__":
    main()
