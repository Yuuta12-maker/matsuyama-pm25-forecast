"""採用した予測方式(線形全変数と LightGBM の平均)を、学習済みモデルから計算する。

学習は research/train.py が行い、ここでは標準ライブラリだけで計算する。
説明変数の作り方は research/evaluate.py の dataset() と同じでなければならない。
材料が足りないときは None を返し、呼び出し側が従来の線形補正に切り替える。
"""
import json
import math
from datetime import datetime, time, timedelta
from functools import lru_cache
from pathlib import Path

HOUR = timedelta(hours=1)
MODELS = Path(__file__).resolve().parent / "models"
MAX_HOUR_GAP = 2  # モデルの基準時刻(5時・15時)とのずれの許容範囲
GROUPS = {"yamaguchi": ["35202020", "35208010", "35207090"],
          "fukuoka": ["40101020", "40106010", "40108510"],
          "nagasaki": ["42210010", "42202520", "42202160"],
          "near": ["38202100", "38401010", "38201530"]}
CITY = ["38201020", "38201030", "38201080", "38201090"]  # 「市内平均」の変数に使う局
NEIGHBORS = [code for codes in GROUPS.values() for code in codes]


def mean(values):
    return sum(values) / len(values)


def recent(series, T, k):
    """T までの k 時間の平均。半分以上そろっていなければ None。"""
    values = [series[h] for h in (T - i * HOUR for i in range(k)) if series.get(h) is not None]
    return mean(values) if len(values) >= k // 2 else None


def across(series_list):
    """複数局の、時刻ごとの平均。"""
    joined = {}
    for series in series_list:
        for t, v in series.items():
            joined.setdefault(t, []).append(v)
    return {t: mean(v) for t, v in joined.items()}


def weather_series(raw):
    """Open-Meteo の応答を変数ごとの系列にする。風は東西・南北成分に分ける。"""
    out = {name: raw[key] for name, key in (
        ("temp", "temperature_2m"), ("hum", "relative_humidity_2m"), ("rain", "precipitation"),
        ("press", "surface_pressure"), ("sun", "shortwave_radiation"), ("ws", "wind_speed_100m"))}
    angle = raw["wind_direction_100m"]
    both = [t for t in out["ws"] if t in angle]
    out["u"] = {t: -out["ws"][t] * math.sin(math.radians(angle[t])) for t in both}
    out["v"] = {t: -out["ws"][t] * math.cos(math.radians(angle[t])) for t in both}
    return out


def features(code, station_index, obs, inputs, T, target):
    """説明変数の辞書。inputs は collect.fetch_inputs() の結果(時刻は datetime)。"""
    start = datetime.combine(target, time())
    hours = [h for h in (start + i * HOUR for i in range(24)) if h > T]

    def ahead(series):
        values = [series[h] for h in hours if series.get(h) is not None]
        return mean(values) if values else None

    x = {"station": station_index}
    for name, codes in GROUPS.items():
        g = across([obs.get(c, {}) for c in codes])
        x[f"{name}6"], x[f"{name}24"] = recent(g, T, 6), recent(g, T, 24)
    city = across([obs.get(c, {}) for c in CITY])
    x["city6"], x["city24"] = recent(city, T, 6), recent(city, T, 24)
    for place, names in (("matsuyama", ("temp", "hum", "rain", "press", "sun", "ws", "u", "v")),
                         ("tsushima", ("u", "v", "rain", "press"))):
        w = weather_series(inputs[f"weather_{place}"])
        for n in names:
            x[f"{place}_t_{n}"], x[f"{place}_r_{n}"] = ahead(w[n]), recent(w[n], T, 24)
    angle = 2 * math.pi * target.timetuple().tm_yday / 365.25
    x["sin"], x["cos"] = math.sin(angle), math.cos(angle)
    cams = inputs["cams_matsuyama"]
    complete = all(cams["pm2_5"].get(h) is not None for h in hours)
    x["c24"], x["c_target"] = recent(cams["pm2_5"], T, 24), ahead(cams["pm2_5"]) if complete else None
    for n in ("dust", "pm10", "aerosol_optical_depth", "sulphur_dioxide", "carbon_monoxide"):
        x[f"c_{n}"] = ahead(cams[n])
    for place in ("tsushima", "yellowsea"):
        c = inputs[f"cams_{place}"]["pm2_5"]
        x[f"c_{place}"], x[f"c_{place}_r"] = ahead(c), recent(c, T, 24)
    for k in (6, 24, 72, 720):
        x[f"o{k}"] = recent(obs[code], T, k)
    return x


def walk(node, x):
    while isinstance(node, list):
        i, cut, missing_left, left, right = node
        v = x[i]
        if isinstance(cut, list):
            go_left = v is not None and int(v) in cut
        else:
            go_left = missing_left if v is None else v <= cut
        node = left if go_left else right
    return node


def calculate(model, code, values):
    """values は model["features"] の順。線形と LightGBM の平均。"""
    linear = model["linear"][code]
    rest = [v for name, v in zip(model["features"], values) if name != "station"]
    line = linear["base"] + sum(c * (f if v is None else v) for c, v, f in zip(linear["coef"], rest, linear["fill"]))
    return (line + sum(walk(tree, values) for tree in model["trees"])) / 2


@lru_cache(maxsize=None)
def read_model(name):
    path = MODELS / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def load_model(T, offset, code):
    """朝生田は、元の4局の予測を変えないよう専用のモデルを使う。"""
    for hour in (5, 15):
        if abs(T.hour - hour) <= MAX_HOUR_GAP:
            return read_model(f"h{hour}_d{offset}{'' if code in CITY else '_asoda'}.json")
    return None


def predict(code, obs, inputs, T, target):
    """T より後の時間帯の平均の予測と幅。使えないときは None。"""
    offset = (target - T.date()).days
    model = load_model(T, offset, code) if inputs and 0 <= offset <= 2 else None
    if model is None or code not in model["stations"]:
        return None
    x = features(code, model["stations"].index(code), obs, inputs, T, target)
    if x["o24"] is None or x["c24"] is None or x["c_target"] is None:
        return None
    if sum(x[name] is None for name in model["features"]) > len(model["features"]) * 0.2:
        return None
    value, check = calculate(model, code, [x[name] for name in model["features"]]), model["check"][code]
    return {"value": value, "lo": value + check["lo"], "hi": value + check["hi"],
            "check": {k: check[k] for k in ("days", "model", "linear")}}
