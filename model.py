"""CAMS を実測値で補正する線形モデルと、過去データでの検証。

予測の基準時刻 T(最新の実測時刻)について、次の値から対象日の平均を求める。
    予測 = a + b*直近24時間の実測平均 + c*同じ24時間のCAMS平均 + d*対象時間帯のCAMS平均
学習には、過去の毎日の「T と同じ時刻」を基準にした組を使う。
直近の実測が足りない局は、a + d*対象時間帯のCAMS平均 だけで補正する。
"""
import math
from datetime import datetime, time, timedelta

HOUR, DAY = timedelta(hours=1), timedelta(days=1)
MIN_RECENT = 12      # 直近24時間のうち必要な実測時間数
MIN_COVERAGE = 0.75  # 正解の平均を作るのに必要な実測の割合
MIN_TRAIN = 90       # 学習に必要な日数
RETRAIN_EVERY = 14   # 検証時に学習し直す間隔(日)


def mean(values):
    return sum(values) / len(values)


def rmse(errors):
    return math.sqrt(mean([e * e for e in errors]))


def quantile(values, q):
    s = sorted(values)
    p = (len(s) - 1) * q
    i = int(p)
    return s[i] + (s[min(i + 1, len(s) - 1)] - s[i]) * (p - i)


def hours_mean(series, hours, min_count):
    values = [series[h] for h in hours if h in series]
    return mean(values) if values and len(values) >= min_count else None


def fit(X, y):
    """最小二乗法(正規方程式をガウス消去)。"""
    n = len(X[0])
    A = [[sum(r[i] * r[j] for r in X) + (1e-6 if i == j else 0) for j in range(n)]
         + [sum(r[i] * t for r, t in zip(X, y))] for i in range(n)]
    for i in range(n):
        p = max(range(i, n), key=lambda k: abs(A[k][i]))
        A[i], A[p] = A[p], A[i]
        for k in range(n):
            if k != i:
                m = A[k][i] / A[i][i]
                A[k] = [a - m * b for a, b in zip(A[k], A[i])]
    return [A[i][n] / A[i][i] for i in range(n)]


def apply(w, x):
    return sum(a * b for a, b in zip(w, x))


def target_hours(T, offset):
    """T の offset 日後の日のうち、T より後の時間帯。"""
    start = datetime.combine(T.date() + offset * DAY, time())
    return [h for h in (start + i * HOUR for i in range(24)) if h > T]


def features(obs, cams, T, offset, full):
    """説明変数。作れないときは None。full=False は CAMS だけを使う。"""
    hours = target_hours(T, offset)
    c_target = hours_mean(cams, hours, len(hours))
    if c_target is None:
        return None
    if not full:
        return [1.0, c_target]
    recent = [T - i * HOUR for i in range(24)]
    o24, c24 = hours_mean(obs, recent, MIN_RECENT), hours_mean(cams, recent, 24)
    if o24 is None or c24 is None:
        return None
    return [1.0, o24, c24, c_target]


def samples(obs, cams, T, offset, full):
    """過去の各日の、T と同じ時刻を基準にした (基準時刻, 説明変数, 正解)。古い順。"""
    if not obs:
        return []
    result, t, first = [], T - DAY, min(obs)
    while t >= first:
        hours = target_hours(t, offset)
        if hours and hours[-1] <= T:  # 結果がすべて判明しているものだけ
            x = features(obs, cams, t, offset, full)
            y = hours_mean(obs, hours, math.ceil(len(hours) * MIN_COVERAGE))
            if x and y is not None:
                result.append((t, x, y))
        t -= DAY
    return result[::-1]


def backtest(data, offset):
    """過去だけで学習して先を予測することを繰り返し、[(予測, 正解, 説明変数)] を返す。"""
    result = []
    i = MIN_TRAIN
    while i < len(data):
        block = data[i:i + RETRAIN_EVERY]
        # ブロック開始時点で正解がまだ判明していない組は学習に使わない
        known = [d for d in data[:i] if d[0] + offset * DAY + DAY <= block[0][0]]
        if len(known) >= MIN_TRAIN - 10:
            w = fit([d[1] for d in known], [d[2] for d in known])
            result += [(apply(w, x), y, x) for _, x, y in block]
        i += RETRAIN_EVERY
    return result


def predict_day(obs, cams, T, target, better=None):
    """target 日の日平均を予測する。すでに実測がある時間はそれを使う。

    better は T より後の時間帯の、精度の高い方式による予測(boost.predict の結果)。
    None なら線形補正で計算する。
    """
    offset = (target - T.date()).days
    hours = target_hours(T, offset)
    start = datetime.combine(target, time())
    past = [h for h in (start + i * HOUR for i in range(24)) if h <= T]
    known = hours_mean(obs, past, max(1, len(past) / 2)) if past else None
    if not hours:
        return None if known is None else {"value": known, "lo": known, "hi": known, "method": "実測"}

    def finish(value, lo, hi, method, check=None):
        if known is not None:  # 経過した時間は実測、残りは予測で日平均にする
            share = len(hours) / 24
            value, lo, hi = (known * (1 - share) + v * share for v in (value, lo, hi))
        result = {"value": max(0.0, value), "lo": max(0.0, lo), "hi": max(0.0, hi), "method": method}
        return {**result, "check": check} if check else result

    if better:
        return finish(better["value"], better["lo"], better["hi"], "LightGBM併用", better["check"])

    for full in (True, False):
        x = features(obs, cams, T, offset, full)
        data = samples(obs, cams, T, offset, full) if x else []
        if len(data) < MIN_TRAIN + RETRAIN_EVERY:
            continue
        tested = backtest(data, offset)
        if not tested:
            continue
        w = fit([d[1] for d in data], [d[2] for d in data])
        errors = [y - p for p, y, _ in tested]
        value = apply(w, x)
        lo, hi = value + quantile(errors, 0.1), value + quantile(errors, 0.9)
        if not full:
            return finish(value, lo, hi, "CAMSのみ")
        return finish(value, lo, hi, "補正", {
            "days": len(tested), "model": rmse(errors),
            "persistence": rmse([y - f[1] for _, y, f in tested]),
            "cams": rmse([y - f[3] for _, y, f in tested])})
    return None


def daily_means(obs, min_hours=18):
    days = {}
    for t, v in obs.items():
        days.setdefault(t.date(), []).append(v)
    return {d: max(0.0, mean(v)) for d, v in days.items() if len(v) >= min_hours}
