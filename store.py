"""SQLite の内容を records/ の月別 CSV と相互に変換する(GitHub 上での蓄積用)。

    python store.py load   CSV → data/pm25.sqlite
    python store.py dump   data/pm25.sqlite → CSV

SQLite をそのまま履歴に入れると容量が増え続けるため、差分の小さい CSV で残す。
"""
import csv
import sys
from pathlib import Path

import collect

ROOT = Path(__file__).resolve().parent
RECORDS = ROOT / "records"
# 表: (月を決める列の位置, 列名)。月を決める列がない meta は1ファイル
TABLES = {
    "obs": (1, ["station", "ts", "value"]),
    "cams": (0, ["ts", "value"]),
    "cams_issued": (0, ["issued_at", "ts", "value"]),
    "predictions": (0, ["issued_at", "station", "target_date", "lead", "value", "lo", "hi", "method"]),
    "meta": (None, ["key", "value"]),
}


def dump(db, records=RECORDS):
    for table, (month, columns) in TABLES.items():
        files = {}
        for row in db.execute(f"SELECT {','.join(columns)} FROM {table} ORDER BY 1, 2"):
            files.setdefault("all" if month is None else row[month][:7], []).append(row)
        for name, rows in files.items():
            path = records / table / f"{name}.csv"
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "w", encoding="utf-8", newline="") as f:
                writer = csv.writer(f, lineterminator="\n")
                writer.writerow(columns)
                writer.writerows(rows)


def load(db, records=RECORDS):
    count = 0
    for table, (_, columns) in TABLES.items():
        for path in sorted((records / table).glob("*.csv")):
            with open(path, encoding="utf-8", newline="") as f:
                reader = csv.reader(f)
                if next(reader) != columns:
                    raise SystemExit(f"{path} の列が想定と違います")
                rows = list(reader)
            # 数値は列の型(REAL/INTEGER)に従って SQLite が変換する
            db.executemany(f"INSERT OR REPLACE INTO {table} ({','.join(columns)}) "
                           f"VALUES ({','.join('?' * len(columns))})", rows)
            count += len(rows)
    db.commit()
    return count


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    (ROOT / "data").mkdir(exist_ok=True)
    db = collect.open_db(ROOT / "data" / "pm25.sqlite")
    if sys.argv[1:] == ["load"]:
        print(f"{load(db)}件を読み込みました")
    elif sys.argv[1:] == ["dump"]:
        dump(db)
        print("records/ に書き出しました")
    else:
        raise SystemExit(__doc__)
