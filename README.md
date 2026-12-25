# 松山市 PM2.5 3日予報

松山市の4局（富久町・和気・味生・垣生小学校）について、今日・明日・明後日のPM2.5日平均を予測します。
個人・非商用の参考用です。Python 3 だけで動き、追加のインストールは不要です。

## 使い方

`更新して開く.bat` をダブルクリックすると、データを取得して予測し、`web/index.html` を開きます。
PCを常時つけておく必要はありません。1日1〜2回の実行で足ります。

- `python main.py --offline` … 通信せず、保存済みデータだけで予測
- `python test_pm25.py` … テスト

## GitHub での自動更新

`.github/workflows/update.yml` が毎日 6:17 と 17:17（日本時間、数分〜数十分遅れることがあります）に実行されます。

- 蓄積データは `records/` の月別CSVに保存されます（`store.py` が SQLite と相互変換）。
- 手動で動かすときは、Actions タブの「予測を更新」→ Run workflow。
- Webページの公開は、Pages を有効にしたうえでリポジトリ変数 `PAGES_ENABLED` を `true` にすると始まります。
- PCの `更新して開く.bat` は、手元の `data/` だけを使います。GitHub側の蓄積とは別です。

## 仕組み

1. `collect.py` … 実測値（そらまめくん）と広域予報（CAMS、Open-Meteo経由）を `data/pm25.sqlite` に蓄積
2. `model.py` … 直近24時間の実測とCAMSから、線形回帰で日平均を予測。幅は過去の検証での誤差の10〜90%
3. `main.py` … `template.html` にデータを埋め込み、`web/index.html` を書き出す

## 注意

- `data/pm25.sqlite` は消さないでください。そらまめくんで取得できるのは直近約1年分で、
  発表時点の予報（`cams_issued`）と予測の記録（`predictions`）は取り直せません。
- 実測値は速報値です。味生はマイナス値を含むノイズが大きいため、除外せず日平均にしています。
- 直近24時間の実測が12時間未満の局は、CAMSだけで補正します（画面に表示されます）。
- 画面の誤差は、保存済みのCAMS値による検証です。発表時点の予報を使う実運用では、これより大きくなる見込みです。
- Open-Meteo の無料枠は非商用のみです。

## データの出典

- 実測値: 環境省 大気汚染物質広域監視システム「そらまめくん」（速報値）を加工
- 広域予報: Copernicus Atmosphere Monitoring Service（CAMS）、[Open-Meteo](https://open-meteo.com/) 経由（CC BY 4.0）を加工
