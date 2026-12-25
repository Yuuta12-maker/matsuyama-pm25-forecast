"""値が高くなりそうな日を、GitHub の Issue への書き込みで知らせる(GitHub Actions 用)。

    python notify.py          今日か明日の予測が基準値を超えていれば知らせる(同じ日は1回だけ)
    python notify.py --test   届くかどうかを確かめる書き込みをする

Issue に書き込むと、GitHub からメールやアプリで所有者に通知が届く。
基準値の根拠は research/RESULTS.md。リポジトリ変数 NOTIFY_THRESHOLD で変えられる。
"""
import json
import os
import sys
import urllib.request
from datetime import date
from pathlib import Path

DEFAULT_THRESHOLD = 18.0
TITLE = "PM2.5が高くなりそうな日のお知らせ"
BOT = "github-actions[bot]"
RELIABLE = ("LightGBM併用", "補正")  # 「CAMSのみ」は誤差が大きいため通知には使わない
LATEST = Path(__file__).resolve().parent / "data" / "latest.json"


def find_alerts(data, threshold):
    """[(日付, 今日/明日, [(局名, 予測)])]。基準値を超えた局を高い順に並べる。"""
    alerts = []
    for lead, word in enumerate(("今日", "明日")):
        high, day = [], None
        for station in data["stations"]:
            f = station["forecast"][lead]
            day, p = f["date"], f["prediction"]
            if p and p["method"] in RELIABLE and p["value"] > threshold:
                high.append((station["name"], p))
        if high:
            alerts.append((day, word, sorted(high, key=lambda s: -s[1]["value"])))
    return alerts


def marker(day):
    return f"<!-- alert:{day} -->"


def message(day, word, high, threshold, owner, page):
    d = date.fromisoformat(day)
    lines = [f"**{word} {d.month}/{d.day}({'月火水木金土日'[d.weekday()]}) は PM2.5 が高めの予報です（最大 {high[0][1]['value']:.0f}μg/m³）**", ""]
    lines += [f"- {name}: {p['value']:.0f}（{p['lo']:.0f}〜{p['hi']:.0f}）" for name, p in high]
    lines += ["", f"日平均の予測が{threshold:g}を超えた局です（環境基準は35以下）。3日分の予報: {page}",
              "", "非公式の参考値です。35を超えるような高濃度はほとんど予測できないため、警戒には県や市の発表を確認してください。",
              "", f"@{owner}", marker(day)]
    return "\n".join(lines)


class GitHub:
    def __init__(self, repository, token):
        self.base, self.token = f"https://api.github.com/repos/{repository}", token

    def call(self, method, path, body=None):
        request = urllib.request.Request(
            self.base + path, json.dumps(body).encode() if body else None, method=method,
            headers={"Authorization": f"Bearer {self.token}", "Accept": "application/vnd.github+json",
                     "User-Agent": "pm25-forecast"})
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.loads(response.read())

    def issue(self):
        """お知らせ用の Issue の番号。なければ作る。"""
        for item in self.call("GET", f"/issues?state=all&creator={BOT.replace('[', '%5B').replace(']', '%5D')}&per_page=100"):
            if item["title"] == TITLE and "pull_request" not in item:
                return item["number"]
        return self.call("POST", "/issues", {"title": TITLE, "body":
                         "日平均の予測が基準値を超えそうな日に、ここへ自動で書き込みます。\n"
                         "通知が不要になったら、この Issue の Unsubscribe を押してください。"})["number"]

    def comments(self, number):
        """自分(bot)の直近の書き込み。他の人の書き込みは無視する。"""
        total = self.call("GET", f"/issues/{number}")["comments"]
        page = max(1, (total + 99) // 100)
        return [c["body"] for c in self.call("GET", f"/issues/{number}/comments?per_page=100&page={page}")
                if c["user"]["login"] == BOT]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    repository, owner = os.environ["GITHUB_REPOSITORY"], os.environ["GITHUB_REPOSITORY_OWNER"]
    threshold = float(os.environ.get("NOTIFY_THRESHOLD") or DEFAULT_THRESHOLD)
    page = f"https://{owner.lower()}.github.io/{repository.split('/')[1]}/"
    github = GitHub(repository, os.environ["GITHUB_TOKEN"])
    if "--test" in sys.argv:
        number = github.issue()
        github.call("POST", f"/issues/{number}/comments", {"body":
                    f"**通知のテストです。** これが届いていれば設定は完了です。\n\n日平均の予測が{threshold:g}を超えそうな日に、同じ形で届きます。{page}\n\n@{owner}"})
        print(f"テスト通知を Issue {number} に書き込みました")
        return
    alerts = find_alerts(json.loads(LATEST.read_text(encoding="utf-8")), threshold)
    if not alerts:
        print(f"基準値{threshold:g}を超える予測はありません")
        return
    number = github.issue()
    sent = github.comments(number)
    for day, word, high in alerts:
        if any(marker(day) in body for body in sent):
            print(f"{day} は通知済みです")
            continue
        github.call("POST", f"/issues/{number}/comments", {"body": message(day, word, high, threshold, owner, page)})
        print(f"{day} を通知しました")


if __name__ == "__main__":
    main()
