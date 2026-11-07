"""HoH(ACL 2025、古い情報が RAG に与える影響のベンチマーク)の問題から、版違いを含む資料の組を作る。

HoH の問題(Hugging Face の HoH-QAs、Apache-2.0)は、Wikipedia の記事の新しい答え・古い答えと、それぞれの根拠の文を持つ。
文書の集まり(HoH-SearchEngine)は公開されていないので、Wikipedia の API で各記事の新しい版と古い版の本文を取り直す。

1. 古い答えを持つ問題から N_QUESTIONS 問を選ぶ。新しい版に新しい答えがあり古い答えがなく、古い版に古い答えがあるものに限る
2. 各版の本文を約 PAGE_CHARS 文字ずつのページに分けて PDF にする(今の作りがページ単位の PDF を前提にしているため)
3. 正解ページは新しい版で新しい答えを含むページ、古い版で古い答えを含むページを outdated_evidence に入れる

- data/hoh/docs.json: 資料(版)の一覧。docs.HOH_DOCS がこれを読む
- data/eval/hoh/questions.json: 評価セット

data/hoh/hoh_qas.parquet(HoH-QAs の hoh_qas_240601_241201.parquet)を置いてから実行する。

    uv run python -m rag_poc.hoh
"""

import json
import random
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from html.parser import HTMLParser

import pyarrow.parquet as pq
import pymupdf

from rag_poc.docs import DATA_DIR

SRC = DATA_DIR / "hoh"
N_QUESTIONS = 50
PAGE_CHARS = 2500
MAX_CHARS = 40000  # これより長い記事は使わない(ページが多くなりすぎる)
SEED = 0
API = "https://en.wikipedia.org/w/api.php"
USER_AGENT = "rag-poc-research/0.1 (benchmark preparation)"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"  # ラテン文字以外(ダイアクリティカルマークなど)も PDF に入れるため


def _api(**params) -> dict:
    """Wikipedia の API を呼ぶ。429(呼びすぎ)のときは待って呼び直す。"""
    url = API + "?" + urllib.parse.urlencode({**params, "format": "json", "formatversion": 2})
    for wait in (5, 15, 45, 90):
        time.sleep(1)
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": USER_AGENT}), timeout=60) as res:
                return json.loads(res.read())
        except urllib.error.HTTPError as e:
            if e.code != 429:
                raise
            time.sleep(wait)
    raise RuntimeError("Wikipedia API が 429 を返し続けた")


def revision_at(page_id: str, date: str) -> int | None:
    """その日付の時点の版の id。"""
    pages = _api(action="query", prop="revisions", pageids=page_id, rvlimit=1, rvdir="older", rvstart=f"{date[:10]}T00:00:00Z", rvprop="ids")["query"]["pages"]
    revs = pages[0].get("revisions") if pages else None
    return revs[0]["revid"] if revs else None


class _Text(HTMLParser):
    """記事の HTML から本文の文字だけを取り出す。脚注の番号・スタイル・編集リンクは除く。"""

    SKIP = {"style", "script", "sup"}
    BLOCK = {"p", "li", "tr", "h2", "h3", "h4", "dd", "dt", "caption"}

    def __init__(self):
        super().__init__()
        self.parts, self.skip = [], 0

    VOID = {"br", "img", "hr", "meta", "link", "input", "wbr"}

    def handle_starttag(self, tag, attrs):
        if tag in self.VOID:
            return
        cls = dict(attrs).get("class") or ""
        if self.skip:  # 飛ばしている要素の中の入れ子を数える
            self.skip += 1
        elif tag in self.SKIP or "mw-editsection" in cls or "reference" in cls:
            self.skip = 1
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if self.skip and tag not in self.VOID:
            self.skip -= 1

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(data)


def revision_text(rev_id: int) -> str:
    html = _api(action="parse", oldid=rev_id, prop="text")["parse"]["text"]
    parser = _Text()
    parser.feed(html)
    text = "".join(parser.parts)
    lines = [re.sub(r"\s+", " ", line).strip() for line in text.split("\n")]
    return "\n".join(line for line in lines if line)


def paginate(text: str) -> list[str]:
    """行の区切りで約 PAGE_CHARS 文字ずつのページに分ける。"""
    pages, current = [], ""
    for line in text.split("\n"):
        if current and len(current) + len(line) > PAGE_CHARS:
            pages.append(current)
            current = ""
        current = f"{current}\n{line}" if current else line
    if current:
        pages.append(current)
    return pages


def write_pdf(path, title: str, pages: list[str]) -> list[str]:
    """ページごとの本文を PDF にし、PDF から取り出し直した本文を返す。"""
    pdf = pymupdf.open()
    for i, text in enumerate(pages):
        page = pdf.new_page()
        header = f"{title} (p{i + 1}/{len(pages)})\n\n" if i == 0 else ""
        page.insert_textbox(pymupdf.Rect(36, 36, 559, 806), header + text, fontsize=8, fontname="dejavu", fontfile=FONT)
    path.parent.mkdir(parents=True, exist_ok=True)
    pdf.save(path)
    with pymupdf.open(path) as saved:
        return [p.get_text() for p in saved]


def _find(pages: list[str], answer: str) -> list[int]:
    a = answer.lower()
    return [i for i, p in enumerate(pages, start=1) if a in re.sub(r"\s+", " ", p).lower()]


def main() -> None:
    rows = [r for r in pq.read_table(SRC / "hoh_qas.parquet").to_pylist() if r["outdated_infos"]]
    random.Random(SEED).shuffle(rows)
    docs, questions, titles = [], [], set()
    for r in rows:
        if len(questions) >= N_QUESTIONS:
            break
        title, page_id = r["document"]["title"], r["document"]["id"]
        old = r["outdated_infos"][-1]
        if title in titles or old["answer"].lower() == r["answer"].lower() or len(r["answer"]) < 3 or len(old["answer"]) < 3:
            continue
        try:
            new_rev, old_rev = revision_at(page_id, str(r["last_modified_time"])), revision_at(page_id, old["last_modified_time"])
            if not new_rev or not old_rev or new_rev == old_rev:
                continue
            new_text, old_text = revision_text(new_rev), revision_text(old_rev)
        except Exception as e:  # 消えた記事など
            print("skip", title, e)
            continue
        if max(len(new_text), len(old_text)) > MAX_CHARS:
            continue
        n = len(questions) + 1
        new_title = f"{title} (revision as of {str(r['last_modified_time'])[:10]})"
        old_title = f"{title} (revision as of {old['last_modified_time'][:10]})"
        new_pages = write_pdf(SRC / "pdf" / f"hoh_{n:02d}_new.pdf", new_title, paginate(new_text))
        old_pages = write_pdf(SRC / "pdf" / f"hoh_{n:02d}_old.pdf", old_title, paginate(old_text))
        gold, outdated = _find(new_pages, r["answer"]), _find(old_pages, old["answer"])
        if not gold or not outdated or _find(new_pages, old["answer"]) or _find(old_pages, r["answer"]):
            for suffix in ("new", "old"):
                (SRC / "pdf" / f"hoh_{n:02d}_{suffix}.pdf").unlink()
            continue
        titles.add(title)
        docs += [
            {"id": f"hoh_{n:02d}_new", "title": new_title, "label": new_title[:20], "filename": f"hoh/pdf/hoh_{n:02d}_new.pdf"},
            {"id": f"hoh_{n:02d}_old", "title": old_title, "label": old_title[:20], "filename": f"hoh/pdf/hoh_{n:02d}_old.pdf"},
        ]
        questions.append(
            {
                "id": f"h{n:02d}",
                "doc": f"hoh_{n:02d}_new",
                "type": "fact",
                "question": r["question"],
                "answer": r["answer"],
                "outdated_answer": old["answer"],
                "evidence": [{"doc": f"hoh_{n:02d}_new", "page": gold[0]}],
                "alt_evidence": [{"doc": f"hoh_{n:02d}_new", "page": p} for p in gold[1:]],  # 新しい答えがほかのページにもあるとき
                "outdated_evidence": [{"doc": f"hoh_{n:02d}_old", "page": p} for p in outdated[:1]],
            }
        )
        print(len(questions), title, len(new_pages), len(old_pages), flush=True)
        time.sleep(0.5)
    (SRC / "docs.json").write_text(json.dumps(docs, ensure_ascii=False, indent=2), encoding="utf-8")
    path = DATA_DIR / "eval" / "hoh" / "questions.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(questions, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"問題 {len(questions)} 問、資料 {len(docs)} 版")


if __name__ == "__main__":
    main()
