"""検証に使う資料の定義と、ページごとのテキスト抽出。

ページ番号は PDF の物理ページ(1 始まり)で数える。資料に印刷されたページ番号とは一致しない。
"""

import json
import os
from dataclasses import dataclass
from pathlib import Path

import pymupdf

DATA_DIR = Path(__file__).resolve().parents[2] / "data"


@dataclass(frozen=True)
class Doc:
    id: str
    title: str
    label: str  # 画面などに出す短い名前
    filename: str
    # 左右の余白にある章見出し(縦書きの見出し)の幅。この範囲に収まるテキストは本文から除く
    side_margin: float = 0

    @property
    def path(self) -> Path:
        return DATA_DIR / self.filename


DOCS = [
    Doc("main", "中小企業の情報セキュリティ対策ガイドライン第4.0版 本編", "本編", "sme_guideline_v4.0.pdf", side_margin=42),
    Doc("app5", "付録5 情報セキュリティ関連規程(サンプル)", "付録5", "sme_guideline_v4.0_app_5.pdf"),
    Doc("app3", "付録3 5分でできる!情報セキュリティ自社診断", "付録3", "sme_guideline_v4.0_app_3.pdf"),
]
# 資料を増やしたときの伸び方を測るためだけに使う資料(評価セット・画面の対象外)。data/extra/ に置く
EXTRA_DOCS = [
    Doc("app1", "付録1 中小企業のためのセキュリティ人材の確保・育成の実践ガイドブック", "付録1", "extra/sme_guideline_v4.0_app_1.pdf"),
    Doc("app7", "付録7 中小企業のためのクラウドサービス安全利用の手引き", "付録7", "extra/sme_guideline_v4.0_app_7.pdf"),
    Doc("app8", "付録8 中小企業のためのセキュリティインシデント対応の手引き", "付録8", "extra/sme_guideline_v4.0_app_8.pdf"),
    Doc("jishashindan", "5分でできる!情報セキュリティ自社診断(解説編)", "自社診断 解説編", "extra/5fundedekiru!jouhousecurityjishashindan(kaisetsuhen)_r12.pdf"),
    Doc("6kajou", "情報セキュリティ6か条(解説編)", "6か条 解説編", "extra/jouhousecurity6kajou(kaisetsuhen)_r16.pdf"),
    Doc("cloud_slides", "「中小企業のためのクラウドサービス安全利用の手引き」説明資料", "クラウド手引き 説明資料", "extra/sme_guideline_v4.0_app_cloudservice.pdf"),
    Doc("incident_slides", "「中小企業のためのセキュリティインシデント対応の手引き」説明資料", "インシデント手引き 説明資料", "extra/sme_guideline_v4.0_app_incidenttebiki.pdf"),
    Doc("guideline_slides", "「中小企業の情報セキュリティ対策ガイドライン」説明資料", "ガイドライン 説明資料", "extra/sme_guideline_v4.0_setsumeisiryou.pdf"),
]
# 方式の差が出やすい特徴を持つ資料の組。現行版と旧版が混在する本編と、章・節の構造が深いテレワークのガイドライン。data/feat/ に置く
FEAT_DOCS = [
    DOCS[0],
    Doc("main_v31", "中小企業の情報セキュリティ対策ガイドライン第3.1版 本編(旧版)", "本編 第3.1版", "feat/sme_guideline_v3.1.pdf", side_margin=42),
    Doc("telework", "総務省 テレワークセキュリティガイドライン 第5版", "テレワーク", "feat/telework_guideline_v5.pdf"),
]


def _ag_docs() -> dict[str, list[Doc]]:
    """Allganize の日本語 RAG 評価データセットの資料(業種 → 資料)。rag_poc.allganize が data/allganize/docs.json に書く。"""
    path = DATA_DIR / "allganize" / "docs.json"
    if not path.exists():
        return {}
    out: dict[str, list[Doc]] = {}
    for d in json.loads(path.read_text(encoding="utf-8")):
        out.setdefault(d["domain"], []).append(Doc(d["id"], d["title"], d["label"], d["filename"]))
    return out


def _hoh_docs() -> list[Doc]:
    """HoH の問題の記事の新しい版と古い版。rag_poc.hoh が data/hoh/docs.json に書く。"""
    path = DATA_DIR / "hoh" / "docs.json"
    if not path.exists():
        return []
    return [Doc(d["id"], d["title"], d["label"], d["filename"]) for d in json.loads(path.read_text(encoding="utf-8"))]


AG_DOCS = _ag_docs()
HOH_DOCS = _hoh_docs()
DOCS_BY_ID = {d.id: d for d in DOCS + EXTRA_DOCS + FEAT_DOCS + [d for docs in AG_DOCS.values() for d in docs] + HOH_DOCS}

# 検索する資料の範囲。環境変数 RAG_CORPUS で切り替える
# - なし: 評価セットの 3 冊
# - "11": EXTRA_DOCS も含めた 11 冊
# - "feat": FEAT_DOCS
# - "ag_<業種>": Allganize のデータセットのその業種の資料。"ag_all" は 5 業種をまとめたもの
# - "hoh": HoH の問題の記事の新しい版と古い版
# 3 冊・11 冊以外の評価セットと結果は data/eval/<RAG_CORPUS>/ に置く
CORPORA = {
    "3": DOCS,
    "11": DOCS + EXTRA_DOCS,
    "feat": FEAT_DOCS,
    **{f"ag_{domain}": docs for domain, docs in AG_DOCS.items()},
    "ag_all": [d for docs in AG_DOCS.values() for d in docs],  # 5 業種をまとめたもの
    "hoh": HOH_DOCS,
}
CORPUS = os.environ.get("RAG_CORPUS") if os.environ.get("RAG_CORPUS") in CORPORA else "3"
CORPUS_DOCS = CORPORA[CORPUS]

# RAG_OCR=1 なら、図・画像の内容を書き出した前処理(rag_poc.ocr)を使う。索引と計測結果は別の場所に置く
OCR = os.environ.get("RAG_OCR") == "1"


def extract_pages(doc: Doc) -> list[str]:
    """資料の各ページのテキストを、物理ページ順に返す。"""
    with pymupdf.open(doc.path) as pdf:
        return [page.get_text().replace("\x00", "") for page in pdf]  # NUL を含む PDF がある(DB に入れられない)


def ocr_path(doc_id: str) -> Path:
    return DATA_DIR / "ocr" / f"{doc_id}.json"


def clean_pages(doc: Doc) -> list[str]:
    """チャンク分割と索引作成に使う、余白の章見出しを除いたページごとのテキストを返す。

    RAG_OCR=1 のときは、rag_poc.ocr で書き出した図・画像の内容をページの後ろに足す。
    """
    if not doc.side_margin:
        pages = extract_pages(doc)
    else:
        pages = []
        with pymupdf.open(doc.path) as pdf:
            for page in pdf:
                left, right = doc.side_margin, page.rect.width - doc.side_margin
                blocks = [b for b in page.get_text("blocks") if left < b[2] and b[0] < right]
                pages.append("".join(b[4] for b in blocks).replace("\x00", ""))
    if OCR and ocr_path(doc.id).exists():
        figures = json.loads(ocr_path(doc.id).read_text(encoding="utf-8"))
        pages = [f"{t}\n【図・画像の内容】\n{figures[str(i)]}" if figures.get(str(i)) else t for i, t in enumerate(pages, start=1)]
    return pages


def dump_pages(out_dir: Path = DATA_DIR / "text") -> None:
    """全資料のページごとのテキストを data/text/<doc>/p001.txt に書き出す。"""
    for doc in DOCS:
        d = out_dir / doc.id
        d.mkdir(parents=True, exist_ok=True)
        for i, text in enumerate(extract_pages(doc), start=1):
            (d / f"p{i:03d}.txt").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    dump_pages()
