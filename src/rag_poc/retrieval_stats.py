"""Allganize の検索だけの計測(業種ごと・図や画像の文字起こしあり)から、ブログ記事に載せる補足の数字を出す。

retrieval_eval の保存済みの結果(data/eval/retrieval_ag_<業種>_ocr/<方式>.json)を読み、
PageIndex で目次ツリーを作れなかった資料の問題を除いた問題で、次を Markdown で出す。

- 方式ごとの正解ページの取得・検索の時間(中央値と p95)・1 問あたりに取ったページ数
- ベクトル → ベクトル + Jev で並べ替えで、正解ページの取得が上がった問題・下がった問題の数
- ベクトル検索の上位 30 チャンク(並べ替えの候補)の時点での正解ページの取得(並べ替えで届く上限)
- ツリー(一括・1 段ずつ下る)が正解ページを取り逃した問題の内訳と、2 つのツリーの差
- 1 段ずつ下るツリーの、1 問あたりの段数(LLM の呼び出し回数。送り直しは含まない)
- 索引作成の料金(埋め込みと目次ツリー)

上位 30 チャンクの取得だけは、質問を埋め込み直して DB を検索する(OpenAI の埋め込みの料金が 1 問 $0.00001 ほどかかる)。
--no-db を付けると、その計測を飛ばす。

    uv run python -m rag_poc.retrieval_stats [--no-db]
"""

import argparse
import json
import math

from rag_poc.docs import DATA_DIR
from rag_poc.evaluate import page_recall
from rag_poc.llm import Usage
from rag_poc.vector_rag import RERANK_CANDIDATES, TOP_K

INDUSTRIES = ["finance", "it", "manufacturing", "public", "retail"]
METHODS = {
    "vector": "ベクトル",
    "pageindex": "ツリー(一括)",
    "pageindex_descent": "ツリー(1 段ずつ下る)",
    "vector_jev": "ベクトル(Jevリランキング)",
}
TREE_METHODS = ["pageindex", "pageindex_descent"]
TREE_DIR = DATA_DIR / "index" / "pageindex_ocr"


def load_rows(method: str) -> list[dict]:
    """5 業種の結果を合わせ、目次ツリーのない資料が正解の問題を除く(compare --ag と同じ除き方)。"""
    rows = []
    for ind in INDUSTRIES:
        path = DATA_DIR / "eval" / f"retrieval_ag_{ind}_ocr" / f"{method}.json"
        for r in json.loads(path.read_text(encoding="utf-8"))["rows"]:
            if (TREE_DIR / f"{r['doc']}.json").exists():
                rows.append({**r, "industry": ind})
    return rows


def load_questions() -> dict[str, dict]:
    qs = {}
    for ind in INDUSTRIES:
        for q in json.loads((DATA_DIR / "eval" / f"ag_{ind}" / "questions.json").read_text(encoding="utf-8")):
            qs[q["id"]] = q
    return qs


def mean(xs) -> float:
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs)


def percentile(xs: list[float], p: float) -> float:
    """最近傍順位法(ceil(p * n) 番目)。"""
    xs = sorted(xs)
    return xs[max(0, math.ceil(p * len(xs)) - 1)]


def recall_at(questions: dict[str, dict], industry_of: dict[str, str], ks: list[int]) -> tuple[dict[int, dict[str, float]], Usage]:
    """業種ごとのチャンクのテーブルを、質問の埋め込みで上位 max(ks) 件まで検索し、上位 k 件のページでの取得を返す。"""
    import numpy as np

    from rag_poc.vector_build import connect, embed

    usage = Usage()
    out = {k: {} for k in ks}
    with connect() as conn:
        for qid, ind in industry_of.items():
            q = questions[qid]
            vec = embed([q["question"]], usage)[0]
            rows = conn.execute(f"SELECT doc, page FROM chunks_ag_{ind}_ocr ORDER BY embedding <=> %s LIMIT %s", (np.array(vec), max(ks))).fetchall()
            for k in ks:
                out[k][qid] = page_recall(q["evidence"], [{"doc": d, "page": p} for d, p in rows[:k]])
    return out, usage


def index_cost() -> dict[str, float]:
    embed_cost = sum(json.loads((DATA_DIR / "index" / f"vector_build_ag_{ind}_ocr.json").read_text())["cost_usd"] for ind in INDUSTRIES)
    trees = [json.loads(p.read_text(encoding="utf-8")) for p in TREE_DIR.glob("*.json") if p.stem.split("_")[0] in INDUSTRIES]
    return {"embed": embed_cost, "tree": sum(t["build"]["cost_usd"] for t in trees), "trees": len(trees)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-db", action="store_true", help="上位 30 チャンクの取得の計測(埋め込みの API を呼ぶ)を飛ばす")
    args = parser.parse_args()

    rows = {m: load_rows(m) for m in METHODS}
    by_id = {m: {r["id"]: r for r in rs} for m, rs in rows.items()}
    questions = load_questions()
    n = len(rows["vector"])
    assert all(len(rs) == n for rs in rows.values()), {m: len(rs) for m, rs in rows.items()}

    print(f"## 方式ごと({n} 問)\n")
    print("| 指標 | " + " | ".join(METHODS.values()) + " |")
    print("|---|" + "---|" * len(METHODS))
    stats = {
        "正解ページを検索で取得できた割合": lambda rs: f"{mean(r['recall'] for r in rs) * 100:.1f}%",
        "検索の API 料金(1 問あたり)": lambda rs: f"${mean(r['usage']['cost_usd'] for r in rs):.5f}",
        "検索にかかった時間(中央値)": lambda rs: f"{percentile([r['ms'] for r in rs], 0.5) / 1000:.2f}秒",
        "検索にかかった時間(p95)": lambda rs: f"{percentile([r['ms'] for r in rs], 0.95) / 1000:.2f}秒",
        "1 問あたりに取得したページ数(平均)": lambda rs: f"{mean(len(r['pages']) for r in rs):.1f}",
        "1 問あたりに取得したページ数(最大)": lambda rs: f"{max(len(r['pages']) for r in rs)}",
    }
    for label, f in stats.items():
        print(f"| {label} | " + " | ".join(f(rows[m]) for m in METHODS) + " |")

    ids = [r["id"] for r in rows["vector"]]
    print("\n## ベクトル → ベクトル(Jevリランキング)\n")
    up = [i for i in ids if (by_id["vector_jev"][i]["recall"] or 0) > (by_id["vector"][i]["recall"] or 0)]
    down = [i for i in ids if (by_id["vector_jev"][i]["recall"] or 0) < (by_id["vector"][i]["recall"] or 0)]
    print(f"- 正解ページの取得が上がった問題: {len(up)} 問 {up}")
    print(f"- 下がった問題: {len(down)} 問 {down}")
    if not args.no_db:
        at, usage = recall_at(questions, {r["id"]: r["industry"] for r in rows["vector"]}, [TOP_K, RERANK_CANDIDATES])
        print(f"- ベクトルの上位 {TOP_K} チャンク(DB を検索し直した値。保存済みの結果と一致するかの確かめ): {mean(at[TOP_K].values()) * 100:.1f}%")
        print(f"- ベクトルの上位 {RERANK_CANDIDATES} チャンク(並べ替えで届く上限): {mean(at[RERANK_CANDIDATES].values()) * 100:.1f}%")
        lost = [i for i in ids if (at[RERANK_CANDIDATES][i] or 0) > (by_id["vector_jev"][i]["recall"] or 0)]
        print(f"- 上位 {RERANK_CANDIDATES} 件にはあったのに、並べ替えの上位 {TOP_K} 件から漏れた問題: {len(lost)} 問 {lost}")
        print(f"- この計測の埋め込みの料金: ${usage.cost_usd:.4f}")

    gold_docs = lambda r: {e["doc"] for e in questions[r["id"]]["evidence"]}
    for m in TREE_METHODS:
        print(f"\n## {METHODS[m]}が正解ページを取り逃した問題\n")
        misses = [r for r in rows[m] if r["recall"] is not None and r["recall"] < 1]
        empty = [r for r in misses if not r["pages"]]
        other_doc = [r for r in misses if r["pages"] and not gold_docs(r) & {p["doc"] for p in r["pages"]}]
        capped = [r for r in misses if r not in other_doc and r not in empty and len(r["pages"]) >= 10]
        same_doc = [r for r in misses if r not in other_doc and r not in empty and r not in capped]
        print(f"- 取り逃し(一部だけ取れたものを含む): {len(misses)} 問")
        print(f"- 節を 1 つも選ばなかった: {len(empty)} 問 {[r['id'] for r in empty]}")
        print(f"- 正解の資料のページを 1 つも取らなかった(別の資料の節を選んだ): {len(other_doc)} 問 {[r['id'] for r in other_doc]}")
        print(f"- 正解の資料は取ったが、ページの上限(10 ページ)に達していた: {len(capped)} 問 {[r['id'] for r in capped]}")
        print(f"- 正解の資料の別の節を選んだ(上限には達していない): {len(same_doc)} 問 {[r['id'] for r in same_doc]}")
        vec_ok = [r["id"] for r in misses if (by_id["vector"][r["id"]]["recall"] or 0) == 1]
        print(f"- うちベクトルでは取れた問題: {len(vec_ok)} 問 {vec_ok}")

    print("\n## ツリー(一括) → ツリー(1 段ずつ下る)\n")
    a, b = by_id["pageindex"], by_id["pageindex_descent"]
    up = [i for i in ids if (b[i]["recall"] or 0) > (a[i]["recall"] or 0)]
    down = [i for i in ids if (b[i]["recall"] or 0) < (a[i]["recall"] or 0)]
    print(f"- 正解ページの取得が上がった問題: {len(up)} 問 {up}")
    print(f"- 下がった問題: {len(down)} 問 {down}")
    q_of = {q["question"]: qid for qid, q in questions.items()}
    rounds = {}
    for ind in INDUSTRIES:
        path = DATA_DIR / "eval" / f"retrieval_ag_{ind}_ocr" / "pageindex_descent_trace.jsonl"
        for line in path.read_text(encoding="utf-8").splitlines():
            t = json.loads(line)
            rounds[q_of[t["question"]]] = t["rounds"]
    rs = [rounds[i] for i in ids]
    counts = {k: rs.count(k) for k in sorted(set(rs))}
    print(f"- 1 問あたりの段数(LLM の呼び出し回数。送り直しは含まない): 平均 {mean(rs):.1f}、内訳 {counts}")

    cost = index_cost()
    print("\n## 索引作成の料金(1 回だけ、図・画像の文字起こしの料金は含まない)\n")
    print(f"- 埋め込み(5 業種): ${cost['embed']:.3f}")
    print(f"- 目次ツリー({cost['trees']} 件。作れなかった資料と作り直しの分は含まない): ${cost['tree']:.3f}")


if __name__ == "__main__":
    main()
