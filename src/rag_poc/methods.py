"""比べる方式の一覧。CLI・API・計測・比較表はここから方式を引く。"""

from collections.abc import Callable

from rag_poc.answer import Passage, Result
from rag_poc.llm import Usage

# 方式 id と表示名
METHODS = {
    "vector": "ベクトル",
    "vector_jev": "ベクトル + Jev で並べ替え",
    "pageindex": "PageIndex",
    "pageindex_descent": "PageIndex(目次ツリーを 1 段ずつ下る)",
}


def pipeline(method: str) -> Callable[[str], Result]:
    """方式の ask 関数を返す。使わない方式の依存(DB・目次ツリー)を読み込まないよう、ここで import する。"""
    if method == "vector":
        from rag_poc.vector_rag import ask
    elif method == "vector_jev":
        from rag_poc.vector_rag import ask_jev as ask
    elif method == "pageindex":
        from rag_poc.pageindex_rag import ask
    elif method == "pageindex_descent":
        from rag_poc.pageindex_descent import ask
    else:
        raise ValueError(f"unknown method: {method}")
    return ask


def retriever(method: str) -> Callable[[str, Usage], list[Passage]]:
    """方式の検索だけを行う関数を返す。回答生成に渡す抜粋を返す。"""
    if method == "pageindex":
        from rag_poc.pageindex_rag import search

        return lambda q, usage: search(q, usage)[0]
    if method == "pageindex_descent":
        from rag_poc.docs import CORPUS
        from rag_poc.pageindex_descent import search
        from rag_poc.retrieval_eval import results_dir

        trace_path = results_dir(CORPUS) / "pageindex_descent_trace.jsonl"
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        return lambda q, usage: search(q, usage, trace_path)[0]
    if method not in ("vector", "vector_jev"):
        raise ValueError(f"unknown method: {method}")
    from rag_poc.vector_rag import retrieve

    return lambda q, usage: retrieve(q, usage, jev=method == "vector_jev")[0]
