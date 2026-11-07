"""PageIndex 方式の検索を、目次ツリーを上から 1 段ずつ下りながら節を選ぶ形にしたもの。

pageindex_rag は全資料の目次ツリーを丸ごと LLM に渡して節を選ばせる。こちらは、各段で今見えている候補だけを見せる。

1. 最初の候補は資料。資料には要約がないので、資料名・ページ数・最上位の節の見出し(要約なし)を見せる
2. LLM は候補ごとに「中を開く(expand)」か「この節を読む(select)」かを選ぶ。子のない節は select しかできず、資料は expand しかできない
3. 開いた候補の子(資料なら最上位の節)を、要約・ページ範囲付きで次の段の候補にする
4. 開くものがなくなるか、select が MAX_NODES 個に達するか、MAX_ROUNDS 段に達したら終わる。
   最後の段で開こうとした節は、そのまま select したものとして扱う(何も取らずに終わらないように)。
   子のない節を expand しようとしたときも、その節を select したものとして扱う

選ぶ節の数(最大 5)・渡すページの上限(10 ページ)・モデルと effort は pageindex_rag と同じにし、違いを節の選び方だけにしている。
各問題の段ごとの選択は data/eval/<結果のディレクトリ>/pageindex_descent_trace.jsonl に追記する(retrieval_eval から呼んだとき)。
"""

import json
import sys
import time

from pydantic import BaseModel, ValidationError

from rag_poc.answer import Passage, Result, generate, unique_pages
from rag_poc.llm import ANSWER_MODEL, Usage, anthropic_client
from rag_poc.pageindex_build import load_tree
from rag_poc.pageindex_rag import MAX_PAGES, SELECT_EFFORT, _indexed_docs, _pages

MAX_NODES = 5
MAX_ROUNDS = 4
ATTEMPTS = 6
MAX_EXPAND = 3  # 1 段で開く候補の数。候補が増えすぎないようにする

DESCENT_SYSTEM = """あなたは資料の目次ツリーを上から 1 段ずつ辿って、質問に答えるために読むべき節を探すアシスタントです。

各段で、今の候補(資料または節)が示されます。候補ごとに次のどちらかを選べます。

- expand: 中を開いて、子の節を次の段で見る。[開ける] の付いた候補だけ選べる。資料は必ず expand してから中の節を選ぶ
- select: この節の本文を読む。[資料] の付いた候補は選べない

方針:
- 質問に答えるのに必要な記述が載っていそうな候補だけを選び、関係が深い順に並べてください。
- 1 段で expand できるのは {max_expand} つまで。select は、これまでに選んだものと合わせて {max_nodes} つまで(これまでの数は示されます)。
- 子の節で足りそうなときは、親を select せずに expand してください(ページ範囲が狭いほうが読む量が少なく済みます)。
- 複数の資料や節にまたがる質問では、それぞれを選んでください。
- どれも関係なさそうなら、両方とも空のリストを返してください。"""


class _Step(BaseModel):
    reasoning: str
    expand: list[str]
    select: list[str]


def _summary(node: dict) -> str:
    return " ".join((node.get("summary") or "").split())


def _doc_candidates() -> dict[str, dict]:
    """最初の段の候補(資料)。キーは資料 id。"""
    out = {}
    for doc in _indexed_docs():
        structure = load_tree(doc.id)["structure"]
        pages = max((n["end_index"] for n in structure), default=0)
        headings = " / ".join(n["title"] for n in structure)
        out[doc.id] = {"kind": "doc", "doc": doc.id, "children": structure, "line": f"[{doc.id}] [資料] [開ける] {doc.title}({pages} ページ)。最上位の節: {headings}"}
    return out


def _node_candidates(doc_id: str, nodes: list[dict]) -> dict[str, dict]:
    out = {}
    for n in nodes:
        key = f"{doc_id}:{n['node_id']}"
        children = n.get("nodes") or []
        mark = " [開ける]" if children else ""
        out[key] = {
            "kind": "node",
            "doc": doc_id,
            "start": n["start_index"],
            "end": n["end_index"],
            "children": children,
            "line": f"[{key}]{mark} {n['title']} (p{n['start_index']}-{n['end_index']}): {_summary(n)}",
        }
    return out


def _step(question: str, candidates: dict[str, dict], selected: list[str], round_no: int, usage: Usage) -> _Step:
    listing = "\n".join(c["line"] for c in candidates.values())
    content = f"質問: {question}\n\n第 {round_no} 段の候補({len(candidates)} 件):\n{listing}\n\nこれまでに select した節: {len(selected)} 個 {selected}"
    # 拒否(refusal)で出力が止まり、JSON が途中で切れることがまれにある。ATTEMPTS 回まで送り直す
    for attempt in range(ATTEMPTS):
        try:
            response = anthropic_client().messages.parse(
                model=ANSWER_MODEL,
                max_tokens=16000,
                system=[{"type": "text", "text": DESCENT_SYSTEM.format(max_expand=MAX_EXPAND, max_nodes=MAX_NODES), "cache_control": {"type": "ephemeral"}}],
                output_config={"effort": SELECT_EFFORT},
                messages=[{"role": "user", "content": content}],
                output_format=_Step,
            )
        except ValidationError as e:
            print(f"選択の出力を読めなかった(試行 {attempt + 1}): {str(e)[:200]}", file=sys.stderr, flush=True)
            continue
        usage.add_message(ANSWER_MODEL, response.usage)
        if response.parsed_output is not None:
            return response.parsed_output
        print(f"選択に失敗した(試行 {attempt + 1}、{response.stop_reason})", file=sys.stderr, flush=True)
    return _Step(reasoning=f"選択の出力を {ATTEMPTS} 回とも読めなかった", expand=[], select=[])


def descend(question: str, usage: Usage) -> tuple[list[dict], list[dict]]:
    """選んだ節(doc・開始/終了ページ)と、段ごとの記録を返す。"""
    candidates = _doc_candidates()
    selected: dict[str, dict] = {}
    trace = []
    for round_no in range(1, MAX_ROUNDS + 1):
        step = _step(question, candidates, list(selected), round_no, usage)
        expand = [k for k in step.expand if k in candidates and candidates[k]["children"]][:MAX_EXPAND]
        # 子のない節を開こうとしたときは、その節を読みたいものとして扱う
        leaves = [k for k in step.expand if k in candidates and not candidates[k]["children"] and candidates[k]["kind"] == "node"]
        for k in step.select + leaves:
            if len(selected) >= MAX_NODES:
                break
            if k in candidates and candidates[k]["kind"] == "node" and k not in selected:
                selected[k] = candidates[k]
        trace.append({"round": round_no, "candidates": len(candidates), "expand": expand, "select": [k for k in step.select + leaves if k in selected], "reasoning": step.reasoning})
        if not expand or len(selected) >= MAX_NODES:
            break
        if round_no == MAX_ROUNDS:
            # 段の上限まで下りた。開こうとした節はそのまま読む
            for k in expand:
                if candidates[k]["kind"] == "node" and len(selected) < MAX_NODES:
                    selected[k] = candidates[k]
            break
        nxt = {}
        for k in expand:
            nxt.update(_node_candidates(candidates[k]["doc"], candidates[k]["children"]))
        candidates = nxt
    return list(selected.values()), trace


def search(question: str, usage: Usage, trace_path=None) -> tuple[list[Passage], list[dict]]:
    nodes, trace = descend(question, usage)
    pages: list[tuple[str, int]] = []
    for node in nodes:
        for page in range(node["start"], node["end"] + 1):
            if (node["doc"], page) not in pages and len(pages) < MAX_PAGES:
                pages.append((node["doc"], page))
    if trace_path is not None:
        with open(trace_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"question": question, "rounds": len(trace), "trace": trace}, ensure_ascii=False) + "\n")
    return [Passage(doc=d, page=p, text=_pages(d)[p - 1]) for d, p in pages], trace


def ask(question: str) -> Result:
    usage = Usage()
    started = time.perf_counter()
    passages, trace = search(question, usage)
    retrieved = time.perf_counter()
    answer = generate(question, passages, usage)
    finished = time.perf_counter()
    return Result(
        method="pageindex_descent",
        question=question,
        answer=answer.answer,
        answerable=answer.answerable,
        sources=[s.model_dump() for s in answer.sources],
        retrieved=unique_pages(passages),
        retrieval_ms=round((retrieved - started) * 1000),
        generation_ms=round((finished - retrieved) * 1000),
        usage=usage,
        detail={"trace": trace},
    )
