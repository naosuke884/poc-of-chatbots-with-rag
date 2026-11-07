# poc-of-chatbots-with-rag

RAG（検索拡張生成）を前提としたチャットボットの PoC。同じ資料・同じ評価セット・同じ回答生成で、検索の方式だけを変えた次の3方式を比較した。

1. **ベクトル**（`vector`）：資料をチャンクに分割・埋め込みし、ベクトル類似度検索で近いチャンクを取って、そのページ全体を渡す
2. **ベクトル + Jev で並べ替え**（`vector_jev`）：ベクトル検索で多めに取ったチャンクを、判定用のモデル Jev で「答えが書かれているか」によって並べ替え、上位をページ全体に広げて渡す。本実装の第一候補
3. **PageIndex**（`pageindex`）：資料の階層構造（目次ツリー）をもとに、LLM の推論で関連箇所を辿って取得する（[PageIndex](https://github.com/VectifyAI/PageIndex) OSS 版）

IPA のガイドライン3冊・148問のほか、資料を11冊に増やした場合、版違いの混在・構造の深い文書、公開ベンチマーク（[Allganize RAG-Evaluation-Dataset-JA](https://huggingface.co/datasets/allganize/RAG-Evaluation-Dataset-JA)・[HoH](https://aclanthology.org/2025.acl-long.301)）でも測っている。

## 結果

| | ベクトル | ベクトル + Jev で並べ替え | PageIndex |
|---|---|---|---|
| 正答率(3 冊・148 問) | 97% | **100%** | 98% |
| 正解ページの取得(11 冊・追加資料の 95 問) | 91% | **97%** | 96% |
| 正答率(版違い・構造の深い文書の 93 問) | 86% | **94%** | **94%** |
| 正答率(Allganize・242 問、図・画像を文字に起こす前処理あり) | 89% | **92%** | 90% |
| 応答時間(3 冊) | **2.6 秒** | 3.2 秒 | 5.1 秒 |
| 1 問あたりの料金(3 冊) | **$0.014** | $0.015 | $0.026 |
| 資料が増えたとき | 時間・料金ともほぼ一定 | 時間・料金ともほぼ一定 | 検索の時間と料金が資料数に比例して増える |

- [docs/report.md](docs/report.md)：結果の要約・採用方針・本実装に向けた課題・検証の経緯
- [docs/comparison.md](docs/comparison.md)：計測ごとの詳しい表・誤答の傾向・試して採らなかった方式

## 検証の前提

| 項目 | 内容 |
|---|---|
| 対象資料 | IPA「[中小企業の情報セキュリティ対策ガイドライン第4.0版](https://www.ipa.go.jp/security/guide/sme/about.html)」の本編・付録5（情報セキュリティ関連規程サンプル）・付録3（自社診断）。追加の計測では、同じガイドラインの付録・説明資料 8 冊、第3.1版、テレワークのガイドライン、Allganize・HoH の資料も使った |
| 回答生成 LLM | Claude Sonnet 5.5（3方式共通）。PageIndex の索引作成は Claude Haiku 5.5 |
| 埋め込み | OpenAI text-embedding-3-large |
| 並べ替え | TypeSafe AI の Jev（`jev-latest`、キーは `TYPESAFE_API_KEY`） |
| ベクトル DB | PostgreSQL + pgvector |
| 評価 | 148問（正解ページ番号付き）、LLM による採点。精度・根拠ページの一致率・速度・コスト・構築の手間を計測して比較する |
| 予算 | API 利用料は合計 $200 まで(2026-10-31 に $100 から引き上げ) |

## 構成

- `src/rag_poc/`：RAG 処理・計測（Python の CLI と FastAPI の HTTP API）。方式ごとの検索は `vector_rag.py`・`pageindex_rag.py`、回答生成は `answer.py`、計測は `evaluate.py`・`retrieval_eval.py`
- `web/`：方式ごとの回答を並べて見る Web UI（TypeScript・React・Vite）
- `docs/`：比較の結果と採用方針
- マルチターン会話・認証は対象外（1問1答のみ）

## 開発環境

Python 3.11 と、pgvector 入りの PostgreSQL を使う。PostgreSQL の接続先は環境変数 `DATABASE_URL` に入れる。作者は dev container で開発し、PostgreSQL を `db` サービスとして同時に起動している。

| 用途 | URL |
|---|---|
| 質問応答 API（FastAPI） | http://localhost:8100 （`--host 0.0.0.0 --port 8100` で起動） |
| Web UI（vite dev） | http://localhost:5180 （`--host 0.0.0.0 --port 5180` で起動） |

API キーは `.env.example` をコピーした `.env` に書く（`.env` はコミットしない）。

Python のパッケージは [uv](https://docs.astral.sh/uv/) で管理する。依存は `pyproject.toml`、固定したバージョンは `uv.lock` にある。

```sh
uv sync                  # uv.lock どおりに仮想環境へ入れる
uv add <package>         # 依存を追加する（uv.lock も更新される）
uv run python -m rag_poc.docs
```

## 資料の扱い

このリポジトリは公開リポジトリのため、検証に使う資料（PDF・Word）はコミットしない。`data/` に置き、`.gitignore` で除外している。

付録5 は Word で配布されているので、LibreOffice で PDF に変換して使う。

```sh
soffice --headless --convert-to pdf --outdir data data/sme_guideline_v4.0_app_5.docx
uv sync
uv run python -m rag_poc.docs   # ページごとのテキストを data/text/<doc>/p001.txt に書き出す
```

| doc | ファイル |
|---|---|
| `main` | `sme_guideline_v4.0.pdf`（本編） |
| `app5` | `sme_guideline_v4.0_app_5.pdf`（付録5、docx から変換） |
| `app3` | `sme_guideline_v4.0_app_3.pdf`（付録3） |

ページ番号は PDF の物理ページ（1 始まり）で数える。資料に印刷されたページ番号とは一致しない。

## 索引の作成

どちらも `data/index/` に結果を書き出す（コミットしない）。本編は左右の余白に縦書きの章見出しがあるので、テキストから除いてから使う（`rag_poc.docs.clean_pages`）。

```sh
uv run python -m rag_poc.pageindex_build   # PageIndex の目次ツリー（Claude Haiku 5.5）→ data/index/pageindex/<doc>.json
uv run python -m rag_poc.vector_build      # チャンク分割・埋め込み（text-embedding-3-large）→ PostgreSQL の chunks テーブル
RAG_CORPUS=11 uv run python -m rag_poc.vector_build   # 追加の 8 冊を含む 11 冊で作る → chunks_11 テーブル(PageIndex は pageindex_build に資料 id を渡す)
```

## 質問応答

```sh
uv run python -m rag_poc.ask --method pageindex "質問"            # 1 問を CLI で答える(--method vector / vector_jev / pageindex_descent も可)
uv run uvicorn rag_poc.api:app --host 0.0.0.0 --port 8100        # 質問応答 API
cd web && npm install && npm run dev                             # Web UI(http://localhost:5180、/api は 8100 へ転送)
```

API は `POST /api/ask`（`{"question": "…", "method": "…"}`。method は `src/rag_poc/methods.py` の方式 id）で、回答・根拠ページ・検索で取得したページ・処理時間・トークン数・料金を返す。Web UI はチェックボックスで選んだ方式に同じ質問を並列で投げ、結果を列に並べて表示する（最初は3方式とも選んだ状態）。

## 評価セット

`data/eval/questions.json`（コミットしない）。148問で、3資料を横断して検索する前提。q01〜q50 は人が作った問題、q51 以降は `rag_poc.evalgen` で LLM が作って点検した問題（人は確認していない）。

```json
{
  "id": "q01",
  "doc": "main",
  "type": "fact",
  "question": "…",
  "answer": "…",
  "evidence": [{"doc": "main", "page": 70, "quote": "…"}]
}
```

- `doc`: 問題を作った資料。配分は `main` 75・`app5` 48・`app3` 25
- `type`: `fact`（事実の参照）/ `multi`（複数の節・資料にまたがる）/ `table`（数値・表の読み取り）/ `unanswerable`（資料に答えがない）
- `evidence`: 正解の根拠のページと、そのページにある文言。`unanswerable` は空

`uv run python -m rag_poc.evalset` で、各 `quote` が指定したページの本文にあるかを確かめる。

`uv run python -m rag_poc.evalgen` は、資料の 2 ページずつから利用者がしそうな言い回しの問題を Claude Opus 5.5 に下書きさせ、3 資料の全文と照らして正解が本文どおりか・答えが 1 つに決まるか（答えのない質問はどの資料にも答えがないか）を点検し、通った問題を元の 50 問（`questions_50.json` に退避）に足す。下書きと点検の結果は `data/eval/drafts.json` に残る。

## 計測

```sh
uv run python -m rag_poc.evaluate pageindex   # 全問を実行・採点し data/eval/results/pageindex.json に保存(vector も同様)
uv run python -m rag_poc.evaluate pageindex --rejudge   # 保存済みの回答を採点し直す
uv run python -m rag_poc.compare              # 各方式の集計値を Markdown の表で出す
uv run python -m rag_poc.scale                # 資料を増やしたときの検索の時間・料金を測る(data/extra/ に追加資料が要る)
uv run python -m rag_poc.evalgold             # 追加の 8 冊にも答えがあるページを正解に補う → data/eval/alt_evidence_11.json
RAG_CORPUS=11 uv run python -m rag_poc.retrieval_eval vector_jev   # 11 冊で検索だけを流し、正解ページの取得を測る(RAG_CORPUS なしなら 3 冊)
uv run python -m rag_poc.evalgen_extra        # 追加の 8 冊から問題を作る → data/eval/questions_extra.json
RAG_CORPUS=11 uv run python -m rag_poc.retrieval_eval vector_jev --extra   # 追加の資料から作った問題で検索を測る
RAG_CORPUS=feat uv run python -m rag_poc.evalgen_feat   # 版違い・構造の深い文書の評価セットを作る → data/eval/feat/questions.json(資料は data/feat/)
RAG_CORPUS=feat uv run python -m rag_poc.evaluate vector_jev   # その評価セットで回答・採点まで測る → data/eval/feat/results/(索引は RAG_CORPUS=feat で vector_build・pageindex_build main_v31 telework)
uv run python -m rag_poc.allganize   # Allganize RAG-Evaluation-Dataset-JA を資料と評価セットの形にする(data/allganize/ に CSV と PDF を置いてから)
RAG_CORPUS=ag_finance uv run python -m rag_poc.evaluate vector_jev   # 業種ごとに測る(finance / it / manufacturing / public / retail)
uv run python -m rag_poc.compare --ag   # 5 業種の結果を合わせて表にする
RAG_CORPUS=ag_finance uv run python -m rag_poc.ocr   # 図・画像のあるページを Haiku で文字に起こす → data/ocr/<資料>.json
RAG_OCR=1 RAG_CORPUS=ag_finance uv run python -m rag_poc.evaluate vector_jev   # 文字起こしを本文に足して測る(索引も RAG_OCR=1 で作り直す)
uv run python -m rag_poc.retrieval_eval --table   # 3 冊と 11 冊の検索の結果を表にする
RAG_OCR=1 RAG_CORPUS=ag_finance uv run python -m rag_poc.retrieval_eval pageindex_descent   # 目次ツリーを 1 段ずつ下る PageIndex で検索だけを測る(業種ごと)
uv run python -m rag_poc.retrieval_stats   # Allganize の検索だけの計測を、取り逃しの内訳などと合わせて表にする
uv run python -m rag_poc.hoh   # HoH の問題から版違いを含む資料の組を作る(data/hoh/ に HoH-QAs の parquet を置いてから)
RAG_CORPUS=hoh uv run python -m rag_poc.retrieval_eval vector_jev   # その資料の組で検索だけを測る
```

質問は 1 問ずつ順に実行する。回答の正しさは Claude Opus 5.5 が正解・正解の根拠ページの本文と比べて correct / partial / incorrect で採点し、答えのない質問は「記載がない」と答えれば correct とする。採点は 2 回行い、判定が食い違った問題は低いほうを採って `needs_review` を付ける(人が見る対象)。あわせて、正解の根拠ページを検索で取得できたか・回答の根拠に挙げたか、処理時間、トークン数、料金を記録する。

比較の結果は [docs/comparison.md](docs/comparison.md)、採用方針と本実装に向けた課題は [docs/report.md](docs/report.md) にまとめている。

## ライセンス

[MIT](LICENSE)。検証に使った資料・評価データセットは含まない（それぞれの配布元の条件に従う）。
