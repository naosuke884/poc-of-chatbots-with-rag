FROM node:22-bookworm-slim

# このコンテナは「実行環境」専用。Claude Code・git・gh・エディタはホストで動かし、
# ビルド・テスト・dev サーバーだけをここで動かす(ホストからは dx コマンドで実行する。
# ~/develop/_shared/bin/dx 参照)。ソース(このリポジトリ)はホストと同じ絶対パスに bind mount する(WORKSPACE。dev-container/.env で渡す)
#
# python3 は uv が作る venv と npm パッケージのビルドスクリプトなど用。python-is-python3 で `python` でも
# 呼べるようにし、追加パッケージは下で作る ~/.venv に入れる(システムの pip は
# PEP 668 で使えないため python3-pip は入れない)
RUN apt-get update \
    && apt-get install -y --no-install-recommends git ca-certificates curl \
        python3 python3-venv python-is-python3 \
    && rm -rf /var/lib/apt/lists/*

# 検証用資料(IPA ガイドライン付録5 の Word)を PDF に変換するための LibreOffice と、
# 日本語を正しく描画するための CJK フォント。psql は pgvector(db サービス)の確認用
RUN apt-get update \
    && apt-get install -y --no-install-recommends libreoffice-writer-nogui fonts-noto-cjk postgresql-client \
    && rm -rf /var/lib/apt/lists/*

# node ユーザーは使わず、ホストと同じ UID/GID 1000 で dev-container ユーザーを
# 明示的に作成する(bind mount したソースをホストと同じ権限で読み書きするため)
RUN userdel -r node || true \
    && groupdel node || true \
    && groupadd -g 1000 dev-container \
    && useradd -m -u 1000 -g dev-container -s /bin/bash dev-container

# ソースはホストと同じ絶対パスに bind mount する。エラーやスタックトレースに出るパスが
# ホストと一致し、ホストの Claude Code やエディタがそのまま開けるようにするため。
# マウントポイントを dev-container 所有で作っておく
ARG WORKSPACE
RUN mkdir -p ${WORKSPACE} && chown dev-container:dev-container ${WORKSPACE}
WORKDIR ${WORKSPACE}

# uv(Python のパッケージ・プロジェクト管理)。リポジトリは uv.lock で依存を固定し、
# uv sync で下の ~/.venv に入れる
COPY --from=ghcr.io/astral-sh/uv:0.13.5 /uv /uvx /usr/local/bin/

# named volume にするディレクトリ。volume の初回作成時にイメージ側の所有権がコピーされるよう、
# 先に dev-container 所有で作っておく
# - ~/.config: コンテナ内のツールのログイン状態や設定
# - ~/.cache/uv, ~/.cache/pip, ~/.npm: 全 dev コンテナで共有するキャッシュ
RUN mkdir -p /home/dev-container/.config \
        /home/dev-container/.cache/uv /home/dev-container/.cache/pip /home/dev-container/.npm \
    && chown -R dev-container:dev-container /home/dev-container/.config \
        /home/dev-container/.cache /home/dev-container/.npm

USER dev-container

# Python の venv はイメージで作り、コンテナごとの named volume(venv)で永続化する
# (全コンテナで共有すると依存が混ざり、Python のバージョン違いで壊れるため)。
# venv は Python のマイナーバージョンに依存するので、FROM の Debian リリース
# (bookworm = Python 3.11。.python-version と揃える)を変えたら venv volume を作り直す
ENV VIRTUAL_ENV=/home/dev-container/.venv
RUN python3 -m venv $VIRTUAL_ENV
ENV PATH=$VIRTUAL_ENV/bin:$PATH
# uv sync / uv run がリポジトリ直下の .venv ではなく上の ~/.venv を使うようにする。
# uv のキャッシュ(~/.cache/uv)と ~/.venv は別 volume でハードリンクできないため copy にする
ENV UV_PROJECT_ENVIRONMENT=$VIRTUAL_ENV \
    UV_LINK_MODE=copy
