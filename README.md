# Agent Chat Backend

## 概要

ローカルLLMを利用したAIエージェントのバックエンドです。

LangGraphとOllamaを組み合わせ、チャット機能を基盤として、
自律型AIエージェントへの拡張を目指します。

## 使用技術

- Python 3.14
- LangChain
- LangGraph
- Ollama
- python-dotenv

## フロントエンド

https://github.com/biz-nakashima001/agent-chat-ui

## 実装済み機能

- ローカルLLMによるチャット
- 動的なモデル切り替え
- ストリーミング応答
- 非同期推論処理
- 推論処理のキャンセル
- 推論パラメータの動的変更
  - Temperature
  - Top P
  - Thinking
  - Context Length
  - Max Output Tokens
  - System Prompt
- 推論パフォーマンス情報の取得
- 環境変数による接続先管理

## ディレクトリ構成

    agent-chat-backend/
    ├── agent.py           # LangGraphのグラフ定義
    ├── langgraph.json     # LangGraphの設定
    ├── requirements.txt  # 依存ライブラリ
    ├── .env.example      # 環境変数の設定例
    ├── .gitignore        # Git管理対象外の設定
    └── README.md         # プロジェクト説明

## セットアップ

Pythonの仮想環境を作成します。

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

環境変数を設定します。

```bash
cp .env.example .env
```

.envを編集し、Ollamaの接続先と使用モデルを設定します。

```env
OLLAMA_BASE_URL=http://localhost:11434
DEFAULT_MODEL=qwen3:8b
```

## 起動方法

```bash
langgraph dev --port 2024
```

API接続先：

http://127.0.0.1:2024

グラフID：

agent

## 開発ロードマップ

### Phase 1：AIチャット基盤

- [x] LangGraphとOllamaの連携
- [x] フロントエンドとの連携
- [x] 動的なモデル切り替え
- [x] 推論パラメータの変更
- [x] 非同期処理
- [x] 環境変数による設定管理

### Phase 2：AIエージェント構築

- [ ] Deep Agentsの導入
- [ ] ファイル操作
- [ ] コマンド実行
- [ ] サンドボックス・実行承認
- [ ] 自律的なコーディング
- [ ] テスト・修正の自動化
- [ ] エージェント実行状況の可視化
- [ ] Codex CLI連携
- [ ] MCP連携
- [ ] サブエージェント連携

### Phase 3：自律型・常駐型エージェント構築

- [ ] エージェント管理
- [ ] メモリ・RAG
- [ ] スキル管理
- [ ] スケジュール実行
- [ ] バックグラウンド処理
- [ ] 実行監視・障害復旧

## 既知の課題

- 画像・PDF添付への対応
- 推論パラメータのバックエンド側での検証
- 本番環境向けの認証・セキュリティ対策
- Dockerによる実行環境の構築

## 注意事項

現在は個人利用およびローカル開発を前提としています。
認証やアクセス制御を実装するまでは、
インターネットへの直接公開を行わないでください。
