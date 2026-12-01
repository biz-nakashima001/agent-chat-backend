import os

from dotenv import load_dotenv
from deepagents import create_deep_agent
from langchain_ollama import ChatOllama
from pathlib import Path
from deepagents.backends import FilesystemBackend

load_dotenv()

# Ollama接続設定
llm = ChatOllama(
    model=os.getenv("DEFAULT_MODEL", "qwen3:8b"),
    base_url=os.getenv(
        "OLLAMA_BASE_URL",
        "http://localhost:11434",
    ),
    temperature=0.3,
    reasoning=True,  # FalseからTrueに変更
    num_ctx=16384,
)

# AI専用の作業ディレクトリ
workspace = Path(__file__).resolve().parent.parent / "workspace"

workspace.mkdir(parents=True, exist_ok=True)

# 実ファイルシステムのバックエンド
backend = FilesystemBackend(
    root_dir=workspace,
    virtual_mode=True,
    max_file_size_mb=10,
)

print(f"Workspace: {workspace}")

# Deep Agentの生成
agent = create_deep_agent(
    model=llm,
    backend=backend,
    system_prompt=(
        "あなたは優秀なAIアシスタントです。"
        "日本語で回答してください。"
        "依存関係のあるツール操作は順番に実行し、"
        "前の操作の成功を確認してから次に進んでください。"
    ),
)

# エージェントの実行
result = agent.invoke({
    "messages": [
        {
            "role": "user",
            "content": """
            以下の作業を実行してください。

            1. /calculator.py を作成する
                加算、減算、乗算、除算の関数を実装する。
                ゼロ除算も考慮すること。

            2. /README.md を作成する
                calculator.py の使い方を日本語で記載する。

            3. glob ツールでPythonファイルを検索する。

            4. grep ツールで関数の定義を検索する。

            5. 作業結果を日本語で報告する。

                依存関係のある操作は、前のツールの
                実行結果を確認してから実行してください。
            """,
        }
    ]
})

# 実行結果の表示
for message in result["messages"]:
    message.pretty_print()

print(result.keys())
print(result.get("files"))

for message in result["messages"]:
    if message.type == "ai":
        print("Content:", repr(message.content))
        print("Tool Calls:", message.tool_calls)
        print("Metadata:", message.response_metadata)
        print("Reasoning:", message.additional_kwargs.get("reasoning_content"))
        print("Invalid Tool Calls:", message.invalid_tool_calls)