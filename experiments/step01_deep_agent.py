import os

from dotenv import load_dotenv
from deepagents import create_deep_agent
from langchain_ollama import ChatOllama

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

# Deep Agentの生成
agent = create_deep_agent(
    model=llm,
    system_prompt="あなたは優秀なAIアシスタントです。日本語で回答してください。",
)

# エージェントの実行
result = agent.invoke({
    "messages": [
        {
            "role": "user",
            "content": """
            以下の作業を順番に実行してください。

            1. /hello.txt というファイルを作成する
            2. ファイルに「Hello Deep Agents!」と書き込む
            3. ファイル一覧を取得する
            4. 作成したファイルを読み込む
            5. 作業結果を日本語で報告する

            必ずツールを使用してください。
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