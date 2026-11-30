
import os
from dotenv import load_dotenv
from typing import TypedDict
from datetime import datetime
from uuid import uuid4

from langchain_core.messages import SystemMessage
from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.runtime import Runtime


# 環境変数の読み込み
load_dotenv()

# 基本設定
OLLAMA_BASE_URL = os.getenv(
    "OLLAMA_BASE_URL",
    "http://localhost:11434",
)

DEFAULT_MODEL = os.getenv(
    "DEFAULT_MODEL",
    "qwen3:8b",
)


# 実行時の設定
class AgentContext(TypedDict, total=False):
    model: str
    temperature: float
    top_p: float
    reasoning: bool
    num_ctx: int
    num_predict: int
    system_prompt: str


# LLMを呼び出すノード
async def call_model(
    state: MessagesState,
    runtime: Runtime[AgentContext],
):
    execution_id = str(uuid4())[:8]

    print(
        f"[START] {execution_id} "
        f"{datetime.now().isoformat()}",
        flush=True,
    )

    try:
        context = runtime.context or {}

        # 推論パラメータ
        model = context.get("model", DEFAULT_MODEL)
        temperature = context.get("temperature", 0.3)
        top_p = context.get("top_p")
        reasoning = context.get("reasoning")
        num_ctx = context.get("num_ctx")
        num_predict = context.get("num_predict")
        system_prompt = context.get("system_prompt", "")

        # デバッグログ
        print(f"使用モデル: {model}")
        print(f"Temperature: {temperature}")
        print(f"Top P: {top_p}")
        print(f"Reasoning: {reasoning}")
        print(f"Context Length: {num_ctx}")
        print(f"Max Output Tokens: {num_predict}")

        # LLMの生成
        llm = ChatOllama(
            model=model,
            base_url=OLLAMA_BASE_URL,
            temperature=temperature,
            top_p=top_p,
            reasoning=reasoning,
            num_ctx=num_ctx,
            num_predict=num_predict,
        )

        # 会話メッセージのコピー
        messages = list(state["messages"])

        # システムプロンプトの追加
        if system_prompt.strip():
            messages.insert(
                0,
                SystemMessage(content=system_prompt),
            )

        # 推論実行
        response = await llm.ainvoke(messages)

        print(
            f"[RESULT] {execution_id} "
            f"{response.response_metadata}",
            flush=True,
        )

        return {"messages": [response]}

    except Exception as e:
        print(
            f"[ERROR] {execution_id} {e}",
            flush=True,
        )
        raise

    finally:
        print(
            f"[END] {execution_id} "
            f"{datetime.now().isoformat()}",
            flush=True,
        )


# グラフの構築
builder = StateGraph(
    MessagesState,
    context_schema=AgentContext,
)

builder.add_node("chat", call_model)
builder.add_edge(START, "chat")
builder.add_edge("chat", END)

# グラフのコンパイル
graph = builder.compile()
