import asyncio
import os

from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from dotenv import load_dotenv

from deepagents import create_deep_agent
from langchain_ollama import ChatOllama

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from backends.docker_sandbox import DockerSandboxBackend


load_dotenv()


async def main():

    llm = ChatOllama(
        model=os.getenv("DEFAULT_MODEL", "qwen3:8b"),
        base_url=os.getenv(
            "OLLAMA_BASE_URL",
            "http://localhost:11434",
        ),
        temperature=0.3,
        reasoning=True,
        num_ctx=16384,
    )

    # 統合テスト専用の一時作業領域
    with TemporaryDirectory(prefix="agent-test-") as tmp:

        workspace = Path(tmp)

        backend = DockerSandboxBackend(
            root_dir=workspace,
        )

        agent = create_deep_agent(
            model=llm,
            backend=backend,
            checkpointer=InMemorySaver(),
            interrupt_on={
                name: {
                    "allowed_decisions": [
                        "approve",
                        "reject",
                    ],
                }
                for name in [
                    "execute",
                    "write_file",
                    "edit_file",
                    "task",
                ]
            },
            system_prompt=(
                "あなたは優秀なAIアシスタントです。"
                "日本語で回答してください。"
                "ユーザーが拒否した操作を再要求しないでください。"
                "今回のテストではexecuteツールだけを使用してください。"
            ),
        )

        config = {
            "configurable": {
                "thread_id": str(uuid4()),
            },
            "recursion_limit": 30,
        }

        print("Workspace:", workspace)
        print("\n=== エージェント実行開始 ===")

        result = await agent.ainvoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "executeツールを使用して、"
                            "python --version を実行してください。"
                            "実行結果を日本語で報告してください。"
                        ),
                    }
                ]
            },
            config,
            version="v2",
        )

        while result.interrupts:

            answers = {}

            for item in result.interrupts:

                print("\n=== 承認要求 ===")
                print("Interrupt ID:", item.id)

                decisions = []

                for action in item.value["action_requests"]:

                    name = action["name"]
                    args = action["args"]

                    print("Tool:", name)
                    print("Args:", args)

                    # 今回は安全な固定コマンドだけを許可
                    allowed = (
                        name == "execute"
                        and args.get("command") == "python --version"
                    )

                    if allowed:
                        answer = input(
                            "実行を承認しますか？ [y/N]: "
                        )
                    else:
                        print("テスト対象外の操作を拒否します")
                        answer = "n"

                    if answer.strip().lower() == "y":
                        decisions.append({
                            "type": "approve",
                        })
                    else:
                        decisions.append({
                            "type": "reject",
                            "message": "実行を拒否しました。",
                        })

                answers[item.id] = {
                    "decisions": decisions,
                }

            result = await agent.ainvoke(
                Command(resume=answers),
                config,
                version="v2",
            )

        print("\n=== 実行結果 ===")

        for message in result.value["messages"]:
            message.pretty_print()

        print("\n=== テスト終了 ===")


if __name__ == "__main__":
    asyncio.run(main())