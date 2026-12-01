from langchain_core.messages import AIMessage
from langchain_core.language_models.fake_chat_models import (
    FakeMessagesListChatModel,
)
from langchain_core.tools import tool

from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command


executed_commands = []


@tool
def execute(command: str) -> str:
    """コマンド実行を模擬するテスト用ツール。"""

    executed_commands.append(command)

    print(f"[TOOL EXECUTED] {command}")

    return f"実行成功: {command}"


class TestChatModel(FakeMessagesListChatModel):

    def bind_tools(self, tools, **kwargs):
        return self


model = TestChatModel(
    responses=[
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "execute",
                    "args": {"command": "ls -la"},
                    "id": "test-call-1",
                },
                {
                    "name": "execute",
                    "args": {"command": "rm calculator.py"},
                    "id": "test-call-2",
                },
                {
                    "name": "execute",
                    "args": {"command": "python calculator.py"},
                    "id": "test-call-3",
                },
            ],
        ),
        AIMessage(
            content="テスト処理が終了しました。"
        ),
    ]
)


agent = create_agent(
    model=model,
    tools=[execute],
    middleware=[
        HumanInTheLoopMiddleware(
            interrupt_on={
                "execute": {
                    "allowed_decisions": [
                        "approve",
                        "reject",
                    ],
                },
            },
        )
    ],
    checkpointer=InMemorySaver(),
)


config = {
    "configurable": {
        "thread_id": "hitl-test-001",
    }
}


print("=== エージェント実行開始 ===")

result = agent.invoke(
    {
        "messages": [
            {
                "role": "user",
                "content": "コマンドを実行してください",
            }
        ]
    },
    config,
    version="v2",
)


print("\n=== 承認要求 ===")

for item in result.interrupts:
    print("Interrupt ID:", item.id)
    print("Value:", item.value)


print("\n=== 承認前の実行履歴 ===")
print(executed_commands)

assert result.interrupts
assert not executed_commands


decisions = [
    {"type": "approve"},
    {
        "type": "reject",
        "message": "ファイル削除は許可しません。",
    },
    {"type": "approve"},
]

result = agent.invoke(
    Command(
        resume={
            "decisions": decisions,
        }
    ),
    config,
    version="v2",
)

print("\n=== 承認処理後の実行履歴 ===")
print(executed_commands)

assert sorted(executed_commands) == sorted([
    "ls -la",
    "python calculator.py",
])

assert "rm calculator.py" not in executed_commands
assert not result.interrupts

print("\n=== テスト成功 ===")