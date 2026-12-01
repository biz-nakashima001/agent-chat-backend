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
                    "args": {
                        "command": "echo Hello HITL",
                    },
                    "id": "test-call-1",
                }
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


answer = input("\n実行を承認しますか？ [y/N]: ")


if answer.lower() == "y":
    decision = {
        "type": "approve",
    }
else:
    decision = {
        "type": "reject",
        "message": "ユーザーが実行を拒否しました。",
    }


result = agent.invoke(
    Command(
        resume={
            "decisions": [decision],
        }
    ),
    config,
    version="v2",
)


print("\n=== 承認処理後の実行履歴 ===")
print(executed_commands)

if answer.lower() == "y":
    assert executed_commands == ["echo Hello HITL"]
else:
    assert not executed_commands

print("\n=== テスト成功 ===")