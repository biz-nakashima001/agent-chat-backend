import asyncio
import os
import subprocess

from pathlib import Path
from uuid import uuid4

from deepagents.backends import FilesystemBackend
from deepagents.backends.protocol import (
    SandboxBackendProtocol,
    ExecuteResponse,
)


class DockerSandboxBackend(
    FilesystemBackend,
    SandboxBackendProtocol,
):
    """Dockerを利用した隔離実行Backend。"""

    MAX_OUTPUT_BYTES = 100_000
    DOCKER_CONTEXT = "desktop-linux"

    def __init__(
        self,
        root_dir: str | Path,
        image: str = "python:3.14-slim",
        timeout: int = 60,
    ):
        self.workspace = Path(root_dir).resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)

        super().__init__(
            root_dir=self.workspace,
            virtual_mode=True,
        )

        self._id = str(uuid4())
        self.image = image
        self.timeout = timeout

    @property
    def id(self) -> str:
        return self._id

    def _docker_command(self, *args: str) -> list[str]:
        """Docker CLIの共通引数を生成する。"""

        return [
            "docker",
            "--context",
            self.DOCKER_CONTEXT,
            *args,
        ]

    def _build_create_command(
        self,
        command: str,
        container_name: str,
    ) -> list[str]:

        return self._docker_command(
            "create",
            "--name", container_name,
            "--label", "app=my-agent-sandbox",
            "--pull", "never",
            "--network", "none",
            "--memory", "512m",
            "--cpus", "1",
            "--pids-limit", "64",
            "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges",
            "--user", f"{os.getuid()}:{os.getgid()}",
            "--read-only",
            "--log-driver", "none",
            "--tmpfs", "/tmp:rw,noexec,nosuid,size=64m",
            "--mount",
            f"type=bind,source={self.workspace},target=/workspace",
            "--workdir", "/workspace",
            self.image,
            "/bin/sh", "-c", command,
        )

    def execute(
        self,
        command: str,
        *,
        timeout: int | None = None,
    ) -> ExecuteResponse:

        try:
            asyncio.get_running_loop()

        except RuntimeError:
            return asyncio.run(
                self.aexecute(
                    command,
                    timeout=timeout,
                )
            )

        raise RuntimeError(
            "非同期環境ではaexecute()を使用してください"
        )

    async def aexecute(
        self,
        command: str,
        *,
        timeout: int | None = None,
    ) -> ExecuteResponse:

        effective_timeout = (
            self.timeout if timeout is None else timeout
        )

        if not 0 < effective_timeout <= 120:
            raise ValueError(
                "timeoutは1〜120秒で指定してください"
            )

        container_name = f"my-agent-{uuid4().hex}"

        create_task = None
        start_task = None
        process = None

        try:
            # コンテナ生成
            create_task = asyncio.create_task(
                asyncio.to_thread(
                    self._create_container,
                    command,
                    container_name,
                )
            )

            # キャンセル時も生成処理の完了を待てるようにする
            await asyncio.shield(create_task)

            # コンテナ実行
            start_task = asyncio.create_task(
                asyncio.create_subprocess_exec(
                    *self._docker_command(
                        "start", "-a", container_name
                    ),
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.STDOUT,
                )
            )

            process = await asyncio.shield(start_task)

            async with asyncio.timeout(effective_timeout):

                output, truncated = await self._read_output(
                    process.stdout
                )

                exit_code = await process.wait()

            return ExecuteResponse(
                output=output.decode(
                    "utf-8", errors="replace"
                ),
                exit_code=exit_code,
                truncated=truncated,
            )

        except TimeoutError:
            return ExecuteResponse(
                output=(
                    f"実行時間が{effective_timeout}秒を"
                    "超えました。"
                ),
                exit_code=124,
                truncated=False,
            )

        except asyncio.CancelledError:
            print(f"実行キャンセル: {container_name}")
            raise

        finally:
            # 生成途中でキャンセルされた場合も完了を待つ
            if create_task is not None:
                try:
                    await asyncio.shield(create_task)
                except Exception:
                    pass

            # 起動途中でキャンセルされた場合
            if start_task is not None and process is None:
                try:
                    process = await asyncio.shield(start_task)
                except Exception:
                    pass

            # Docker CLIプロセスの停止
            if process is not None:
                if process.returncode is None:
                    try:
                        process.kill()
                    except ProcessLookupError:
                        pass

                # 残りの出力を破棄しながら回収する
                if process.stdout is not None:
                    await self._read_output(process.stdout)

                await process.wait()

            # コンテナの削除
            await asyncio.to_thread(
                self._cleanup_container,
                container_name,
            )

    def _create_container(
        self,
        command: str,
        container_name: str,
    ) -> None:

        result = subprocess.run(
            self._build_create_command(
                command,
                container_name,
            ),
            capture_output=True,
            text=True,
            timeout=15,
            shell=False,
        )

        if result.returncode != 0:
            raise RuntimeError(
                f"コンテナ生成失敗: {result.stderr}"
            )

    def _cleanup_container(
        self,
        container_name: str,
    ) -> None:

        subprocess.run(
            self._docker_command(
                "rm", "-f", container_name
            ),
            capture_output=True,
            text=True,
            timeout=10,
            shell=False,
        )

        # コンテナが残っていないことを確認
        result = subprocess.run(
            self._docker_command(
                "ps", "-a",
                "--filter", f"name=^/{container_name}$",
                "--format", "{{.Names}}",
            ),
            capture_output=True,
            text=True,
            timeout=10,
            shell=False,
        )

        if result.returncode != 0:
            raise RuntimeError(
                f"コンテナ残存確認失敗: {result.stderr}"
            )

        if result.stdout.strip():
            raise RuntimeError(
                f"コンテナ削除失敗: {container_name}"
            )

    async def _read_output(
        self,
        stream: asyncio.StreamReader,
    ) -> tuple[bytes, bool]:

        output = bytearray()
        truncated = False

        while True:
            chunk = await stream.read(4096)

            if not chunk:
                break

            remaining = (
                self.MAX_OUTPUT_BYTES - len(output)
            )

            if len(chunk) > remaining:
                truncated = True

            if remaining > 0:
                output.extend(chunk[:remaining])

        return bytes(output), truncated