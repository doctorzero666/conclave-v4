"""Async CLI Agent — 通过 asyncio subprocess 调用外部 CLI 工具（Claude Code / Codex CLI）。

安全策略（复用 V3）：
- 使用 shutil.which() 查找可执行文件，避免 PATH 注入
- 使用 list args（禁用 shell=True），避免命令注入
- 超时三段式清理：terminate → wait(2s) → kill
- stdout 10MB 上限，防止内存溢出
"""

from __future__ import annotations

import asyncio
import shutil
from typing import Optional

from conclave.message import ContentBlock, ErrorCode, ErrorInfo, Message

from .base import AgentCapabilities, BaseAgent, RespondRequest, StreamChunk

# stdout 最大读取字节数（10MB）
MAX_STDOUT_BYTES = 10 * 1024 * 1024

# 支持的 CLI 可执行文件及其默认参数模板
CLI_PRESETS: dict[str, list[str]] = {
    "claude": ["{prompt}"],
    "codex": ["exec", "{prompt}", "--skip-git-repo-check"],
}


class CLIAgent(BaseAgent):
    """通过 asyncio.create_subprocess_exec 调用外部 CLI 工具获取模型响应。

    安全策略：
    - 使用 shutil.which() 查找可执行文件，避免 PATH 注入
    - 使用 list args（禁用 shell=True），避免命令注入
    - 超时三段式清理：terminate → wait(2s) → kill
    - stdout 10MB 上限，防止内存溢出

    Usage:
        agent = CLIAgent(name="claude", model="claude-sonnet-4", executable="claude")
        response = await agent.respond(RespondRequest.from_text("What is AI?"))
    """

    def __init__(
        self,
        name: str,
        model: str,
        executable: str,
        args_template: Optional[list[str]] = None,
        timeout: int = 180,
    ) -> None:
        """Initialize the CLI agent.

        Args:
            name: Agent identifier, e.g., "claude" or "codex".
            model: Model identifier, e.g., "claude-sonnet-4".
            executable: Executable name (resolved via shutil.which).
            args_template: Argument template list; "{prompt}" is replaced.
                           None uses the preset for the executable.
            timeout: Default timeout in seconds.
        """
        super().__init__(name=name, model=model)
        self.timeout = timeout

        # Resolve executable path
        resolved = shutil.which(executable)
        if resolved is None:
            raise FileNotFoundError(
                f"'{executable}' not found in PATH.\n"
                f"To install:\n"
                f"  Claude Code: npm install -g @anthropic-ai/claude-code\n"
                f"  Codex CLI:   npm install -g @openai/codex"
            )
        self.executable_path: str = resolved

        # Argument template
        if args_template is not None:
            self.args_template = args_template
        elif executable in CLI_PRESETS:
            self.args_template = CLI_PRESETS[executable]
        else:
            self.args_template = ["{prompt}"]

    # ── capabilities ─────────────────────────────────────────────

    async def capabilities(self) -> AgentCapabilities:
        """CLI agent does not support streaming."""
        return AgentCapabilities(
            supports_streaming=False,
            supports_images=False,
            max_context_tokens=100000,
            models=[self.model],
        )

    # ── respond ──────────────────────────────────────────────────

    async def respond(self, request: RespondRequest) -> Message:
        """Call the external CLI tool and return the response as a Message.

        Args:
            request: RespondRequest with messages, system_prompt, timeout.

        Returns:
            A V4 Message with the CLI output as text content,
            or an error message on failure.
        """
        # Extract the last user prompt from messages
        prompt = self._extract_prompt(request.messages)
        system_prompt = request.system_prompt
        timeout = request.timeout or self.timeout

        try:
            # Build argument list (replace {prompt} placeholder)
            args = [arg.format(prompt=prompt) for arg in self.args_template]

            # Launch subprocess (list args, no shell)
            proc = await asyncio.create_subprocess_exec(
                self.executable_path,
                *args,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                start_new_session=True,
            )

            # Write system_prompt to stdin (if provided)
            if system_prompt and proc.stdin is not None:
                try:
                    proc.stdin.write((system_prompt + "\n").encode("utf-8"))
                    await proc.stdin.drain()
                except Exception:
                    pass

            # Close stdin
            if proc.stdin is not None:
                try:
                    proc.stdin.close()
                except Exception:
                    pass

            # Read stdout with timeout, byte limit
            stdout_lines: list[str] = []
            stderr_text = ""
            total_bytes = 0
            truncated = False
            timed_out = False

            try:
                # Read stdout line by line
                if proc.stdout is not None:
                    while True:
                        try:
                            line_bytes = await asyncio.wait_for(
                                proc.stdout.readline(), timeout=timeout
                            )
                        except asyncio.TimeoutError:
                            timed_out = True
                            break

                        if not line_bytes:
                            break

                        line = line_bytes.decode("utf-8", errors="replace")
                        stdout_lines.append(line)
                        total_bytes += len(line_bytes)

                        if total_bytes > MAX_STDOUT_BYTES:
                            truncated = True
                            break

                # Read stderr
                if proc.stderr is not None:
                    try:
                        stderr_bytes = await asyncio.wait_for(
                            proc.stderr.read(), timeout=5
                        )
                        stderr_text = stderr_bytes.decode("utf-8", errors="replace")
                    except asyncio.TimeoutError:
                        pass

            except Exception:
                pass

            # Wait for process or kill
            if timed_out or truncated:
                await self._kill_process(proc)
            else:
                try:
                    await asyncio.wait_for(proc.wait(), timeout=5)
                except asyncio.TimeoutError:
                    await self._kill_process(proc)

            text = "".join(stdout_lines).strip()

            # Build result
            if timed_out:
                return self._make_error(
                    ErrorCode.TIMEOUT,
                    f"CLI process timed out after {timeout}s",
                )
            if truncated:
                return self._make_error(
                    ErrorCode.CONTEXT_LENGTH_EXCEEDED,
                    f"Output truncated at {MAX_STDOUT_BYTES // (1024 * 1024)}MB",
                )
            if proc.returncode and proc.returncode != 0:
                error_detail = stderr_text.strip()[:500] if stderr_text else f"exit code {proc.returncode}"
                return self._make_error(
                    ErrorCode.PROVIDER_UNAVAILABLE,
                    f"CLI process failed: {error_detail}",
                )

            # Success
            return Message.text_message(
                text=text,
                role="agent",
                agent_id=self.name,
                model=self.model,
            )

        except FileNotFoundError as e:
            return self._make_error(ErrorCode.PROVIDER_UNAVAILABLE, str(e))
        except Exception as e:
            return self._make_error(ErrorCode.UNKNOWN, f"CLI invocation failed: {e}")

    # ── respond_stream ───────────────────────────────────────────

    async def respond_stream(self, request: RespondRequest) -> None:
        """CLI agent does not support true streaming; delegates to base.

        Yields:
            StreamChunk objects with the complete response.
        """
        async for chunk in super().respond_stream(request):
            yield chunk

    # ── helpers ──────────────────────────────────────────────────

    async def _kill_process(self, proc: asyncio.subprocess.Process) -> None:
        """Three-stage process cleanup: terminate → wait(2s) → kill."""
        try:
            proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), timeout=2)
            except asyncio.TimeoutError:
                proc.kill()
                await proc.wait()
        except Exception:
            try:
                proc.kill()
                await proc.wait()
            except Exception:
                pass

    def _extract_prompt(self, messages: list[Message]) -> str:
        """Extract the last user message text from conversation history."""
        for msg in reversed(messages):
            if msg.role == "user":
                return msg.text
        # Fallback: use the last message text
        if messages:
            return messages[-1].text
        return ""

    def _make_error(self, code: ErrorCode, message: str) -> Message:
        """Create an error message with proper agent metadata."""
        return Message.error_message(
            code=code,
            message=message,
            retryable=(code == ErrorCode.TIMEOUT),
            agent_id=self.name,
        )

    @staticmethod
    def detect(executable_name: str) -> bool:
        """Check if a CLI tool is installed and available in PATH.

        Args:
            executable_name: Executable name, e.g., "claude" or "codex".

        Returns:
            True if the executable is found in PATH.
        """
        return shutil.which(executable_name) is not None
