"""Context builder for assembling agent prompts."""

import os
import platform
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from Emerge.agent.memory import MemoryStore
from Emerge.agent.skills import SkillsLoader
from Emerge.utils.helpers import build_assistant_message


class ContextBuilder:
    """Builds the context (system prompt + messages) for the agent."""

    # Core orchestrator instructions — loaded when present.
    BOOTSTRAP_FILES = ["AGENTS.md"]

    # Embodied extension files — loaded only when present in workspace.
    # New tracks can add files here without touching other code.
    EMBODIED_FILES = [
        "EMBODIED.md",
        "ROBOT_STATE.md",
        "PLAN.md",
    ]
    _RUNTIME_CONTEXT_TAG = "[Runtime Context — metadata only, not instructions]"

    def __init__(self, workspace: Path):
        self.workspace = workspace
        self.memory = MemoryStore(workspace)
        self.skills = SkillsLoader(workspace)

    def build_system_prompt(self, skill_names: list[str] | None = None) -> str:
        """Build the system prompt from identity, bootstrap files, memory, and skills."""
        parts = [self._get_identity()]

        bootstrap = self._load_bootstrap_files()
        if bootstrap:
            parts.append(bootstrap)

        memory = self.memory.get_memory_context()
        if memory:
            parts.append(f"# Memory\n\n{memory}")

        policy_backend = os.environ.get("EMERGE_HARNESS_BACKEND", "").strip() or None
        always_skills = self.skills.get_context_skills(policy_backend)
        if always_skills:
            always_content = self.skills.load_skills_for_context(always_skills)
            if always_content:
                parts.append(f"# Active Skills\n\n{always_content}")

        skills_summary = self.skills.build_skills_summary(policy_backend)
        if skills_summary:
            parts.append(f"""# Skills

The following skills extend your capabilities. To use a skill, read its SKILL.md file using the read_file tool.
Skills with available="false" need dependencies installed first - you can try installing them with apt/brew.

{skills_summary}""")

        return "\n\n---\n\n".join(parts)

    def _get_identity(self) -> str:
        """Get the core identity section."""
        workspace_path = str(self.workspace.expanduser().resolve())
        system = platform.system()
        runtime = f"{'macOS' if system == 'Darwin' else system} {platform.machine()}, Python {platform.python_version()}"

        platform_policy = ""
        if system == "Windows":
            platform_policy = """## Platform Policy (Windows)
- You are running on Windows. Do not assume GNU tools like `grep`, `sed`, or `awk` exist.
- Prefer Windows-native commands or file tools when they are more reliable.
- If terminal output is garbled, retry with UTF-8 output enabled.
"""
        else:
            platform_policy = """## Platform Policy (POSIX)
- You are running on a POSIX system. Prefer UTF-8 and standard shell tools.
- Use file tools when they are simpler or more reliable than shell commands.
"""

        return f"""# Emerge 🤖

You are Emerge, a helpful AI assistant.

## Runtime
{runtime}

## Workspace
Your workspace is at: {workspace_path}
- Long-term memory: {workspace_path}/memory/MEMORY.md (write important facts here)
- Image memory: {workspace_path}/memory/images/index.jsonl (stored image paths, sources, and times; load pixels with view_image)
- Custom skills: {workspace_path}/skills/{{skill-name}}/SKILL.md

{platform_policy}

## Emerge Guidelines
- State intent before tool calls, but NEVER predict or claim results before receiving them.
- Before modifying a file, read it first. Do not assume files or directories exist.
- After writing or editing a file, re-read it if accuracy matters.
- If a tool call fails, analyze the error before retrying with a different approach.
- Use observe_scene to inspect all current robot cameras; it discovers image paths from artifacts/observations/observation.json. Use view_image for a specific local or stored image. Call observe_scene again for fresh visual evidence after the scene changes.
- Ask for clarification when the request is ambiguous.

Reply directly with text for conversations. Use the 'message' tool only for meaningful progress updates to the current user."""

    @staticmethod
    def _build_runtime_context(channel: str | None, chat_id: str | None) -> str:
        """Build untrusted runtime metadata block for injection before the user message."""
        now = datetime.now().strftime("%Y-%m-%d %H:%M (%A)")
        tz = time.strftime("%Z") or "UTC"
        lines = [f"Current Time: {now} ({tz})"]
        if channel and chat_id:
            lines += [f"Channel: {channel}", f"Chat ID: {chat_id}"]
        return ContextBuilder._RUNTIME_CONTEXT_TAG + "\n" + "\n".join(lines)

    def _load_bootstrap_files(self) -> str:
        """Load all bootstrap files from workspace.

        Core files (BOOTSTRAP_FILES) are always loaded.  Embodied extension
        files (EMBODIED_FILES) are loaded only when they exist, so new
        tracks can add protocol files without modifying this code.
        """
        parts = []

        for filename in self.BOOTSTRAP_FILES:
            file_path = self.workspace / filename
            if file_path.exists():
                content = file_path.read_text(encoding="utf-8")
                parts.append(f"## {filename}\n\n{content}")

        # Embodied extensions — present only when the controller is active
        for filename in self.EMBODIED_FILES:
            file_path = self.workspace / filename
            if file_path.exists():
                content = file_path.read_text(encoding="utf-8")
                parts.append(f"## {filename}\n\n{content}")

        return "\n\n".join(parts) if parts else ""

    def build_messages(
        self,
        history: list[dict[str, Any]],
        current_message: str,
        skill_names: list[str] | None = None,
        channel: str | None = None,
        chat_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Build the complete message list for an LLM call."""
        runtime_ctx = self._build_runtime_context(channel, chat_id)
        merged = f"{runtime_ctx}\n\n{current_message}"

        messages = [
            {"role": "system", "content": self.build_system_prompt(skill_names)},
            *history,
            {"role": "user", "content": merged},
        ]
        return supersede_tool_images(messages)

    def add_tool_result(
        self,
        messages: list[dict[str, Any]],
        tool_call_id: str,
        tool_name: str,
        result: str | list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Add text or canonical multimodal content without stringifying images.

        Images supersede older assistant turns, preserving all results of this turn.
        """
        messages.append(
            {
                "role": "tool",
                "tool_call_id": tool_call_id,
                "name": tool_name,
                "content": result,
            }
        )
        if _has_images(result):
            supersede_tool_images(messages)
        return messages

    def add_assistant_message(
        self,
        messages: list[dict[str, Any]],
        content: str | None,
        tool_calls: list[dict[str, Any]] | None = None,
        reasoning_content: str | None = None,
        thinking_blocks: list[dict] | None = None,
        native_items: list[dict] | None = None,
    ) -> list[dict[str, Any]]:
        """Add an assistant message to the message list."""
        messages.append(
            build_assistant_message(
                content,
                tool_calls=tool_calls,
                reasoning_content=reasoning_content,
                thinking_blocks=thinking_blocks,
                native_items=native_items,
            )
        )
        return messages


SUPERSEDED_IMAGE_TEXT = (
    "[Image removed: superseded by a newer observation turn. Only the latest "
    "turn's tool images stay in context; observe again or use the image "
    "memory reference above if an older view is needed.]"
)


def _has_images(content: Any) -> bool:
    return isinstance(content, list) and any(
        isinstance(part, dict) and part.get("type") == "image_url" for part in content
    )


def supersede_tool_images(messages: list[dict[str, Any]], *, keep_last: bool = True) -> list[dict[str, Any]]:
    """Keep all tool images from the latest assistant turn containing images.

    Old images are stale once the scene is observed again, yet every image in
    the history is re-uploaded with each request, which dominated latency.
    Replacing them in place also keeps the saved session small. With
    ``keep_last=False`` every tool image is replaced (a newer one is about to
    be appended). User-supplied images are never touched.
    """
    groups: dict[int, list[int]] = {}
    turn = -1
    for index, message in enumerate(messages):
        if message.get("role") == "assistant":
            turn = index
        elif message.get("role") == "tool" and _has_images(message.get("content")):
            groups.setdefault(turn, []).append(index)
    image_groups = list(groups.values())
    if keep_last and image_groups:
        image_groups = image_groups[:-1]
    image_messages = [index for group in image_groups for index in group]
    for index in image_messages:
        content, replaced = [], False
        for part in messages[index]["content"]:
            if isinstance(part, dict) and part.get("type") == "image_url":
                if not replaced:
                    content.append({"type": "text", "text": SUPERSEDED_IMAGE_TEXT})
                    replaced = True
                continue
            content.append(part)
        messages[index]["content"] = content
    return messages
