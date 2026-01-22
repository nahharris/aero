from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable

from rich.console import RenderableType
from rich.rule import Rule
from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Container, VerticalScroll
from textual.widgets import Footer, Header, Input, Static

from .commands import COMMANDS, complete_commands
from .config import (
    AppConfig,
    ModelConfig,
    config_dir,
    ensure_config,
    save_active_model,
)
from .logging_utils import setup_logging
from .model import AirModel, ChatMessage

CONFIG_NAME = "aero.toml"


class ChatMessageView(Static):
    def __init__(self, content: str, style: str | None = None) -> None:
        super().__init__()
        self.content = content
        self.style = style

    def render(self) -> RenderableType:
        return Text(self.content, style=self.style)


class SpeakerDivider(Static):
    def __init__(self, label: str, style: str) -> None:
        super().__init__()
        self.label = label
        self.style = style

    def render(self) -> RenderableType:
        return Rule(title=self.label, style=self.style, characters="─")


class CommandInput(Input):
    def key_tab(self) -> None:
        self.app.action_complete_command()
        self.focus()


class Aero(App):
    CSS = """
    Screen {
        layout: vertical;
    }

    #messages {
        height: 1fr;
        padding: 1 2;
    }

    #composer {
        height: auto;
        padding: 1 2;
        border-top: solid $accent;
    }

    #input {
        height: auto;
    }
    """

    BINDINGS = [
        Binding("ctrl+c", "request_quit", show=False),
        Binding("shift+enter", "insert_newline", show=False),
    ]

    def __init__(self) -> None:
        super().__init__()
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        os.environ.setdefault("HF_HUB_ENABLE_HF_XET", "1")
        os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
        self.config_path = config_dir() / CONFIG_NAME
        self.logger = setup_logging(self.config_path.parent)
        self.config = self._load_config()
        self.messages: list[ChatMessage] = []
        self.model_config: ModelConfig | None = self._select_active_model()
        self.hf_token = self._resolve_hf_token()
        self.model: AirModel | None = None
        self.last_speaker: str | None = None
        self.cuda_checked = False

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        with Container():
            yield VerticalScroll(id="messages")
        with Container(id="composer"):
            yield CommandInput(id="input", placeholder="Type a message or /help")
        yield Footer()

    def on_mount(self) -> None:
        self.query_one("#input", Input).focus()
        self._system_notice("Welcome to Aero. Type /help for commands.")
        if self.model_config:
            self._system_notice(f"Active model: {self.model_config.name}", level="info")
        else:
            self._system_notice(
                "No active model. Use /model <name> to select.", level="warning"
            )

    async def on_input_submitted(self, event: Input.Submitted) -> None:
        text = event.value.rstrip()
        event.input.value = ""
        if not text:
            return
        if text.startswith("/"):
            await self._handle_command(text)
            return
        await self._handle_user_message(text)

    def action_complete_command(self) -> None:
        input_widget = self.query_one("#input", Input)
        options = list(complete_commands(input_widget.value))
        if not options:
            return
        input_widget.value = options[0]
        input_widget.cursor_position = len(input_widget.value)

    def action_insert_newline(self) -> None:
        input_widget = self.query_one("#input", Input)
        input_widget.insert_text_at_cursor("\n")

    def action_request_quit(self) -> None:
        self.exit()

    async def _handle_command(self, text: str) -> None:
        parts = text.split()
        command = parts[0].lower()
        args = parts[1:]

        if command == "/help":
            self._render_help()
        elif command in ("/quit", "/exit"):
            self.exit()
        elif command == "/models":
            self._render_models()
        elif command == "/model":
            await self._select_model(args)
        elif command == "/clear":
            await self._clear_view()
        elif command == "/reset":
            await self._reset_session()
        else:
            self._system_notice(f"Unknown command: {command}", level="warning")

    async def _handle_user_message(self, text: str) -> None:
        self._append_message("user", text)
        if not self.model_config:
            self._system_notice(
                "Select a model with /model before chatting.", level="warning"
            )
            return
        if not self.hf_token:
            self._system_notice(
                "Tip: set AERO_HF_TOKEN or hf_token in the config for gated models.",
                level="warning",
            )
        if not self.model:
            self._system_notice(
                f"Downloading and loading {self.model_config.name}. This may take a while..."
            )
            try:
                self.model = AirModel(self.model_config, self.hf_token)
            except Exception as exc:
                self._handle_model_error("Model load failed", exc)
                return
            if not self.cuda_checked:
                self._maybe_warn_cuda()
                self.cuda_checked = True
            self._system_notice("Model loaded. Generating response...")
        else:
            self._system_notice("Generating response...")
        try:
            reply = self.model.generate(self.messages)
        except Exception as exc:
            self._handle_model_error("Generation failed", exc)
            return
        reply_text = reply.split("Assistant:")[-1].strip()
        self._append_message("assistant", reply_text)

    def _append_message(self, role: str, content: str) -> None:
        self.messages.append(ChatMessage(role=role, content=content))
        label, label_style, message_style = self._speaker_styles(role)
        if role != self.last_speaker:
            divider = SpeakerDivider(label=f" {label} ", style=label_style)
            self.query_one("#messages", VerticalScroll).mount(divider)
            self.last_speaker = role
        elif self.query_one("#messages", VerticalScroll).children:
            spacer = ChatMessageView("", style=None)
            self.query_one("#messages", VerticalScroll).mount(spacer)
        message_view = ChatMessageView(content, style=message_style)
        self.query_one("#messages", VerticalScroll).mount(message_view)
        self.query_one("#messages", VerticalScroll).scroll_end(animate=False)

    def _system_notice(self, message: str, level: str = "info") -> None:
        if level == "error":
            self.logger.error("notice: %s", message)
        elif level == "warning":
            self.logger.warning("notice: %s", message)
        else:
            self.logger.info("notice: %s", message)
        role = "system"
        label, label_style, message_style = self._speaker_styles(role, level)
        if role != self.last_speaker:
            divider = SpeakerDivider(label=f" {label} ", style=label_style)
            self.query_one("#messages", VerticalScroll).mount(divider)
            self.last_speaker = role
        message_view = ChatMessageView(message, style=message_style)
        self.query_one("#messages", VerticalScroll).mount(message_view)
        self.query_one("#messages", VerticalScroll).scroll_end(animate=False)

    def _handle_model_error(self, prefix: str, exc: Exception) -> None:
        self.logger.exception("%s: %s", prefix, exc)
        message = str(exc)
        lowered = message.lower()
        if "gated" in lowered or "403" in message:
            if self.hf_token:
                self._system_notice(
                    f"{prefix}: access denied for this model. "
                    "Your token is set, but Hugging Face access is required. "
                    "Request access to the model repo and try again.",
                    level="error",
                )
            else:
                self._system_notice(
                    f"{prefix}: access denied for this model. "
                    "Set AERO_HF_TOKEN or update hf_token in the config, then retry.",
                    level="warning",
                )
            return
        if "cuda" in lowered and "not compiled" in lowered:
            self._system_notice(
                f"{prefix}: CUDA is unavailable in this PyTorch build. "
                "Install a CUDA-enabled torch build or switch to a CPU model.",
                level="error",
            )
            return
        if "_is_stateful" in lowered:
            self._system_notice(
                f"{prefix}: dependency mismatch detected between AirLLM and Transformers. "
                "Try reinstalling with the pinned versions from pyproject.toml.",
                level="error",
            )
            return
        self._system_notice(f"{prefix}: {exc}", level="error")

    def _render_help(self) -> None:
        lines = [f"{cmd.name} - {cmd.description}" for cmd in COMMANDS]
        self._system_notice("\n".join(lines))

    def _render_models(self) -> None:
        if not self.config.models:
            self._system_notice(
                "No models configured. Update aero.toml.", level="warning"
            )
            return

        lines = [f"{model.name} -> {model.source}" for model in self.config.models]
        self._system_notice("\n".join(lines))

    async def _select_model(self, args: Iterable[str]) -> None:
        args_list = list(args)
        if not args_list:
            self._system_notice("Usage: /model <name>", level="warning")
            return
        name = args_list[0]
        for model in self.config.models:
            if model.name == name:
                self.model_config = model
                self.model = None
                save_active_model(self.config_path, name)
                self._system_notice(f"Active model set to {name}.")
                return
        self._system_notice(f"Model not found: {name}", level="warning")

    async def _clear_view(self) -> None:
        self.query_one("#messages", VerticalScroll).remove_children()

    async def _reset_session(self) -> None:
        self.messages.clear()
        self.last_speaker = None
        await self._clear_view()
        self._system_notice("Chat history cleared.", level="warning")

    def _load_config(self) -> AppConfig:
        return ensure_config(self.config_path)

    def _resolve_hf_token(self) -> str | None:
        env_token = os.getenv("AERO_HF_TOKEN")
        if env_token:
            return env_token
        if self.config.hf_token:
            return self.config.hf_token
        return None

    def _speaker_styles(self, role: str, level: str = "info") -> tuple[str, str, str]:
        if role == "user":
            return "You", "bold cyan", "white"
        if role == "system":
            if level == "error":
                return "System", "bold red", "red"
            if level == "warning":
                return "System", "bold yellow", "yellow"
            return "System", "bold magenta", "magenta"
        return "Assistant", "bold green", "white"

    def _maybe_warn_cuda(self) -> None:
        try:
            import torch
        except Exception:
            self._system_notice(
                "PyTorch is not installed; GPU acceleration is unavailable.",
                level="warning",
            )
            return
        if torch.cuda.is_available():
            return
        self._system_notice(
            "CUDA is not available. Install a CUDA-enabled torch build to use GPU acceleration.",
            level="warning",
        )

    def _select_active_model(self) -> ModelConfig | None:
        if not self.config.active_model:
            return None
        for model in self.config.models:
            if model.name == self.config.active_model:
                return model
        return None


def run() -> None:
    app = Aero()
    app.run()
