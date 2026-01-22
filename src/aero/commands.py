from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class CommandSpec:
    name: str
    description: str


COMMANDS: tuple[CommandSpec, ...] = (
    CommandSpec("/help", "Show available commands"),
    CommandSpec("/quit", "Exit the application"),
    CommandSpec("/models", "List configured models"),
    CommandSpec("/model", "Select active model"),
    CommandSpec("/clear", "Clear the chat transcript"),
    CommandSpec("/reset", "Reset conversation history"),
)


def complete_commands(value: str) -> Iterable[str]:
    if not value.startswith("/"):
        return []
    lowered = value.strip().lower()
    return [command.name for command in COMMANDS if command.name.startswith(lowered)]
