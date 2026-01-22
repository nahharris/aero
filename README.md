# Aero

Aero is a chat-only terminal UI for running AirLLM models. It focuses on simple, predictable chat interactions with slash commands for everything outside of message sending.

## Features

- Chat-only experience (no agents or tools)
- Multiline input with `Shift+Enter`
- Slash commands with tab autocomplete
- Configurable models via `aero.toml`
- Optional Hugging Face token support

## Requirements

- Python 3.10–3.12 (CUDA wheels are unavailable for 3.13)
- A model compatible with AirLLM

## Install

```bash
uv sync
```

Dependencies are pinned to match `airllm` upstream requirements and the issue workaround.

## Run

```bash
uv run aero
```

## Configuration

Aero stores settings in `~/.config/aero/aero.toml` (Windows: `%APPDATA%\aero\aero.toml`).

Edit the file to update models or tokens:

```toml
active_model = "llama2-7b"
hf_token = ""

[[models]]
name = "llama2-7b"
source = "meta-llama/Llama-2-7b-hf"
max_new_tokens = 256
compression = ""
```

`hf_token` is optional. The `AERO_HF_TOKEN` environment variable takes priority if set.

## Commands

- `/help` show available commands
- `/quit` exit the app
- `/models` list configured models
- `/model <name>` select an active model
- `/clear` clear the chat transcript
- `/reset` reset conversation history

## Notes

- Models are downloaded and loaded on first use.
- This project pins CUDA 12.1 PyTorch wheels via the PyTorch index.
- Logs are written to `~/.config/aero/aero.log` (Windows: `%APPDATA%\aero\aero.log`).
- If a gated model fails to load, provide a Hugging Face token with `AERO_HF_TOKEN` or `hf_token` in `aero.toml`.
