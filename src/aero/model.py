from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List

from airllm import AutoModel

from .config import ModelConfig


@dataclass
class ChatMessage:
    role: str
    content: str


class AirModel:
    def __init__(self, config: ModelConfig, hf_token: str | None = None) -> None:
        self.config = config
        self.model = AutoModel.from_pretrained(
            config.source,
            compression=config.compression or None,
            hf_token=hf_token,
        )
        self.tokenizer = self.model.tokenizer

    def generate(self, messages: Iterable[ChatMessage]) -> str:
        prompt = self._format_prompt(messages)
        inputs = self.tokenizer(
            [prompt],
            return_tensors="pt",
            return_attention_mask=False,
            truncation=True,
            max_length=4096,
            padding=False,
        )
        input_ids = inputs["input_ids"]
        model_device = getattr(self.model, "device", None)
        if model_device is not None:
            input_ids = input_ids.to(model_device)
        output = self.model.generate(
            input_ids,
            max_new_tokens=self.config.max_new_tokens,
            use_cache=True,
            return_dict_in_generate=True,
        )
        decoded = self.tokenizer.decode(output.sequences[0])
        cleaned = decoded.replace(prompt, "").strip()
        if "Assistant:" in cleaned:
            cleaned = cleaned.split("Assistant:")[-1].strip()
        if "User:" in cleaned:
            cleaned = cleaned.split("User:")[0].strip()
        if "System:" in cleaned:
            cleaned = cleaned.split("System:")[0].strip()
        return cleaned

    def _format_prompt(self, messages: Iterable[ChatMessage]) -> str:
        parts: List[str] = []
        for msg in messages:
            role = msg.role.capitalize()
            parts.append(f"{role}: {msg.content}")
        parts.append("Assistant:")
        return "\n".join(parts)
