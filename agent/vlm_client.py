"""The swappable model boundary.

Everything model-specific hides behind :class:`VLMClient`. The planner
builds a prompt and (optionally) an annotated screenshot, hands them to a
``VLMClient``, and gets back raw text. Swapping Qwen2.5-VL for GLM-4V or a
self-hosted UI-TARS is a matter of writing one adapter -- the orchestrator
never changes.

We deliberately do NOT hard-wire Anthropic/OpenAI endpoints: the default
network-accessible adapter speaks the OpenAI-compatible chat schema that
DashScope (Qwen) and Zhipu (GLM) both expose.
"""

from __future__ import annotations

import abc
import base64
import os
from typing import List, Optional


class VLMClient(abc.ABC):
    """Turn (system prompt, user prompt, optional image) into text."""

    @abc.abstractmethod
    def complete(
        self, system: str, user: str, image_path: Optional[str] = None
    ) -> str:
        raise NotImplementedError


class EchoVLMClient(VLMClient):
    """Offline test double: returns whatever script it was primed with.

    Prime it with a list of raw model responses (usually JSON strings); each
    ``complete`` call pops the next one. When exhausted it emits a ``done``
    action so loops terminate instead of hanging.
    """

    def __init__(self, responses: Optional[List[str]] = None) -> None:
        self._responses = list(responses or [])
        self.calls: List[dict] = []

    def complete(self, system: str, user: str, image_path: Optional[str] = None) -> str:
        self.calls.append({"system": system, "user": user, "image_path": image_path})
        if self._responses:
            return self._responses.pop(0)
        return '{"action": "done", "thought": "no scripted response left", "expect": ""}'


class OpenAICompatVLMClient(VLMClient):
    """Adapter for any OpenAI-compatible chat-completions endpoint.

    Works with Alibaba DashScope (Qwen2.5-VL) and Zhipu (GLM-4V) by pointing
    ``base_url`` at their compatible endpoints. The ``openai`` package is
    imported lazily so this module imports with no third-party deps.

    Example (DashScope / Qwen2.5-VL)::

        client = OpenAICompatVLMClient(
            model="qwen2.5-vl-7b-instruct",
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
            api_key_env="DASHSCOPE_API_KEY",
        )
    """

    def __init__(
        self,
        model: str,
        base_url: Optional[str] = None,
        api_key_env: str = "VLM_API_KEY",
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> None:
        self.model = model
        self.base_url = base_url
        self.api_key_env = api_key_env
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._client = None

    def _ensure_client(self):
        if self._client is None:
            from openai import OpenAI  # type: ignore

            api_key = os.environ.get(self.api_key_env)
            if not api_key:
                raise RuntimeError(
                    f"No API key in ${self.api_key_env}. Set it or use EchoVLMClient."
                )
            self._client = OpenAI(api_key=api_key, base_url=self.base_url)
        return self._client

    def complete(self, system: str, user: str, image_path: Optional[str] = None) -> str:
        client = self._ensure_client()
        content: list = [{"type": "text", "text": user}]
        if image_path:
            content.insert(
                0,
                {
                    "type": "image_url",
                    "image_url": {"url": _data_uri(image_path)},
                },
            )
        resp = client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": content},
            ],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        return resp.choices[0].message.content or ""


def _data_uri(image_path: str) -> str:
    with open(image_path, "rb") as fh:
        b64 = base64.b64encode(fh.read()).decode("ascii")
    return f"data:image/png;base64,{b64}"
