"""Small OpenAI-compatible multimodal JSON gateway used only by VLM baselines."""

from __future__ import annotations

import json
import re
import time
from typing import Any, Sequence


_FENCE_PATTERN = '`' * 3 + r'(?:json)?\n?(.*?)\n?' + '`' * 3


def _parse_json_response(raw_text: str) -> dict[str, Any]:
    """Local parser keeps the VLM package independent from classifier registration."""
    try:
        clean = re.sub(_FENCE_PATTERN, r'\1', str(raw_text), flags=re.DOTALL).strip()
        parsed = json.loads(clean)
    except (json.JSONDecodeError, TypeError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


class VLMJsonGateway:
    """Send one or more images plus a prompt and require a JSON object response."""

    def __init__(self, client=None, model: str | None = None, *, temperature: float = 0.0,
                 max_tokens: int = 16384, strict: bool = False):
        self.client = client
        self.model = model
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.strict = strict

    def ask_json(
        self,
        prompt: str,
        image_data_urls: Sequence[str],
        *,
        system_prompt: str,
        fallback: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not self.client:
            return dict(fallback or {})
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        content.extend(
            {"type": "image_url", "image_url": {"url": url, "detail": "high"}}
            for url in image_data_urls
        )
        try:
            started = time.time()
            request = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": content},
                ],
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
                "response_format": {"type": "json_object"},
            }
            # Qwen 3.7 Plus is a hybrid-thinking model whose thinking mode is on by
            # default. The benchmark needs deterministic structured extraction, not
            # a long hidden chain of thought, so disable it explicitly. OpenAI's SDK
            # serializes extra_body fields at the top level of the HTTP request.
            if str(self.model).lower().startswith("qwen"):
                request["extra_body"] = {"enable_thinking": False}
            response = self.client.chat.completions.create(
                **request,
            )
            print("  [+] VLM call successful, inference time: %.2fs" % (time.time() - started))
            parsed = _parse_json_response(response.choices[0].message.content)
            if self.strict and (response.choices[0].finish_reason != "stop" or not parsed):
                raise ValueError("VLM returned invalid JSON or an incomplete response")
            return parsed
        except Exception as exc:  # noqa: BLE001 - baseline must fail as one drawing, not crash batch
            if self.strict:
                raise
            print("  [VLM] API call failed: %s: %s" % (type(exc).__name__, exc))
            return dict(fallback or {})
