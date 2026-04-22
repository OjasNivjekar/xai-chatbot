from __future__ import annotations

import json
import os
from typing import Iterable
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class OllamaChatAdapter:
    def __init__(self) -> None:
        self.base_url = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
        self.model = os.getenv("OLLAMA_MODEL", "llama3.2:3b").strip()
        self.enabled = True

    def _build_messages(self, history: Iterable[dict], prompt: str) -> list[dict]:
        messages: list[dict] = []
        for message in history:
            role = message.get("role", "user")
            content = str(message.get("content", "")).strip()
            if not content:
                continue
            ollama_role = "assistant" if role == "assistant" else "user"
            messages.append({"role": ollama_role, "content": content})

        messages.append({"role": "user", "content": prompt})
        return messages

    def generate(self, prompt: str, history: list[dict] | None = None) -> str:
        payload = {
            "model": self.model,
            "messages": self._build_messages(history or [], prompt),
            "stream": False,
            "options": {"temperature": 0.4},
        }

        request = Request(
            f"{self.base_url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urlopen(request, timeout=60) as response:
                data = json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            details = exc.read().decode("utf-8", errors="ignore")
            raise RuntimeError(f"Ollama API error: {exc.code} {details}") from exc
        except URLError as exc:
            raise RuntimeError("Could not reach Ollama. Is Ollama running on http://127.0.0.1:11434?") from exc

        content = data.get("message", {}).get("content", "").strip()
        if not content:
            raise RuntimeError("Ollama returned an empty response.")
        return content
