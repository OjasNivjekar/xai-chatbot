from __future__ import annotations

import json
import os
from typing import Iterable
from urllib.parse import quote
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class GeminiChatAdapter:
    def __init__(self) -> None:
        self.api_key = os.getenv("GEMINI_API_KEY", "").strip()
        self.model = os.getenv("GEMINI_MODEL", "gemini-2.0-flash").strip()
        self.enabled = bool(self.api_key)

    def _build_contents(self, history: Iterable[dict], grounded_prompt: str) -> list[dict]:
        contents: list[dict] = []
        for message in history:
            role = message.get("role", "user")
            text = str(message.get("content", "")).strip()
            if not text:
                continue
            gemini_role = "model" if role == "assistant" else "user"
            contents.append({"role": gemini_role, "parts": [{"text": text}]})

        contents.append({"role": "user", "parts": [{"text": grounded_prompt}]})
        return contents

    def generate(self, grounded_prompt: str, history: list[dict] | None = None) -> str:
        if not self.enabled:
            raise RuntimeError("GEMINI_API_KEY is not set.")

        payload = {
            "contents": self._build_contents(history or [], grounded_prompt),
            "generationConfig": {
                "temperature": 0.4,
                "topP": 0.9,
                "maxOutputTokens": 220,
            },
        }

        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{quote(self.model)}:generateContent?key={quote(self.api_key)}"
        )
        request = Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
            },
            method="POST",
        )

        try:
            with urlopen(request, timeout=30) as response:
                data = json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            details = exc.read().decode("utf-8", errors="ignore")
            raise RuntimeError(f"Gemini API error: {exc.code} {details}") from exc
        except URLError as exc:
            raise RuntimeError("Could not reach Gemini API.") from exc

        candidates = data.get("candidates") or []
        if not candidates:
            raise RuntimeError("Gemini returned no candidates.")

        parts = candidates[0].get("content", {}).get("parts", [])
        text = "".join(part.get("text", "") for part in parts).strip()
        if not text:
            raise RuntimeError("Gemini returned an empty response.")
        return text
