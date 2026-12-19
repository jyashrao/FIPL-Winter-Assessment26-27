"""Gemini REST API client with structured JSON output, retries, telemetry, and disk caching."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import httpx

from solution.config import Settings


class GeminiError(RuntimeError):
    """Raised when a Gemini API call fails after retries."""


def _compute_cost(
    input_tokens: int,
    output_tokens: int,
    input_price_per_m: float,
    output_price_per_m: float,
) -> float:
    cost = (input_tokens / 1_000_000.0) * input_price_per_m + (
        output_tokens / 1_000_000.0
    ) * output_price_per_m
    return round(cost, 6)


class DiskCache:
    """Simple JSON key-value cache stored in .cache/ for speed and repeatability."""

    def __init__(self, path: Path):
        self.path = path
        self._data: dict[str, Any] = {}
        if path.is_file():
            try:
                self._data = json.loads(path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                self._data = {}

    def get(self, key: str) -> Any | None:
        return self._data.get(key)

    def set(self, key: str, value: Any) -> None:
        self._data[key] = value
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(
                json.dumps(self._data, indent=2, sort_keys=True),
                encoding="utf-8",
            )
        except OSError:
            pass


class GeminiClient:
    """Minimal, dependency-light Gemini REST client (works cleanly on Python 3.10–3.14+)."""

    def __init__(self, settings: Settings, use_cache: bool | None = None):
        self.settings = settings
        self.use_cache = settings.enable_cache if use_cache is None else use_cache
        self._llm_cache = DiskCache(settings.cache_dir / "llm_cache.json")
        self._emb_cache = DiskCache(settings.cache_dir / "embedding_cache.json")

    @property
    def available(self) -> bool:
        return bool(self.settings.gemini_api_key)

    def _headers(self) -> dict[str, str]:
        return {
            "Content-Type": "application/json",
            "x-goog-api-key": self.settings.gemini_api_key,
        }

    def _cache_key(self, payload: dict[str, Any]) -> str:
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def embed_text(self, text: str) -> tuple[list[float], int, float]:
        """Return (embedding_vector, input_tokens_est, cost_usd)."""
        if not self.available:
            raise GeminiError("GEMINI_API_KEY is not configured.")
        model = self.settings.gemini_embedding_model
        key = self._cache_key({"model": model, "text": text})
        if self.use_cache:
            cached = self._emb_cache.get(key)
            if cached is not None:
                return cached["values"], 0, 0.0

        url = f"{self.settings.gemini_base_url}/models/{model}:embedContent"
        body = {
            "model": f"models/{model}",
            "content": {"parts": [{"text": text[:8000]}]},
        }
        last_err: Exception | None = None
        for attempt in range(self.settings.max_retries + 1):
            try:
                with httpx.Client(timeout=self.settings.request_timeout_s) as client:
                    resp = client.post(url, headers=self._headers(), json=body)
                if resp.status_code == 429 or resp.status_code >= 500:
                    last_err = GeminiError(f"HTTP {resp.status_code}: {resp.text[:250]}")
                    time.sleep(0.5 * (2**attempt))
                    continue
                resp.raise_for_status()
                data = resp.json()
                values = data.get("embedding", {}).get("values")
                if not values:
                    raise GeminiError(f"Missing embedding values in response: {str(data)[:200]}")
                est_tokens = max(1, len(text.split()) * 4 // 3)
                cost = round(
                    (est_tokens / 1_000_000.0) * self.settings.embedding_price_per_m, 6
                )
                if self.use_cache:
                    self._emb_cache.set(key, {"values": values})
                return values, est_tokens, cost
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                if attempt < self.settings.max_retries:
                    time.sleep(0.5 * (2**attempt))
        raise GeminiError(f"Embedding call failed: {last_err}")

    def generate_json(
        self,
        system_instruction: str,
        user_prompt: str,
        response_schema: dict[str, Any] | None = None,
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        """Call Gemini generateContent and return parsed JSON plus telemetry metadata."""
        if not self.available:
            raise GeminiError("GEMINI_API_KEY is not configured.")

        model = self.settings.gemini_model
        gen_cfg: dict[str, Any] = {
            "temperature": temperature,
            "responseMimeType": "application/json",
        }
        if response_schema:
            gen_cfg["responseSchema"] = response_schema

        cache_payload = {
            "model": model,
            "system": system_instruction,
            "user": user_prompt,
            "temperature": temperature,
        }
        key = self._cache_key(cache_payload)
        if self.use_cache:
            cached = self._llm_cache.get(key)
            if cached is not None:
                return {
                    "parsed": cached["parsed"],
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "cost_usd": 0.0,
                    "model": f"{model} (cached)",
                    "cached": True,
                }

        url = f"{self.settings.gemini_base_url}/models/{model}:generateContent"
        body = {
            "systemInstruction": {"parts": [{"text": system_instruction}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": gen_cfg,
        }

        last_err: Exception | None = None
        for attempt in range(self.settings.max_retries + 1):
            try:
                with httpx.Client(timeout=self.settings.request_timeout_s) as client:
                    resp = client.post(url, headers=self._headers(), json=body)
                if resp.status_code == 429 or resp.status_code >= 500:
                    last_err = GeminiError(f"HTTP {resp.status_code}: {resp.text[:250]}")
                    time.sleep(0.6 * (2**attempt))
                    continue
                if resp.status_code >= 400:
                    raise GeminiError(f"HTTP {resp.status_code}: {resp.text[:400]}")
                data = resp.json()
                candidates = data.get("candidates") or []
                if not candidates:
                    raise GeminiError(f"Empty candidates from Gemini: {str(data)[:300]}")
                parts = candidates[0].get("content", {}).get("parts", [])
                text = "".join(p.get("text", "") for p in parts).strip()
                parsed = _parse_json_lenient(text)

                usage = data.get("usageMetadata") or {}
                in_tok = int(usage.get("promptTokenCount") or 0)
                cand_tok = int(usage.get("candidatesTokenCount") or 0)
                think_tok = int(usage.get("thoughtsTokenCount") or 0)
                if cand_tok or think_tok:
                    out_tok = cand_tok + think_tok
                else:
                    out_tok = max(0, int(usage.get("totalTokenCount") or 0) - in_tok)
                cost = _compute_cost(
                    in_tok,
                    out_tok,
                    self.settings.input_price_per_m,
                    self.settings.output_price_per_m,
                )
                if self.use_cache:
                    self._llm_cache.set(key, {"parsed": parsed})
                return {
                    "parsed": parsed,
                    "input_tokens": in_tok,
                    "output_tokens": out_tok,
                    "cost_usd": cost,
                    "model": model,
                    "cached": False,
                }
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                if attempt < self.settings.max_retries:
                    time.sleep(0.6 * (2**attempt))
        raise GeminiError(f"Gemini generate_json failed: {last_err}")


def _parse_json_lenient(text: str) -> dict[str, Any]:
    """Parse JSON response, stripping markdown code fences if a model emits them."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1]
        if cleaned.endswith("```"):
            cleaned = cleaned.rsplit("```", 1)[0]
        cleaned = cleaned.strip()
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected JSON object, got {type(parsed).__name__}")
    return parsed
