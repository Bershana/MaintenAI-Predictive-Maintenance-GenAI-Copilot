"""LLM client abstraction supporting Google Gemini API and Groq API.

Never substitutes mock or hardcoded responses when an API key is missing or an
API call fails; raises explicit configuration/invocation exceptions instead.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import requests
from google import genai
from google.genai import types

from src.config import resolve_llm_provider
from src.logging_config import get_logger

logger = get_logger(__name__)

GROQ_CHAT_COMPLETIONS_URL = "https://api.groq.com/openai/v1/chat/completions"


class LLMConfigurationError(RuntimeError):
    """Raised when no valid LLM API key or provider configuration is present."""


class LLMInvocationError(RuntimeError):
    """Raised when the external LLM API request fails or returns empty content."""


class BaseLLMClient(Protocol):
    """Protocol for grounded text generation clients."""

    provider_name: str
    model_name: str

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
    ) -> str: ...


@dataclass
class GeminiLLMClient:
    """Google Gemini API client using the official `google-genai` SDK."""

    api_key: str
    model_name: str = "gemini-2.5-flash"
    provider_name: str = "gemini"

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
    ) -> str:
        try:
            client = genai.Client(api_key=self.api_key)
            response = client.models.generate_content(
                model=self.model_name,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=temperature,
                ),
            )
        except Exception as exc:
            logger.error("Gemini API invocation failed for model '%s'.", self.model_name)
            raise LLMInvocationError(
                f"Gemini API call failed ({type(exc).__name__}). Verify GEMINI_API_KEY, model '{self.model_name}', and network connectivity."
            ) from exc

        text = (getattr(response, "text", None) or "").strip()
        if not text:
            raise LLMInvocationError("Gemini API returned an empty response.")
        return text


@dataclass
class GroqLLMClient:
    """Groq API client using the OpenAI-compatible chat completions endpoint."""

    api_key: str
    model_name: str = "llama-3.3-70b-versatile"
    provider_name: str = "groq"
    timeout: int = 45

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
    ) -> str:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
        }
        try:
            resp = requests.post(
                GROQ_CHAT_COMPLETIONS_URL,
                headers=headers,
                json=payload,
                timeout=self.timeout,
            )
            resp.raise_for_status()
            data = resp.json()
        except requests.RequestException as exc:
            status = getattr(getattr(exc, "response", None), "status_code", "unknown")
            logger.error("Groq API request failed (status=%s, model=%s).", status, self.model_name)
            raise LLMInvocationError(
                f"Groq API call failed (HTTP {status}). Verify GROQ_API_KEY, model '{self.model_name}', and network connectivity."
            ) from exc

        try:
            text = data["choices"][0]["message"]["content"].strip()
        except (KeyError, IndexError, AttributeError, TypeError) as exc:
            raise LLMInvocationError("Groq API returned an unexpected response payload.") from exc

        if not text:
            raise LLMInvocationError("Groq API returned an empty response.")
        return text


def create_llm_client(preferred_provider: str | None = None) -> BaseLLMClient:
    """Instantiate the configured LLM client (Gemini default or Groq if configured)."""
    try:
        provider, model_name, api_key = resolve_llm_provider(preferred_provider)
    except ValueError as exc:
        raise LLMConfigurationError(str(exc)) from exc

    logger.info("Initialized LLM client: provider=%s, model=%s", provider, model_name)
    if provider == "gemini":
        return GeminiLLMClient(api_key=api_key, model_name=model_name)
    return GroqLLMClient(api_key=api_key, model_name=model_name)
