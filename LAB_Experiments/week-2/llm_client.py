from abc import ABC, abstractmethod

import httpx2
import requests
from google import genai
from google.genai.errors import APIError
from requests.exceptions import ConnectionError, HTTPError, RequestException, Timeout


class LLMProviderError(RuntimeError):
    """Raised when a provider cannot generate a response."""


class LLMProvider(ABC):
    @abstractmethod
    def generate(self, prompt: str) -> str:
        """Generate text from a prompt."""


class GeminiProvider(LLMProvider):
    def __init__(self, api_key: str, model: str) -> None:
        if not api_key.strip():
            raise ValueError("GEMINI_API_KEY is missing from the Week 2 .env file.")
        if not model.strip():
            raise ValueError(
                "GEMINI_MODEL is missing. Set it to the exact model ID specified by your lab."
            )

        self._api_key = api_key
        self.model = model.strip()
        self.client = genai.Client(api_key=api_key)

    def generate(self, prompt: str) -> str:
        try:
            self.client.models.get(model=self.model)
            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt,
            )
        except APIError as error:
            status = getattr(error, "code", "unknown")
            details = str(error).replace(self._api_key, "[REDACTED]")
            raise LLMProviderError(
                f"Gemini API request failed (HTTP {status}): {details}"
            ) from error
        except httpx2.TimeoutException as error:
            raise LLMProviderError("Gemini request timed out.") from error
        except httpx2.TransportError as error:
            details = str(error).replace(self._api_key, "[REDACTED]")
            raise LLMProviderError(f"Gemini connection failed: {details}") from error

        text = response.text
        if not text or not text.strip():
            raise LLMProviderError("Gemini returned an empty text response.")
        return text


class OllamaProvider(LLMProvider):
    def __init__(
        self,
        model: str = "llama3.2",
        url: str = "http://localhost:11434/api/generate",
        timeout: float = 120.0,
    ) -> None:
        self.model = model
        self.url = url
        self.timeout = timeout

    def generate(self, prompt: str) -> str:
        try:
            response = requests.post(
                self.url,
                json={"model": self.model, "prompt": prompt, "stream": False},
                timeout=self.timeout,
            )
            response.raise_for_status()
            payload = response.json()
        except Timeout as error:
            raise LLMProviderError("Ollama request timed out.") from error
        except ConnectionError as error:
            raise LLMProviderError(
                "Cannot connect to Ollama at http://localhost:11434. "
                "Start Ollama and try again."
            ) from error
        except HTTPError as error:
            status = error.response.status_code if error.response is not None else "unknown"
            raise LLMProviderError(f"Ollama returned HTTP {status}.") from error
        except RequestException as error:
            raise LLMProviderError(f"Ollama request failed: {error}") from error

        text = payload.get("response")
        if not isinstance(text, str) or not text.strip():
            raise LLMProviderError("Ollama returned no generated response text.")
        return text


class LLMClient:
    def __init__(self, provider: LLMProvider) -> None:
        if not isinstance(provider, LLMProvider):
            raise TypeError("provider must implement LLMProvider.")
        self.provider = provider

    def generate(self, prompt: str) -> str:
        return self.provider.generate(prompt)
