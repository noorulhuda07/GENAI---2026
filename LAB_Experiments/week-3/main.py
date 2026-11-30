import math
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from llm_client import GeminiProvider, LLMClient, LLMProviderError, OllamaProvider
from usage_logger import UsageLogger, UsageLoggerError


def _read_price(environment_name: str) -> float:
    raw_value = os.getenv(environment_name, "0").strip()
    try:
        price = float(raw_value)
    except ValueError as error:
        raise ValueError(
            f"{environment_name} must be a non-negative number."
        ) from error
    if not math.isfinite(price) or price < 0:
        raise ValueError(f"{environment_name} must be a finite, non-negative number.")
    return price


def main() -> int:
    load_dotenv(dotenv_path=Path(__file__).with_name(".env"))
    usage_logger: UsageLogger | None = None

    try:
        choice = input("Select a provider (1: Gemini, 2: Ollama): ").strip()
        if choice not in {"1", "2"}:
            print("Choose 1 for Gemini or 2 for Ollama.", file=sys.stderr)
            return 1

        prompt = input("Enter your prompt: ").strip()
        if not prompt:
            print("The prompt cannot be empty.", file=sys.stderr)
            return 1

        usage_logger = UsageLogger()

        if choice == "1":
            provider = GeminiProvider(
                api_key=os.getenv("GEMINI_API_KEY", ""),
                model="gemini-2.5-flash",
            )
        else:
            provider = OllamaProvider(model="llama3.2")

        client = LLMClient(
            provider,
            usage_logger,
            gemini_input_price_per_million=_read_price(
                "GEMINI_INPUT_PRICE_PER_MILLION"
            ),
            gemini_output_price_per_million=_read_price(
                "GEMINI_OUTPUT_PRICE_PER_MILLION"
            ),
        )
        result = client.generate(prompt)

        print("\nLLM response:")
        print(result.text)
        print("\nUsage:")
        print(f"Provider: {result.provider}")
        print(f"Model: {result.model}")
        print(f"Input tokens: {result.input_tokens}")
        print(f"Output tokens: {result.output_tokens}")
        print(f"Total tokens: {result.total_tokens}")
        print(f"Latency: {result.latency_ms:.2f} ms")
        print(f"Estimated hosted API cost: ${result.estimated_cost_usd:.8f} USD")
        if result.cost_note:
            print(result.cost_note)
        return 0
    except (UsageLoggerError, LLMProviderError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    finally:
        if usage_logger is not None:
            usage_logger.close()


if __name__ == "__main__":
    raise SystemExit(main())