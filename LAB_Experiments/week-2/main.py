import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from llm_client import (
    GeminiProvider,
    LLMClient,
    LLMProviderError,
    OllamaProvider,
)


def main() -> int:
    load_dotenv(dotenv_path=Path(__file__).with_name(".env"))

    choice = input("Choose a provider (gemini/ollama): ").strip().lower()
    if choice == "gemini":
        try:
            provider = GeminiProvider(
                api_key=os.getenv("GEMINI_API_KEY", ""),
                model=os.getenv("GEMINI_MODEL", ""),
            )
        except ValueError as error:
            print(error, file=sys.stderr)
            return 1
    elif choice == "ollama":
        provider = OllamaProvider()
    else:
        print("Invalid choice. Enter 'gemini' or 'ollama'.", file=sys.stderr)
        return 1

    prompt = input("Enter your prompt: ").strip()
    if not prompt:
        print("Prompt cannot be empty.", file=sys.stderr)
        return 1

    try:
        answer = LLMClient(provider).generate(prompt)
    except LLMProviderError as error:
        print(error, file=sys.stderr)
        return 1

    print("\nLLM Response:")
    print(answer)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
