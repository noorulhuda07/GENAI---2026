import unittest

from llm_client import LLMClient, LLMProvider


class FakeProvider(LLMProvider):
    def __init__(self, response: str) -> None:
        self.response = response
        self.last_prompt: str | None = None

    def generate(self, prompt: str) -> str:
        self.last_prompt = prompt
        return self.response


class LLMClientTests(unittest.TestCase):
    def test_generate_forwards_prompt_and_returns_provider_response(self) -> None:
        provider = FakeProvider("A fake answer.")
        client = LLMClient(provider)

        result = client.generate("Explain a loop.")

        self.assertEqual(result, "A fake answer.")
        self.assertEqual(provider.last_prompt, "Explain a loop.")

    def test_same_client_interface_works_when_provider_is_switched(self) -> None:
        first_client = LLMClient(FakeProvider("Gemini-like answer."))
        second_client = LLMClient(FakeProvider("Ollama-like answer."))

        self.assertEqual(first_client.generate("Hello"), "Gemini-like answer.")
        self.assertEqual(second_client.generate("Hello"), "Ollama-like answer.")


if __name__ == "__main__":
    unittest.main()
