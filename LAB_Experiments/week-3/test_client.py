import os
import unittest
from unittest.mock import MagicMock, Mock, patch

import requests
from google.genai.errors import APIError
from pymongo.errors import PyMongoError

from llm_client import (
    GeminiProvider,
    LLMClient,
    LLMProvider,
    LLMProviderError,
    LLMResult,
    OllamaProvider,
)
from usage_logger import UsageLogger, UsageLoggerError


class FakeProvider(LLMProvider):
    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)
        self.calls = 0

    def generate(self, prompt):
        self.calls += 1
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class FakeLogger:
    def __init__(self, saved=True):
        self.records = []
        self.saved = saved

    def log_call(self, record):
        self.records.append(dict(record))
        return self.saved


class LLMClientTests(unittest.TestCase):
    def test_success_tracks_tokens_cost_latency_and_logs(self):
        provider = FakeProvider(
            LLMResult(
                text="A generated answer.",
                provider="gemini",
                model="gemini-2.5-flash",
                input_tokens=1000,
                output_tokens=200,
            )
        )
        logger = FakeLogger()
        client = LLMClient(
            provider,
            logger,
            gemini_input_price_per_million=2.0,
            gemini_output_price_per_million=10.0,
        )

        result = client.generate("Question")

        self.assertEqual(result.text, "A generated answer.")
        self.assertEqual(result.input_tokens, 1000)
        self.assertEqual(result.output_tokens, 200)
        self.assertEqual(result.total_tokens, 1200)
        self.assertAlmostEqual(result.estimated_cost_usd, 0.004)
        self.assertGreaterEqual(result.latency_ms, 0)
        self.assertEqual(len(logger.records), 1)
        self.assertEqual(logger.records[0]["status"], "success")
        self.assertEqual(logger.records[0]["total_tokens"], 1200)
        self.assertNotIn("prompt", logger.records[0])

    def test_local_result_has_zero_hosted_cost_and_explains_exclusions(self):
        provider = FakeProvider(
            LLMResult(
                text="Local answer.",
                provider="ollama",
                model="llama3.2",
                input_tokens=4,
                output_tokens=8,
            )
        )
        result = LLMClient(provider, FakeLogger()).generate("Question")

        self.assertEqual(result.estimated_cost_usd, 0)
        self.assertIn("electricity", result.cost_note)

    def test_non_retryable_failure_is_logged_and_not_retried(self):
        provider = FakeProvider(LLMProviderError("invalid request"))
        logger = FakeLogger()

        with self.assertRaisesRegex(LLMProviderError, "invalid request"):
            LLMClient(provider, logger).generate("Question")

        self.assertEqual(provider.calls, 1)
        self.assertEqual(len(logger.records), 1)
        self.assertEqual(logger.records[0]["status"], "failed")
        self.assertEqual(logger.records[0]["error_message"], "invalid request")
        self.assertIn("request_id", logger.records[0])

    def test_retryable_errors_use_exponential_backoff_then_log_success(self):
        provider = FakeProvider(
            LLMProviderError("temporary", retryable=True),
            LLMProviderError("temporary", retryable=True),
            LLMResult("answer", "ollama", "llama3.2"),
        )
        logger = FakeLogger()

        with patch("llm_client.time.sleep") as sleep:
            result = LLMClient(
                provider,
                logger,
                backoff_base_seconds=0.25,
            ).generate("Question")

        self.assertEqual(result.text, "answer")
        self.assertEqual(provider.calls, 3)
        self.assertEqual(sleep.call_args_list[0].args, (0.25,))
        self.assertEqual(sleep.call_args_list[1].args, (0.5,))
        self.assertEqual(len(logger.records), 1)
        self.assertEqual(logger.records[0]["status"], "success")

    def test_final_retryable_failure_is_logged_once(self):
        provider = FakeProvider(
            LLMProviderError("unavailable", retryable=True),
            LLMProviderError("unavailable", retryable=True),
            LLMProviderError("unavailable", retryable=True),
        )
        logger = FakeLogger()

        with patch("llm_client.time.sleep"):
            with self.assertRaisesRegex(LLMProviderError, "unavailable"):
                LLMClient(provider, logger).generate("Question")

        self.assertEqual(provider.calls, 3)
        self.assertEqual(len(logger.records), 1)
        self.assertEqual(logger.records[0]["status"], "failed")

    def test_failed_mongodb_logging_does_not_repeat_successful_llm_request(self):
        provider = FakeProvider(LLMResult("answer", "ollama", "llama3.2"))
        logger = FakeLogger(saved=False)

        result = LLMClient(provider, logger).generate("Question")

        self.assertEqual(result.text, "answer")
        self.assertEqual(provider.calls, 1)
        self.assertEqual(len(logger.records), 1)


class ProviderTests(unittest.TestCase):
    def test_gemini_usage_metadata_is_captured_without_network(self):
        sdk_client = Mock()
        sdk_client.models.generate_content.return_value = Mock(
            text="Gemini answer",
            usage_metadata=Mock(
                prompt_token_count=12,
                candidates_token_count=7,
            ),
        )
        with patch("llm_client.genai.Client", return_value=sdk_client):
            result = GeminiProvider("fake-key", "gemini-2.5-flash").generate(
                "Prompt"
            )

        self.assertEqual(result.input_tokens, 12)
        self.assertEqual(result.output_tokens, 7)
        self.assertEqual(result.total_tokens, 19)
        sdk_client.models.generate_content.assert_called_once_with(
            model="gemini-2.5-flash",
            contents="Prompt",
        )

    def test_gemini_api_error_marks_temporary_status_retryable(self):
        sdk_client = Mock()
        sdk_client.models.generate_content.side_effect = APIError(
            503, {"error": {"message": "temporarily unavailable"}}
        )
        with patch("llm_client.genai.Client", return_value=sdk_client):
            provider = GeminiProvider("fake-key", "gemini-2.5-flash")

        with self.assertRaises(LLMProviderError) as raised:
            provider.generate("Prompt")
        self.assertTrue(raised.exception.retryable)
        self.assertEqual(raised.exception.status_code, 503)

    def test_ollama_request_uses_non_streaming_and_token_counts(self):
        response = Mock()
        response.json.return_value = {
            "response": "Local answer",
            "prompt_eval_count": 5,
            "eval_count": 9,
        }
        with patch("llm_client.requests.post", return_value=response) as post:
            result = OllamaProvider().generate("Prompt")

        post.assert_called_once_with(
            "http://localhost:11434/api/generate",
            json={"model": "llama3.2", "prompt": "Prompt", "stream": False},
            timeout=(5.0, 120.0),
        )
        self.assertEqual(result.input_tokens, 5)
        self.assertEqual(result.output_tokens, 9)

    def test_ollama_retries_only_temporary_http_statuses(self):
        for status, expected in ((503, True), (404, False)):
            response = Mock()
            response.status_code = status
            response.raise_for_status.side_effect = requests.HTTPError(
                response=response
            )
            with self.subTest(status=status):
                with patch("llm_client.requests.post", return_value=response):
                    with self.assertRaises(LLMProviderError) as raised:
                        OllamaProvider().generate("Prompt")
                self.assertEqual(raised.exception.retryable, expected)


class UsageLoggerTests(unittest.TestCase):
    def _mongo_mocks(self):
        client = MagicMock()
        collection = Mock()
        database = MagicMock()
        client.__getitem__.return_value = database
        database.__getitem__.return_value = collection
        return client, collection

    def test_ping_write_retry_utc_timestamp_and_close(self):
        client, collection = self._mongo_mocks()
        collection.replace_one.side_effect = [
            PyMongoError("temporary"),
            None,
        ]
        with patch.dict(os.environ, {"MONGODB_URI": "mongodb://example.invalid"}):
            with patch("usage_logger.MongoClient", return_value=client) as factory:
                with patch("usage_logger.time.sleep"):
                    usage_logger = UsageLogger()
                    saved = usage_logger.log_call({"request_id": "req-1"})

        self.assertTrue(saved)
        factory.assert_called_once()
        self.assertEqual(factory.call_args.kwargs["serverSelectionTimeoutMS"], 5000)
        self.assertEqual(factory.call_args.kwargs["connectTimeoutMS"], 5000)
        self.assertEqual(factory.call_args.kwargs["socketTimeoutMS"], 10000)
        client.admin.command.assert_called_once_with("ping")
        self.assertEqual(collection.replace_one.call_count, 2)
        document = collection.replace_one.call_args.args[1]
        self.assertEqual(document["_id"], "req-1")
        self.assertEqual(document["request_id"], "req-1")
        self.assertEqual(document["timestamp"].utcoffset().total_seconds(), 0)
        usage_logger.close()
        client.close.assert_called_once()

    def test_final_database_failure_returns_false_after_three_attempts(self):
        client, collection = self._mongo_mocks()
        collection.replace_one.side_effect = PyMongoError("unavailable")
        with patch.dict(os.environ, {"MONGODB_URI": "mongodb://example.invalid"}):
            with patch("usage_logger.MongoClient", return_value=client):
                with patch("usage_logger.time.sleep"):
                    usage_logger = UsageLogger()
                    saved = usage_logger.log_call({"request_id": "req-2"})

        self.assertFalse(saved)
        self.assertEqual(collection.replace_one.call_count, 3)
        usage_logger.close()

    def test_failed_ping_closes_client_and_reports_safe_error(self):
        client, _ = self._mongo_mocks()
        client.admin.command.side_effect = PyMongoError("private connection detail")
        with patch.dict(os.environ, {"MONGODB_URI": "mongodb://example.invalid"}):
            with patch("usage_logger.MongoClient", return_value=client):
                with self.assertRaises(UsageLoggerError) as raised:
                    UsageLogger()

        self.assertIn("Could not connect to MongoDB Atlas", str(raised.exception))
        self.assertNotIn("private connection detail", str(raised.exception))
        client.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()