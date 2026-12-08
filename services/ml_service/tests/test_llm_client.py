import unittest
from unittest.mock import Mock, patch

import requests
from pydantic import ValidationError

from app.llm_client import GAP_PROMPT, TOPIC_PROMPT, GapResponse, OllamaClient, TopicResponse


class OllamaClientTests(unittest.TestCase):
    @patch("app.llm_client.requests.post")
    def test_schema_and_request_options(self, post):
        """Verify schema and request options."""
        post.return_value.json.return_value = {
            "message": {"content": '{"name":"Graph Neural Network Learning","description":"Network representation."}'},
        }
        client = OllamaClient(enabled=True, url="http://ollama:11434/", timeout=(2, 45))

        result = client.generate(TOPIC_PROMPT, {"keywords": ["graph"]}, TopicResponse)

        self.assertEqual(result.name, "Graph Neural Network Learning")
        self.assertEqual(post.call_args.args[0], "http://ollama:11434/api/chat")
        self.assertEqual(post.call_args.kwargs["timeout"], (2, 45))
        payload = post.call_args.kwargs["json"]
        self.assertEqual(payload["model"], "qwen3:4b")
        self.assertFalse(payload["think"])
        self.assertFalse(payload["stream"])
        self.assertEqual(payload["format"], TopicResponse.model_json_schema())
        self.assertIn(TOPIC_PROMPT, payload["messages"][1]["content"])

    @patch("app.llm_client.requests.post", side_effect=requests.Timeout)
    def test_timeout_disables_requests_only_for_this_client(self, post):
        """Verify timeout disables requests only for this client."""
        client = OllamaClient(enabled=True)
        with self.assertLogs("ml-service", level="WARNING"):
            self.assertIsNone(client.generate(TOPIC_PROMPT, {}, TopicResponse))
        self.assertIsNone(client.generate(GAP_PROMPT, {}, GapResponse))
        post.assert_called_once()
        self.assertTrue(OllamaClient(enabled=True).enabled)

    @patch("app.llm_client.requests.post")
    def test_disabled_client_and_context_limit_skip_requests(self, post):
        """Verify disabled client and context limit skip requests."""
        self.assertIsNone(OllamaClient().generate(TOPIC_PROMPT, {}, TopicResponse))
        with self.assertLogs("ml-service", level="WARNING"):
            self.assertIsNone(OllamaClient(enabled=True).generate(TOPIC_PROMPT, {"papers": "x" * 10_001}, TopicResponse))
        post.assert_not_called()

    @patch("app.llm_client.requests.post")
    def test_malformed_response_allows_next_request(self, post):
        """Verify malformed response allows next request."""
        malformed = Mock()
        malformed.json.return_value = {"message": {"content": '{"name":"AI","description":"Too generic."}'}}
        valid = Mock()
        valid.json.return_value = {
            "message": {"content": '{"name":"Learning Graph Representations","description":"Graph encoders."}'},
        }
        post.side_effect = [malformed, valid]
        client = OllamaClient(enabled=True)

        with self.assertLogs("ml-service", level="WARNING"):
            self.assertIsNone(client.generate(TOPIC_PROMPT, {}, TopicResponse))
        self.assertEqual(client.generate(TOPIC_PROMPT, {}, TopicResponse).name, "Learning Graph Representations")

    def test_gap_response_validation(self):
        """Verify gap response validation."""
        rejected = {
            "name": "", "description": "", "research_question": "", "explanation": "",
            "is_relevant": False, "relevance_score": 0,
        }
        self.assertFalse(GapResponse.model_validate(rejected).is_relevant)
        for changes in ({"is_relevant": True}, {"is_relevant": "false"}, {"relevance_score": 1.1}):
            with self.subTest(changes=changes), self.assertRaises(ValidationError):
                GapResponse.model_validate({**rejected, **changes})


if __name__ == "__main__":
    unittest.main()
