import os
import unittest
from unittest.mock import Mock, patch

from langchain_core.documents import Document

from main import (
    WORKERS_AI_MODEL,
    _missing_configuration,
    answer_question,
    cloudflare_error_message,
)


class FakeRetriever:
    def __init__(self, documents: list[Document]) -> None:
        self.documents = documents

    def invoke(self, input: str) -> list[Document]:
        return self.documents


class SearchAgentTests(unittest.TestCase):
    @patch("main.requests.post")
    def test_answers_from_workers_ai_using_retrieved_passages(
        self, post: Mock
    ) -> None:
        retriever = FakeRetriever(
            [Document(page_content="The library opens at 9 AM.", metadata={"filename": "hours.md"})]
        )
        response = Mock()
        response.json.return_value = {
            "result": {"response": "It opens at 9 AM [1]."}
        }
        post.return_value = response

        configuration = {
            "CF_ACCOUNT_ID": "account",
            "CF_WORKERS_AI_API_TOKEN": "workers-token",
        }
        with patch.dict(os.environ, configuration, clear=True):
            answer, sources = answer_question("When does it open?", retriever)

        self.assertEqual(answer, "It opens at 9 AM [1].")
        self.assertEqual(sources, ["[1] hours.md"])
        self.assertEqual(
            post.call_args.args[0],
            "https://api.cloudflare.com/client/v4/accounts/account/ai/run/"
            + WORKERS_AI_MODEL,
        )
        self.assertEqual(post.call_args.kwargs["headers"]["Authorization"], "Bearer workers-token")
        self.assertIn(
            "The library opens at 9 AM.",
            post.call_args.kwargs["json"]["messages"][1]["content"],
        )

    @patch("main.requests.post")
    def test_no_passages_returns_no_results_message_without_calling_model(
        self, post: Mock
    ) -> None:
        retriever = FakeRetriever([])

        answer, sources = answer_question("Unknown question", retriever)

        self.assertEqual(
            answer, "Cloudflare Search returned no useful passages for that question."
        )
        self.assertEqual(sources, [])
        post.assert_not_called()

    @patch("main.requests.post")
    def test_empty_workers_ai_answer_is_reported(self, post: Mock) -> None:
        retriever = FakeRetriever([Document(page_content="Some text.")])
        response = Mock()
        response.json.return_value = {"result": {"response": "  "}}
        post.return_value = response

        with patch.dict(
            os.environ,
            {"CF_ACCOUNT_ID": "account", "CF_API_TOKEN": "token"},
            clear=True,
        ):
            with self.assertRaisesRegex(ValueError, "Workers AI returned no answer"):
                answer_question("Question", retriever)

    def test_missing_configuration_does_not_require_google_api_key(self) -> None:
        configuration = {
            "CF_ACCOUNT_ID": "account",
            "CF_AI_SEARCH_API_TOKEN": "token",
            "CF_AI_SEARCH_INSTANCE_NAME": "instance",
        }
        with patch.dict(os.environ, configuration, clear=True):
            self.assertEqual(_missing_configuration(), [])

    def test_cloudflare_status_messages_distinguish_common_causes(self) -> None:
        self.assertIn("authentication", cloudflare_error_message(401))
        self.assertIn("permissions", cloudflare_error_message(403))
        self.assertIn("instance name", cloudflare_error_message(404))
        self.assertIn("HTTP 429", cloudflare_error_message(429))
        self.assertIn("before receiving an HTTP status", cloudflare_error_message(None))


if __name__ == "__main__":
    unittest.main()
