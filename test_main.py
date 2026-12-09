import os
import unittest
from unittest.mock import patch

from langchain_core.documents import Document

from main import _missing_configuration, answer_question, cloudflare_error_message


class FakeRetriever:
    def __init__(self, documents: list[Document]) -> None:
        self.documents = documents

    def invoke(self, input: str) -> list[Document]:
        return self.documents


class SearchAgentTests(unittest.TestCase):
    def test_returns_retrieved_passages_and_source(self) -> None:
        retriever = FakeRetriever(
            [Document(page_content="The library opens at 9 AM.", metadata={"filename": "hours.md"})]
        )

        answer, sources = answer_question("When does it open?", retriever)

        self.assertEqual(answer, "[1] The library opens at 9 AM.")
        self.assertEqual(sources, ["[1] hours.md"])

    def test_no_passages_returns_no_results_message(self) -> None:
        retriever = FakeRetriever([])

        answer, sources = answer_question("Unknown question", retriever)

        self.assertEqual(
            answer, "Cloudflare Search returned no useful passages for that question."
        )
        self.assertEqual(sources, [])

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


if __name__ == "__main__":
    unittest.main()
