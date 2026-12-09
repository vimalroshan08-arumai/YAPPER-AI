import unittest
from types import SimpleNamespace

from langchain_core.documents import Document

from main import NO_ANSWER, answer_question, cloudflare_error_message


class FakeRetriever:
    def __init__(self, documents: list[Document]) -> None:
        self.documents = documents

    def invoke(self, input: str) -> list[Document]:
        return self.documents


class FakeModel:
    def __init__(self, answer: str) -> None:
        self.answer = answer
        self.prompt = ""

    def invoke(self, input: str) -> SimpleNamespace:
        self.prompt = input
        return SimpleNamespace(text=self.answer)


class SearchAgentTests(unittest.TestCase):
    def test_answers_from_retrieved_passages_and_returns_source(self) -> None:
        retriever = FakeRetriever(
            [Document(page_content="The library opens at 9 AM.", metadata={"filename": "hours.md"})]
        )
        model = FakeModel("It opens at 9 AM [1].")

        answer, sources = answer_question("When does it open?", retriever, model)

        self.assertEqual(answer, "It opens at 9 AM [1].")
        self.assertEqual(sources, ["[1] hours.md"])
        self.assertIn("The library opens at 9 AM.", model.prompt)

    def test_no_passages_returns_without_calling_model(self) -> None:
        retriever = FakeRetriever([])
        model = FakeModel("This must not be used.")

        answer, sources = answer_question("Unknown question", retriever, model)

        self.assertEqual(
            answer, "Cloudflare Search returned no useful passages for that question."
        )
        self.assertEqual(sources, [])
        self.assertEqual(model.prompt, "")

    def test_empty_model_answer_uses_abstention_message(self) -> None:
        retriever = FakeRetriever([Document(page_content="Some text.")])
        model = FakeModel("  ")

        answer, _ = answer_question("Question", retriever, model)

        self.assertEqual(answer, NO_ANSWER)

    def test_cloudflare_status_messages_distinguish_common_causes(self) -> None:
        self.assertIn("authentication", cloudflare_error_message(401))
        self.assertIn("permissions", cloudflare_error_message(403))
        self.assertIn("instance name", cloudflare_error_message(404))


if __name__ == "__main__":
    unittest.main()
