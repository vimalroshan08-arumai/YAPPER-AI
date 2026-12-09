import os
from typing import Protocol

import httpx
import requests
from dotenv import load_dotenv
from langchain_cloudflare import CloudflareAISearchRetriever
from langchain_core.documents import Document


class Retriever(Protocol):
    def invoke(self, input: str) -> list[Document]: ...


def _source_label(document: Document) -> str | None:
    for key in ("source", "url", "link", "filename", "title"):
        value = document.metadata.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def answer_question(question: str, retriever: Retriever) -> tuple[str, list[str]]:
    documents = retriever.invoke(question)
    passages: list[str] = []
    sources: list[str] = []

    for document in documents:
        passage = document.page_content.strip()
        if not passage:
            continue

        source_number = len(sources) + 1
        label = _source_label(document) or "source metadata unavailable"
        sources.append(f"[{source_number}] {label}")
        passages.append(f"[{source_number}] {passage}")

    if not passages:
        return "Cloudflare Search returned no useful passages for that question.", []

    return "\n\n".join(passages), sources


def cloudflare_error_message(status_code: int | None) -> str:
    if status_code == 401:
        return (
            "Cloudflare rejected authentication (401). Check that the token is "
            "valid and belongs to the account in CF_ACCOUNT_ID."
        )
    if status_code == 403:
        return (
            "Cloudflare denied access (403). Check the token's AI Search:Edit "
            "and AI Search:Run permissions in the correct account."
        )
    if status_code == 404:
        return (
            "Cloudflare could not find the target (404). Check the account, "
            "exact instance name, and namespace; the default namespace is "
            "'default'."
        )
    if status_code is not None:
        return (
            f"Cloudflare Search failed (HTTP {status_code}). "
            "Check the Cloudflare account, instance, token, and try again."
        )
    return "Cloudflare Search failed. Check your connection and account settings."


def _missing_configuration() -> list[str]:
    missing: list[str] = []
    if not os.getenv("CF_ACCOUNT_ID"):
        missing.append("CF_ACCOUNT_ID")
    if not (
        os.getenv("CF_AI_SEARCH_API_TOKEN")
        or os.getenv("CF_API_TOKEN")
    ):
        missing.append("CF_AI_SEARCH_API_TOKEN or CF_API_TOKEN")
    if not os.getenv("CF_AI_SEARCH_INSTANCE_NAME"):
        missing.append("CF_AI_SEARCH_INSTANCE_NAME")
    return missing


def main() -> None:
    load_dotenv(override=False)
    missing = _missing_configuration()
    if missing:
        print(
            "Configuration is missing: "
            + ", ".join(missing)
            + ". Add the required values to your local .env file."
        )
        return

    try:
        retriever = CloudflareAISearchRetriever()
    except ValueError:
        print(
            "Could not initialize Cloudflare Search. Check the local account "
            "and instance configuration."
        )
        return

    print("Ask a question. Enter 'exit' or 'quit' to leave.")
    while True:
        try:
            question = input("\nQuestion> ").strip()
        except EOFError:
            print()
            return

        if question.lower() in {"exit", "quit"}:
            print("Goodbye.")
            return
        if not question:
            continue

        try:
            answer, sources = answer_question(question, retriever)
        except requests.HTTPError as error:
            status_code = error.response.status_code if error.response else None
            print(cloudflare_error_message(status_code))
            continue
        except (requests.ConnectionError, requests.Timeout, httpx.RequestError):
            print("A network request failed. Check your internet connection and retry.")
            continue

        print(f"\n{answer}")
        if sources:
            print("\nSources:")
            for source in sources:
                print(f"- {source}")


if __name__ == "__main__":
    main()
