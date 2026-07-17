#!/usr/bin/env python
"""Verify the pinned LangChain stack and the imports used by this project."""

from importlib.metadata import PackageNotFoundError, version


EXPECTED_VERSIONS = {
    "langchain": "1.3.14",
    "langchain-classic": "1.0.8",
    "langchain-community": "0.4.2",
    "langchain-core": "1.4.9",
    "langchain-huggingface": "1.2.2",
    "langchain-openai": "1.3.5",
    "langchain-text-splitters": "1.1.2",
}


def main() -> int:
    errors = []
    for package, expected in EXPECTED_VERSIONS.items():
        try:
            installed = version(package)
        except PackageNotFoundError:
            errors.append(f"{package}: not installed")
            continue
        if installed != expected:
            errors.append(f"{package}: expected {expected}, found {installed}")

    try:
        from langchain_community.retrievers import BM25Retriever  # noqa: F401
        from langchain_community.vectorstores import FAISS  # noqa: F401
        from langchain_core.documents import Document  # noqa: F401
        from langchain_huggingface import HuggingFaceEmbeddings  # noqa: F401
        from langchain_openai import ChatOpenAI  # noqa: F401
        from langchain_text_splitters import (  # noqa: F401
            MarkdownHeaderTextSplitter,
            RecursiveCharacterTextSplitter,
        )
    except Exception as exc:
        errors.append(f"LangChain import check failed: {exc}")

    if errors:
        print("LangChain environment check failed:")
        for error in errors:
            print(f"- {error}")
        return 1

    print("LangChain environment check passed.")
    for package, expected in EXPECTED_VERSIONS.items():
        print(f"- {package}=={expected}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
