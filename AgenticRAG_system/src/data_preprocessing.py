"""Build private NEKB chunks without distributing source or assessment data."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

ANSWER_INDEX = {letter: index for index, letter in enumerate("ABCDEFGH")}
HEADERS = [("#", "Header 1"), ("##", "Header 2"), ("###", "Header 3"), ("####", "Header 4")]


def clean_chunk(text: str) -> str:
    value = text.replace("扫二维码免费看视频", "")
    return "\n".join(line for line in value.splitlines() if ".jpg" not in line).strip()


def markdown_chunks(markdown_dir: Path) -> list[str]:
    chunks: list[str] = []
    header_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=HEADERS, strip_headers=False)
    for path in sorted(markdown_dir.glob("*.md")):
        header_blocks = header_splitter.split_text(path.read_text(encoding="utf-8"))
        for chunk_size, overlap in ((512, 64), (256, 32)):
            splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=overlap)
            for document in splitter.split_documents(header_blocks):
                if content := clean_chunk(document.page_content):
                    chunks.append(content)
    return chunks


def qa_chunks(excel_dir: Path) -> list[str]:
    chunks: list[str] = []
    for path in sorted(excel_dir.glob("*.xls*")):
        table = pd.read_excel(path)
        required = {"title", "choice", "answer"}
        if not required.issubset(table.columns):
            continue
        for question, choices, answer in zip(table["title"], table["choice"], table["answer"]):
            question = re.sub(r"<.*?>", "", str(question or "")).strip()
            answer = str(answer or "").strip()
            choices = str(choices or "").strip()
            if answer in ANSWER_INDEX:
                options = [value for value in re.split(r"[A-Z][.．]", choices) if value.strip()]
                index = ANSWER_INDEX[answer]
                if index >= len(options):
                    continue
                answer_text = f"{answer}。{options[index].strip()}"
                chunks.append(f"问题：{question}\n选项：{choices}\n答案：{answer_text}")
            else:
                chunks.append(f"问题：{question}\n答案：{answer}")
    return chunks


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--markdown-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data_splits.json"))
    parser.add_argument("--include-qa", action="store_true")
    parser.add_argument("--qa-dir", type=Path)
    args = parser.parse_args()

    chunks = markdown_chunks(args.markdown_dir)
    if args.include_qa:
        if not args.qa_dir:
            parser.error("--include-qa requires --qa-dir")
        chunks = qa_chunks(args.qa_dir) + chunks

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"chunks_written={len(chunks)}")


if __name__ == "__main__":
    main()
