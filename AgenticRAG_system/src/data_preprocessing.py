"""Build NEKB chunks with the hybrid chunking strategy.

Heading blocks preserve subject, chapter, section, and subsection context.
Each block is then split at 512 characters with a 64-character overlap and
at 256 characters with a 32-character overlap.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--markdown-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data_splits.json"))
    args = parser.parse_args()

    chunks = markdown_chunks(args.markdown_dir)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"chunks_written={len(chunks)}")


if __name__ == "__main__":
    main()
