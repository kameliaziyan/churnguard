"""Split the playbooks into one chunk per "## section"."""

from dataclasses import dataclass
from pathlib import Path

MAX_CHUNK_CHARS = 1200


@dataclass
class Chunk:
    source_file: str
    title: str
    section: str
    content: str


def chunk_folder(folder: Path) -> list[Chunk]:
    chunks = []
    for path in sorted(folder.glob("*.md")):
        markdown = path.read_text(encoding="utf-8")
        chunks.extend(chunk_markdown(path.name, markdown))
    return chunks


def chunk_markdown(source_file: str, markdown: str) -> list[Chunk]:
    parts = markdown.split("\n## ")
    # the first part is the document title
    title = parts[0].strip().splitlines()[0].removeprefix("# ")

    chunks = []
    for part in parts[1:]:
        section, _, body = part.partition("\n")
        for text in split_long_text(body.strip()):
            chunks.append(Chunk(source_file, title, section.strip(), text))
    return chunks


def split_long_text(text: str, max_chars: int = MAX_CHUNK_CHARS) -> list[str]:
    pieces = []
    current = ""
    for paragraph in text.split("\n\n"):
        if current == "":
            current = paragraph
        elif len(current) + len(paragraph) > max_chars:
            pieces.append(current)
            current = paragraph
        else:
            current = current + "\n\n" + paragraph
    if current:
        pieces.append(current)
    return pieces
