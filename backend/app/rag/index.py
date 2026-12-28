"""Rebuild the search index of the playbooks:  python -m app.rag.index

markdown files -> chunks -> vectors -> knowledge_chunks table
"""

from sqlalchemy import delete
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db import get_engine, init_db
from app.models import KnowledgeChunk
from app.rag.chunking import chunk_folder
from app.rag.embeddings import get_embedder


def build_index() -> tuple[int, str]:
    """Replace all chunks. Returns the number of chunks and the name of the embedding model."""
    init_db()
    embedder = get_embedder()
    chunks = chunk_folder(get_settings().playbooks_dir)

    # Title and section are part of the text, because the paragraph itself may not repeat the topic.
    texts = [f"{chunk.title}\n{chunk.section}\n{chunk.content}" for chunk in chunks]
    vectors = embedder.embed(texts)

    with Session(get_engine()) as session:
        session.execute(delete(KnowledgeChunk))
        for chunk, vector in zip(chunks, vectors, strict=True):
            row = KnowledgeChunk(
                source_file=chunk.source_file,
                title=chunk.title,
                section=chunk.section,
                content=chunk.content,
                embedding_model=embedder.name,
                embedding=vector,
            )
            session.add(row)
        session.commit()
    return len(chunks), embedder.name


if __name__ == "__main__":
    count, model_name = build_index()
    print(f"Indexed {count} chunks with {model_name}")
