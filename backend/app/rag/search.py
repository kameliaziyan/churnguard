"""Search the playbooks: turn the question into a vector and find the chunks with the closest vectors."""

from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.errors import NotReadyError
from app.models import KnowledgeChunk
from app.rag.embeddings import get_embedder


@dataclass
class SearchResult:
    title: str
    section: str
    content: str
    score: float  # cosine similarity: 1 = same direction, 0 = nothing in common


def search_chunks(session: Session, query: str, limit: int = 3) -> list[SearchResult]:
    embedder = get_embedder()
    check_index(session, embedder.name)

    query_vector = embedder.embed([query])[0]
    if not any(query_vector):  # only zeros: the query has no useful words
        return []

    # pgvector adds this calculation to SQL. It gives a DISTANCE: 0 = same direction.
    distance = KnowledgeChunk.embedding.cosine_distance(query_vector)
    rows = session.execute(select(KnowledgeChunk, distance).order_by(distance).limit(limit)).all()

    results = []
    for chunk, chunk_distance in rows:
        similarity = 1 - chunk_distance
        # There is always a "closest" chunk, even for a pizza recipe. So we need a minimum score.
        if similarity >= embedder.min_score:
            results.append(SearchResult(chunk.title, chunk.section, chunk.content, round(similarity, 3)))
    return results


def check_index(session: Session, model_name: str) -> None:
    """Vectors from different models cannot be compared, so stop instead of returning nonsense."""
    indexed_with = session.scalar(select(KnowledgeChunk.embedding_model).limit(1))
    if indexed_with != model_name:
        raise NotReadyError(
            f"The knowledge base is indexed with '{indexed_with}', but '{model_name}' is active. Run `make index`."
        )
