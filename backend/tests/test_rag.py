import math

import pytest
from sqlalchemy import update

from app.config import get_settings
from app.errors import NotReadyError
from app.models import EMBEDDING_DIM, KnowledgeChunk
from app.rag.chunking import chunk_folder, chunk_markdown, split_long_text
from app.rag.embeddings import HashingEmbedder
from app.rag.search import search_chunks


def test_markdown_is_split_by_section():
    chunks = chunk_markdown("a.md", "# Title\n\n## One\nFirst text.\n\n## Two\nSecond text.\n")
    assert [(c.title, c.section, c.content) for c in chunks] == [
        ("Title", "One", "First text."),
        ("Title", "Two", "Second text."),
    ]


def test_long_text_is_split_between_paragraphs_without_losing_any():
    paragraphs = [f"Paragraph {i} " + "x" * 80 for i in range(5)]
    pieces = split_long_text("\n\n".join(paragraphs), max_chars=200)
    assert len(pieces) > 1
    assert "\n\n".join(pieces).split("\n\n") == paragraphs


def test_all_six_playbooks_are_chunked():
    assert len({chunk.source_file for chunk in chunk_folder(get_settings().playbooks_dir)}) == 6


def test_hashing_embeddings_are_normalised_and_deterministic():
    first, second, other = HashingEmbedder().embed(["failed payments", "failed payment", "training session"])
    assert len(first) == EMBEDDING_DIM
    assert math.isclose(sum(value**2 for value in first), 1)
    assert first == second  # word endings are ignored
    assert first != other


@pytest.mark.parametrize(
    ("query", "expected_title", "expected_section"),
    [
        ("What discount can I offer on a renewal?", "Renewal and Discount Policy", "Discount limits"),
        ("What do I do after repeated failed payments?", "Payment Recovery Playbook", "Repeated failed payments"),
        ("When should I escalate a support ticket?", "Support Escalation Playbook", "When to escalate"),
    ],
)
def test_search_finds_the_right_section(session, query, expected_title, expected_section):
    results = search_chunks(session, query)
    assert (results[0].title, results[0].section) == (expected_title, expected_section)
    assert results == sorted(results, key=lambda result: result.score, reverse=True)


def test_search_returns_nothing_for_unrelated_questions(session):
    assert search_chunks(session, "best pizza recipe") == []
    assert search_chunks(session, "what is the") == []


def test_search_refuses_an_index_from_another_embedding_model(session):
    session.execute(update(KnowledgeChunk).values(embedding_model="another-model"))
    with pytest.raises(NotReadyError):
        search_chunks(session, "discount")
    session.rollback()
