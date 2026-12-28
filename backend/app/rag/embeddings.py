"""Turn text into vectors (embeddings).

An embedding is a list of numbers that describes a text. Similar texts get similar lists, so we can
find related texts by comparing numbers.

There are two versions. Both have a name, a min_score and an embed() method, so the rest of the code
does not need to know which one is used:
- OpenAIEmbedder understands meaning ("bill" is close to "invoice").
- HashingEmbedder works offline, but only finds texts that share words.
"""

import hashlib
import math
import re

from openai import OpenAI, OpenAIError

from app.config import get_settings
from app.errors import LLMError
from app.models import EMBEDDING_DIM

# Words that appear everywhere and say nothing about the topic.
STOPWORDS = set(
    "a about an and are as at be been by but can do does for from has have how i if in is it its may me must my not of "
    "on or our should so than that the their them then there these they this to us was we were what when which who why "
    "will with within you your customer customers company according policy playbook".split()
)


def get_embedder():
    settings = get_settings()
    if settings.use_openai:
        return OpenAIEmbedder(settings.openai_api_key, settings.openai_embedding_model)
    return HashingEmbedder()


class OpenAIEmbedder:
    min_score = 0.25  # search results with a lower similarity are not relevant

    def __init__(self, api_key: str, model: str):
        self.name = model
        self.client = OpenAI(api_key=api_key, timeout=30)

    def embed(self, texts: list[str]) -> list[list[float]]:
        try:
            response = self.client.embeddings.create(model=self.name, input=texts, dimensions=EMBEDDING_DIM)
        except OpenAIError as exc:
            raise LLMError(f"The OpenAI embeddings request failed ({type(exc).__name__}).") from exc
        return [item.embedding for item in response.data]


class HashingEmbedder:
    """Counts words, but without a list of all known words.

    A hash function turns every word into a number, and this number is the word's position in the
    vector. The same word always gets the same position, so texts that share words get similar vectors.
    """

    name = "local-hashing-v2"
    min_score = 0.12

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_one(text) for text in texts]

    def embed_one(self, text: str) -> list[float]:
        vector = [0.0] * EMBEDDING_DIM
        for word in split_into_words(text):
            vector[word_position(word)] += 1
        return scale_to_length_one(vector)


def split_into_words(text: str) -> list[str]:
    """Lowercase words without stopwords and without common endings."""
    words = []
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        if word not in STOPWORDS:
            words.append(remove_ending(word))
    return words


def remove_ending(word: str) -> str:
    """payments -> payment, failed -> fail. This way different forms of a word match each other."""
    for ending in ["ing", "ed", "es", "s"]:
        if word.endswith(ending) and len(word) - len(ending) >= 4:
            word = word.removesuffix(ending)
            break
    # "escalate" and "escalated" should both become "escalat".
    if len(word) > 4:
        word = word.removesuffix("e")
    return word


def word_position(word: str) -> int:
    # We need hashlib because Python's own hash() gives different numbers after every restart.
    hash_as_hex = hashlib.md5(word.encode()).hexdigest()
    return int(hash_as_hex, 16) % EMBEDDING_DIM


def scale_to_length_one(vector: list[float]) -> list[float]:
    """Without this, a long text would have a "bigger" vector than a short text about the same topic."""
    length = math.sqrt(sum(value * value for value in vector))
    if length == 0:
        return vector
    return [value / length for value in vector]
