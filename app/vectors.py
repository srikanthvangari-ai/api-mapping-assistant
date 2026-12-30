"""Turn text into vectors. Shared by the search and the matching model."""
import hashlib
import re

import numpy as np


def words(text: str) -> list[str]:
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    return [w for w in re.findall(r"[a-z]+|\d+", text.lower()) if w not in {"the", "of", "a", "an", "to", "in", "for", "and", "is"}]


class LocalEmbedder:
    """Vectors from words and word parts. No download, but it only matches wording, not meaning."""

    def __init__(self, size: int = 4096):
        self.size, self.weight = size, np.ones(size)

    def _count(self, text: str) -> np.ndarray:
        vector = np.zeros(self.size)
        for word in words(text):
            for part in [word] + [f"#{word[i:i + 4]}" for i in range(len(word) - 3)]:
                slot = int.from_bytes(hashlib.blake2b(part.encode(), digest_size=4).digest(), "big") % self.size
                vector[slot] += 1.0 if part == word else 0.4
        return np.log1p(vector)

    def _finish(self, vector: np.ndarray) -> list[float]:
        vector = vector * self.weight
        return (vector / (np.linalg.norm(vector) or 1)).tolist()

    def documents(self, texts: list[str]) -> list[list[float]]:
        counts = [self._count(t) for t in texts]
        seen = sum((c > 0).astype(float) for c in counts)
        self.weight = np.log((1 + len(texts)) / (1 + seen)) + 0.1
        return [self._finish(c) for c in counts]

    def query(self, text: str) -> list[float]:
        return self._finish(self._count(text))


class FastEmbedder:
    """Vectors from a small language model that runs on a normal CPU. It is downloaded once."""

    def __init__(self, model: str = "BAAI/bge-small-en-v1.5"):
        from fastembed import TextEmbedding
        self.model = TextEmbedding(model)

    def documents(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self.model.embed(texts)]

    def query(self, text: str) -> list[float]:
        return next(iter(self.model.query_embed(text))).tolist()


def build(name: str):
    choices = {"local": LocalEmbedder, "fastembed": FastEmbedder}
    if name not in choices:
        raise ValueError("EMBEDDER must be local or fastembed")
    return choices[name]()
