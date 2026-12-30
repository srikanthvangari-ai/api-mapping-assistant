"""A small model that learns, from mappings people made before, which fields belong together.

It is logistic regression: each clue about a pair of fields gets a weight, and the weights are learned from examples.
"""
import json
from pathlib import Path

import numpy as np

from app.catalog import Field, Operation
from app.vectors import LocalEmbedder, words

CLUES = ["name", "description", "everything", "shared words", "same type", "same format", "both lists", "both fixed choices", "one is a list"]


def _leaf(f: Field) -> str:
    return f.path.replace("[]", "").split(".")[-1]


class Matcher:
    def __init__(self, weights=None, limit: float = 0.5):
        self.weights = None if weights is None else np.array(weights)
        self.limit = limit
        self.vector = LocalEmbedder(1024)._count

    def _alike(self, a: str, b: str) -> float:
        x, y = self.vector(a), self.vector(b)
        size = np.linalg.norm(x) * np.linalg.norm(y)
        return float(x @ y / size) if size else 0.0

    def clues(self, s: Field, t: Field) -> list[float]:
        a, b = set(words(s.path + " " + s.description)), set(words(t.path + " " + t.description))
        return [self._alike(_leaf(s), _leaf(t)), self._alike(s.description, t.description),
                self._alike(s.path + " " + s.description, t.path + " " + t.description), len(a & b) / (len(a | b) or 1),
                float(s.type == t.type or {s.type, t.type} == {"integer", "number"}), float(bool(s.format) and s.format[:4] == t.format[:4]),
                float(bool(s.list_name) and bool(t.list_name)), float(bool(s.enum) and bool(t.enum)),
                float(bool(s.list_name) != bool(t.list_name))]

    def table(self, source: Operation, target: Operation) -> np.ndarray:
        return np.array([[self.clues(s, t) for s in source.fields] for t in target.fields])

    def train(self, examples: list[tuple[Operation, Operation, dict]], steps: int = 3000, rate: float = 0.5, keep_small: float = 0.002) -> None:
        rows, answers = [], []
        for source, target, fields in examples:
            table = self.table(source, target)
            for i, t in enumerate(target.fields):
                for j, s in enumerate(source.fields):
                    rows.append(table[i, j])
                    answers.append(float(fields.get(t.path) == s.path))
        x, y = np.column_stack([np.array(rows), np.ones(len(rows))]), np.array(answers)
        balance = np.where(y == 1, (y == 0).sum() / max(y.sum(), 1), 1.0)   # most pairs do not match, so matches count more
        w = np.zeros(x.shape[1])
        for _ in range(steps):
            guess = 1 / (1 + np.exp(-np.clip(x @ w, -30, 30)))
            w -= rate * (x.T @ (balance * (guess - y)) / balance.sum() + keep_small * np.append(w[:-1], 0))
        self.weights = w

    def match(self, source: Operation, target: Operation) -> dict[str, tuple[str | None, float]]:
        """For each target field: the source field and a confidence. Each source field is used once."""
        table = self.table(source, target)
        score = 1 / (1 + np.exp(-(table @ self.weights[:-1] + self.weights[-1])))
        result = {t.path: (None, round(float(score[i].max()), 2)) for i, t in enumerate(target.fields)}
        while score.size and score.max() >= self.limit:
            i, j = np.unravel_index(score.argmax(), score.shape)
            result[target.fields[i].path] = (source.fields[j].path, round(float(score[i, j]), 2))
            score[i, :] = score[:, j] = -1
        return result

    def save(self, path: Path) -> None:
        path.write_text(json.dumps({"weights": dict(zip(CLUES + ["start"], self.weights.round(4).tolist())), "limit": self.limit}, indent=2) + "\n")

    @classmethod
    def load(cls, path: Path) -> "Matcher":
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls([data["weights"][c] for c in CLUES + ["start"]], data["limit"])


def load_examples(operations: dict[str, Operation], path: Path) -> list[tuple[Operation, Operation, dict]]:
    return [(operations[e["source"]], operations[e["target"]], e["fields"]) for e in json.loads(path.read_text(encoding="utf-8"))]
