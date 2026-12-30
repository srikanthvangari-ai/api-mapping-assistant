"""Measure the search and the matching model.

Each integration is tested with a model that was trained without any example for that target API.
"""
import json

import numpy as np

from app import catalog, settings, vectors
from app.matcher import Matcher, load_examples
from app.search import ApiSearch


class NamesOnly(Matcher):
    """The simple method to beat: compare field names and nothing else."""

    def train(self, examples, **_):
        self.weights = np.array([20.0] + [0.0] * 8 + [0.0])
        best = (-1.0, 0.0)
        for cut in np.arange(0.05, 1, 0.05):
            self.weights[-1] = -20 * cut
            best = max(best, (score(self, examples)["f1"], cut))
        self.weights[-1] = -20 * best[1]


def score(model, examples) -> dict:
    right = proposed = expected = fields = perfect = 0
    for source, target, answer in examples:
        found = {t: s for t, (s, _) in model.match(source, target).items()}
        right += sum(s is not None and answer[t] == s for t, s in found.items())
        proposed += sum(s is not None for s in found.values())
        expected += sum(s is not None for s in answer.values())
        perfect += sum(answer[t] == s for t, s in found.items())
        fields += len(answer)
    return {"right": right, "proposed": proposed, "expected": expected, "decided_right": perfect, "fields": fields,
            "f1": 2 * right / ((proposed + expected) or 1)}


def cross_check(kind, examples) -> dict:
    total: dict = {}
    for example in examples:
        model = kind()
        model.train([e for e in examples if e[1].id != example[1].id])
        for k, v in score(model, [example]).items():
            total[k] = total.get(k, 0) + v
    return total


def main() -> None:
    settings.load_env()
    operations = catalog.load(settings.ROOT / "specs")
    examples = load_examples(operations, settings.ROOT / "data" / "labels.json")
    for title, kind in (("Field names only", NamesOnly), ("Trained model", Matcher)):
        r = cross_check(kind, examples)
        print(f"{title}: found {r['right']} of {r['expected']} matching fields, {r['proposed'] - r['right']} wrong suggestions, "
              f"{r['decided_right']} of {r['fields']} fields fully right")
    search = ApiSearch(operations, vectors.build(settings.get("EMBEDDER", "local")))
    requests = json.loads((settings.ROOT / "data" / "requests.json").read_text(encoding="utf-8"))
    models = {}
    for t in {e[1].id for e in examples}:
        models[t] = Matcher()
        models[t].train([e for e in examples if e[1].id != t])
    alone = [(search.find(r["text"], "source")[0][0], search.find(r["text"], "target")[0][0]) for r in requests]
    together = [tuple(side[0] for side in search.find_pair(r["text"], models[r["target"]])) for r in requests]
    for title, found in (("Search by text only", alone), ("Search by text and matching fields", together)):
        print(f"{title}: both APIs right for {sum(f == (r['source'], r['target']) for f, r in zip(found, requests))} of {len(requests)} requests")


if __name__ == "__main__":
    main()
