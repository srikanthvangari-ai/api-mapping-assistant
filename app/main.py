"""Start here: python -m app.main serve | train"""
import json
import sys

from app import catalog, settings, vectors
from app.mapping import ChatModel
from app.matcher import Matcher, load_examples
from app.search import ApiSearch
from app.web import build_web

WEIGHTS, LABELS = settings.ROOT / "data" / "weights.json", settings.ROOT / "data" / "labels.json"
APPROVED = settings.ROOT / "var" / "approved.jsonl"


def training_examples(operations: dict) -> list:
    examples = {(a.id, b.id): (a, b, fields) for a, b, fields in load_examples(operations, LABELS)}
    if APPROVED.exists():                          # the newest approval replaces older answers for the same pair
        for line in APPROVED.read_text(encoding="utf-8").splitlines():
            e = json.loads(line)
            if e["source"] in operations and e["target"] in operations:
                examples[e["source"], e["target"]] = (operations[e["source"]], operations[e["target"]], e["fields"])
    return list(examples.values())


def build_app():
    operations, model = catalog.load(settings.ROOT / "specs"), None
    if settings.get("LLM_URL") and settings.get("LLM_MODEL"):
        model = ChatModel(settings.get("LLM_URL"), settings.get("LLM_MODEL"), settings.get("LLM_API_KEY"))
    search = ApiSearch(operations, vectors.build(settings.get("EMBEDDER", "local")))
    return build_web(operations, search, Matcher.load(WEIGHTS), model, APPROVED)


def main() -> None:
    settings.load_env()
    match sys.argv[1:]:
        case ["serve"]:
            import uvicorn
            print("Mapping page: http://127.0.0.1:8090")
            uvicorn.run(build_app(), host=settings.get("WEB_HOST", "127.0.0.1"), port=8090, log_level="warning")
        case ["train"]:
            examples = training_examples(catalog.load(settings.ROOT / "specs"))
            matcher = Matcher()
            matcher.train(examples)
            matcher.save(WEIGHTS)
            print(f"Trained on {len(examples)} mappings. Weights are in data/weights.json")
        case _:
            sys.exit("Usage: python -m app.main serve | train")


if __name__ == "__main__":
    main()
