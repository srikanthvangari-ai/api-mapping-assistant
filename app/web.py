"""The mapping page. It is for one person on their own computer, so it has no sign-in and only accepts local requests."""
import json
from pathlib import Path

from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel, Field as Limit

from app.mapping import check, export, suggest


class Request(BaseModel):
    text: str = Limit(min_length=3, max_length=500)


class Rule(BaseModel):
    target: str
    source: str | None = None
    constant: str | int | float | bool | None = None
    change: str = "copy"
    choices: dict[str, str | None] = {}
    confidence: float = 0
    by: str = ""


class Mapping(BaseModel):
    source: str
    target: str
    rules: list[Rule]


def build_web(operations, search, matcher, model, approved: Path) -> FastAPI:
    app = FastAPI(title="API mapping assistant", docs_url=None, redoc_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])

    def pair(source: str, target: str):
        a, b = operations.get(source), operations.get(target)
        if not a or not b or a.role != "source" or b.role != "target":
            raise HTTPException(404, "No such pair of operations")
        return a, b

    @app.get("/")
    def page() -> FileResponse:
        return FileResponse(Path(__file__).parent / "page.html")

    @app.post("/api/search")
    def find(body: Request) -> dict:
        sources, targets = search.find_pair(body.text, matcher)
        def show(role, best):
            rest = [o.id for o in operations.values() if o.role == role and o.id not in best]
            return [{"id": o, "label": f"{operations[o].system}: {operations[o].summary}", "suggested": o in best} for o in best + rest]
        return {"sources": show("source", sources), "targets": show("target", targets)}

    @app.get("/api/suggest")
    def propose(source: str, target: str) -> dict:
        a, b = pair(source, target)
        rules, note = suggest(a, b, matcher, model)
        show = lambda f: {"path": f.path, "description": f.description, "required": f.required, "type": f.type, "enum": f.enum}
        return {"rules": rules, "note": note, "sourceFields": [show(f) for f in a.fields], "targetFields": [show(f) for f in b.fields]}

    @app.post("/api/check")
    def test(body: Mapping) -> dict:
        return check([r.model_dump() for r in body.rules], *pair(body.source, body.target))

    @app.post("/api/export")
    def save(body: Mapping, x_review: str = Header("")) -> PlainTextResponse:
        # Another website cannot add this header without permission, so it cannot approve a mapping in your name.
        if x_review != "1":
            raise HTTPException(403, "Use the mapping page")
        source, target = pair(body.source, body.target)
        rules = [r.model_dump() for r in body.rules]
        if check(rules, source, target)["problems"]:
            raise HTTPException(400, "The mapping still has open problems")
        # Approved mappings become training examples: python -m app.main train
        approved.parent.mkdir(parents=True, exist_ok=True)
        with approved.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"source": source.id, "target": target.id, "fields": {r["target"]: r["source"] for r in rules}}) + "\n")
        return PlainTextResponse(export(rules, source, target))

    return app
