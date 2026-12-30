"""Suggest a mapping, check it, and export it as code."""
import json
from pathlib import Path

import httpx
from jsonschema import Draft202012Validator, FormatChecker

from app.catalog import Field, Operation
from app.convert import convert
from app.matcher import Matcher
from app.vectors import words

CHANGES = {"copy", "divide_100", "to_date", "to_text", "to_number", "to_integer", "choices"}


def guess_choice(value: str, options: tuple) -> str | None:
    """Translate "express" to "EXP": same text, or an abbreviation. Only when exactly one option fits."""
    def fits(option: str) -> bool:
        short, long = sorted((option.lower(), value.lower()), key=len)
        letters = iter(long)
        return short == long or (len(short) >= 2 and short[0] == long[0] and len(short) < len(long) and all(c in letters for c in short))
    found = [o for o in options if o.lower() == value.lower()] or [o for o in options if fits(o)]
    return found[0] if len(found) == 1 else None


def choose_change(s: Field, t: Field) -> tuple[str, dict]:
    if t.enum and s.enum and not set(s.enum) <= set(t.enum):
        return "choices", {v: guess_choice(v, t.enum) for v in s.enum}
    number = {"integer", "number"}
    if s.type in number and "cents" in words(s.path + " " + s.description) and "cents" not in words(t.path + " " + t.description):
        return "divide_100", {}
    if s.format == "date-time" and t.format == "date":
        return "to_date", {}
    if s.type == t.type or (s.type == "integer" and t.type == "number"):
        return "copy", {}
    return {"string": "to_text", "integer": "to_integer", "number": "to_number"}.get(t.type, "copy"), {}


def rule(t: Field, s: Field | None = None, confidence: float = 0.0, by: str = "") -> dict:
    kind, choices = choose_change(s, t) if s else ("copy", {})
    return {"target": t.path, "source": s.path if s else None, "constant": None, "change": kind, "choices": choices,
            "confidence": confidence, "by": by}


RULES = """You connect two business APIs. Reply with one JSON object and nothing else: {"target field": "source field" or null}.
Use only the source fields given, each at most once. Use null when no source field carries the same information."""


class ChatModel:
    """Any service with an OpenAI-style chat API: Mistral, OpenAI, or Ollama on your own computer."""

    def __init__(self, url: str, model: str, key: str = "", http: httpx.Client | None = None):
        self.url, self.model, self.http = url.rstrip("/"), model, http or httpx.Client(timeout=90)
        self.headers = {"Authorization": f"Bearer {key}"} if key else {}

    def __call__(self, rules: str, question: str) -> dict:
        r = self.http.post(f"{self.url}/chat/completions", headers=self.headers, json={
            "model": self.model, "temperature": 0, "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": rules}, {"role": "user", "content": question}]})
        r.raise_for_status()
        return json.loads(r.json()["choices"][0]["message"]["content"])


def suggest(source: Operation, target: Operation, matcher: Matcher, model=None) -> tuple[list[dict], str]:
    """Return one rule per target field, and a note when the AI model could not be used."""
    found, note = matcher.match(source, target), ""
    rules = [rule(t, source.field(found[t.path][0]) if found[t.path][0] else None, found[t.path][1],
                  "trained model" if found[t.path][0] else "") for t in target.fields]
    used = {r["source"] for r in rules}
    open_rules, free = [r for r in rules if r["source"] is None], [s for s in source.fields if s.path not in used]
    if model and open_rules and free:
        def show(f): return {"field": f.path, "type": f.type, "description": f.description}
        try:
            answer = model(RULES, json.dumps({"target fields": [show(target.field(r["target"])) for r in open_rules],
                                              "source fields": [show(s) for s in free]}))
            names = {s.path: s for s in free}
            for i, r in enumerate(rules):
                pick = answer.get(r["target"]) if r["source"] is None else None
                s = names.pop(pick, None) if isinstance(pick, str) else None      # unknown or repeated fields are ignored
                if s and bool(s.list_name) == bool(target.field(r["target"]).list_name):
                    rules[i] = rule(target.field(r["target"]), s, 0.0, "AI model")
        except Exception as e:
            note = f"The AI model could not be used ({type(e).__name__}). Open fields are left for you."
    return rules, note


def example(operation: Operation) -> dict:
    """Build a sample message from the example values in the API description."""
    def build(node):
        if node.get("type") == "object":
            return {k: build(v) for k, v in node.get("properties", {}).items()}
        return [build(node["items"])] if node.get("type") == "array" else node.get("example")
    return build(operation.schema)


def check(rules: list[dict], source: Operation, target: Operation) -> dict:
    """Find what is still missing, then convert a sample message and test the result against the target API."""
    problems, notes = [], []
    sources, targets = {f.path: f for f in source.fields}, {f.path: f for f in target.fields}
    if sorted(r["target"] for r in rules) != sorted(targets):
        return {"problems": ["The mapping does not list every target field exactly once"], "notes": [], "input": None, "output": None}
    lists: dict[str, set] = {}
    for r in rules:
        t, s = targets[r["target"]], sources.get(r["source"])
        if r["source"] is not None and s is None:
            problems.append(f"{t.path}: the source field {r['source']} does not exist")
        elif r["change"] not in CHANGES:
            problems.append(f"{t.path}: unknown change")
        elif s and bool(s.list_name) != bool(t.list_name):
            problems.append(f"{t.path}: a list field can only be matched with another list field")
        elif r["change"] == "choices" and s and (missing := [v for v in s.enum if r["choices"].get(v) is None]):
            problems.append(f"{t.path}: choose a translation for {', '.join(missing)}")
        elif s is None and r["constant"] in (None, "") and t.required:
            problems.append(f"{t.path}: required, so it needs a source field or a fixed value")
        elif s and t.required and not s.required:
            notes.append(f"{t.path} is required, but {s.path} can be missing")
        if s and t.list_name:
            lists.setdefault(t.list_name, set()).add(s.list_name)
    problems += [f"{name}: all fields must come from the same source list" for name, found in lists.items() if len(found) > 1]
    sample, output = example(source), None
    if not problems:
        try:
            output = convert(rules, sample)
            for e in Draft202012Validator(target.schema, format_checker=FormatChecker()).iter_errors(output):
                problems.append(f"{'.'.join(map(str, e.absolute_path)) or 'message'}: {e.message}")
        except (ValueError, TypeError) as e:
            problems.append(f"The sample could not be converted: {e}")
    return {"problems": problems, "notes": notes, "input": sample, "output": output}


def export(rules: list[dict], source: Operation, target: Operation) -> str:
    """One Python file that runs on its own: the converter, the mapping and a small command line."""
    keep = [{k: r[k] for k in ("target", "source", "constant", "change", "choices")} for r in rules
            if r["source"] is not None or r["constant"] not in (None, "")]
    lines = ",\n".join("    " + repr(r) for r in keep)
    engine = (Path(__file__).parent / "convert.py").read_text(encoding="utf-8").split('"""', 2)[2].strip()
    return (f'"""{source.id} to {target.id}\n\nUse: python this_file.py < message.json\nGenerated from a mapping that a person approved.\n"""\n'
            f"import json\nimport sys\n\n\n{engine}\n\n\nRULES = [\n{lines},\n]\n\n\n"
            'if __name__ == "__main__":\n    print(json.dumps(convert(RULES, json.load(sys.stdin)), indent=2, ensure_ascii=False))\n')
