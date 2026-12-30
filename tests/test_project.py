import json
import subprocess
import sys

import httpx
import pytest
from fastapi.testclient import TestClient

from app import catalog, settings, vectors
from app.convert import convert
from app.main import LABELS, WEIGHTS
from app.mapping import ChatModel, check, choose_change, example, export, guess_choice, rule, suggest
from app.matcher import Matcher, load_examples
from app.search import ApiSearch
from app.web import build_web
from evals.run import NamesOnly, score

ORDER, SHIP, SALES, PICK = "webshop.orderPlaced", "shipping.createShipment", "erp.createSalesOrder", "warehouse.createPickOrder"


@pytest.fixture(scope="session")
def ops():
    return catalog.load(settings.ROOT / "specs")


@pytest.fixture(scope="session")
def matcher():
    return Matcher.load(WEIGHTS)


def ready(ops, matcher, source, target, **fixed):
    rules, _ = suggest(ops[source], ops[target], matcher)
    for r in rules:
        if r["target"] in fixed:
            r["constant"] = fixed[r["target"]]
    return rules


# ---- reading API descriptions ----
def test_catalog_reads_operations_and_lists(ops):
    assert len(ops) == 14 and ops[ORDER].role == "source" and ops[SHIP].role == "target"
    f = ops[ORDER].field("lines[].priceCents")
    assert (f.type, f.list_name, f.required) == ("integer", "lines", True)
    assert ops[ORDER].field("giftNote").required is False


def test_references_to_other_files_are_refused():
    with pytest.raises(ValueError):
        catalog._resolve({"$ref": "https://attacker.example/x.yaml"}, {})


# ---- the trained model ----
def test_training_beats_comparing_names_on_an_api_it_never_saw(ops):
    examples = load_examples(ops, LABELS)
    unseen = [e for e in examples if e[1].id == SHIP]
    results = {}
    for kind in (NamesOnly, Matcher):
        model = kind()
        model.train([e for e in examples if e[1].id != SHIP])
        results[kind] = score(model, unseen)["right"]
    assert results[Matcher] > results[NamesOnly]


def test_labels_point_to_real_fields(ops):
    for source, target, fields in load_examples(ops, LABELS):
        assert set(fields) == {f.path for f in target.fields}
        assert {s for s in fields.values() if s} <= {f.path for f in source.fields}


def test_each_source_field_is_used_once(ops, matcher):
    used = [s for s, _ in matcher.match(ops[ORDER], ops[SALES]).values() if s]
    assert len(used) == len(set(used))


def test_search_finds_both_apis(ops, matcher):
    search = ApiSearch(ops, vectors.LocalEmbedder())
    text = "Book a parcel with the carrier as soon as someone orders in the web shop"
    assert [side[0] for side in search.find_pair(text, matcher)] == [ORDER, SHIP]


# ---- converting ----
def test_order_becomes_a_valid_sales_order(ops, matcher):
    result = check(ready(ops, matcher, ORDER, SALES, salesOrganization="1000"), ops[ORDER], ops[SALES])
    assert result["problems"] == []
    assert result["output"]["documentDate"] == "2027-01-14"
    assert result["output"]["items"] == [{"material": "A-550", "orderQuantity": 2, "netPrice": 12.5}]


def test_several_list_items_and_missing_optional_fields():
    rules = [{"target": "rows[].a", "source": "items[].x", "constant": None, "change": "copy", "choices": {}},
             {"target": "rows[].kind", "source": None, "constant": "K", "change": "copy", "choices": {}},
             {"target": "note", "source": "text", "constant": None, "change": "copy", "choices": {}}]
    assert convert(rules, {"items": [{"x": 1}, {"x": 2}, {}]}) == {"rows": [{"a": 1, "kind": "K"}, {"a": 2, "kind": "K"}, {"kind": "K"}]}
    assert convert(rules, {"items": []}) == {"rows": []}


@pytest.mark.parametrize("kind,value,want", [("divide_100", 1999, 19.99), ("to_text", 5, "5"), ("to_number", "2.5", 2.5),
                                             ("to_integer", "3", 3), ("to_date", "2027-01-14T09:30:00Z", "2027-01-14")])
def test_changes(kind, value, want):
    assert convert([{"target": "t", "source": "s", "constant": None, "change": kind, "choices": {}}], {"s": value}) == {"t": want}


def test_unsafe_conversions_stop():
    for kind, value in (("to_integer", "2.5"), ("choices", "unknown"), ("eval", 1)):
        with pytest.raises(ValueError):
            convert([{"target": "t", "source": "s", "constant": None, "change": kind, "choices": {"a": "A"}}], {"s": value})


def test_choices_are_guessed_only_when_clear():
    assert guess_choice("express", ("STD", "EXP")) == "EXP" and guess_choice("standard", ("STD", "EXP")) == "STD"
    assert guess_choice("standard", ("normal", "express")) is None and guess_choice("s", ("small", "standard")) is None


def test_cents_are_noticed(ops):
    assert choose_change(ops["webshop.getProduct"].field("priceCents"), ops["erp.createMaterial"].field("standardPrice"))[0] == "divide_100"


# ---- checking ----
def test_open_required_field_and_open_choice_are_reported(ops, matcher):
    assert "pickupSite" in check(ready(ops, matcher, ORDER, SHIP), ops[ORDER], ops[SHIP])["problems"][0]
    assert any("standard" in p for p in check(ready(ops, matcher, ORDER, PICK), ops[ORDER], ops[PICK])["problems"])


def test_wrong_mapping_fails_against_the_target_schema(ops, matcher):
    rules = ready(ops, matcher, ORDER, SHIP, pickupSite="ZRH-1")
    broken = [rule(ops[SHIP].field(r["target"]), ops[ORDER].field("customer.fullName")) if r["target"] == "receiver.email" else r for r in rules]
    assert any("email" in p for p in check(broken, ops[ORDER], ops[SHIP])["problems"])
    mixed = [{**r, "source": "orderNo"} if r["target"] == "contents[].sku" else r for r in rules]
    assert any("list" in p for p in check(mixed, ops[ORDER], ops[SHIP])["problems"])
    assert check(rules[1:], ops[ORDER], ops[SHIP])["problems"]


def test_exported_file_runs_alone_and_gives_the_same_result(ops, matcher, tmp_path):
    rules = ready(ops, matcher, ORDER, SHIP, pickupSite='ZRH"); import os #')
    path = tmp_path / "integration.py"
    path.write_text(export(rules, ops[ORDER], ops[SHIP]), encoding="utf-8")
    run = subprocess.run([sys.executable, "-I", str(path)], input=json.dumps(example(ops[ORDER])), capture_output=True, text=True, check=True)
    assert json.loads(run.stdout) == check(rules, ops[ORDER], ops[SHIP])["output"]


# ---- the AI model only fills gaps, and is checked ----
def test_ai_model_answers_are_checked(ops):
    nothing = Matcher.load(WEIGHTS)
    nothing.limit = 1.1                                   # pretend the trained model found nothing
    asked = []
    def model(rules, question):
        asked.append(json.loads(question))
        return {"clientRef": "orderNo", "receiver.name": "orderNo", "receiver.email": "invented", "contents[].sku": "currency", "product": 5}
    rules, note = suggest(ops[ORDER], ops[SHIP], nothing, model)
    assert {r["target"]: r["source"] for r in rules if r["source"]} == {"clientRef": "orderNo"} and note == ""
    assert "test.person@example.com" not in json.dumps(asked)


def test_ai_model_failure_leaves_the_fields_open(ops, matcher):
    def model(*_): raise httpx.ReadTimeout("slow")
    rules, note = suggest(ops[ORDER], ops[SHIP], matcher, model)
    assert len(rules) == 11 and "could not be used" in note


def test_chat_model_request():
    def service(request):
        assert request.url.path == "/v1/chat/completions" and json.loads(request.content)["model"] == "m"
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"a": null}'}}]})
    assert ChatModel("http://ai.test/v1", "m", http=httpx.Client(transport=httpx.MockTransport(service)))("r", "q") == {"a": None}


# ---- the page ----
def test_web_flow(ops, matcher, tmp_path):
    saved = tmp_path / "approved.jsonl"
    web = TestClient(build_web(ops, ApiSearch(ops, vectors.LocalEmbedder()), matcher, None, saved))
    assert "Connect two systems" in web.get("/").text
    assert web.get("/", headers={"Host": "attacker.example"}).status_code == 400
    assert web.post("/api/search", json={"text": "Send shop orders to the parcel company"}).json()["targets"][0]["id"] == SHIP
    assert web.get("/api/suggest", params={"source": SHIP, "target": ORDER}).status_code == 404
    body = {"source": ORDER, "target": SHIP, "rules": web.get("/api/suggest", params={"source": ORDER, "target": SHIP}).json()["rules"]}
    ok = {"X-Review": "1"}
    assert web.post("/api/export", json=body, headers=ok).status_code == 400
    body["rules"][-1]["constant"] = "ZRH-1"
    assert web.post("/api/check", json=body).json()["problems"] == []
    assert web.post("/api/export", json=body).status_code == 403 and not saved.exists()
    assert "RULES = [" in web.post("/api/export", json=body, headers=ok).text
    assert json.loads(saved.read_text())["fields"]["clientRef"] == "orderNo"
