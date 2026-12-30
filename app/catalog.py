"""Read OpenAPI files and turn each operation into a flat list of fields."""
from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass(frozen=True)
class Field:
    path: str                    # "customer.mail", or "lines[].articleNo" inside a list
    type: str
    description: str
    required: bool
    format: str = ""
    enum: tuple = ()
    example: object = None

    @property
    def list_name(self) -> str:
        return self.path.split("[]")[0] if "[]" in self.path else ""


@dataclass(frozen=True)
class Operation:
    id: str                      # "erp.createSalesOrder"
    system: str
    summary: str
    description: str
    role: str                    # "source" gives data, "target" receives it
    fields: tuple[Field, ...]
    schema: dict = field(hash=False, compare=False)

    def field(self, path: str) -> Field:
        return next(f for f in self.fields if f.path == path)


def _resolve(node, doc):
    if isinstance(node, dict):
        if "$ref" in node:
            if not node["$ref"].startswith("#/"):
                raise ValueError("Only references inside the same file are supported")
            found = doc
            for part in node["$ref"][2:].split("/"):
                found = found[part]
            return _resolve(found, doc)
        return {k: _resolve(v, doc) for k, v in node.items()}
    return [_resolve(v, doc) for v in node] if isinstance(node, list) else node


def _flatten(schema: dict, prefix: str = "", required: bool = True) -> list[Field]:
    fields = []
    for name, node in schema.get("properties", {}).items():
        path, needed = prefix + name, required and name in schema.get("required", [])
        if node.get("type") == "object":
            fields += _flatten(node, path + ".", needed)
        elif node.get("type") == "array":
            if "[]" in path or node["items"].get("type") != "object":
                raise ValueError(f"{path}: only one level of object lists is supported")
            fields += _flatten(node["items"], path + "[].", needed)
        else:
            fields.append(Field(path, node["type"], node.get("description", ""), needed, node.get("format", ""),
                                tuple(node.get("enum", ())), node.get("example")))
    return fields


def load(folder: Path) -> dict[str, Operation]:
    operations = {}
    for path in sorted(folder.glob("*.yaml")):
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
        entries = [(role, op) for paths in (doc.get("paths", {}), doc.get("webhooks", {})) for item in paths.values()
                   for method, op in item.items() if method in ("get", "post", "put", "patch")
                   for role in ["source" if method == "get" or paths is doc.get("webhooks") else "target"]]
        for role, op in entries:
            body = op["requestBody"] if "requestBody" in op else op["responses"]["200"]
            schema = _resolve(body["content"]["application/json"]["schema"], doc)
            name = f"{path.stem}.{op['operationId']}"
            operations[name] = Operation(name, doc["info"]["title"], op["summary"], op.get("description", ""), role,
                                         tuple(_flatten(schema)), schema)
    return operations
