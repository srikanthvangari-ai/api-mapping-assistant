"""Apply a finished mapping to a message. Plain code with no AI, so the same input always gives the same output.

This file uses only the Python standard library, because it is copied into every exported integration.
"""


def read(data, path):
    """Return the value at a path such as "customer.mail", or None when it is missing."""
    for part in path.split("."):
        if not isinstance(data, dict) or part not in data:
            return None
        data = data[part]
    return data


def write(data, path, value):
    *parents, last = path.split(".")
    for part in parents:
        data = data.setdefault(part, {})
    data[last] = value


def change(value, rule):
    kind = rule["change"]
    if kind == "copy":
        return value
    if kind == "divide_100":
        return round(value / 100, 2)
    if kind == "to_date":
        return value[:10]
    if kind == "to_text":
        return str(value)
    if kind == "to_number":
        return float(value)
    if kind == "to_integer":
        if float(value) != int(float(value)):
            raise ValueError(f"{rule['target']}: {value} is not a whole number")
        return int(float(value))
    if kind == "choices":
        if value not in rule["choices"]:
            raise ValueError(f"{rule['target']}: no translation for {value!r}")
        return rule["choices"][value]
    raise ValueError(f"Unknown change: {kind}")


def convert(rules, source):
    target = {}
    in_lists = [r for r in rules if "[]." in r["target"]]
    for rule in rules:
        if rule in in_lists:
            continue
        value = rule["constant"] if rule["source"] is None else read(source, rule["source"])
        if value is not None:
            write(target, rule["target"], value if rule["source"] is None else change(value, rule))
    for name in dict.fromkeys(r["target"].split("[].")[0] for r in in_lists):
        group = [r for r in in_lists if r["target"].split("[].")[0] == name]
        origin = next((r["source"].split("[].")[0] for r in group if r["source"]), None)
        rows = []
        for item in (read(source, origin) or []) if origin else []:
            row = {}
            for rule in group:
                value = rule["constant"] if rule["source"] is None else read(item, rule["source"].split("[].")[1])
                if value is not None:
                    write(row, rule["target"].split("[].")[1], value if rule["source"] is None else change(value, rule))
            rows.append(row)
        if origin:
            write(target, name, rows)
    return target
