"""Export FastAPI's contract and generate the matching TypeScript schemas without a server."""
import sys as _bootstrap_sys
from pathlib import Path as _bootstrap_path
_bootstrap_root = str(_bootstrap_path(__file__).resolve().parents[1])
if _bootstrap_root not in _bootstrap_sys.path:
    _bootstrap_sys.path.insert(0, _bootstrap_root)
import json
from pathlib import Path

from backend.app import create_app

OUTPUT = Path(__file__).resolve().parents[1] / "docs" / "api"


def ts(schema):
    if "$ref" in schema:
        return schema["$ref"].rsplit("/", 1)[-1]
    if "const" in schema:
        return json.dumps(schema["const"])
    if "enum" in schema:
        return " | ".join(json.dumps(value) for value in schema["enum"])
    if "anyOf" in schema or "oneOf" in schema:
        return " | ".join(ts(item) for item in schema.get("anyOf", schema.get("oneOf")))
    kind = schema.get("type")
    if kind == "array":
        return "Array<" + ts(schema.get("items", {})) + ">"
    if kind == "object":
        required = set(schema.get("required", []))
        props = [f"{json.dumps(name)}{'?' if name not in required else ''}: {ts(item)}"
                 for name, item in schema.get("properties", {}).items()]
        extra = schema.get("additionalProperties", not props)
        if extra:
            props.append("[key: string]: " + (ts(extra) if isinstance(extra, dict) else "unknown"))
        return "{ " + "; ".join(props) + " }"
    return {"integer": "number", "number": "number", "boolean": "boolean",
            "string": "string", "null": "null"}.get(kind, "unknown")


def main():
    spec = create_app().openapi()
    OUTPUT.mkdir(exist_ok=True)
    (OUTPUT / "openapi.json").write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    types = ["// Generated from FastAPI OpenAPI. Do not edit."]
    for name, schema in sorted(spec["components"]["schemas"].items()):
        types.append(f"export type {name} = {ts(schema)};")
    (OUTPUT / "contracts.ts").write_text("\n".join(types) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
