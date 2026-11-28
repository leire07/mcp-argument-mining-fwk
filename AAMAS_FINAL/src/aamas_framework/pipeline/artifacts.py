import hashlib
import json
from pathlib import Path


def jsonable(value):
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, list):
        return [jsonable(item) for item in value]
    if isinstance(value, tuple):
        return [jsonable(item) for item in value]
    if isinstance(value, dict):
        return {key: jsonable(item) for key, item in value.items()}
    return value


def write_json(path: Path, value) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = jsonable(value)
    encoded = json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")
    path.write_bytes(encoded)
    return hashlib.sha256(encoded).hexdigest()

