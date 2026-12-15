"""Read one directory and check the current checkpoint. Runs on the inference host."""
import json
import os
from pathlib import Path
import sys


def inspect_folder(path, kind):
    folder = Path(path).expanduser().resolve(strict=True)
    children = sorted((p.name for p in folder.iterdir()
                       if not p.name.startswith(".") and p.is_dir()
                       and all(ord(c) >= 32 for c in p.name)), key=str.casefold)
    candidate = folder
    if not (folder / "config.json").is_file() and "pretrained_model" in children:
        candidate = folder / "pretrained_model"
    result = dict(folder=str(folder), parent=str(folder.parent), children=children, checkpoint="")
    config = candidate / "config.json"
    if not config.is_file():
        return result
    try:
        with config.open(encoding="utf-8") as stream:
            policy = json.load(stream).get("type")
    except (ValueError, AttributeError):
        result["error"] = "config"
        return result
    if policy != kind:
        result["error"] = "type"
        return result
    for filename in ("model.safetensors", "policy_preprocessor.json", "policy_postprocessor.json"):
        if not (candidate / filename).is_file():
            result["missing"] = filename
            return result
        if not os.access(candidate / filename,os.R_OK):
            result["error"] = "unreadable"
            return result
    if any(not os.access(f,os.R_OK) for f in candidate.glob("policy_*processor*.safetensors")):
        result["error"] = "unreadable"
        return result
    if kind == "pi05" and not (candidate / "tokenizer").is_dir():
        result["missing"] = "tokenizer"
        return result
    result["checkpoint"] = str(candidate)
    result["weights_bytes"] = (candidate / "model.safetensors").stat().st_size
    return result


if __name__ == "__main__":
    try:
        result = inspect_folder(sys.argv[1], sys.argv[2])
    except PermissionError:
        result = {"error": "denied"}
    except (OSError, RuntimeError):
        result = {"error": "path"}
    print("SO101_DIR " + json.dumps(result, ensure_ascii=True))
