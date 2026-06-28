"""
00_check_setup.py — Verify the environment before running the LangChain examples.

Uses ONLY the Python standard library, so it runs before you `pip install` anything.

Checks:
  1. Ollama daemon is reachable.
  2. The target local model is pulled.
  3. That model reports the capabilities the examples need (vision + tools).
  4. ANTHROPIC_API_KEY is set (for the Claude Sonnet 4.6 examples).

Run:  python 00_check_setup.py
Override the model:  python 00_check_setup.py qwen3.5:4b
"""

import json
import os
import sys
import urllib.request
import urllib.error

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
TARGET_MODEL = sys.argv[1] if len(sys.argv) > 1 else "qwen3.5:4b"
NEEDED_CAPS = {"vision", "tools"}  # multimodal example + tool-calling example

OK, WARN, FAIL = "[ OK ]", "[WARN]", "[FAIL]"


def _post(path: str, payload: dict, timeout: float = 5.0) -> dict:
    req = urllib.request.Request(
        f"{OLLAMA_HOST}{path}",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def _get(path: str, timeout: float = 5.0) -> dict:
    with urllib.request.urlopen(f"{OLLAMA_HOST}{path}", timeout=timeout) as r:
        return json.load(r)


def check_ollama_daemon() -> bool:
    try:
        _get("/api/tags")
        print(f"{OK} Ollama daemon reachable at {OLLAMA_HOST}")
        return True
    except (urllib.error.URLError, OSError) as e:
        print(f"{FAIL} Cannot reach Ollama at {OLLAMA_HOST} ({e}).")
        print("       Start it with `ollama serve` (or ensure the Ollama service is running).")
        return False


def list_models() -> list[str]:
    try:
        tags = _get("/api/tags")
        return [m["name"] for m in tags.get("models", [])]
    except Exception:
        return []


def check_model(model: str) -> bool:
    local = list_models()
    # Ollama names may carry a :tag — match exactly or by bare name.
    present = model in local or any(m.split(":")[0] == model.split(":")[0] for m in local)
    if not present:
        print(f"{FAIL} Model '{model}' not found locally. Pull it with:  ollama pull {model}")
        if local:
            print(f"       Local models: {', '.join(local)}")
        return False
    print(f"{OK} Model '{model}' is pulled.")

    try:
        info = _post("/api/show", {"model": model})
    except Exception as e:
        print(f"{WARN} Could not read capabilities for '{model}' ({e}).")
        return True

    caps = set(info.get("capabilities", []))
    print(f"       capabilities: {sorted(caps) or 'unknown'}")
    missing = NEEDED_CAPS - caps
    if missing:
        print(f"{WARN} '{model}' is missing {sorted(missing)}.")
        if "vision" in missing:
            print("       For the multimodal example, pull a vision model, e.g.:  ollama pull qwen2.5vl")
        return True  # not fatal — only affects the example(s) needing that capability
    print(f"{OK} '{model}' supports everything the examples need (vision + tools).")
    return True


def check_anthropic_key() -> bool:
    if os.environ.get("ANTHROPIC_API_KEY"):
        print(f"{OK} ANTHROPIC_API_KEY is set (Claude examples will run).")
        return True
    print(f"{WARN} ANTHROPIC_API_KEY not set — Claude examples will fail until you export it.")
    print("       The Ollama (local) half of every example still works without it.")
    return False


def main() -> int:
    print(f"Checking setup (target model: {TARGET_MODEL})\n")
    daemon = check_ollama_daemon()
    model_ok = check_model(TARGET_MODEL) if daemon else False
    check_anthropic_key()  # advisory only — never blocks

    print()
    if daemon and model_ok:
        print("Ready: the local (Ollama) examples can run now.")
        return 0
    print("Not ready: fix the [FAIL] item(s) above.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
