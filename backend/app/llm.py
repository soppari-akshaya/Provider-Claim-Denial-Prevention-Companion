import json

import requests

from .config import OLLAMA_HOST, OLLAMA_MODEL


# ============================================================
# REUSABLE HTTP SESSION
# ============================================================

_session = requests.Session()


# ============================================================
# NORMAL CHAT (non-streaming, kept for other callers)
# ============================================================

def chat(system: str, user: str) -> str:
    """
    Fast non-streaming Ollama chat.

    Keeps the model warm between requests and limits
    unnecessary generation/context to improve response time.
    """

    system = str(system or "").strip()
    user = str(user or "").strip()

    if not user:
        return ""

    payload = {
        "model": OLLAMA_MODEL,
        "stream": False,
        "keep_alive": "10m",

        "messages": [
            {
                "role": "system",
                "content": system
            },
            {
                "role": "user",
                "content": user
            }
        ],

        "options": {
            "temperature": 0.1,
            "num_predict": 120,
            "top_k": 20,
            "top_p": 0.85,
            "num_ctx": 1536
        }
    }

    try:
        response = _session.post(
            f"{OLLAMA_HOST}/api/chat",
            json=payload,
            timeout=(2, 45)
        )

        response.raise_for_status()

        data = response.json() or {}

        message = data.get("message") or {}
        content = message.get("content", "")

        return str(content).strip()

    except requests.Timeout:
        raise RuntimeError(
            "Ollama response timed out. "
            "Please make sure the Ollama model is running."
        )

    except requests.RequestException as exc:
        raise RuntimeError(
            f"Unable to connect to Ollama: {exc}"
        )


# ============================================================
# STREAMING CHAT
# ============================================================

def chat_stream(system: str, user: str):
    """
    Streaming Ollama chat. Yields text chunks as they are generated
    instead of waiting for the full response, so the frontend can
    render tokens progressively.
    """

    system = str(system or "").strip()
    user = str(user or "").strip()

    if not user:
        return

    payload = {
        "model": OLLAMA_MODEL,
        "stream": True,
        "keep_alive": "10m",

        "messages": [
            {
                "role": "system",
                "content": system
            },
            {
                "role": "user",
                "content": user
            }
        ],

        "options": {
            "temperature": 0.1,
            "num_predict": 120,
            "top_k": 20,
            "top_p": 0.85,
            "num_ctx": 1536
        }
    }

    try:
        response = _session.post(
            f"{OLLAMA_HOST}/api/chat",
            json=payload,
            stream=True,
            timeout=(2, 45)
        )

        response.raise_for_status()

        for line in response.iter_lines():

            if not line:
                continue

            try:
                data = json.loads(line)
            except (ValueError, TypeError):
                continue

            message = data.get("message") or {}
            content = message.get("content", "")

            if content:
                yield content

            if data.get("done"):
                break

    except requests.Timeout:
        raise RuntimeError(
            "Ollama response timed out. "
            "Please make sure the Ollama model is running."
        )

    except requests.RequestException as exc:
        raise RuntimeError(
            f"Unable to connect to Ollama: {exc}"
        )


# ============================================================
# WARM UP
# ============================================================

def warm_up():
    """
    Sends a throwaway chat request on server startup so the model
    is loaded into memory (and kept warm via keep_alive) before the
    first real user message arrives. Silently no-ops on failure so
    a missing/unavailable Ollama instance never blocks app startup.
    """

    try:
        chat(
            "You are a helpful assistant.",
            "Hello"
        )
    except Exception as exc:
        print(f"[ClaimGuard WARM-UP WARNING] {exc}", flush=True)


# ============================================================
# MODEL AVAILABILITY
# ============================================================

def get_ollama_models():
    """
    Return installed Ollama model names.
    """

    response = _session.get(
        f"{OLLAMA_HOST}/api/tags",
        timeout=(2, 5)
    )

    response.raise_for_status()

    data = response.json() or {}

    return {
        str(item.get("name", "")).split(":")[0]
        for item in (data.get("models") or [])
        if item.get("name")
    }


def model_available(model_name: str) -> bool:
    """
    Check whether the requested Ollama model is installed.
    """

    try:
        requested = str(model_name or "").split(":")[0]

        return requested in get_ollama_models()

    except Exception:
        return False


# ============================================================
# OLLAMA HEALTH
# ============================================================

def is_ollama_available() -> bool:
    """
    Fast Ollama availability check.

    Does not generate an LLM response.
    """

    try:
        response = _session.get(
            f"{OLLAMA_HOST}/api/tags",
            timeout=(2, 3)
        )

        return response.ok

    except Exception:
        return False