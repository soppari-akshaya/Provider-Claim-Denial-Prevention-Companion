import json

import requests

from .config import (
    AI_ENABLED,
    AI_PROVIDER,
    OLLAMA_API_KEY,
    OLLAMA_HOST,
    OLLAMA_MODEL,
    OPENAI_API_KEY,
    OPENAI_BASE_URL,
    OPENAI_MODEL,
)


# ============================================================
# REUSABLE HTTP SESSION
# ============================================================

_session = requests.Session()


def is_ai_enabled() -> bool:
    return bool(AI_ENABLED and AI_PROVIDER in {"ollama", "openai"})


def _ollama_headers() -> dict:
    if OLLAMA_API_KEY:
        return {"Authorization": f"Bearer {OLLAMA_API_KEY}"}
    return {}


def _openai_headers() -> dict:
    return {
        "Authorization": f"Bearer {OPENAI_API_KEY}",
        "Content-Type": "application/json",
    }


# ============================================================
# NORMAL CHAT (non-streaming, kept for other callers)
# ============================================================

def chat(system: str, user: str) -> str:
    """
    Non-streaming LLM chat supporting Ollama or an OpenAI-compatible API.
    """
    if not is_ai_enabled():
        raise RuntimeError(
            "External AI chat is disabled or not configured."
        )

    system = str(system or "").strip()
    user = str(user or "").strip()

    if not user:
        return ""

    if AI_PROVIDER == "openai":
        return _openai_chat(system, user)

    return _ollama_chat(system, user)


def _ollama_chat(system: str, user: str) -> str:
    if not OLLAMA_HOST:
        raise RuntimeError("OLLAMA_HOST is not configured.")

    payload = {
        "model": OLLAMA_MODEL,
        "stream": False,
        "keep_alive": "10m",
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "options": {
            "temperature": 0.1,
            "num_predict": 120,
            "top_k": 20,
            "top_p": 0.85,
            "num_ctx": 1536,
        },
    }

    try:
        response = _session.post(
            f"{OLLAMA_HOST}/api/chat",
            json=payload,
            headers=_ollama_headers(),
            timeout=(3, 45),
        )
        response.raise_for_status()
        data = response.json() or {}
        message = data.get("message") or {}
        return str(message.get("content", "")).strip()
    except requests.Timeout:
        raise RuntimeError(
            "Ollama response timed out. "
            "Please make sure the Ollama service is reachable."
        )
    except requests.RequestException as exc:
        raise RuntimeError(f"Unable to connect to Ollama: {exc}")


def _openai_chat(system: str, user: str) -> str:
    if not OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY is not configured.")

    payload = {
        "model": OPENAI_MODEL,
        "temperature": 0.1,
        "max_tokens": 220,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }

    try:
        response = _session.post(
            f"{OPENAI_BASE_URL}/chat/completions",
            json=payload,
            headers=_openai_headers(),
            timeout=(5, 45),
        )
        response.raise_for_status()
        data = response.json() or {}
        choices = data.get("choices") or []
        if not choices:
            return ""
        msg = choices[0].get("message") or {}
        return str(msg.get("content", "")).strip()
    except requests.Timeout:
        raise RuntimeError("External AI provider timed out.")
    except requests.RequestException as exc:
        raise RuntimeError(f"Unable to connect to external AI provider: {exc}")


# ============================================================
# STREAMING CHAT
# ============================================================

def chat_stream(system: str, user: str):
    """
    Streaming LLM chat supporting Ollama or an OpenAI-compatible API.
    Yields text chunks progressively.
    """
    if not is_ai_enabled():
        raise RuntimeError(
            "External AI chat is disabled or not configured."
        )

    system = str(system or "").strip()
    user = str(user or "").strip()

    if not user:
        return

    if AI_PROVIDER == "openai":
        yield from _openai_chat_stream(system, user)
    else:
        yield from _ollama_chat_stream(system, user)


def _ollama_chat_stream(system: str, user: str):
    if not OLLAMA_HOST:
        raise RuntimeError("OLLAMA_HOST is not configured.")

    payload = {
        "model": OLLAMA_MODEL,
        "stream": True,
        "keep_alive": "10m",
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "options": {
            "temperature": 0.1,
            "num_predict": 120,
            "top_k": 20,
            "top_p": 0.85,
            "num_ctx": 1536,
        },
    }

    try:
        response = _session.post(
            f"{OLLAMA_HOST}/api/chat",
            json=payload,
            headers=_ollama_headers(),
            stream=True,
            timeout=(3, 45),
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
            "Please make sure the Ollama service is reachable."
        )
    except requests.RequestException as exc:
        raise RuntimeError(f"Unable to connect to Ollama: {exc}")


def _openai_chat_stream(system: str, user: str):
    if not OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY is not configured.")

    payload = {
        "model": OPENAI_MODEL,
        "temperature": 0.1,
        "max_tokens": 220,
        "stream": True,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }

    try:
        response = _session.post(
            f"{OPENAI_BASE_URL}/chat/completions",
            json=payload,
            headers=_openai_headers(),
            stream=True,
            timeout=(5, 45),
        )
        response.raise_for_status()

        for raw_line in response.iter_lines(decode_unicode=True):
            if not raw_line:
                continue
            line = raw_line.strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                data = json.loads(data_str)
            except (ValueError, TypeError):
                continue
            choices = data.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            content = delta.get("content", "")
            if content:
                yield content
    except requests.Timeout:
        raise RuntimeError("External AI provider timed out.")
    except requests.RequestException as exc:
        raise RuntimeError(f"Unable to connect to external AI provider: {exc}")


# ============================================================
# WARM UP
# ============================================================

def warm_up():
    """
    Warms up local/external Ollama on startup when enabled.
    Skips cleanly when AI is disabled or using a remote API.
    """
    if not is_ai_enabled():
        print("[ClaimGuard AI] External AI disabled; ML risk scoring and policy rules remain active.", flush=True)
        return

    if AI_PROVIDER != "ollama":
        print(f"[ClaimGuard AI] Configured provider: {AI_PROVIDER} ({OPENAI_MODEL}).", flush=True)
        return

    try:
        chat("You are a helpful assistant.", "Hello")
    except Exception as exc:
        print(f"[ClaimGuard WARM-UP WARNING] {exc}", flush=True)


# ============================================================
# MODEL AVAILABILITY & HEALTH
# ============================================================

def get_ollama_models():
    """Return installed Ollama model names."""
    if not OLLAMA_HOST:
        return set()
    response = _session.get(
        f"{OLLAMA_HOST}/api/tags",
        headers=_ollama_headers(),
        timeout=(2, 5),
    )
    response.raise_for_status()
    data = response.json() or {}
    return {
        str(item.get("name", "")).split(":")[0]
        for item in (data.get("models") or [])
        if item.get("name")
    }


def model_available(model_name: str) -> bool:
    """Check whether the requested Ollama model is installed."""
    if not is_ai_enabled() or AI_PROVIDER != "ollama":
        return False
    try:
        requested = str(model_name or "").split(":")[0]
        return requested in get_ollama_models()
    except Exception:
        return False


def is_ollama_available() -> bool:
    """Fast Ollama availability check without generating an LLM response."""
    if not is_ai_enabled() or AI_PROVIDER != "ollama" or not OLLAMA_HOST:
        return False
    try:
        response = _session.get(
            f"{OLLAMA_HOST}/api/tags",
            headers=_ollama_headers(),
            timeout=(2, 3),
        )
        return response.ok
    except Exception:
        return False


def is_llm_available() -> bool:
    """Check whether the configured AI provider is ready."""
    if not is_ai_enabled():
        return False
    if AI_PROVIDER == "openai":
        return bool(OPENAI_API_KEY)
    if AI_PROVIDER == "ollama":
        return is_ollama_available()
    return False
