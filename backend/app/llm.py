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
    XAI_API_KEY,
    XAI_BASE_URL,
    XAI_MODEL,
)


# ============================================================
# REUSABLE HTTP SESSION
# ============================================================

_session = requests.Session()


def is_ai_enabled() -> bool:
    return bool(AI_ENABLED and AI_PROVIDER in {"xai", "openai", "ollama"})


def get_active_model() -> str:
    if AI_PROVIDER == "xai":
        return XAI_MODEL
    if AI_PROVIDER == "openai":
        return OPENAI_MODEL
    if AI_PROVIDER == "ollama":
        return OLLAMA_MODEL
    return ""


def _ollama_headers() -> dict:
    if OLLAMA_API_KEY:
        return {"Authorization": f"Bearer {OLLAMA_API_KEY}"}
    return {}


def _compat_headers(api_key: str) -> dict:
    return {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }


def _compat_provider_settings() -> tuple[str, str, str, str]:
    """Return (base_url, api_key, model, label) for OpenAI-compatible providers."""
    if AI_PROVIDER == "xai":
        return XAI_BASE_URL, XAI_API_KEY, XAI_MODEL, "xAI Grok"
    return OPENAI_BASE_URL, OPENAI_API_KEY, OPENAI_MODEL, "OpenAI"


def _compat_error_message(response: requests.Response, provider_label: str, model: str) -> str:
    detail = ""
    try:
        body = response.json() or {}
        err = body.get("error")
        if isinstance(err, dict):
            detail = str(err.get("message") or "").strip()
        elif err:
            detail = str(err).strip()
        elif body.get("message"):
            detail = str(body.get("message")).strip()
    except Exception:
        detail = ""

    low = detail.lower()
    status = response.status_code

    if status == 401 or "invalid api key" in low or "incorrect api key" in low:
        return f"{provider_label} authentication failed (HTTP 401). Please check your API key configuration."

    if status == 402 or "credit" in low or "billing" in low or "insufficient" in low:
        return f"{provider_label} request rejected due to insufficient credits or billing limits (HTTP {status})."

    if status == 403:
        return f"{provider_label} access denied (HTTP 403). Check API key permissions or model access."

    if status == 404 or "model" in low and ("not found" in low or "does not exist" in low):
        return f"{provider_label} model '{model}' was not found (HTTP {status}). Check the configured model name."

    if status == 429 or "rate limit" in low or "quota" in low:
        return f"{provider_label} rate limit reached (HTTP 429). Please wait a moment and try again."

    if status >= 500:
        return f"{provider_label} service is temporarily unavailable (HTTP {status})."

    return f"{provider_label} returned HTTP {status}: {detail or response.reason}"


def _ollama_error_message(response: requests.Response) -> str:
    detail = ""
    try:
        detail = str((response.json() or {}).get("error") or "").strip()
    except Exception:
        detail = ""

    if response.status_code == 404 or "not found" in detail.lower():
        return (
            f"Ollama model '{OLLAMA_MODEL}' is not installed. "
            f"Run 'ollama pull {OLLAMA_MODEL}' and try again."
        )

    return f"Ollama returned HTTP {response.status_code}: {detail or response.reason}"


# ============================================================
# NORMAL CHAT (non-streaming, kept for other callers)
# ============================================================

def chat(system: str, user: str) -> str:
    """
    Non-streaming LLM chat supporting xAI Grok, OpenAI-compatible APIs, or Ollama.
    """
    if not is_ai_enabled():
        raise RuntimeError(
            "AI chat is disabled or not configured. "
            "Set AI_ENABLED=true and configure XAI_API_KEY, OPENAI_API_KEY, or OLLAMA_HOST."
        )

    system = str(system or "").strip()
    user = str(user or "").strip()

    if not user:
        return ""

    if AI_PROVIDER in {"xai", "openai"}:
        base_url, api_key, model, label = _compat_provider_settings()
        return _compat_chat(base_url, api_key, model, label, system, user)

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
            "num_predict": 256,
            "top_k": 20,
            "top_p": 0.85,
            "num_ctx": 2048,
        },
    }

    try:
        response = _session.post(
            f"{OLLAMA_HOST}/api/chat",
            json=payload,
            headers=_ollama_headers(),
            timeout=(3, 45),
        )
        if not response.ok:
            raise RuntimeError(_ollama_error_message(response))
        data = response.json() or {}
        message = data.get("message") or {}
        return str(message.get("content", "")).strip()
    except RuntimeError:
        raise
    except requests.Timeout:
        raise RuntimeError(
            f"Ollama timed out while waiting for model '{OLLAMA_MODEL}'."
        )
    except requests.ConnectionError:
        raise RuntimeError(
            f"Cannot connect to Ollama at {OLLAMA_HOST}. "
            f"Make sure Ollama is running and '{OLLAMA_MODEL}' is pulled."
        )
    except requests.RequestException:
        raise RuntimeError(
            f"Request to Ollama at {OLLAMA_HOST} failed."
        )


def _compat_chat(
    base_url: str,
    api_key: str,
    model: str,
    provider_label: str,
    system: str,
    user: str,
) -> str:
    if not api_key:
        raise RuntimeError(f"{provider_label} API key is not configured.")

    payload = {
        "model": model,
        "temperature": 0.1,
        "max_tokens": 300,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }

    try:
        response = _session.post(
            f"{base_url}/chat/completions",
            json=payload,
            headers=_compat_headers(api_key),
            timeout=(5, 45),
        )
        if not response.ok:
            raise RuntimeError(_compat_error_message(response, provider_label, model))
        data = response.json() or {}
        choices = data.get("choices") or []
        if not choices:
            return ""
        msg = choices[0].get("message") or {}
        return str(msg.get("content", "")).strip()
    except RuntimeError:
        raise
    except requests.Timeout:
        raise RuntimeError(f"{provider_label} timed out while generating a response.")
    except requests.RequestException:
        raise RuntimeError(f"Unable to connect to {provider_label}.")


# ============================================================
# STREAMING CHAT
# ============================================================

def chat_stream(system: str, user: str):
    """
    Streaming LLM chat supporting xAI Grok, OpenAI-compatible APIs, or Ollama.
    Yields text chunks progressively.
    """
    if not is_ai_enabled():
        raise RuntimeError(
            "AI chat is disabled or not configured. "
            "Set AI_ENABLED=true and configure XAI_API_KEY, OPENAI_API_KEY, or OLLAMA_HOST."
        )

    system = str(system or "").strip()
    user = str(user or "").strip()

    if not user:
        return

    if AI_PROVIDER in {"xai", "openai"}:
        base_url, api_key, model, label = _compat_provider_settings()
        yield from _compat_chat_stream(base_url, api_key, model, label, system, user)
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
            "num_predict": 256,
            "top_k": 20,
            "top_p": 0.85,
            "num_ctx": 2048,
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
        if not response.ok:
            raise RuntimeError(_ollama_error_message(response))

        for line in response.iter_lines():
            if not line:
                continue
            try:
                data = json.loads(line)
            except (ValueError, TypeError):
                continue

            if data.get("error"):
                raise RuntimeError(f"Ollama error: {data['error']}")

            message = data.get("message") or {}
            content = message.get("content", "")
            if content:
                yield content
            if data.get("done"):
                break
    except RuntimeError:
        raise
    except requests.Timeout:
        raise RuntimeError(
            f"Ollama timed out while waiting for model '{OLLAMA_MODEL}'."
        )
    except requests.ConnectionError:
        raise RuntimeError(
            f"Cannot connect to Ollama at {OLLAMA_HOST}. "
            f"Make sure Ollama is running and '{OLLAMA_MODEL}' is pulled."
        )
    except requests.RequestException:
        raise RuntimeError(
            f"Request to Ollama at {OLLAMA_HOST} failed."
        )


def _compat_chat_stream(
    base_url: str,
    api_key: str,
    model: str,
    provider_label: str,
    system: str,
    user: str,
):
    if not api_key:
        raise RuntimeError(f"{provider_label} API key is not configured.")

    payload = {
        "model": model,
        "temperature": 0.1,
        "max_tokens": 300,
        "stream": True,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }

    try:
        response = _session.post(
            f"{base_url}/chat/completions",
            json=payload,
            headers=_compat_headers(api_key),
            stream=True,
            timeout=(5, 45),
        )
        if not response.ok:
            raise RuntimeError(_compat_error_message(response, provider_label, model))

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
            if data.get("error"):
                err = data["error"]
                msg = err.get("message") if isinstance(err, dict) else str(err)
                raise RuntimeError(f"{provider_label} error: {msg}")
            choices = data.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            content = delta.get("content", "")
            if content:
                yield content
    except RuntimeError:
        raise
    except requests.Timeout:
        raise RuntimeError(f"{provider_label} timed out while streaming a response.")
    except requests.RequestException:
        raise RuntimeError(f"Unable to connect to {provider_label}.")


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
        print(f"[ClaimGuard AI] Configured provider: {AI_PROVIDER} ({get_active_model()}).", flush=True)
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
    if AI_PROVIDER == "xai":
        return bool(XAI_API_KEY)
    if AI_PROVIDER == "openai":
        return bool(OPENAI_API_KEY)
    if AI_PROVIDER == "ollama":
        return is_ollama_available()
    return False
