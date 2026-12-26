"""
AutoSage Core Engine — Unified LLM Ops Gateway & Cost Intelligence Service (Task 4.2)
"""

import time
from typing import Any, Dict, List, Optional, Tuple

import httpx

from config import settings
from services import network_security
from services.http_safety import redact_sensitive_text


class UpstreamLLMProviderError(RuntimeError):
    """Controlled upstream error raised when an external LLM provider returns malformed/empty/error responses."""

# Pricing per 1,000,000 tokens in USD (input, output)
PRICING_REGISTRY: Dict[str, Dict[str, Dict[str, float]]] = {
    "openai": {
        "gpt-4o": {"input_per_1m": 2.50, "output_per_1m": 10.00},
        "gpt-4o-mini": {"input_per_1m": 0.15, "output_per_1m": 0.60},
        "gpt-4.1": {"input_per_1m": 2.00, "output_per_1m": 8.00},
        "gpt-4.1-mini": {"input_per_1m": 0.40, "output_per_1m": 1.60},
    },
    "anthropic": {
        "claude-3-5-sonnet-latest": {"input_per_1m": 3.00, "output_per_1m": 15.00},
        "claude-3-5-haiku-latest": {"input_per_1m": 0.80, "output_per_1m": 4.00},
        "claude-sonnet-4-20250514": {"input_per_1m": 3.00, "output_per_1m": 15.00},
    },
    "gemini": {
        "gemini-2.5-flash": {"input_per_1m": 0.15, "output_per_1m": 0.60},
        "gemini-2.5-pro": {"input_per_1m": 1.25, "output_per_1m": 10.00},
        "gemini-2.0-flash": {"input_per_1m": 0.10, "output_per_1m": 0.40},
    },
    "groq": {
        "llama-3.3-70b-versatile": {"input_per_1m": 0.59, "output_per_1m": 0.79},
        "llama-3.1-8b-instant": {"input_per_1m": 0.05, "output_per_1m": 0.08},
        "mixtral-8x7b-32768": {"input_per_1m": 0.24, "output_per_1m": 0.24},
    },
    "ollama": {
        "llama3.1": {"input_per_1m": 0.0, "output_per_1m": 0.0},
        "qwen2.5": {"input_per_1m": 0.0, "output_per_1m": 0.0},
    },
}


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def get_model_pricing(provider: str, model: str) -> Dict[str, float]:
    prov_map = PRICING_REGISTRY.get(provider.lower(), {})
    if model in prov_map:
        return prov_map[model]
    for k, v in prov_map.items():
        if model.lower().startswith(k.lower()):
            return v
    if provider.lower() == "ollama":
        return {"input_per_1m": 0.0, "output_per_1m": 0.0}
    return {"input_per_1m": 0.50, "output_per_1m": 1.50}


def estimate_cost_usd(provider: str, model: str, prompt_tokens: int, completion_tokens: int) -> float:
    rates = get_model_pricing(provider, model)
    cost = (prompt_tokens / 1_000_000.0) * rates["input_per_1m"] + (
        completion_tokens / 1_000_000.0
    ) * rates["output_per_1m"]
    return round(cost, 8)


def _allow_private_for_provider(provider: str) -> bool:
    global_priv = bool(getattr(settings, "ALLOW_PRIVATE_NETWORK_EGRESS", False))
    if global_priv:
        return True
    prov = (provider or "").strip().lower()
    if prov == "ollama" and not settings.is_production and bool(getattr(settings, "ALLOW_LOCAL_OLLAMA", False)):
        return True
    return False


def validate_provider_base_url(provider: str, base_url: Optional[str]) -> Optional[str]:
    """Validate an LLM provider base_url against SSRF and cleartext credential leakage."""
    clean = (base_url or "").strip()
    if not clean:
        return None
    prov = (provider or "").strip().lower()
    allow_priv = _allow_private_for_provider(prov)
    global_priv = bool(getattr(settings, "ALLOW_PRIVATE_NETWORK_EGRESS", False))
    require_https = prov != "ollama" and not global_priv
    return network_security.validate_outbound_url(
        clean,
        allow_private=allow_priv,
        require_https=require_https,
        resolve_dns=True,
    )


async def invoke_llm_provider(
    provider: str,
    model: str,
    messages: List[Dict[str, str]],
    *,
    api_key: str = "",
    base_url: Optional[str] = None,
    temperature: float = 0.3,
    max_tokens: int = 512,
    simulate_if_unconfigured: bool = False,
) -> Dict[str, Any]:
    """
    Route an OpenAI-compatible chat completion across OpenAI, Anthropic, Gemini, Groq, or Ollama.
    Returns normalized OpenAI chat.completion payload with accurate token & cost telemetry.
    """
    prov = provider.lower()
    t0 = time.perf_counter()

    prompt_text = "\n".join(m.get("content", "") for m in messages)
    est_prompt_tokens = estimate_tokens(prompt_text)

    if not api_key and prov != "ollama":
        if simulate_if_unconfigured:
            user_last = next((m["content"] for m in reversed(messages) if m.get("role") == "user"), "")
            sim_reply = (
                f"[AutoSage Gateway Preview · {prov}/{model}] "
                f"Sanitized prompt received ({est_prompt_tokens} est. tokens): {user_last[:160]}"
            )
            comp_tokens = estimate_tokens(sim_reply)
            latency_ms = round((time.perf_counter() - t0) * 1000, 2)
            return {
                "id": f"chatcmpl-sim-{int(time.time() * 1000)}",
                "object": "chat.completion",
                "model": model,
                "provider": prov,
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": sim_reply}, "finish_reason": "stop"}
                ],
                "usage": {
                    "prompt_tokens": est_prompt_tokens,
                    "completion_tokens": comp_tokens,
                    "total_tokens": est_prompt_tokens + comp_tokens,
                },
                "latency_ms": latency_ms,
                "simulated": True,
            }
        raise ValueError(f"No API key configured for provider '{prov}'. Configure an org provider key or enable simulation.")

    default_bases = {
        "openai": "https://api.openai.com/v1",
        "groq": "https://api.groq.com/openai/v1",
        "ollama": str(getattr(settings, "OLLAMA_BASE_URL", "") or "http://localhost:11434/v1"),
        "anthropic": "https://api.anthropic.com",
        "gemini": "https://generativelanguage.googleapis.com/v1beta",
    }
    raw_base = (base_url or "").strip() or default_bases.get(prov, "")
    if not raw_base:
        raise ValueError(f"Unsupported provider: {provider}")
    effective_base = validate_provider_base_url(prov, raw_base) or raw_base
    allow_priv = _allow_private_for_provider(prov)

    async with network_security.create_safe_async_client(timeout=45.0, allow_private=allow_priv) as client:
        if prov in ("openai", "groq", "ollama"):
            endpoint = f"{effective_base.rstrip('/')}/chat/completions"
            headers = {"Content-Type": "application/json"}
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
            try:
                resp = await client.post(
                    endpoint,
                    headers=headers,
                    json={"model": model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens},
                )
                resp.raise_for_status()
                data = resp.json()
            except Exception as exc:
                raise UpstreamLLMProviderError(
                    f"Provider '{prov}' request failed: {redact_sensitive_text(exc)}"
                ) from exc

            if not isinstance(data, dict):
                raise UpstreamLLMProviderError(f"Provider '{prov}' returned non-object response payload")
            choices = data.get("choices")
            if not isinstance(choices, list) or len(choices) == 0 or not isinstance(choices[0], dict):
                raise UpstreamLLMProviderError(f"Provider '{prov}' returned empty or invalid 'choices'")
            msg = choices[0].get("message")
            if not isinstance(msg, dict) or msg.get("content") is None:
                raise UpstreamLLMProviderError(f"Provider '{prov}' returned choice without message content")
            content = str(msg.get("content"))

            usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
            pt = int(usage.get("prompt_tokens") or est_prompt_tokens)
            ct = int(usage.get("completion_tokens") or estimate_tokens(content))
            return {
                "id": data.get("id", f"chatcmpl-{int(time.time())}"),
                "object": "chat.completion",
                "model": model,
                "provider": prov,
                "choices": choices,
                "usage": {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct},
                "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
                "simulated": False,
            }

        if prov == "anthropic":
            endpoint = f"{effective_base.rstrip('/')}/v1/messages"
            sys_msgs = [m["content"] for m in messages if m.get("role") == "system"]
            chat_msgs = [
                {"role": "assistant" if m.get("role") == "assistant" else "user", "content": m.get("content", "")}
                for m in messages if m.get("role") != "system"
            ]
            body: Dict[str, Any] = {
                "model": model,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "messages": chat_msgs or [{"role": "user", "content": ""}],
            }
            if sys_msgs:
                body["system"] = "\n\n".join(sys_msgs)
            try:
                resp = await client.post(
                    endpoint,
                    headers={
                        "x-api-key": api_key,
                        "anthropic-version": "2023-06-01",
                        "Content-Type": "application/json",
                    },
                    json=body,
                )
                resp.raise_for_status()
                data = resp.json()
            except Exception as exc:
                raise UpstreamLLMProviderError(
                    f"Provider 'anthropic' request failed: {redact_sensitive_text(exc)}"
                ) from exc

            if not isinstance(data, dict):
                raise UpstreamLLMProviderError("Provider 'anthropic' returned non-object response payload")
            content_blocks = data.get("content")
            if not isinstance(content_blocks, list) or len(content_blocks) == 0:
                raise UpstreamLLMProviderError("Provider 'anthropic' returned empty 'content' blocks")
            text_parts = [
                str(b.get("text")) for b in content_blocks if isinstance(b, dict) and b.get("text") is not None
            ]
            if not text_parts:
                raise UpstreamLLMProviderError("Provider 'anthropic' returned content blocks without text")
            content = "".join(text_parts)
            usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
            pt = int(usage.get("input_tokens") or est_prompt_tokens)
            ct = int(usage.get("output_tokens") or estimate_tokens(content))
            return {
                "id": data.get("id", f"msg-{int(time.time())}"),
                "object": "chat.completion",
                "model": model,
                "provider": prov,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct},
                "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
                "simulated": False,
            }

        if prov == "gemini":
            endpoint = f"{effective_base.rstrip('/')}/models/{model}:generateContent"
            contents = [
                {
                    "role": "model" if m.get("role") == "assistant" else "user",
                    "parts": [{"text": m.get("content", "")}],
                }
                for m in messages
            ]
            try:
                resp = await client.post(
                    endpoint,
                    headers={
                        "x-goog-api-key": api_key,
                        "Content-Type": "application/json",
                    },
                    json={"contents": contents, "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens}},
                )
                resp.raise_for_status()
                data = resp.json()
            except Exception as exc:
                raise UpstreamLLMProviderError(
                    f"Provider 'gemini' request failed: {redact_sensitive_text(exc)}"
                ) from exc

            if not isinstance(data, dict):
                raise UpstreamLLMProviderError("Provider 'gemini' returned non-object response payload")
            cands = data.get("candidates")
            if not isinstance(cands, list) or len(cands) == 0 or not isinstance(cands[0], dict):
                raise UpstreamLLMProviderError("Provider 'gemini' returned empty or invalid 'candidates'")
            content_obj = cands[0].get("content")
            parts = content_obj.get("parts") if isinstance(content_obj, dict) else None
            if not isinstance(parts, list) or len(parts) == 0:
                raise UpstreamLLMProviderError("Provider 'gemini' returned candidate without content parts")
            text_parts = [str(p.get("text")) for p in parts if isinstance(p, dict) and p.get("text") is not None]
            if not text_parts:
                raise UpstreamLLMProviderError("Provider 'gemini' returned candidate parts without text")
            content = "".join(text_parts)
            um = data.get("usageMetadata") if isinstance(data.get("usageMetadata"), dict) else {}
            pt = int(um.get("promptTokenCount") or est_prompt_tokens)
            ct = int(um.get("candidatesTokenCount") or estimate_tokens(content))
            return {
                "id": f"gemini-{int(time.time())}",
                "object": "chat.completion",
                "model": model,
                "provider": prov,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct},
                "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
                "simulated": False,
            }

    raise ValueError(f"Unsupported provider: {provider}")

