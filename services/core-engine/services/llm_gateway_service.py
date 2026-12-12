"""
AutoSage Core Engine — Unified LLM Ops Gateway & Cost Intelligence Service (Task 4.2)
"""

import time
from typing import Any, Dict, List, Optional, Tuple

import httpx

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

    async with httpx.AsyncClient(timeout=45.0) as client:
        if prov in ("openai", "groq", "ollama"):
            default_bases = {
                "openai": "https://api.openai.com/v1",
                "groq": "https://api.groq.com/openai/v1",
                "ollama": "http://localhost:11434/v1",
            }
            endpoint = f"{(base_url or default_bases[prov]).rstrip('/')}/chat/completions"
            headers = {"Content-Type": "application/json"}
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
            resp = await client.post(
                endpoint,
                headers=headers,
                json={"model": model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens},
            )
            resp.raise_for_status()
            data = resp.json()
            usage = data.get("usage") or {}
            pt = int(usage.get("prompt_tokens") or est_prompt_tokens)
            content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
            ct = int(usage.get("completion_tokens") or estimate_tokens(content))
            return {
                "id": data.get("id", f"chatcmpl-{int(time.time())}"),
                "object": "chat.completion",
                "model": model,
                "provider": prov,
                "choices": data.get("choices", [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}]),
                "usage": {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct},
                "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
                "simulated": False,
            }

        if prov == "anthropic":
            endpoint = f"{(base_url or 'https://api.anthropic.com').rstrip('/')}/v1/messages"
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
            content_blocks = data.get("content", [])
            content = "".join(b.get("text", "") for b in content_blocks if isinstance(b, dict))
            usage = data.get("usage") or {}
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
            endpoint = (
                f"{(base_url or 'https://generativelanguage.googleapis.com/v1beta').rstrip('/')}"
                f"/models/{model}:generateContent?key={api_key}"
            )
            contents = [
                {
                    "role": "model" if m.get("role") == "assistant" else "user",
                    "parts": [{"text": m.get("content", "")}],
                }
                for m in messages
            ]
            resp = await client.post(
                endpoint,
                json={"contents": contents, "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens}},
            )
            resp.raise_for_status()
            data = resp.json()
            cands = data.get("candidates", [])
            parts = cands[0].get("content", {}).get("parts", []) if cands else []
            content = "".join(p.get("text", "") for p in parts)
            um = data.get("usageMetadata") or {}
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

