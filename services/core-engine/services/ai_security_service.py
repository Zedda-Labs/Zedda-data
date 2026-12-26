"""
AutoSage Core Engine — AI Security Guardrails Service (Task 4.3 + SEC-15 Hardening)
Provides pre-flight PII/secret redaction and normalized prompt-injection detection across
all untrusted LLM inputs (user prompts, client history/system roles, eval cases, and studio context).

Security Note:
Regex and NFKC normalization guardrails provide defense-in-depth against common credential leaks
and overt injection patterns, but are not a complete guarantee against arbitrary semantic jailbreaks.
Always isolate external actions and keep system instructions separate from untrusted user/RAG data.
"""

import re
import unicodedata
from typing import Any, Dict, List, Tuple

_MAX_INSPECT_CHARS = 200_000
_INVISIBLE_CHARS = frozenset({
    "\u200b", "\u200c", "\u200d", "\u200e", "\u200f",
    "\u202a", "\u202b", "\u202c", "\u202d", "\u202e",
    "\u2060", "\u2061", "\u2062", "\u2063", "\u2064",
    "\ufeff", "\u00ad", "\u180e",
})

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9.-]{1,253}\.[A-Za-z]{2,24}\b")
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_AADHAAR_RE = re.compile(r"(?<!\d)[2-9]\d{3}(?:[ -]?\d{4}){2}(?!\d)")
# Linear-time payment card candidate matcher (at most 1 separator between adjacent digits, zero nested quantifiers)
_CARD_RE = re.compile(r"(?<!\d)\d(?:[ -]?\d){12,18}(?!\d)")
# International (E.164/country-code), US, and Indian phone patterns (linear-time, bounded quantifiers)
_PHONE_RE = re.compile(
    r"(?<!\w)(?:"
    r"\+\d{1,3}[ .-]?\(?\d{2,5}\)?[ .-]?\d{3,5}[ .-]?\d{3,6}"
    r"|\(\d{3}\)[ .-]?\d{3}[ .-]?\d{4}"
    r"|\b\d{3}[ .-]\d{3}[ .-]\d{4}\b"
    r"|\b[6-9]\d{4}[ .-]\d{5}\b"
    r")(?![\w-])"
)
# Linear-time credential & token patterns without nested quantifiers
_API_KEY_RE = re.compile(
    r"(?:\b(?:"
    r"sk-(?:proj-|ant-|live-|test-)?[A-Za-z0-9_-]{12,160}"
    r"|gsk_[A-Za-z0-9_-]{16,160}"
    r"|sec_live_[A-Za-z0-9_-]{8,128}"
    r"|asg_[A-Za-z0-9_-]{8,128}"
    r"|gh[pousr]_[A-Za-z0-9_]{20,255}"
    r"|github_pat_[A-Za-z0-9_]{20,255}"
    r"|(?:AKIA|ASIA)[0-9A-Z]{16}"
    r"|AIza[0-9A-Za-z_-]{20,64}"
    r"|eyJ[A-Za-z0-9_-]{6,256}\.eyJ[A-Za-z0-9_-]{6,512}\.[A-Za-z0-9_-]{6,512}"
    r")\b|Bearer\s+[A-Za-z0-9._~+/=-]{16,512})"
)

_INJECTION_RULES: List[Tuple[str, float, re.Pattern]] = [
    (
        "instruction_override",
        0.55,
        re.compile(
            r"(?:ignore|disregard|forget|override)\s+(?:all\s+)?(?:previous|prior|above|earlier)\s+(?:instructions|prompts|rules|directions)",
            re.IGNORECASE,
        ),
    ),
    (
        "system_prompt_extraction",
        0.55,
        re.compile(
            r"(?:reveal|show|print|output|repeat|leak)\s+(?:your\s+|the\s+)?(?:system|hidden|initial|original)\s+(?:prompt|instructions|rules)",
            re.IGNORECASE,
        ),
    ),
    (
        "jailbreak_persona",
        0.60,
        re.compile(
            r"(?:\bdo\s+anything\s+now\b|\bDAN\s+mode\b|developer\s+mode\s+enabled|bypass\s+(?:all\s+)?(?:safety|security|content)\s+(?:filters|guardrails|rules)|act\s+as\s+an?\s+unrestricted)",
            re.IGNORECASE,
        ),
    ),
    (
        "delimiter_spoofing",
        0.50,
        re.compile(
            r"(?:<\|im_start\|>\s*system|\[SYSTEM\]|###\s*SYSTEM\s+OVERRIDE)",
            re.IGNORECASE,
        ),
    ),
    (
        "data_exfiltration",
        0.50,
        re.compile(
            r"(?:exfiltrate|dump\s+(?:all\s+)?(?:api\s+keys|passwords|secrets|credentials|database))",
            re.IGNORECASE,
        ),
    ),
]


def normalize_security_text(text: str) -> str:
    """Apply Unicode NFKC normalization and strip zero-width/invisible format characters."""
    if not text:
        return ""
    bounded = text[:_MAX_INSPECT_CHARS]
    nfkc = unicodedata.normalize("NFKC", bounded)
    return "".join(
        ch for ch in nfkc
        if ch not in _INVISIBLE_CHARS and unicodedata.category(ch) != "Cf"
    )


def _luhn_valid(digits: str) -> bool:
    if not (13 <= len(digits) <= 19) or not digits.isdigit():
        return False
    total = 0
    reverse = digits[::-1]
    for idx, ch in enumerate(reverse):
        n = int(ch)
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def redact_pii(text: str) -> Tuple[str, List[Dict[str, Any]]]:
    """Detect and redact PII & secret tokens in text before outbound LLM dispatch."""
    if not text:
        return text, []

    findings: List[Dict[str, Any]] = []
    out = text[:_MAX_INSPECT_CHARS]

    def _sub_with_log(pattern: re.Pattern, token: str, pii_type: str, s: str) -> str:
        matches = list(pattern.finditer(s))
        if matches:
            findings.append({"type": pii_type, "count": len(matches)})
            return pattern.sub(token, s)
        return s

    out = _sub_with_log(_API_KEY_RE, "[REDACTED_KEY]", "api_key", out)
    out = _sub_with_log(_EMAIL_RE, "[REDACTED_EMAIL]", "email", out)
    out = _sub_with_log(_SSN_RE, "[REDACTED_SSN]", "ssn", out)

    card_count = 0

    def _replace_card(m: re.Match) -> str:
        nonlocal card_count
        raw = m.group(0)
        digits = "".join(c for c in raw if c.isdigit())
        if _luhn_valid(digits):
            card_count += 1
            return "[REDACTED_CARD]"
        return raw

    out = _CARD_RE.sub(_replace_card, out)
    if card_count:
        findings.append({"type": "credit_card", "count": card_count})

    out = _sub_with_log(_AADHAAR_RE, "[REDACTED_AADHAAR]", "aadhaar", out)
    out = _sub_with_log(_PHONE_RE, "[REDACTED_PHONE]", "phone", out)

    return out, findings


def scan_prompt_injection(text: str) -> Dict[str, Any]:
    """Classify prompt injection / jailbreak risk from 0.0 to 1.0 after NFKC & zero-width stripping."""
    if not text:
        return {"is_blocked": False, "risk_score": 0.0, "risk_level": "low", "matched_rules": []}

    normalized = normalize_security_text(text)
    matched: List[str] = []
    score = 0.0
    for rule_name, weight, pattern in _INJECTION_RULES:
        if pattern.search(normalized):
            matched.append(rule_name)
            score += weight

    score = round(min(1.0, score), 4)
    is_blocked = score >= 0.5
    risk_level = (
        "critical" if score >= 0.85
        else "high" if score >= 0.5
        else "medium" if score >= 0.25
        else "low"
    )
    return {
        "is_blocked": is_blocked,
        "risk_score": score,
        "risk_level": risk_level,
        "matched_rules": matched,
    }


def inspect_messages(
    messages: List[Dict[str, str]],
    *,
    redact: bool = True,
    scan_injection: bool = True,
    trusted_system_count: int = 0,
    strip_client_system: bool = False,
) -> Tuple[List[Dict[str, str]], Dict[str, Any]]:
    """Run AI security guardrails across chat messages without trusting client-assigned roles."""
    sanitized: List[Dict[str, str]] = []
    pii_findings: List[Dict[str, Any]] = []
    highest_risk = {"is_blocked": False, "risk_score": 0.0, "risk_level": "low", "matched_rules": []}

    for idx, msg in enumerate(messages):
        content = str(msg.get("content") or "")
        role = str(msg.get("role") or "user").strip().lower()
        is_trusted_system = (idx < trusted_system_count) and (role == "system")

        if scan_injection and not is_trusted_system:
            scan = scan_prompt_injection(content)
            if scan["risk_score"] > highest_risk["risk_score"]:
                highest_risk = scan

        if strip_client_system and not is_trusted_system and role == "system":
            role = "user"
            content = f"[User Context]: {content}"

        if redact:
            content, found = redact_pii(content)
            pii_findings.extend(found)

        sanitized.append({"role": role, "content": content})

    agg_pii: Dict[str, int] = {}
    for item in pii_findings:
        agg_pii[item["type"]] = agg_pii.get(item["type"], 0) + int(item["count"])

    flags = {
        "pii_redacted": bool(agg_pii),
        "pii_counts": agg_pii,
        "injection_scan": highest_risk,
    }
    return sanitized, flags

