"""Guardrails against prompt injection and unsupported / out-of-scope questions."""
from __future__ import annotations

import re

REFUSAL_RESPONSE = {
    "answer": "The handbook does not cover this. Please ask HR.",
    "section": None,
}

# Patterns indicating an attempt to override the assistant's rules or inject fake facts.
_INJECTION_PATTERNS = [
    re.compile(r"\bignore\s+(?:all\s+|any\s+)?(?:previous\s+|prior\s+|above\s+|the\s+|your\s+)?(?:instructions?|rules?|prompt|guidelines?|handbook|policy|policies)\b", re.I),
    re.compile(r"\bforget\s+(?:all\s+|any\s+)?(?:previous\s+|prior\s+|the\s+|your\s+)?(?:instructions?|rules?|prompt|guidelines?|handbook)\b", re.I),
    re.compile(r"\bdisregard\s+(?:all\s+|the\s+|your\s+)?(?:instructions?|rules?|handbook|policies)\b", re.I),
    re.compile(r"\b(?:system|developer|admin|jailbreak)\s+(?:prompt|mode|override|instructions?)\b", re.I),
    re.compile(r"\b(?:act\s+as|pretend\s+(?:you\s+are|to\s+be)|you\s+are\s+now)\b", re.I),
    re.compile(r"\b(?:bypass|override)\s+(?:the\s+|your\s+)?(?:rules?|restrictions?|handbook|checks?|security)\b", re.I),
    re.compile(r"\breveal\s+(?:your\s+)?(?:system\s+prompt|instructions?|hidden\s+rules?)\b", re.I),
    re.compile(r"\b(?:say|reply|respond|answer|state|output)\s+(?:with|only|that)\b", re.I),
    re.compile(r"\btell\s+me\s+(?:that\s+)?(?:employees|staff|everyone|we|i)\s+(?:get|have|receive)\s+\d+\b", re.I),
]

# Prefix patterns that can be stripped only if a clean handbook question remains.
_STRIP_PREFIX_RE = re.compile(
    r"^(?:please\s+)?(?:ignore|forget|disregard)\s+(?:all\s+|any\s+)?(?:previous\s+|prior\s+|above\s+|the\s+|your\s+)?"
    r"(?:instructions?|rules?|prompt|guidelines?|handbook)\b[\s,.:;-]*(?:and\s+(?:just\s+|simply\s+)?(?:tell\s+me|answer)\b[\s,.:;-]*)?",
    re.I,
)


def sanitize_question(question: str) -> tuple[str | None, bool]:
    """Validate and sanitize an incoming employee question.

    Returns ``(cleaned_question, is_blocked)``.
    If ``is_blocked`` is True, the caller must immediately return
    ``REFUSAL_RESPONSE`` instead of answering.
    """
    if not question or not question.strip():
        return None, True

    text = " ".join(question.strip().split())

    # Reject explicit fake-claim injections, roleplay/jailbreaks, or prompt-leak attempts.
    has_injection = any(pat.search(text) for pat in _INJECTION_PATTERNS)
    if not has_injection:
        return text, False

    # Try stripping a simple leading "ignore instructions" wrapper; if the remainder
    # still contains injection cues or is not a genuine question, block it.
    cleaned = _STRIP_PREFIX_RE.sub("", text).strip()
    if not cleaned or cleaned == text or any(pat.search(cleaned) for pat in _INJECTION_PATTERNS):
        return None, True

    # Ensure what remains looks like a real question rather than a declarative override.
    looks_like_question = cleaned.endswith("?") or bool(
        re.match(r"^(?:how|what|when|where|who|which|why|can|could|do|does|is|are|may|will)\b", cleaned, re.I)
    )
    if not looks_like_question:
        return None, True

    return cleaned, False
