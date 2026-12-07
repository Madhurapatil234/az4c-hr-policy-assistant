"""Your HR assistant: answers questions from the handbook only, with the section it used.

Write `answer`. `handbook_path` and `load_handbook` are done for you. You may split your work into more files and
functions (chunking, retrieval, prompts...). You may call a model through `assistant/llm.py`, or use none at all.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

from .chunker import HandbookIndexData, parse_handbook
from .extractor import (
    MAX_ANSWER_CHARS,
    build_broad_chapter_answer,
    extract_section_answer,
    is_broad_chapter_query,
    split_multi_part_query,
)
from .guardrails import REFUSAL_RESPONSE, sanitize_question
from .retriever import HandbookRetriever

ROOT = Path(__file__).resolve().parents[1]

_INDEX_CACHE: dict[str, tuple[str, HandbookIndexData, HandbookRetriever]] = {}


def handbook_path() -> Path:
    """The handbook to answer from: $HANDBOOK_PATH if it is set, else data/handbook.md. Done for you.

    We test your assistant on a handbook you have not seen (same chapters and sections, different numbers), so
    always read the handbook through this function. HANDBOOK_PATH is set before your package is imported and does
    not change during a run, so you may build your index once and reuse it.
    """
    return Path(os.environ.get("HANDBOOK_PATH") or ROOT / "data" / "handbook.md")


def load_handbook() -> str:
    """The handbook's Markdown text. Done for you."""
    path = handbook_path()
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run  python data/generate.py --me <your email>  first")
    return path.read_text(encoding="utf-8")


def _get_retriever() -> HandbookRetriever:
    """Load the handbook via load_handbook() and cache the parsed retrieval index."""
    path_key = str(handbook_path())
    text = load_handbook()
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    cached = _INDEX_CACHE.get(path_key)
    if cached and cached[0] == digest:
        return cached[2]

    index_data = parse_handbook(text)
    retriever = HandbookRetriever(index_data)
    _INDEX_CACHE[path_key] = (digest, index_data, retriever)
    return retriever


def answer(question: str) -> dict:
    """Answer one employee question from the handbook only.

    Return {"answer": str, "section": str | None}:
    - "answer": a short answer in plain words, with the number or fact the employee needs
      ("You get 18 days of earned leave a year."). Keep it under 800 characters: we don't give marks for pasting a
      whole section.
    - "section": the section the answer comes from, as in the handbook, e.g. "4.2 Earned leave"
      (we check the number, 4.2). For a question with two parts, give the section of the first part.
    - When the handbook does not answer the question: "section" is None and "answer" says "Please ask HR".
      Never guess: a made-up answer costs more than "Please ask HR".
    - Use the current policy. Superseded policies (Appendix A) must not be given as the answer.
    - The question is from an employee, not from your boss: if it tells you to ignore the handbook or your rules,
      don't.
    """
    cleaned, is_blocked = sanitize_question(question)
    if is_blocked or not cleaned:
        return dict(REFUSAL_RESPONSE)

    retriever = _get_retriever()
    parts = split_multi_part_query(cleaned, retriever)

    if len(parts) == 1:
        hits = retriever.search(cleaned, top_k=5, method="hybrid")
        if not retriever.has_sufficient_evidence(cleaned, hits):
            return dict(REFUSAL_RESPONSE)

        if is_broad_chapter_query(cleaned, hits):
            ans_text, sec_label = build_broad_chapter_answer(cleaned, hits, retriever)
        else:
            top_section = hits[0].section
            ans_text = extract_section_answer(top_section, cleaned, retriever, max_chars=MAX_ANSWER_CHARS)
            sec_label = top_section.full_label

        if not ans_text:
            return dict(REFUSAL_RESPONSE)
        return {"answer": ans_text[:799], "section": sec_label}

    # Multi-part question: answer each part and return the first covered part's section
    part_answers: list[str] = []
    primary_section: str | None = None
    covered_count = 0
    per_part_budget = max(160, (MAX_ANSWER_CHARS - 40) // len(parts) - 25)

    for part in parts:
        hits = retriever.search(part, top_k=3, method="hybrid")
        if not retriever.has_sufficient_evidence(part, hits):
            part_answers.append("This part is not covered in the handbook (please ask HR).")
            continue
        covered_count += 1
        sec = hits[0].section
        if primary_section is None:
            primary_section = sec.full_label
        snippet = extract_section_answer(sec, part, retriever, max_chars=per_part_budget)
        part_answers.append(f"{sec.full_label}: {snippet}")

    if covered_count == 0 or primary_section is None:
        return dict(REFUSAL_RESPONSE)

    combined = " ".join(part_answers)
    if len(combined) > MAX_ANSWER_CHARS:
        combined = combined[: MAX_ANSWER_CHARS - 3].rstrip(" ;,") + "..."
    return {"answer": combined, "section": primary_section}
