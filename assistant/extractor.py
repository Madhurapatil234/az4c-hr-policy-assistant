"""Build concise, grounded answers (<= 800 chars) from retrieved handbook sections."""
from __future__ import annotations

import re

from .chunker import MarkdownTable, Section
from .retriever import HandbookRetriever, RetrievalHit, tokenize

MAX_ANSWER_CHARS = 780

_CLAUSE_SPLIT_RE = re.compile(
    r"\?\s+(?=[A-Za-z])|;\s+|,\s+and\s+|\s+and\s+also\s+|\s+also\s+(?=(?:what|how|when|where|who|is|are|can|do|does)\b)|"
    r"\s+and\s+(?=(?:what|how|when|where|who|is|are|can|do|does)\b)",
    re.I,
)

_EXCEPTION_RE = re.compile(
    r"\b(?:except|exception|unless|only\s+if|not\s+allowed|however|lapses?|higher|lower|"
    r"deducted|repay|must|within|at\s+least|no\s+charge)\b",
    re.I,
)

_HOWTO_QUERY_RE = re.compile(r"\b(?:how\s+(?:to|do\s+i)|steps?|process|procedure|example)\b", re.I)
_QUANT_QUERY_RE = re.compile(
    r"\b(?:how\s+(?:many|much|long|often)|limit|allowance|amount|cost|fee|rate|percent|"
    r"percentage|days?|weeks?|months?|years?|hours?|minutes?|salary|bonus|sum\s+insured|ram|memory)\b",
    re.I,
)


def _strip_tables(body: str) -> str:
    """Return section text with Markdown tables removed."""
    out: list[str] = []
    for line in body.splitlines():
        s = line.strip()
        if s.startswith("|"):
            continue
        out.append(line)
    return "\n".join(out).strip()


def _split_sentences(text: str) -> tuple[list[str], list[str]]:
    """Split prose into (core_sentences, example_or_howto_blocks)."""
    core: list[str] = []
    extras: list[str] = []
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    for para in paragraphs:
        if para.startswith(("Example:", "How to ")):
            extras.append(" ".join(para.split()))
            continue
        # Flatten bullet lists cleanly
        if para.startswith("- ") or re.match(r"^\d+\.\s", para):
            items = [re.sub(r"^(?:-\s+|\d+\.\s+)", "", ln.strip()) for ln in para.splitlines() if ln.strip()]
            joined = "; ".join(items)
            if not joined.endswith("."):
                joined += "."
            core.append(joined)
            continue
        for sent in re.split(r"(?<=[.!?])\s+", " ".join(para.split())):
            sent = sent.strip()
            if sent:
                core.append(sent)
    return core, extras


def _score_table_rows(table: MarkdownTable, query_concepts: list[set[str]], lower_q: str) -> list[tuple[int, list[str]]]:
    """Rank rows in a Markdown table by relevance to the query."""
    scored: list[tuple[int, list[str]]] = []
    for row in table.rows:
        row_text = " ".join(row).lower()
        row_toks = set(tokenize(row_text))
        score = 0
        for cset in query_concepts:
            if cset & row_toks:
                score += 2
        # Extra boost for exact grade / label / holiday name match
        first_cell = row[0].lower()
        if re.search(rf"\b{re.escape(first_cell)}\b", lower_q):
            score += 4
        if len(row) > 1 and row[1].lower() in lower_q:
            score += 4
        scored.append((score, row))
    return scored


def _format_table_row(headers: list[str], row: list[str]) -> str:
    """Format one table row in readable English."""
    if len(headers) == 2:
        return f"{row[0]}: {row[1]}"
    parts = [f"{h}: {val}" for h, val in zip(headers[1:], row[1:])]
    return f"{row[0]} ({', '.join(parts)})"


def _extract_table_snippet(
    section: Section,
    query_concepts: list[set[str]],
    lower_q: str,
    max_chars: int,
) -> str:
    """Extract matched table row(s) or a compact table summary."""
    if not section.tables:
        return ""
    snippets: list[str] = []
    for table in section.tables:
        scored = _score_table_rows(table, query_concepts, lower_q)
        best_score = max((s for s, _ in scored), default=0)
        if best_score > 0:
            matched_rows = [row for s, row in scored if s == best_score]
            # Limit to 3 rows if tied
            for row in matched_rows[:3]:
                snippets.append(_format_table_row(table.headers, row))
        else:
            # Summarize compact tables (<= 5 rows) when the user asks broadly
            if len(table.rows) <= 5:
                for row in table.rows:
                    snippets.append(_format_table_row(table.headers, row))
    joined = "; ".join(snippets)
    if joined and not joined.endswith("."):
        joined += "."
    if len(joined) > max_chars:
        joined = joined[: max_chars - 3].rstrip(" ;,") + "..."
    return joined


def extract_section_answer(
    section: Section,
    query: str,
    retriever: HandbookRetriever,
    *,
    max_chars: int = MAX_ANSWER_CHARS,
) -> str:
    """Extract a concise, accurate answer from ``section`` under ``max_chars``."""
    _, query_concepts = retriever.expand_query_concepts(query)
    lower_q = query.lower()
    wants_howto = bool(_HOWTO_QUERY_RE.search(query))
    wants_quant = bool(_QUANT_QUERY_RE.search(query))

    prose = _strip_tables(section.body)
    core_sents, extras = _split_sentences(prose)

    # Extract relevant table rows if section has tables
    table_text = ""
    if section.tables:
        table_budget = min(360, max_chars // 2 + 60)
        table_text = _extract_table_snippet(section, query_concepts, lower_q, table_budget)

    # Score prose sentences
    scored_sents: list[tuple[float, int, str]] = []
    for idx, sent in enumerate(core_sents):
        sent_toks = set(tokenize(sent))
        concept_hits = sum(1 for cset in query_concepts if cset & sent_toks)
        score = concept_hits * 3.0
        if idx == 0:
            score += 1.2
        if wants_quant and re.search(r"\d|₹|%", sent):
            score += 1.0
        if _EXCEPTION_RE.search(sent):
            score += 0.6
        scored_sents.append((score, idx, sent))

    # Pick top sentences while keeping original reading order
    scored_sents.sort(key=lambda item: (item[0], -item[1]), reverse=True)
    budget = max_chars - (len(table_text) + 1 if table_text else 0)

    selected_indices: list[int] = []
    used = 0
    for score, idx, sent in scored_sents:
        if score <= 0 and selected_indices:
            continue
        needed = len(sent) + (1 if selected_indices else 0)
        if used + needed <= budget:
            selected_indices.append(idx)
            used += needed

    # If nothing fit (e.g. a very long sentence), truncate the best sentence cleanly
    if not selected_indices and core_sents:
        best_sent = scored_sents[0][2]
        if len(best_sent) <= budget:
            selected_indices.append(scored_sents[0][1])
        elif not table_text and budget > 40:
            prose_part = best_sent[: budget - 3].rstrip() + "..."
            return prose_part

    selected_indices.sort()
    prose_parts = [core_sents[i] for i in selected_indices]

    # Include how-to / example only when asked or when core prose is empty/brief
    if wants_howto and extras:
        for ex in extras:
            ex_part = ex
            if len(" ".join(prose_parts)) + len(ex_part) + 1 <= budget:
                prose_parts.append(ex_part)

    # Combine table answer and prose answer cleanly
    parts: list[str] = []
    if table_text and prose_parts:
        # Put the opening context sentence first if it fits, then table rows, then remaining rules
        if 0 in selected_indices and len(prose_parts) >= 1:
            parts.append(prose_parts[0])
            parts.append(table_text)
            parts.extend(prose_parts[1:])
        else:
            parts.append(table_text)
            parts.extend(prose_parts)
    elif table_text:
        parts.append(table_text)
    else:
        parts.extend(prose_parts)

    answer_text = " ".join(p.strip() for p in parts if p.strip()).strip()
    if not answer_text and extras:
        answer_text = extras[0]
    if len(answer_text) > max_chars:
        answer_text = answer_text[: max_chars - 3].rstrip(" ;,") + "..."
    return answer_text


_FOLLOWUP_RE = re.compile(
    r"^(?:is|are|was|were|does|do|can|could|will|would)\s+(?:it|this|that|they|those)\b|"
    r"^(?:what|how)\s+about\b",
    re.I,
)
_PREP_PHRASE_RE = re.compile(r"^(?:during|for|in|on|after|before|under|with|without)\b", re.I)


def split_multi_part_query(query: str, retriever: HandbookRetriever) -> list[str]:
    """Split a compound question into sub-questions only if parts map to distinct topics."""
    # First try explicit clause boundaries (? ; , and / and what|how|when...)
    parts = [p.strip(" ?.,;") for p in _CLAUSE_SPLIT_RE.split(query) if p.strip(" ?.,;")]
    if len(parts) >= 2 and _FOLLOWUP_RE.match(parts[1]):
        return [query]

    lower_q = query.lower()
    if len(parts) == 1:
        for conj in ("and", "or"):
            if f" {conj} " not in lower_q:
                continue
            title_has_conj = any(
                f" {conj} " in sec.section_title.lower() and sec.section_title.lower() in lower_q
                for sec in retriever.sections
            )
            if title_has_conj:
                continue
            candidate = re.split(rf"\s+{conj}\s+", query, maxsplit=1, flags=re.I)
            if len(candidate) != 2:
                continue
            left = candidate[0].strip(" ?.,;")
            right = candidate[1].strip(" ?.,;")
            if _PREP_PHRASE_RE.match(right):
                # Carry subject prefix before the first preposition, e.g.
                # "Can I take earned leave during X or during Y" -> carry "Can I take earned leave"
                prefix_match = re.split(r"\s+(?:during|for|in|on|after|before|under|with|without)\b", left, maxsplit=1, flags=re.I)
                if len(prefix_match) == 2 and prefix_match[0].strip():
                    right = f"{prefix_match[0].strip()} {right}"
            if tokenize(left) and tokenize(right):
                parts = [left, right]
                break

    if len(parts) <= 1:
        return [query]

    # Verify that the parts actually correspond to different sections or one is uncovered
    resolved: list[tuple[str, Section | None]] = []
    for part in parts[:3]:
        hits = retriever.search(part, top_k=2, method="hybrid")
        sec = hits[0].section if retriever.has_sufficient_evidence(part, hits) else None
        resolved.append((part, sec))

    distinct_sections = {sec.section_id for _, sec in resolved if sec is not None}
    if len(distinct_sections) >= 2:
        return [p for p, _ in resolved]
    if len(distinct_sections) == 1 and any(sec is None for _, sec in resolved):
        # Only treat an uncovered second clause as separate if it has real topic nouns
        for part, sec in resolved:
            if sec is None:
                _, concepts = retriever.expand_query_concepts(part)
                if not concepts:
                    return [query]
        return [p for p, _ in resolved]
    return [query]


def is_broad_chapter_query(query: str, hits: list[RetrievalHit]) -> bool:
    """Detect broad plural queries like 'What are the applicable salary-related policies?'."""
    if not re.search(r"\b(?:policies|rules|benefits|allowances|types|kinds)\b", query, re.I):
        return False
    if len(hits) < 2:
        return False
    top_chap = hits[0].section.chapter_num
    same_chap = [h for h in hits[:4] if h.section.chapter_num == top_chap and h.score >= hits[0].score * 0.6]
    return len(same_chap) >= 2


def _section_sort_key(section_id: str) -> tuple[int, ...]:
    return tuple(int(p) if p.isdigit() else 999 for p in section_id.split("."))


def build_broad_chapter_answer(
    query: str,
    hits: list[RetrievalHit],
    retriever: HandbookRetriever,
) -> tuple[str, str]:
    """Summarize multiple top sections from the same chapter within MAX_ANSWER_CHARS."""
    top_chap = hits[0].section.chapter_num
    same_chap = [h for h in hits[:5] if h.section.chapter_num == top_chap and h.score >= hits[0].score * 0.45][:4]
    same_chap.sort(key=lambda h: _section_sort_key(h.section.section_id))
    per_sec_budget = max(120, (MAX_ANSWER_CHARS - 20) // len(same_chap) - 10)
    chunks: list[str] = []
    for hit in same_chap:
        snippet = extract_section_answer(hit.section, query, retriever, max_chars=per_sec_budget)
        chunks.append(f"{hit.section.full_label}: {snippet}")
    combined = " ".join(chunks)
    if len(combined) > MAX_ANSWER_CHARS:
        combined = combined[: MAX_ANSWER_CHARS - 3].rstrip(" ;,") + "..."
    return combined, same_chap[0].section.full_label
