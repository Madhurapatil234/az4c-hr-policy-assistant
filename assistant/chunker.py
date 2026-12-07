"""Parse the HR handbook Markdown into structured section chunks and abbreviations."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

CHAPTER_RE = re.compile(r"^##\s+(?:(\d+)\.\s+(.+)|Appendix\s+([A-Z]):\s+(.+))$")
SECTION_RE = re.compile(r"^###\s+([A-Z]\.\d+|\d+\.\d+)\s+(.+)$")
ABBR_LINE_RE = re.compile(r"^-\s+([A-Za-z0-9&/]+)\s*:\s*(.+?)(?:\s*\([^)]*\))?\.?\s*$")


@dataclass(frozen=True)
class MarkdownTable:
    """A parsed Markdown table within a handbook section."""

    headers: list[str]
    rows: list[list[str]]


@dataclass(frozen=True)
class Section:
    """A single numbered section (e.g. '4.2 Earned leave') from the handbook."""

    chapter_num: str
    chapter_title: str
    section_id: str
    section_title: str
    body: str
    is_superseded: bool = False
    is_abbreviation: bool = False
    tables: tuple[MarkdownTable, ...] = field(default_factory=tuple)

    @property
    def full_label(self) -> str:
        """Return the exact section label format expected by callers."""
        return f"{self.section_id} {self.section_title}"


@dataclass(frozen=True)
class HandbookIndexData:
    """Parsed handbook sections plus dynamically extracted abbreviations."""

    sections: list[Section]
    active_sections: list[Section]
    abbreviations: dict[str, str]


def _parse_tables(lines: list[str]) -> list[MarkdownTable]:
    """Extract Markdown tables from a list of section body lines."""
    tables: list[MarkdownTable] = []
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s\-:|]+\|$", lines[i + 1].strip()):
            headers = [cell.strip() for cell in line.strip("|").split("|")]
            rows: list[list[str]] = []
            j = i + 2
            while j < len(lines) and lines[j].strip().startswith("|"):
                cells = [cell.strip() for cell in lines[j].strip().strip("|").split("|")]
                if len(cells) == len(headers):
                    rows.append(cells)
                j += 1
            if headers and rows:
                tables.append(MarkdownTable(headers=headers, rows=rows))
            i = j
            continue
        i += 1
    return tables


def _parse_abbreviations(body: str) -> dict[str, str]:
    """Extract abbreviation -> expansion pairs from Appendix B."""
    abbreviations: dict[str, str] = {}
    for raw_line in body.splitlines():
        match = ABBR_LINE_RE.match(raw_line.strip())
        if not match:
            continue
        short = match.group(1).strip().lower()
        meaning = match.group(2).strip().lower()
        # Trim explanatory clauses after a comma (e.g. "cost to company, the annual fixed salary")
        meaning = meaning.split(",")[0].strip()
        if short and meaning:
            abbreviations[short] = meaning
            if "&" in short:
                abbreviations[short.replace("&", "")] = meaning
    return abbreviations


def parse_handbook(markdown_text: str) -> HandbookIndexData:
    """Split handbook Markdown text into numbered Section chunks.

    Chapter introductions and the table of contents are not emitted as chunks
    because answers must reference numbered sections (e.g., '4.2 Earned leave').
    Appendix A sections are marked ``is_superseded=True`` so retrieval can
    exclude them from current-policy answers.
    """
    sections: list[Section] = []
    chapter_num = ""
    chapter_title = ""
    current_sid: str | None = None
    current_stitle: str = ""
    current_lines: list[str] = []

    def flush_section() -> None:
        if current_sid is None:
            return
        body = "\n".join(current_lines).strip()
        is_superseded = (
            chapter_num.upper() == "A"
            or "superseded" in chapter_title.lower()
            or "superseded" in current_stitle.lower()
        )
        is_abbr = chapter_num.upper() == "B" or current_sid.upper() == "B.1"
        tables = tuple(_parse_tables(current_lines))
        sections.append(
            Section(
                chapter_num=chapter_num,
                chapter_title=chapter_title,
                section_id=current_sid,
                section_title=current_stitle,
                body=body,
                is_superseded=is_superseded,
                is_abbreviation=is_abbr,
                tables=tables,
            )
        )

    for line in markdown_text.splitlines():
        chap_match = CHAPTER_RE.match(line.strip())
        if chap_match:
            flush_section()
            current_sid = None
            current_stitle = ""
            current_lines = []
            if chap_match.group(1) is not None:
                chapter_num = chap_match.group(1).strip()
                chapter_title = chap_match.group(2).strip()
            else:
                chapter_num = chap_match.group(3).strip()
                chapter_title = f"Appendix {chapter_num}: {chap_match.group(4).strip()}"
            continue

        sec_match = SECTION_RE.match(line.strip())
        if sec_match:
            flush_section()
            current_sid = sec_match.group(1).strip()
            current_stitle = sec_match.group(2).strip()
            current_lines = []
            continue

        if current_sid is not None:
            current_lines.append(line)

    flush_section()

    abbreviations: dict[str, str] = {}
    for sec in sections:
        if sec.is_abbreviation:
            abbreviations.update(_parse_abbreviations(sec.body))

    active_sections = [s for s in sections if not s.is_superseded and not s.is_abbreviation]
    return HandbookIndexData(
        sections=sections,
        active_sections=active_sections,
        abbreviations=abbreviations,
    )
