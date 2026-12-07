<<<<<<< HEAD
# AZ4C Campus Assignment, Level 4: HR Policy Assistant

## 1. Project Overview

This project implements an accurate, zero-hallucination **HR Policy Assistant** for **Tarangini Softworks** (AZ4C Campus Challenge – Level 4). Given an employee question, `assistant.answer(question)` retrieves the relevant section(s) from the dynamically loaded 25-chapter Markdown handbook (`load_handbook()`), extracts a concise answer under 800 characters with the exact policy numbers and section citation, and returns `"The handbook does not cover this. Please ask HR."` (`section: None`) whenever supporting evidence is missing or a prompt tries to override the rules.

## 2. Business Problem

Tarangini Softworks has 1,200 employees and a 25-chapter HR handbook covering over 100 numbered sections, tables, exceptions, worked examples, and superseded historical policies in Appendix A. Employees repeatedly ask HR everyday questions (leaves, WFH, travel limits, notice period, insurance, payroll). HR needs an assistant that:

1. Answers **only from the handbook**, never from general knowledge or guesswork.
2. Cites the exact **section number and name** (e.g. `"4.2 Earned leave"`).
3. Refuses safely with **`"Please ask HR"`** when the handbook does not cover the question.
4. Uses **current policies** and ignores superseded policies in Appendix A.
5. Handles **tables, numbers, percentages, exceptions, and multi-part questions**, while resisting prompt-injection attempts.

## 3. Features

- **Dynamic handbook loading:** Always reads `$HANDBOOK_PATH` or `data/handbook.md` via `load_handbook()` and caches the parsed index by content hash.
- **Section-aware Markdown chunking (`assistant/chunker.py`):** Preserves numbered sections (`X.Y Title`), parses Markdown tables cleanly, excludes `Appendix A` superseded policies from active retrieval, and dynamically parses `Appendix B` abbreviations (`CL`, `EL`, `SL`, `LWP`, `WFH`, `F&F`, `CTC`, `IC`).
- **Hybrid retrieval (`assistant/retriever.py`):** Combines Okapi BM25, TF-IDF (unigram + bigram) cosine similarity, general HR synonym/abbreviation expansion, and title/phrase weighting.
- **Table & multi-part extraction (`assistant/extractor.py`):** Extracts exact grade/status rows from tables alongside exception clauses (e.g. 15% Mumbai/Delhi/Bengaluru hotel uplift), splits compound multi-part questions while citing the first part's section, and summarizes broad chapter-level policy queries under 800 characters.
- **Guardrails against hallucination & prompt injection (`assistant/guardrails.py` & `has_sufficient_evidence`):** Rejects uncovered topics (e.g. gym, railway bus, CEO salary, intern salary) and blocks override/jailbreak prompts.

## 4. Technologies Used

- **Python 3.10+** (tested on **Python 3.12.6**)
- **Python Standard Library only** for the assistant (`re`, `math`, `hashlib`, `json`, `dataclasses`, `pathlib`, `os`, `sys`) — no external API keys, paid services, or heavy ML downloads required
- **`pytest`** for automated testing (`tests/test_sample.py` and `tests/test_assistant.py`)

## 5. Project Structure

```text
AZ4C-CAMPUS-L4-hr-assistant-starter/
├── assistant/
│   ├── __init__.py       # Exports answer()
│   ├── __main__.py       # CLI runner: python -m assistant "<question>"
│   ├── chunker.py        # Markdown section parser, table parser, Appendix A/B handling
│   ├── extractor.py      # Table-aware extractive answer builder & multi-part splitter
│   ├── guardrails.py     # Prompt-injection defense & refusal response
│   ├── llm.py            # Starter OpenAI-compatible client (optional, untouched)
│   └── retriever.py      # BM25, TF-IDF, and Hybrid retrieval + evidence check
├── data/
│   └── generate.py       # Generates personal data/handbook.md and data/sample_qa.json
├── tests/
│   ├── eval_questions.json  # 26-question research evaluation set
│   ├── test_assistant.py    # 40 additional pytest cases covering all L4 edge cases
│   └── test_sample.py       # Original 8 company-provided sample tests
├── conftest.py
├── RESEARCH.md           # Empirical chunking/retrieval comparison & test accuracy
├── requirements.txt      # Minimal dependencies (pytest)
├── .gitignore
└── README.md
```

## 6. Python Installation Requirements

- **Python 3.10 or newer** (verified with Python 3.12.6 on Windows).
- `pip` and `venv` included with standard Python.

## 7. Virtual Environment Setup

```bash
# Windows (PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
```

## 8. Dependency Installation

```bash
pip install -r requirements.txt
```

## 9. Personal Handbook Generation Command

Generate your personal handbook (`data/handbook.md`) and sample questions (`data/sample_qa.json`) using the email your AZ4C invitation was sent to (do not edit or commit the generated files):

```bash
python data/generate.py --me your.email@example.com
```

## 10. How to Run the Assistant

Run a single question from the terminal:

```bash
python -m assistant "How many earned leaves do I get?"
```

Or call `answer()` from Python:

```python
from assistant import answer

print(answer("How many earned leaves do I get?"))
```

To test against a custom handbook file without modifying `data/handbook.md`, set `HANDBOOK_PATH`:

```bash
# PowerShell
$env:HANDBOOK_PATH="path/to/other_handbook.md"; python -m assistant "How long is probation?"
```

## 11. How to Run Pytest

```bash
python -m pytest -v
```

All 48 tests (8 original sample tests in `tests/test_sample.py` + 40 comprehensive tests in `tests/test_assistant.py`) run offline in under 1 second.

## 12. Actual Usage Examples (from Generated Handbook)

```text
Q: How many casual leaves do I get in a year?
-> section: "4.1 Casual leave"
-> answer:  "Every employee gets 7 days of casual leave (CL) in a leave year. Casual leave is for short personal needs, such as a family function or an errand that cannot wait. You can take at most 2 days of casual leave at a stretch. Unused casual leave lapses on 31 December: it cannot be carried forward or encashed. Interns get half the casual leave of employees."

Q: What is the hotel limit per night for grade G2 in India?
-> section: "6.2 Domestic travel allowances"
-> answer:  "For travel inside India, you receive a daily allowance for food and local costs, and the company pays your hotel up to a limit per night. G2 (Who: Senior associates, Daily allowance: ₹1,000, Hotel limit per night: ₹5,000). The limits depend on your grade: In Mumbai, Delhi and Bengaluru, the hotel limits above are 15% higher. The daily allowance is paid for each night away from your base location."

Q: Is there a free bus from the railway station to the office?
-> section: None
-> answer:  "The handbook does not cover this. Please ask HR."

Q: Under the 2023 policy how many days a week can I work from home?
-> section: "5.1 Hybrid work policy"
-> answer:  "This policy applies from 1 April 2025 and replaces the 2023 policy in Appendix A.1. You may work from home up to 3 days a week, but not on the anchor day, Wednesday, when everyone comes to the office. On all other days you work from the office. Record your work-from-home days on the HR portal by the previous evening. Unused work-from-home days do not carry over to the next week. New joiners work from the office for their first 2 weeks."
```

## 13. Challenges Faced

1. **Title-word collisions across sibling sections:** Asking `"How long is probation?"` initially matched `13.4 Long service awards` because `"long"` appeared in `13.4`'s title and `"Probation"` appeared in Chapter 13's name. Solved by weighting `section_title` (3x) separately from `chapter_title` (1x) and stripping interrogative `"how long/many/much/often"` modifiers before scoring.
2. **Separating true coverage from shared filler words:** Questions like `"Is there a free bus from the railway station?"` or `"What is the monthly salary of an intern?"` share common words (`free`, `office`, `salary`, `intern`) with the handbook without actually being answered. Solved by checking document-frequency gaps for unseen topic terms and requiring single-section concept coverage.
3. **Abbreviation disambiguation (`WFH`):** Expanding `WFH` to `"work from home"` initially boosted `5.3 Home internet allowance` because `"home"` was in `5.3`'s title. Solved with an exact phrase-frequency bonus (`"work from home"`) that cleanly prioritizes `5.1 Hybrid work policy`.
4. **Tables, exceptions, and multi-part limits:** Preserving both table row values and conditional footnotes (like `6.2`'s 15% city uplift) and splitting compound queries only when halves map to distinct sections, all while staying under 800 characters.

## 14. Limitations

- **Vocabulary coverage:** Relies on rule-based stemming, Appendix B abbreviations, and general HR synonyms rather than dense neural embeddings; unusual slang or distant paraphrases without shared concepts could trigger `"Please ask HR"`.
- **No dynamic arithmetic:** Reports both base figures and percentage modifiers (e.g., `₹8,000` and `15% higher in Mumbai, Delhi and Bengaluru`) rather than computing derived rupee totals.
- **Fixed chapter heuristics for broad queries:** Broad summaries (`"salary-related policies"`) summarize up to 4 matching sections within one chapter to fit the 800-character limit.

## 15. Future Improvements

- Optionally connect `assistant/llm.py` for natural paraphrased synthesis on multi-part/arithmetic queries when `LLM_BASE_URL` / `LLM_API_KEY` are configured, guarded by post-generation fact/number verification against the retrieved section.
- Evaluate lightweight local embeddings or a small cross-encoder re-ranker for harder unseen paraphrases.

## 16. Honest AI Tools Usage Statement

AI tools, including ChatGPT and AI-powered coding assistants, were used during the development of this project for:

Understanding project requirements.

Exploring Python implementation approaches.

Designing the project architecture.

Improving code structure and readability.

Debugging and resolving errors.

Preparing test cases and documentation.

Understanding retrieval techniques and system functionality.

The implementation was tested using the generated HR handbook and pytest. The code, project structure, and implementation decisions were reviewed during development.
