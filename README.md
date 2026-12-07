# HR Policy Assistant | AZ4C Campus Challenge – Level 4

A Python-based HR Policy Assistant designed to help employees get accurate, section-referenced answers from a company HR handbook.

**Built for:** Tarangini Softworks  
**Challenge:** AZ4C Campus Challenge – Level 4  
**Technology:** Python | Information Retrieval | NLP Concepts | Pytest

---

## 1. Project Overview

Employees often need quick answers about company policies, including leaves, work-from-home rules, travel allowances, insurance, payroll and notice periods. Finding the correct information in a large HR handbook can take time and may require repeated communication with the HR department.

To address this problem, I developed an **HR Policy Assistant** that retrieves relevant information from a 25-chapter Markdown handbook and provides concise, evidence-based answers with exact section references.

The assistant is designed around one important principle:

**If the handbook does not provide sufficient information, the assistant should not guess. It should direct the employee to HR.**

The system also handles policy exceptions, tables, historical policies and prompt-injection attempts.

## 2. Business Problem

Tarangini Softworks has approximately 1,200 employees and an HR handbook containing 25 chapters, numbered sections, policy tables, exceptions and historical policy information.

The challenge was to build an assistant that could:

- Answer employee questions using only the supplied handbook.
- Retrieve the correct policy instead of matching only common keywords.
- Provide the exact section number and section name.
- Handle tables, numerical limits, percentages and exceptions.
- Distinguish current policies from superseded policies.
- Handle questions containing multiple policy-related parts.
- Refuse unsupported questions instead of generating misleading answers.
- Resist attempts to override its instructions through prompt injection.

## 3. Key Features

### Evidence-Based Answering
Retrieves information from the dynamically loaded handbook instead of relying on general knowledge.

### Hybrid Information Retrieval
Combines BM25 keyword ranking with TF-IDF unigram and bigram similarity to improve relevant section retrieval.

### Section-Aware Document Processing
Identifies numbered headings, preserves section information and processes Markdown tables.

### Policy Version Handling
Excludes superseded policies in Appendix A from active policy retrieval and prioritizes current policy information.

### Table and Exception Handling
Extracts relevant table rows and associated exceptions, including grade-based allowances and location-specific limits.

### Multi-Part Question Handling
Identifies compound questions and retrieves information relevant to their individual parts.

### Prompt-Injection Protection
Uses guardrails to prevent user instructions from overriding the assistant's handbook-only answering rules.

### Safe Fallback Responses
When sufficient supporting information is unavailable, the assistant returns:

`The handbook does not cover this. Please ask HR.`

## 4. Technical Architecture

The project follows a modular Python architecture, with separate components for document processing, retrieval, answer extraction and safety checks.

```text
                Employee Question
                       |
                       v
              Input & Guardrails
                       |
                       v
                Query Processing
                       |
                       v
              Hybrid Retrieval
                /          \
               v            v
             BM25         TF-IDF
                \          /
                 \        /
                  v      v
              Relevant Sections
                       |
                       v
              Evidence Validation
                       |
                +------+------+
                |             |
             Sufficient     Insufficient
              Evidence       Evidence
                |             |
                v             v
          Answer Builder   Ask HR Response
                |
                v
          Section Citation
                |
                v
             Final Answer
```

### Main Components

| File | Responsibility |
|---|---|
| `assistant/__init__.py` | Exposes the main `answer()` function |
| `assistant/__main__.py` | Provides command-line execution |
| `assistant/chunker.py` | Parses handbook sections, headings and tables |
| `assistant/retriever.py` | Implements BM25, TF-IDF and hybrid retrieval |
| `assistant/extractor.py` | Builds answers from retrieved evidence |
| `assistant/guardrails.py` | Handles safety rules and prompt-injection attempts |
| `assistant/llm.py` | Contains the optional starter LLM client |

## 5. Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.12.6 | Core application development and testing |
| Python Standard Library | Text processing, ranking, parsing and application logic |
| BM25 | Keyword-based information retrieval |
| TF-IDF | Text representation and similarity scoring |
| Regular Expressions | Section and query pattern processing |
| Pytest | Automated testing |

The assistant's core implementation uses the Python standard library. Pytest is used for automated tests.

No external API key or paid AI service is required to run the core assistant.

## 6. Project Structure

```text
AZ4C-CAMPUS-L4-hr-assistant-starter/
│
├── assistant/
│   ├── __init__.py
│   ├── __main__.py
│   ├── chunker.py
│   ├── extractor.py
│   ├── guardrails.py
│   ├── llm.py
│   └── retriever.py
│
├── data/
│   └── generate.py
│
├── tests/
│   ├── eval_questions.json
│   ├── test_assistant.py
│   └── test_sample.py
│
├── conftest.py
├── RESEARCH.md
├── requirements.txt
├── .gitignore
└── README.md
```

The handbook and sample QA data are generated locally and should not be committed to the public repository.

## 7. Installation and Setup

### Prerequisites

- Python 3.10 or newer
- Git
- VS Code or another Python-compatible editor

### Step 1: Clone the repository

```bash
git clone https://github.com/Madhurapatil234/az4c-hr-policy-assistant.git
cd az4c-hr-policy-assistant
```

### Step 2: Create a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Step 3: Install dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 4: Generate the personal handbook

Use the email address associated with your AZ4C challenge invitation:

```bash
python data/generate.py --me your.email@example.com
```

This generates the handbook and sample QA data locally.

Do not upload these generated personal data files to GitHub.

## 8. Running the Application

Run the assistant from the terminal:

```bash
python -m assistant "How many earned leaves do I get?"
```

You can also import the main function:

```python
from assistant import answer

result = answer("How many earned leaves do I get?")
print(result)
```

## 9. Sample Outputs

The following examples demonstrate the assistant's expected behaviour using the generated challenge handbook.

### Example 1: Casual Leave

**Question:** How many casual leaves do I get in a year?

**Retrieved section:** `4.1 Casual leave`

**Answer:** Every employee gets 7 days of casual leave in a leave year. A maximum of 2 days can be taken at a stretch. Unused casual leave lapses on 31 December and cannot be carried forward or encashed.

### Example 2: Travel Allowance

**Question:** What is the hotel limit per night for grade G2 in India?

**Retrieved section:** `6.2 Domestic travel allowances`

**Answer:** The hotel limit for G2 is ₹5,000 per night. In Mumbai, Delhi and Bengaluru, the hotel limit is 15% higher.

### Example 3: Unsupported Question

**Question:** Is there a free bus from the railway station to the office?

**Retrieved section:** None

**Answer:** The handbook does not cover this. Please ask HR.

### Example 4: Historical Policy

**Question:** Under the 2023 policy, how many days a week can I work from home?

**Retrieved section:** `5.1 Hybrid work policy`

**Answer:** The current policy became effective on 1 April 2025 and replaces the 2023 policy. Employees may work from home up to 3 days a week, except Wednesday, which is the office anchor day.

## 10. Testing and Validation

Testing was performed using the company-provided sample tests and additional tests covering Level 4 requirements.

| Test Suite | Number of Tests |
|---|---:|
| Company-provided sample tests | 8 |
| Additional project tests | 40 |
| **Total** | **48** |

**Observed local test result:**

```text
48 passed in 1.23s
```

Command used:

```bash
pytest -v
```

The tests cover areas such as:

- Correct policy retrieval.
- Section citations.
- Table-based answers.
- Policy exceptions.
- Historical policy handling.
- Unsupported questions.
- Prompt-injection attempts.
- Multi-part questions.

Passing these tests validates the tested scenarios; it does not guarantee that every possible unseen question will be answered correctly.

## 11. Engineering Challenges and Solutions

### Challenge 1: Retrieving the Correct Section

Some handbook sections contain similar words, which can cause incorrect retrieval.

**Solution:** Improved retrieval scoring by considering section titles separately from chapter titles and applying phrase-based relevance adjustments.

### Challenge 2: Avoiding Unsupported Answers

Some questions contain words that also appear in the handbook but do not have a direct policy answer.

**Solution:** Added evidence validation and topic-coverage checks before generating the final response.

### Challenge 3: Handling Abbreviations

HR terminology such as CL, EL and WFH can appear in different forms.

**Solution:** Used abbreviation expansion based on the handbook glossary and HR-related synonyms.

### Challenge 4: Extracting Information from Tables

Important policy limits may be stored in tables rather than paragraphs.

**Solution:** Implemented table-aware parsing and extraction to preserve relevant row values and exceptions.

### Challenge 5: Handling Multiple Questions

A single employee question may ask about multiple policy topics.

**Solution:** Added multi-part question handling to identify and retrieve relevant information for different parts.

## 12. Research and Evaluation

The project includes a separate research document:

`RESEARCH.md`

It documents the retrieval approaches evaluated, experimental setup, measurements and observations.

The research compares different retrieval and chunking approaches using the project's evaluation questions.

## 13. Current Limitations

- Retrieval depends on handbook vocabulary, synonyms and abbreviation coverage.
- Unusual paraphrases may not always retrieve the correct section.
- The system reports percentage-based exceptions rather than performing every possible derived calculation.
- Broad questions use section-selection heuristics to keep answers concise.
- The assistant depends on the accuracy and completeness of the supplied handbook.

## 14. Future Improvements

- Evaluate lightweight semantic embeddings for improved paraphrase handling.
- Improve retrieval ranking with a cross-encoder re-ranker.
- Extend numerical reasoning while verifying every calculated result against handbook evidence.
- Add a user-friendly web interface.
- Expand automated evaluation with more complex employee questions.

## 15. AI Tools Usage

AI tools, including ChatGPT and AI-powered coding assistants, were used during development to support:

- Understanding project requirements.
- Exploring Python implementation approaches.
- Planning the application architecture.
- Improving code structure and readability.
- Debugging and resolving implementation issues.
- Preparing test cases and project documentation.
- Understanding information retrieval techniques.

The implementation was tested using the generated handbook and automated pytest suite. The code, project structure and implementation decisions were reviewed during development.

---

**Developed as part of the AZ4C Campus Challenge – Level 4.**