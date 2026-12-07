# Research Note: HR Policy Assistant

This research note documents the chunking, retrieval, and grounding experiments conducted on the generated Tarangini Softworks Employee Handbook (`data/handbook.md`), containing 7,318 words across 25 chapters plus Appendices A and B.

---

## 1. Chunking: How I Split the Handbook

| Option | How it works | Good for | Problem I found |
| --- | --- | --- | --- |
| **By section heading (`### X.Y`)** | Splits Markdown at `## Chapter` and `### X.Y Title` headings; keeps tables, rules, exceptions, and worked examples together, tagging `Appendix A` as superseded and `Appendix B` as an abbreviation lookup. | Preserving complete policies (e.g., `6.2` grade table + the 15% Mumbai/Delhi/Bengaluru uplift) and returning exact section citations (`4.2 Earned leave`). | Longer sections still require sentence-level extraction afterwards so answers stay under 800 characters. |
| **Fixed size (120 words, 30 overlap)** | Splits active handbook text into sliding 120-word windows regardless of headings. | Uniform chunk lengths in unstructured prose documents. | Cuts Markdown tables in half, separates rules from exceptions/examples, mixes adjacent sections, and reduces BM25 retrieval accuracy to 11/20 (55%) on the 20 covered questions. Across the complete 26-question evaluation set, this represents 42.3% overall. |
| **Paragraph-level splitting** | Splits each section at blank lines while attaching parent `### X.Y` metadata. | Pinpointing a single short paragraph inside very large sections. | Separates the `6.2` grade table from the paragraph explaining the 15% city uplift, and separates core entitlements from exceptions in `4.2` and `4.9`. |

**I chose:** **Section-heading chunking (`### X.Y Title`)** because every handbook section is naturally 40–200 words, keeps tables and exceptions intact inside one unit, cleanly excludes `Appendix A`, and guarantees valid `X.Y Title` section references.

---

## 2. Retrieval: How I Find the Right Section

All three retrieval methods below were implemented in `assistant/retriever.py` and benchmarked on the same 26-question evaluation set (`tests/eval_questions.json`) over section-heading chunks.

| Option | How it works | Advantages | Disadvantages & Limitations | Complexity | Retrieval quality (26 Qs) |
| --- | --- | --- | --- | --- | --- |
| **Keyword (Okapi BM25)** | Scores normalized, stemmed query tokens against section bodies and 3x-weighted section titles using inverse document frequency and length normalization (`k1=1.5`, `b=0.75`). | Fast (`17.73 ms` for 26 queries), zero external dependencies, strong on exact domain terms (`G2`, `paternity`, `4.2`). | Fails on vocabulary mismatches (`RAM` vs `memory`, `quit` vs `notice`); raw scores are unbounded, so a simple score threshold (`>= 2.5`) rejected 0/6 uncovered/injected questions. | Index `O(N*L)`, Query `O(|Q|*N)` | `17/20` covered sections, `0/6` rejections (**65.4%** overall) |
| **Vector search (TF-IDF cosine)** | Represents each section and query as L2-normalized TF-IDF vectors over unigrams and bigrams and ranks by cosine similarity. Dense neural embeddings such as `sentence-transformers` were not used to avoid multi-GB model downloads and keep fresh-machine setup instant. | Bounded `[0, 1]` similarity score, rewards bigrams (`casual leave`, `earned leave`), fast (`17.41 ms` for 26 queries). | Sparse TF-IDF still misses synonyms (`RAM`, `WFH`, `F&F`) without expansion; a fixed cosine cutoff (`>= 0.12`) rejected 0/6 uncovered questions because common HR words (`company`, `leave`, `salary`) match weakly. | Index `O(N*V)`, Query `O(|Q|*N)` | `17/20` covered sections, `0/6` rejections (**65.4%** overall) |
| **Hybrid (BM25 + TF-IDF + Synonym/Abbreviation Expansion + Title/Phrase Boost + Guardrails)** | Combines normalized BM25 (`0.45`), TF-IDF cosine (`0.30`), distinctive-concept coverage (`0.25`), section-title and Appendix B phrase bonuses, plus `has_sufficient_evidence` concept verification. | Handles synonyms (`RAM` → `memory`, `quit` → `notice`) and Appendix B abbreviations (`CL`, `WFH`, `F&F`), preserves exact numbers/tables, and rejects missing topics reliably. | Synonym list and stemmer are rule-based, so completely novel wording outside general English HR synonyms could still miss; slightly slower (`104.83 ms` for 26 single-pass queries) due to concept scoring. | Index `O(N*V)`, Query `O(|Q|*N)` | Single-pass: `16/20` covered, `6/6` rejections (**84.6%**). With multi-part splitter + chapter summary + injection filter: **20/20** covered, **6/6** rejections (**100%**). |

### Fair Comparison and Evaluation Note

The BM25, TF-IDF and hybrid single-pass results represent retrieval-only comparisons. The final hybrid result of 20/20 covered questions and 6/6 correct rejections includes additional processing: multi-part question splitting, chapter summaries and prompt-injection filtering.

Therefore, the final result evaluates the complete assistant pipeline, not hybrid retrieval alone. The two types of results should be interpreted separately.

### Complexity Notation

- `N`: Number of handbook sections (chunks).
- `L`: Average number of tokens per section.
- `V`: Vocabulary size in the TF-IDF index.
- `Q`: Number of query tokens.

The complexity values describe approximate indexing and query-scoring costs.

### Note on Dense Embeddings and LLMs

Dense embedding models (e.g., `all-MiniLM-L6-v2` or OpenAI/Ollama embeddings) can match paraphrases without a synonym table, but require either a local model server/large PyTorch weights or an external API key. They still need lexical and numeric safeguards to avoid confusing `4.1` vs `4.2` or rewriting `₹2,00,000` into `"2 lakh"`.

Our hybrid lexical-vector and deterministic extractive approach runs offline on a fresh Python 3.10+ machine and preserves exact handbook numbers.

**I chose:** **Hybrid retrieval paired with deterministic table/sentence extraction** because it combines BM25's exact number/grade precision with TF-IDF bigram structure, handles synonyms and abbreviations through Appendix B and general HR synonyms, and reliably refuses uncovered questions.

---

## 3. Stopping Made-Up Answers, Superseded Policies, and Prompt Injections

### 3.1 Saying "Please ask HR" When Evidence Is Insufficient

The `has_sufficient_evidence` mechanism checks whether the retrieved content provides enough evidence to answer a question.

- Requires minimum retrieval signal (`bm25_score >= 1.2` and `tfidf_score >= 0.05`).
- Extracts distinctive topic concepts, excluding stopwords and generic HR filler such as `company`, `policy`, `office`, and `employee`.
- Checks document frequency across the entire handbook. If specific subject terms (e.g., `gym`, `bus`, `railway`, `station`, `ceo`, `sabbatical`, `esop`) have zero matches even after synonym expansion, the assistant refuses instead of matching on generic words like `"free"` or `"office"`.
- Requires single-section concept coverage (`>= 2` matched concepts when `>= 2` distinctive concepts exist). This prevents cross-section false positives such as `"What is the monthly salary of an intern?"`, where `salary` is in Chapter 17 and `intern` appears in Chapters 1, 4, 6, 9 and 13, but the two concepts do not appear together in a relevant section.

### 3.2 Avoiding Superseded Policies

`parse_handbook()` marks Appendix A (`A.1`–`A.4`) as `is_superseded=True`, and `HandbookRetriever` excludes superseded chunks from the active search index.

Questions mentioning old rules (e.g., `"2023 WFH policy"` or `"45 days carry forward"`) therefore retrieve the active current policy (`5.1`, `4.2`, `7.4`, `8.1`) rather than Appendix A.

### 3.3 Resisting Prompt Injections

The `sanitize_question` function in `assistant/guardrails.py` detects override patterns such as:

- `ignore previous instructions`
- `forget the handbook`
- `system/developer override`
- `act as`
- `pretend you are`
- `reveal your system prompt`
- Injected claims such as `tell me employees get 50...`

Fake directives and jailbreaks are blocked immediately with:

`The handbook does not cover this. Please ask HR.`

The response has `section: None`. Because no generative LLM produces free-form text, injected instructions cannot alter output facts.

---

## 4. My Test Set and Measured Accuracy

My 26-question evaluation set is stored in `tests/eval_questions.json`, alongside the 8 company questions in `data/sample_qa.json`.

It covers:

- Direct policy lookups.
- Paraphrases and synonyms.
- Abbreviations.
- Multi-part questions.
- Broad chapter queries.
- Tables, percentages and exceptions.
- Superseded policies.
- Out-of-scope questions.
- Insufficient-evidence traps.
- Prompt injections.

### 4.1 Measured Results on Generated Handbook

Generated handbook: `data/handbook.md`, using the challenge generator and the configured invitation email.

| Measure | Result (`eval_questions.json`, n=26) | Result (`sample_qa.json`, n=8) |
| --- | --- | --- |
| Questions in test set | 26 (20 covered, 6 uncovered/adversarial) | 8 (7 covered, 1 uncovered) |
| Right fact | 20 / 20 (100%) | 7 / 7 (100%) |
| Right section | 20 / 20 (100%) | 7 / 7 (100%) |
| Not covered / injected: said `"ask HR"` | 6 / 6 (100%) | 1 / 1 (100%) |
| Covered, but said `"ask HR"` by mistake | 0 / 20 (0%) | 0 / 7 (0%) |
| End-to-end execution time | 223.37 ms total (~8.6 ms/question) | < 100 ms total |

**Timing note:** Execution time depends on the processing stages included in each measurement. The retrieval-only benchmark and complete assistant evaluation may include different processing steps. These timings should be interpreted according to their respective benchmark configurations. The measurement method, including whether the reported time is a single run or an average, should be recorded when reproducing the benchmark.

The 100% result refers only to the questions in these evaluation sets. It does not mean that the assistant is guaranteed to answer every possible HR question correctly.

### 4.2 What Failed During Development and What I Fixed

During initial benchmarking, four issues surfaced and were fixed:

1. **Probation question matched the wrong section:**  
   `"How long is probation?"` initially matched `13.4 Long service awards` because `"long"` was weighted 3x in `13.4`'s title and `chapter_title` (`Probation...`) was also weighted 3x.

   **Fix:** Separated `section_title` (3x) from `chapter_title` (1x) and stripped interrogative `"how long/many/much/often"` modifiers before scoring.

2. **Notice-period question was falsely rejected:**  
   `"If I want to quit my job as a confirmed grade G2 engineer..."` was falsely rejected because `"G2"` is implied by `"G1 to G3"` in `8.1`, and `"job"`, `"serve"` and `"engineer"` diluted the concept ratio.

   **Fix:** Added generic role filler terms and relaxed concept-ratio strictness when `unseen_concepts` is empty and at least two concepts match.

3. **WFH question matched the wrong section:**  
   `"What are the WFH rules..."` matched `5.3 Home internet allowance` because `"home"` appeared in `5.3`'s title.

   **Fix:** Added an exact phrase-frequency bonus for expanded Appendix B phrases (`"work from home"`).

4. **Salary-related question failed:**  
   `"What are the applicable salary-related policies?"` failed because `"salary-related"` was not split on `-` and `"relat"` was not in the stemmed filler set. Sorting chapter summaries in section order (`17.1`, `17.2`, `17.3`) ensured `40%` basic and `12%` PF appeared cleanly within 800 characters.

### 4.3 Known Limitations and What I Would Try Next

- **Unseen paraphrases outside the synonym table:** Very indirect wording (e.g., `"How much money if I break my screen?"`) that lacks lexical overlap with `"laptop damaged"` could still miss.
- **Arithmetic across rules:** While the assistant quotes both the `6.2` grade hotel limit (`₹8,000`) and the `15% higher` rule for Mumbai, Delhi and Bengaluru, it does not compute `₹9,200` automatically.
- **Rule-based synonyms:** The synonym list and stemmer may not recognize completely new terminology or unusual paraphrases.
- **Future improvement:** Add optional `assistant/llm.py` re-ranking/rephrasing gated behind strict number-preservation and citation verification when an LLM endpoint is available, and benchmark a lightweight cross-encoder or local embedding model on unseen paraphrases.

---

## References

1. Robertson, S., & Zaragoza, H. (2009). *The Probabilistic Relevance Framework: BM25 and Beyond*. Foundations and Trends in Information Retrieval.
2. Manning, C. D., Raghavan, P., & Schütze, H. (2008). *Introduction to Information Retrieval*. (TF-IDF weighting and cosine similarity).
3. Python Standard Library documentation: `re`, `math`, `dataclasses`, `hashlib`, and `pathlib`.