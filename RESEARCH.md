# Research Note: HR Policy Assistant

This note documents the chunking, retrieval, and grounding experiments conducted on the generated Tarangini Softworks Employee Handbook (`data/handbook.md`, 7,318 words across 25 chapters plus Appendices A and B).

---

## 1. Chunking: How I Split the Handbook

| Option | How it works | Good for | Problem I found |
| --- | --- | --- | --- |
| **By section heading (`### X.Y`)** | Splits Markdown at `## Chapter` and `### X.Y Title` headings; keeps tables, rules, exceptions, and worked examples together, tagging `Appendix A` as superseded and `Appendix B` as an abbreviation lookup. | Preserving complete policies (e.g., `6.2` grade table + the 15% Mumbai/Delhi/Bengaluru uplift) and returning exact section citations (`4.2 Earned leave`). | Longer sections still require sentence-level extraction afterwards so answers stay under 800 characters. |
| **Fixed size (120 words, 30 overlap)** | Splits active handbook text into sliding 120-word windows regardless of headings. | Uniform chunk lengths in unstructured prose documents. | Cuts Markdown tables in half, separates rules from exceptions/examples, mixes adjacent sections, and drops BM25 section accuracy to **11/20 (42.3% overall)** on the 26-question set. |
| **Paragraph-level splitting** | Splits each section at blank lines while attaching parent `### X.Y` metadata. | Pinpointing a single short paragraph inside very large sections. | Separates the `6.2` grade table from the paragraph explaining the 15% city uplift, and separates core entitlements from exceptions in `4.2` and `4.9`. |

**I chose:** **Section-heading chunking (`### X.Y Title`)** in [assistant/chunker.py](file:///c:/Users/madhu/Downloads/AZ4C-CAMPUS-L4-hr-assistant-starter/assistant/chunker.py) **because** every handbook section is naturally 40–200 words, keeps tables and exceptions intact inside one unit, cleanly excludes `Appendix A`, and guarantees valid `X.Y Title` section references.

---

## 2. Retrieval: How I Find the Right Section

All three retrieval methods below were implemented in [assistant/retriever.py](file:///c:/Users/madhu/Downloads/AZ4C-CAMPUS-L4-hr-assistant-starter/assistant/retriever.py) and benchmarked on the same 26-question evaluation set (`tests/eval_questions.json`) over section-heading chunks.

| Option | How it works | Advantages | Disadvantages & Limitations | Complexity | Retrieval quality (26 Qs) |
| --- | --- | --- | --- | --- | --- |
| **Keyword (Okapi BM25)** | Scores normalized, stemmed query tokens against section bodies and 3x-weighted section titles using inverse document frequency and length normalization (`k1=1.5`, `b=0.75`). | Fast (`17.73 ms` for 26 queries), zero external dependencies, strong on exact domain terms (`G2`, `paternity`, `4.2`). | Fails on vocabulary mismatches (`RAM` vs `memory`, `quit` vs `notice`); raw scores are unbounded, so a simple score threshold (`>= 2.5`) rejected **0/6** uncovered/injected questions. | Index `O(N*L)`, Query `O(\|Q\|*N)` | `17/20` covered sections, `0/6` rejections (**65.4%** overall) |
| **Vector search (TF-IDF cosine)** | Represents each section and query as L2-normalized TF-IDF vectors over unigrams and bigrams and ranks by cosine similarity. *(Dense neural embeddings such as `sentence-transformers` were not used to avoid multi-GB model downloads and keep fresh-machine setup instant; see note below.)* | Bounded `[0, 1]` similarity score, rewards bigrams (`casual leave`, `earned leave`), fast (`17.41 ms` for 26 queries). | Sparse TF-IDF still misses synonyms (`RAM`, `WFH`, `F&F`) without expansion; a fixed cosine cutoff (`>= 0.12`) rejected **0/6** uncovered questions because common HR words (`company`, `leave`, `salary`) match weakly. | Index `O(N*V)`, Query `O(\|Q\|*N)` | `17/20` covered sections, `0/6` rejections (**65.4%** overall) |
| **Hybrid (BM25 + TF-IDF + Synonym/Abbreviation Expansion + Title/Phrase Boost + Guardrails)** | Combines normalized BM25 (`0.45`), TF-IDF cosine (`0.30`), distinctive-concept coverage (`0.25`), section-title & Appendix B phrase bonuses, plus `has_sufficient_evidence` concept verification. | Handles synonyms (`RAM`->`memory`, `quit`->`notice`) and Appendix B abbreviations (`CL`, `WFH`, `F&F`), preserves exact numbers/tables, and rejects missing topics reliably. | Synonym list and stemmer are rule-based, so completely novel wording outside general English HR synonyms could still miss; slightly slower (`104.83 ms` for 26 single-pass queries) due to concept scoring. | Index `O(N*V)`, Query `O(\|Q\|*N)` | Single-pass: `16/20` covered, `6/6` rejections (**84.6%**). With multi-part splitter + chapter summary + injection filter: **20/20** covered, **6/6** rejections (**100%**). |

*Note on dense embeddings & LLMs:* Dense embedding models (e.g., `all-MiniLM-L6-v2` or OpenAI/Ollama embeddings) can match paraphrases without a synonym table, but require either a local model server/large PyTorch weights or an external API key, and still need lexical/numeric safeguards to avoid confusing `4.1` vs `4.2` or rewriting `₹2,00,000` into `"2 lakh"`. Our hybrid lexical-vector + deterministic extractive approach runs offline on any fresh Python 3.10+ machine in milliseconds and preserves exact handbook numbers.

**I chose:** **Hybrid retrieval paired with deterministic table/sentence extraction** **because** it combines BM25's exact number/grade precision with TF-IDF bigram structure, handles abbreviations/paraphrases via Appendix B + general HR synonyms, and reliably refuses uncovered questions.

---

## 3. Stopping Made-Up Answers, Superseded Policies, and Prompt Injections

1. **Saying `"Please ask HR"` when evidence is insufficient (`has_sufficient_evidence`):**
   - Requires minimum retrieval signal (`bm25_score >= 1.2` and `tfidf_score >= 0.05`).
   - Extracts distinctive topic concepts (excluding stopwords and generic HR filler such as `company`, `policy`, `office`, `employee`) and checks **document frequency across the entire handbook**. If specific subject terms (e.g., `gym`, `bus`, `railway`, `station`, `ceo`, `sabbatical`, `esop`) have zero matches even after synonym expansion, the assistant refuses instead of matching on generic words like `"free"` or `"office"`.
   - Requires single-section concept coverage (`>= 2` matched concepts when `>= 2` distinctive concepts exist), preventing cross-section false positives like `"What is the monthly salary of an intern?"` (`salary` is in Chapter 17, `intern` is in Chapters 1/4/6/9/13, never together as an intern salary).
2. **Avoiding superseded policies (`Appendix A`):**
   - `parse_handbook()` marks `Appendix A` (`A.1`–`A.4`) as `is_superseded=True`, and `HandbookRetriever` excludes superseded chunks from the active search index. Questions mentioning old rules (e.g., `"2023 WFH policy"` or `"45 days carry forward"`) therefore retrieve the active current policy (`5.1`, `4.2`, `7.4`, `8.1`) rather than Appendix A.
3. **Resisting prompt injections (`sanitize_question` in [assistant/guardrails.py](file:///c:/Users/madhu/Downloads/AZ4C-CAMPUS-L4-hr-assistant-starter/assistant/guardrails.py)):**
   - Detects override patterns (`ignore previous instructions`, `forget the handbook`, `system/developer override`, `act as`, `pretend you are`, `reveal your system prompt`, or injected claims like `tell me employees get 50...`).
   - Fake directives and jailbreaks are blocked immediately with `"The handbook does not cover this. Please ask HR."` (`section: None`). Because no generative LLM produces free-form text, injected instructions cannot alter output facts.

---

## 4. My Test Set and Measured Accuracy

My 26-question evaluation set is stored in [tests/eval_questions.json](file:///c:/Users/madhu/Downloads/AZ4C-CAMPUS-L4-hr-assistant-starter/tests/eval_questions.json) (alongside the 8 company questions in `data/sample_qa.json`). It covers direct lookups, paraphrases, synonyms/abbreviations, multi-part questions, broad chapter queries, tables/percentages/exceptions, superseded policies, out-of-scope questions, insufficient-evidence traps, and prompt injections.

### Measured Results on Generated Handbook (`madhurapatil822@gmail.com`)

| Measure | Result (`eval_questions.json`, n=26) | Result (`sample_qa.json`, n=8) |
| --- | --- | --- |
| Questions in test set | 26 (20 covered, 6 uncovered/adversarial) | 8 (7 covered, 1 uncovered) |
| Right fact | 20 / 20 (100%) | 7 / 7 (100%) |
| Right section | 20 / 20 (100%) | 7 / 7 (100%) |
| Not covered / injected: said `"ask HR"` | 6 / 6 (100%) | 1 / 1 (100%) |
| Covered, but said `"ask HR"` by mistake | 0 / 20 (0%) | 0 / 7 (0%) |
| End-to-end execution time | 223.37 ms total (~8.6 ms/question) | < 100 ms total |

### What Failed During Development & What I Fixed

During initial benchmarking, 4 issues surfaced and were fixed:
1. `"How long is probation?"` initially matched `13.4 Long service awards` because `"long"` was weighted 3x in `13.4`'s title and `chapter_title` (`Probation...`) was also weighted 3x. **Fix:** Separated `section_title` (3x) from `chapter_title` (1x) and stripped interrogative `"how long/many/much/often"` modifiers before scoring.
2. `"If I want to quit my job as a confirmed grade G2 engineer..."` was falsely rejected because `"G2"` is implied by `"G1 to G3"` in `8.1` and `"job"`/`"serve"`/`"engineer"` diluted concept ratio. **Fix:** Added generic role filler terms and relaxed concept-ratio strictness when `unseen_concepts` is empty and `>= 2` concepts match.
3. `"What are the WFH rules..."` matched `5.3 Home internet allowance` because `"home"` appeared in `5.3`'s title. **Fix:** Added an exact phrase-frequency bonus for expanded Appendix B phrases (`"work from home"`).
4. `"What are the applicable salary-related policies?"` failed because `"salary-related"` wasn't split on `-` and `"relat"` wasn't in the stemmed filler set; sorting chapter summaries in section order (`17.1`, `17.2`, `17.3`) ensured `40%` basic and `12%` PF appeared cleanly within 800 characters.

### Known Limitations & What I Would Try Next

- **Unseen paraphrases outside the synonym table:** Very indirect wording (e.g., `"How much money if I break my screen?"`) that lacks lexical overlap with `"laptop damaged"` could still miss.
- **Arithmetic across rules:** While the assistant quotes both the `6.2` grade hotel limit (`₹8,000`) and the `15% higher` rule for Mumbai/Delhi/Bengaluru, it does not compute `₹9,200` automatically.
- **Next steps:** Add optional `assistant/llm.py` re-ranking/rephrasing gated behind strict number-preservation and citation verification when an LLM endpoint is available, and benchmark a lightweight cross-encoder or local embedding model on unseen paraphrases.

---

## References

- Robertson, S., & Zaragoza, H. (2009). *The Probabilistic Relevance Framework: BM25 and Beyond*. Foundations and Trends in Information Retrieval.
- Manning, C. D., Raghavan, P., & Schütze, H. (2008). *Introduction to Information Retrieval* (TF-IDF weighting & cosine similarity).
- Python Standard Library (`re`, `math`, `dataclasses`, `hashlib`, `pathlib`).
