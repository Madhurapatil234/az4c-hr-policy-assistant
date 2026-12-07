"""Section-level retrieval using BM25, TF-IDF cosine, and Hybrid scoring."""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from .chunker import HandbookIndexData, Section

TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.&/-][a-z0-9]+)*")

_STOPWORDS = frozenset({
    "a", "an", "and", "any", "are", "as", "at", "be", "been", "being", "but", "by",
    "can", "could", "did", "do", "does", "doing", "done", "each", "every", "for",
    "from", "get", "gets", "getting", "got", "had", "has", "have", "having", "how",
    "i", "if", "in", "into", "is", "it", "its", "many", "may", "me", "might", "much",
    "must", "my", "no", "not", "of", "on", "or", "our", "out", "per", "please",
    "policies", "policy", "rule", "rules", "should", "so", "some", "such", "take",
    "takes", "taking", "tell", "than", "that",
    "the", "their", "them", "then", "there", "these", "they", "this", "those", "to",
    "too", "under", "up", "us", "was", "we", "were", "what", "when", "where", "which",
    "who", "whom", "whose", "why", "will", "with", "would", "you", "your",
})

# Generic HR/question filler words ignored when checking whether a query's specific
# subject (e.g. "gym", "bus", "railway", "ceo") is actually present in the handbook.
_GENERIC_FILLER = frozenset({
    "allow", "allowed", "amount", "applicable", "apply", "available", "benefit",
    "benefits", "company", "cover", "covered", "day", "days", "detail", "details",
    "different", "duration", "employee", "employees", "explain", "give", "given",
    "handbook", "happen", "happens", "hour", "hours", "india", "inside", "job", "know",
    "limit", "limits", "long", "maximum", "minimum", "month", "months", "need",
    "needed", "number", "office", "often", "outside", "people", "person", "policy",
    "policies", "position", "provide", "provided", "provides", "question", "receive",
    "receives", "related", "require", "required", "role", "roles", "rule", "rules",
    "say", "says", "section", "serve", "staff", "tarangini", "softworks", "time", "use",
    "used", "using", "want", "week", "weeks", "work", "working", "year", "years", "yearly",
})

# General English/HR linguistic synonyms (no hardcoded policy answers or section IDs).
_SYNONYM_GROUPS: list[set[str]] = [
    {"ram", "memory"},
    {"quit", "resign", "resignation", "leaving", "notice"},
    {"wfh", "telecommute", "telework", "remote"},
    {"vacation", "pto", "leave"},
    {"doctor", "physician", "medical", "clinic"},
    {"ill", "illness", "sick", "sickness", "unwell"},
    {"mom", "mother", "dad", "father", "parent", "parents"},
    {"pregnant", "pregnancy", "maternity", "childbirth", "delivery", "expecting"},
    {"paternity", "fatherhood"},
    {"wedding", "marry", "married", "marriage"},
    {"funeral", "death", "died", "dies", "bereavement"},
    {"compoff", "compensatory", "overtime"},
    {"fuel", "petrol", "mileage", "vehicle", "car"},
    {"airfare", "airline", "flight", "flights", "plane"},
    {"computer", "notebook", "macbook", "laptop"},
    {"paycheck", "wage", "wages", "compensation", "remuneration", "payday", "salary", "payroll", "ctc"},
    {"increment", "hike", "appraisal", "evaluation", "performance", "review"},
    {"severance", "settlement", "fnf"},
    {"coverage", "mediclaim", "insurance", "insured", "cover"},
    {"developer", "programmer", "coder", "swe", "software", "engineer"},
    {"onboarding", "fresher", "newcomer", "joiner", "joining", "induction"},
    {"attire", "clothing", "clothes", "dress", "wear", "outfit"},
    {"bully", "bullying", "harass", "harassment", "posh"},
    {"evacuation", "fire", "drill", "drills"},
    {"reimburse", "reimbursement", "repay", "refund", "claim", "expense", "expenses"},
    {"upskill", "course", "courses", "certification", "certifications", "training", "learning"},
    {"onsite", "posting", "deputation"},
    {"counseling", "counselling", "therapy", "therapist", "eap"},
    {"passcode", "credentials", "password", "passwords"},
    {"two-wheeler", "scooter", "motorcycle", "bike"},
    {"cab", "taxi"},
    {"encash", "encashment", "payout", "paid"},
    {"carry", "carryover", "rollover"},
    {"cab", "taxi", "auto-rickshaw"},
    {"probationary", "probation"},
    {"subsidiary", "subsidies"},
    {"buyback", "buy"},
]


def _stem(word: str) -> str:
    """Apply lightweight, predictable suffix stripping for English HR vocabulary."""
    if len(word) <= 3:
        return word
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("ing") and len(word) > 5:
        base = word[:-3]
        if base.endswith(("at", "iv", "iz")):
            return base + "e"
        if len(base) >= 3 and base[-1] == base[-2] and base[-1] not in "lsz":
            return base[:-1]
        return base
    if word.endswith("ed") and len(word) > 4:
        base = word[:-2]
        if base.endswith(("at", "iv", "iz")):
            return base + "e"
        return base
    if word.endswith("es") and len(word) > 4 and word[-3] in "sxzho":
        return word[:-2]
    if word.endswith("s") and not word.endswith(("ss", "us", "is")) and len(word) > 3:
        return word[:-1]
    return word


_GENERIC_FILLER_STEMS = frozenset(_GENERIC_FILLER | {_stem(w) for w in _GENERIC_FILLER})


def tokenize(text: str, *, remove_stopwords: bool = True, stem: bool = True) -> list[str]:
    """Tokenize text into normalized lowercase words/numbers."""
    cleaned = text.lower().replace("₹", " ").replace("f&f", "f&f ")
    cleaned = re.sub(r"(?<=\d),(?=\d)", "", cleaned)
    raw_tokens = TOKEN_RE.findall(cleaned)
    tokens: list[str] = []
    for tok in raw_tokens:
        # Split hyphen/slash composites (e.g. "salary-related" -> "salary", "related")
        parts = [p for p in re.split(r"[/-]", tok) if p]
        for part in parts:
            if remove_stopwords and part in _STOPWORDS:
                continue
            norm = _stem(part) if stem else part
            if norm and (not remove_stopwords or norm not in _STOPWORDS):
                tokens.append(norm)
    return tokens


@dataclass(frozen=True)
class RetrievalHit:
    """A retrieved handbook section with diagnostic scores."""

    section: Section
    score: float
    bm25_score: float
    tfidf_score: float
    matched_concepts: int
    total_concepts: int
    unseen_concepts: tuple[str, ...]


class HandbookRetriever:
    """Indexes active handbook sections and supports BM25, TF-IDF, and Hybrid search."""

    def __init__(self, index_data: HandbookIndexData) -> None:
        self.sections = index_data.active_sections
        self.abbreviations = index_data.abbreviations
        self._synonym_map = self._build_synonym_map()

        # Precompute document tokens (with title tokens repeated for field weighting)
        self._doc_tokens: list[list[str]] = []
        self._doc_title_tokens: list[set[str]] = []
        self._doc_all_tokens: list[set[str]] = []
        self._doc_tf: list[Counter[str]] = []
        self._doc_bigrams: list[Counter[tuple[str, str]]] = []
        self._df: Counter[str] = Counter()
        self._bigram_df: Counter[tuple[str, str]] = Counter()

        for sec in self.sections:
            sec_title_toks = tokenize(sec.section_title)
            chap_title_toks = tokenize(sec.chapter_title)
            body_toks = tokenize(sec.body)
            # Weight section title tokens 3x and chapter title 1x so chapter names
            # (e.g. "13. Probation, performance and rewards") don't overshadow sibling titles.
            combined = sec_title_toks * 3 + chap_title_toks + body_toks
            self._doc_tokens.append(combined)
            self._doc_title_tokens.append(set(sec_title_toks))
            self._doc_all_tokens.append(set(combined))
            tf = Counter(combined)
            self._doc_tf.append(tf)
            for t in tf:
                self._df[t] += 1

            bigrams = Counter(zip(combined, combined[1:]))
            self._doc_bigrams.append(bigrams)
            for bg in bigrams:
                self._bigram_df[bg] += 1

        self._n_docs = len(self.sections)
        self._avgdl = (
            sum(len(toks) for toks in self._doc_tokens) / self._n_docs if self._n_docs else 1.0
        )

        # Precompute TF-IDF L2 norms for cosine similarity
        self._tfidf_vectors: list[dict[str | tuple[str, str], float]] = []
        self._tfidf_norms: list[float] = []
        for idx in range(self._n_docs):
            vec: dict[str | tuple[str, str], float] = {}
            for term, count in self._doc_tf[idx].items():
                idf = self._tfidf_idf(self._df[term])
                vec[term] = (1.0 + math.log(count)) * idf
            for bg, count in self._doc_bigrams[idx].items():
                if self._bigram_df[bg] > 0:
                    idf = self._tfidf_idf(self._bigram_df[bg]) * 0.7
                    vec[bg] = (1.0 + math.log(count)) * idf
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            self._tfidf_vectors.append(vec)
            self._tfidf_norms.append(norm)

    def _build_synonym_map(self) -> dict[str, set[str]]:
        syn_map: dict[str, set[str]] = {}
        for group in _SYNONYM_GROUPS:
            stemmed_group = {_stem(w) for w in group}
            for item in stemmed_group:
                syn_map.setdefault(item, set()).update(stemmed_group)
        # Add Appendix B abbreviations dynamically extracted from the handbook
        for short, expansion in self.abbreviations.items():
            exp_toks = set(tokenize(expansion))
            short_stem = _stem(short)
            all_terms = {short, short_stem} | exp_toks
            for term in all_terms:
                syn_map.setdefault(term, set()).update(all_terms)
        return syn_map

    def _tfidf_idf(self, df: int) -> float:
        return math.log((self._n_docs + 1.0) / (df + 1.0)) + 1.0

    def _bm25_idf(self, df: int) -> float:
        return math.log((self._n_docs - df + 0.5) / (df + 0.5) + 1.0)

    def expand_query_concepts(self, query: str) -> tuple[list[str], list[set[str]]]:
        """Return raw normalized tokens plus distinctive concept sets for sufficiency checks."""
        # Strip interrogative modifiers like "how long" so "long" doesn't match "Long service awards"
        cleaned_q = re.sub(r"\bhow\s+(?:long|many|much|often)\b", " ", query.lower())
        raw_toks = tokenize(cleaned_q, remove_stopwords=True, stem=True)
        if not raw_toks:
            raw_toks = tokenize(query, remove_stopwords=True, stem=True)
        expanded: list[str] = list(raw_toks)
        concepts: list[set[str]] = []

        # Also check multi-word abbreviations or phrases before stemming
        lower_q = query.lower()
        for abbr, meaning in self.abbreviations.items():
            if re.search(rf"\b{re.escape(abbr)}\b", lower_q):
                expanded.extend(tokenize(meaning))

        for tok in raw_toks:
            syns = self._synonym_map.get(tok, {tok})
            for s in syns:
                if s != tok:
                    expanded.append(s)
            if tok not in _GENERIC_FILLER_STEMS and not tok.isdigit():
                concepts.append(set(syns) | {tok})

        # Deduplicate while preserving order
        seen: set[str] = set()
        dedup_expanded: list[str] = []
        for tok in expanded:
            if tok not in seen:
                seen.add(tok)
                dedup_expanded.append(tok)
        return dedup_expanded, concepts

    def _score_bm25(self, query_tokens: list[str], raw_tokens: list[str]) -> list[float]:
        """Compute Okapi BM25 score per section (raw terms get 1.0, expanded synonyms 0.55)."""
        k1 = 1.5
        b = 0.75
        raw_set = set(raw_tokens)
        scores = [0.0] * self._n_docs
        for term in query_tokens:
            df = self._df.get(term, 0)
            if df == 0:
                continue
            idf = self._bm25_idf(df)
            weight = 1.0 if term in raw_set else 0.55
            for i in range(self._n_docs):
                tf = self._doc_tf[i].get(term, 0)
                if tf == 0:
                    continue
                dl = len(self._doc_tokens[i])
                denom = tf + k1 * (1.0 - b + b * dl / self._avgdl)
                scores[i] += weight * idf * (tf * (k1 + 1.0)) / denom
        return scores

    def _score_tfidf(self, query_tokens: list[str], raw_tokens: list[str]) -> list[float]:
        """Compute TF-IDF cosine similarity per section."""
        if not query_tokens:
            return [0.0] * self._n_docs
        raw_set = set(raw_tokens)
        q_vec: dict[str | tuple[str, str], float] = {}
        q_counts = Counter(query_tokens)
        for term, count in q_counts.items():
            df = self._df.get(term, 0)
            if df == 0:
                continue
            weight = 1.0 if term in raw_set else 0.55
            q_vec[term] = weight * (1.0 + math.log(count)) * self._tfidf_idf(df)

        raw_bigrams = Counter(zip(raw_tokens, raw_tokens[1:]))
        for bg, count in raw_bigrams.items():
            df = self._bigram_df.get(bg, 0)
            if df > 0:
                q_vec[bg] = (1.0 + math.log(count)) * self._tfidf_idf(df) * 0.7

        q_norm = math.sqrt(sum(v * v for v in q_vec.values()))
        if q_norm == 0.0:
            return [0.0] * self._n_docs

        scores: list[float] = []
        for i in range(self._n_docs):
            d_vec = self._tfidf_vectors[i]
            dot = sum(q_val * d_vec[k] for k, q_val in q_vec.items() if k in d_vec)
            scores.append(dot / (q_norm * self._tfidf_norms[i]))
        return scores

    def search(self, query: str, top_k: int = 5, method: str = "hybrid") -> list[RetrievalHit]:
        """Retrieve top-k sections for ``query`` using 'bm25', 'tfidf', or 'hybrid'."""
        if not self.sections:
            return []

        cleaned_q = re.sub(r"\bhow\s+(?:long|many|much|often)\b", " ", query.lower())
        raw_tokens = tokenize(cleaned_q, remove_stopwords=True, stem=True)
        if not raw_tokens:
            raw_tokens = tokenize(query, remove_stopwords=True, stem=True)
        if not raw_tokens:
            return []

        if method in ("bm25", "tfidf"):
            query_tokens = raw_tokens
            concepts = [
                {tok} for tok in raw_tokens if tok not in _GENERIC_FILLER_STEMS and not tok.isdigit()
            ]
        else:
            query_tokens, concepts = self.expand_query_concepts(query)

        bm25_scores = self._score_bm25(query_tokens, raw_tokens)
        tfidf_scores = self._score_tfidf(query_tokens, raw_tokens)

        max_bm25 = max(bm25_scores) if bm25_scores else 0.0
        max_tfidf = max(tfidf_scores) if tfidf_scores else 0.0

        # Identify distinctive concepts that do not appear anywhere in active sections
        all_vocab = set(self._df.keys())
        unseen_concepts: list[str] = []
        for cset in concepts:
            if not (cset & all_vocab):
                unseen_concepts.append(sorted(cset)[0])

        # Check explicit section ID mention (e.g. "4.2" or "17.1")
        mentioned_sids = set(re.findall(r"\b\d+\.\d+\b", query))
        lower_q = query.lower()

        hits: list[RetrievalHit] = []
        for i, sec in enumerate(self.sections):
            doc_set = self._doc_all_tokens[i]
            title_set = self._doc_title_tokens[i]
            matched_concepts = sum(1 for cset in concepts if cset & doc_set)

            if method == "bm25":
                final_score = bm25_scores[i]
            elif method == "tfidf":
                final_score = tfidf_scores[i]
            else:
                norm_bm25 = (bm25_scores[i] / max_bm25) if max_bm25 > 0 else 0.0
                norm_tfidf = (tfidf_scores[i] / max_tfidf) if max_tfidf > 0 else 0.0

                # Title & concept-coverage boosts help distinguish e.g. 4.1 vs 3.1
                title_hits = sum(1 for cset in concepts if cset & title_set)
                title_bonus = min(0.25, 0.12 * title_hits)
                concept_ratio = (matched_concepts / len(concepts)) if concepts else 0.0
                sid_bonus = 0.25 if sec.section_id in mentioned_sids else 0.0
                exact_title_bonus = 0.20 if sec.section_title.lower() in lower_q else 0.0

                # Small bonus if a grade code (G1-G4) mentioned in query appears in section
                grade_tokens = set(re.findall(r"\bg[1-4]\b", lower_q))
                grade_bonus = 0.10 if (grade_tokens and (grade_tokens & doc_set)) else 0.0

                # Bonus when an expanded Appendix B phrase (e.g. WFH -> "work from home")
                # occurs prominently in the section title or body
                phrase_bonus = 0.0
                sec_norm = f"{sec.section_title} {sec.body}".lower().replace("-", " ")
                for abbr, meaning in self.abbreviations.items():
                    if re.search(rf"\b{re.escape(abbr)}\b", lower_q):
                        cnt = sec_norm.count(meaning)
                        if cnt:
                            phrase_bonus += min(0.30, 0.10 * cnt)

                final_score = (
                    0.45 * norm_bm25
                    + 0.30 * norm_tfidf
                    + 0.25 * concept_ratio
                    + title_bonus
                    + sid_bonus
                    + exact_title_bonus
                    + grade_bonus
                    + phrase_bonus
                )

            hits.append(
                RetrievalHit(
                    section=sec,
                    score=final_score,
                    bm25_score=bm25_scores[i],
                    tfidf_score=tfidf_scores[i],
                    matched_concepts=matched_concepts,
                    total_concepts=len(concepts),
                    unseen_concepts=tuple(unseen_concepts),
                )
            )

        hits.sort(key=lambda h: (h.score, h.bm25_score, h.tfidf_score), reverse=True)
        return hits[:top_k]

    def has_sufficient_evidence(self, query: str, hits: list[RetrievalHit]) -> bool:
        """Decide whether the top retrieved section reliably answers ``query``."""
        if not hits:
            return False
        top = hits[0]

        # Must have non-trivial retrieval signal in both lexical overlap and vector similarity
        if top.bm25_score < 1.2 or top.tfidf_score < 0.05:
            return False

        # If query has distinctive non-filler concepts, enforce coverage checks
        if top.total_concepts > 0:
            # Reject when key subject nouns/verbs do not exist anywhere in the handbook
            # (e.g. "gym", "bus", "railway", "station", "ceo", "esop", "sabbatical").
            if top.unseen_concepts and top.matched_concepts == 0:
                return False
            if len(top.unseen_concepts) >= 2 and top.matched_concepts < len(top.unseen_concepts):
                return False
            # If the ONLY distinctive topic concept in the question is missing from the entire
            # handbook (e.g., "gym" in "Does the company pay for my gym?", where "pay" is generic
            # or matches payroll while "gym" has DF=0), reject!
            if top.unseen_concepts and top.matched_concepts / top.total_concepts <= 0.5:
                return False

            # Even if words exist separately in the handbook, require reasonable concept coverage
            # in the single best section (prevents "intern salary" matching "intern" or "salary" alone).
            if top.total_concepts >= 2 and top.matched_concepts < 2:
                return False
            if top.total_concepts == 1 and top.matched_concepts == 0:
                return False

        # Guard against queries whose rare words exist in different sections but never together
        # in the top section (e.g. "salary of an intern": "intern" and "salary" never co-occur).
        raw_toks = [
            t for t in tokenize(query, remove_stopwords=True, stem=True)
            if t not in _GENERIC_FILLER_STEMS and not t.isdigit()
        ]
        if len(raw_toks) >= 2 and top.total_concepts <= 3:
            rare_terms = [t for t in raw_toks if 0 < self._df.get(t, 0) <= 10]
            if len(rare_terms) >= 2:
                top_set = self._doc_all_tokens[self.sections.index(top.section)]
                rare_matched = sum(
                    1 for t in rare_terms
                    if (self._synonym_map.get(t, {t}) | {t}) & top_set
                )
                if rare_matched < len(rare_terms) and top.bm25_score < 4.0:
                    if top.matched_concepts < top.total_concepts:
                        return False

        return True
