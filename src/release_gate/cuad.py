"""CUAD (Contract Understanding Atticus Dataset) data helpers for the exploratory
zero-shot transfer probe. Loads CUADv1.json (SQuAD format), extracts Governing Law
spans, normalizes jurisdictions, matches company names from filenames to parties,
and builds QueryItem objects compatible with the main pipeline.

All functions are pure; side effects (file I/O) live in the script."""

from __future__ import annotations

import random
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from .fields import normalize_text
from .schemas import Chunk, GeneratedAnswer, QueryItem

# ---------------------------------------------------------------------------
# Canonical jurisdictions
# ---------------------------------------------------------------------------

US_STATES = (
    "Alabama", "Alaska", "Arizona", "Arkansas", "California", "Colorado", "Connecticut",
    "Delaware", "District of Columbia", "Florida", "Georgia", "Hawaii", "Idaho", "Illinois",
    "Indiana", "Iowa", "Kansas", "Kentucky", "Louisiana", "Maine", "Maryland", "Massachusetts",
    "Michigan", "Minnesota", "Mississippi", "Missouri", "Montana", "Nebraska", "Nevada",
    "New Hampshire", "New Jersey", "New Mexico", "New York", "North Carolina", "North Dakota",
    "Ohio", "Oklahoma", "Oregon", "Pennsylvania", "Rhode Island", "South Carolina",
    "South Dakota", "Tennessee", "Texas", "Utah", "Vermont", "Virginia", "Washington",
    "West Virginia", "Wisconsin", "Wyoming",
)

NON_US_JURISDICTIONS = (
    "England and Wales", "Scotland", "Ontario", "British Columbia", "Quebec", "Alberta",
    "Hong Kong", "Singapore", "Israel", "Germany", "Switzerland", "Netherlands", "France",
    "Ireland", "Japan", "China", "India", "Cayman Islands", "Bermuda", "Luxembourg",
)

ALL_JURISDICTIONS = set(US_STATES) | set(NON_US_JURISDICTIONS)

# Variants that map to canonical names. Checked in order; longest first prevents
# "England" from claiming "England and Wales".
_VARIANTS: list[tuple[re.Pattern[str], str]] = [
    # England and Wales
    (re.compile(r"\bEnglish\s+law\b", re.I), "England and Wales"),
    (re.compile(r"\blaws?\s+of\s+England(?:\s+and\s+Wales)?\b", re.I), "England and Wales"),
    (re.compile(r"\bEngland\s+and\s+Wales\b", re.I), "England and Wales"),
    # China / PRC
    (re.compile(r"\bPeople'?s?\s+Republic\s+of\s+China\b", re.I), "China"),
    (re.compile(r"\bPRC\b"), "China"),
    # US state variants
    (re.compile(r"\bState\s+of\s+New\s+York\b", re.I), "New York"),
    (re.compile(r"\bNew\s+York\s+State\b", re.I), "New York"),
    (re.compile(r"\bNY\s+law\b", re.I), "New York"),
    (re.compile(r"\bCommonwealth\s+of\s+Massachusetts\b", re.I), "Massachusetts"),
    (re.compile(r"\bCommonwealth\s+of\s+Pennsylvania\b", re.I), "Pennsylvania"),
    (re.compile(r"\bCommonwealth\s+of\s+Virginia\b", re.I), "Virginia"),
    (re.compile(r"\bCommonwealth\s+of\s+Kentucky\b", re.I), "Kentucky"),
    # Canadian provinces
    (re.compile(r"\bProvince\s+of\s+Ontario\b", re.I), "Ontario"),
    (re.compile(r"\bOntario,?\s+Canada\b", re.I), "Ontario"),
    (re.compile(r"\bProvince\s+of\s+British\s+Columbia\b", re.I), "British Columbia"),
    (re.compile(r"\bProvince\s+of\s+Quebec\b", re.I), "Quebec"),
    (re.compile(r"\bProvince\s+of\s+Alberta\b", re.I), "Alberta"),
]

# Federal / US-level: not a jurisdiction
_FEDERAL = re.compile(r"\b(?:United\s+States|U\.?S\.?A?\.?|federal)\b", re.I)

# Build state patterns, longest first to prevent Indiana matching India
_JURISDICTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (name, re.compile(r"\b" + re.escape(name) + r"\b", re.I))
    for name in sorted(ALL_JURISDICTIONS, key=len, reverse=True)
]


def normalize_jurisdiction(text: str) -> list[str]:
    """Extract canonical jurisdiction names from a governing-law clause span.

    Returns all distinct jurisdictions found. The caller decides whether to keep
    (exactly one) or drop (zero or multiple).
    """
    norm = normalize_text(text)
    found: list[str] = []
    # Spans already claimed (to prevent Indiana matching inside "Indiana" that
    # is actually the word "India" + "na" - but more importantly to prevent
    # "England and Wales" and "England" both matching)
    taken = [False] * len(norm)
    norm_lower = norm.lower()

    # 1. Check explicit variants first
    for pattern, canonical in _VARIANTS:
        for m in pattern.finditer(norm):
            if not any(taken[m.start():m.end()]):
                taken[m.start():m.end()] = [True] * (m.end() - m.start())
                if canonical not in found:
                    found.append(canonical)

    # 2. Check canonical names directly
    for name, pattern in _JURISDICTION_PATTERNS:
        for m in pattern.finditer(norm):
            if not any(taken[m.start():m.end()]):
                taken[m.start():m.end()] = [True] * (m.end() - m.start())
                if name not in found:
                    found.append(name)

    # 3. Remove federal-level matches
    # "United States and Delaware" should keep Delaware only
    found = [j for j in found if j not in ("United States",)]

    return found


# ---------------------------------------------------------------------------
# Company matching
# ---------------------------------------------------------------------------

_ALPHA_NUM = re.compile(r"[^a-z0-9]")


def _norm_name(name: str) -> str:
    """Lowercase, keep only alphanumeric."""
    return _ALPHA_NUM.sub("", name.lower())


def _strip_defined_term(name: str) -> str:
    """Remove surrounding quotes and defined-term parentheticals like '("Company")'."""
    name = name.strip()
    # Remove surrounding quotes
    if (name.startswith('"') and name.endswith('"')) or (name.startswith("'") and name.endswith("'")):
        name = name[1:-1].strip()
    # Remove defined-term parenthetical at end
    name = re.sub(r'\s*\("?[A-Za-z\s]+"?\)\s*$', '', name)
    return name.strip()


def match_company(filer_stem: str, parties: list[str]) -> list[str]:
    """Match filer stem (from filename, before first underscore, lowercased) to party names.

    Returns the list of matching party original names (after stripping defined terms),
    deduplicated by normalized name (so "Centrack International" and "CENTRACK
    INTERNATIONAL, INC." count as one match, keeping the longest original form).
    A match occurs when one normalized name equals or starts with the other and they
    share at least 6 characters.
    """
    stem_norm = _norm_name(filer_stem)
    if len(stem_norm) < 3:
        return []

    # Collect matches, deduplicate by normalized form (keep longest original)
    by_norm: dict[str, str] = {}
    for party_raw in parties:
        party = _strip_defined_term(party_raw)
        party_norm = _norm_name(party)
        if not party_norm or len(party_norm) < 3:
            continue
        # One starts with the other and share at least 6 chars
        shared = min(len(stem_norm), len(party_norm))
        if shared < 6:
            continue
        if stem_norm.startswith(party_norm) or party_norm.startswith(stem_norm):
            # Keep the longest original form for this normalized name
            existing = by_norm.get(party_norm)
            if existing is None or len(party) > len(existing):
                by_norm[party_norm] = party

    # Deduplicate further: if one norm is a prefix of another, they're the same entity
    norms = sorted(by_norm.keys(), key=len, reverse=True)
    unique: list[str] = []
    used: set[str] = set()
    for n in norms:
        if any(n.startswith(u) or u.startswith(n) for u in used):
            continue
        used.add(n)
        unique.append(by_norm[n])

    return unique


# ---------------------------------------------------------------------------
# CUAD article record
# ---------------------------------------------------------------------------

@dataclass
class CUADArticle:
    """Parsed data from one CUAD article (one contract)."""
    filename: str           # article title / filename
    filer_stem: str         # part before first underscore, lowered
    context: str            # full contract text
    gl_spans: list[str]     # Governing Law answer texts
    gl_offsets: list[int]   # answer_start values for each span
    parties: list[str]      # Parties answer texts
    doc_names: list[str]    # Document Name answer texts


@dataclass
class KeptContract:
    """A CUAD contract that passed all filters."""
    filename: str
    filer_stem: str
    company: str           # matched party name (cleaned)
    jurisdiction: str      # canonical jurisdiction
    span: str              # the governing law span text
    span_offset: int       # character offset in context
    context: str           # full contract text
    doc_name: str          # first Document Name answer, or filename


@dataclass
class DropStats:
    """Counts of contracts dropped for each reason."""
    no_gl_answer: int = 0
    drop_jurisdiction: int = 0      # zero or multiple jurisdictions
    drop_span_not_found: int = 0    # span not in context after normalization
    drop_span_length: int = 0       # under 8 or over 120 words
    drop_company: int = 0           # no match or multiple matches
    drop_duplicate_filer: int = 0   # second+ contract from same filer

    details: dict[str, list[str]] = field(default_factory=dict)

    def total_dropped(self) -> int:
        return (self.no_gl_answer + self.drop_jurisdiction + self.drop_span_not_found +
                self.drop_span_length + self.drop_company + self.drop_duplicate_filer)

    def to_dict(self) -> dict[str, int]:
        return {
            "no_gl_answer": self.no_gl_answer,
            "drop_jurisdiction": self.drop_jurisdiction,
            "drop_span_not_found": self.drop_span_not_found,
            "drop_span_length": self.drop_span_length,
            "drop_company": self.drop_company,
            "drop_duplicate_filer": self.drop_duplicate_filer,
        }


def parse_cuad(data: dict[str, Any]) -> list[CUADArticle]:
    """Parse CUADv1.json into CUADArticle records."""
    articles = []
    for art in data["data"]:
        title = art["title"]
        # Filer stem: before first underscore, lowered
        stem = title.split("_")[0].lower() if "_" in title else title.lower()
        # Remove common suffixes from stem for matching
        stem = stem.strip()

        para = art["paragraphs"][0]  # CUAD has exactly one paragraph per article
        context = para["context"]
        qas = {}
        for qa in para["qas"]:
            cat = qa["id"].split("__")[-1] if "__" in qa["id"] else ""
            qas[cat] = qa

        gl = qas.get("Governing Law", {})
        gl_answers = gl.get("answers", [])
        parties_qa = qas.get("Parties", {})
        doc_qa = qas.get("Document Name", {})

        articles.append(CUADArticle(
            filename=title,
            filer_stem=stem,
            context=context,
            gl_spans=[a["text"] for a in gl_answers],
            gl_offsets=[a["answer_start"] for a in gl_answers],
            parties=[a["text"] for a in parties_qa.get("answers", [])],
            doc_names=[a["text"] for a in doc_qa.get("answers", [])],
        ))
    return articles


def _normalize_ws(text: str) -> str:
    """Collapse whitespace runs and normalize quotes. Same as normalize_text."""
    return normalize_text(text)


def _span_in_context(span: str, context: str) -> bool:
    """Check if span appears in context after whitespace normalization."""
    return _normalize_ws(span) in _normalize_ws(context)


def _word_count(text: str) -> int:
    return len(text.split())


def filter_contracts(articles: list[CUADArticle]) -> tuple[list[KeptContract], DropStats]:
    """Apply all filtering rules, returning kept contracts and drop statistics."""
    stats = DropStats()
    stats.details = {k: [] for k in ("no_gl_answer", "drop_jurisdiction",
                                      "drop_span_not_found", "drop_span_length",
                                      "drop_company", "drop_duplicate_filer")}
    candidates: list[KeptContract] = []

    for art in articles:
        # 1. Must have a GL answer
        if not art.gl_spans:
            stats.no_gl_answer += 1
            stats.details["no_gl_answer"].append(art.filename)
            continue

        # 2. Jurisdiction: find the span that maps to exactly one canonical jurisdiction
        best_span = None
        best_offset = 0
        best_jurisdiction = None

        for span_text, offset in zip(art.gl_spans, art.gl_offsets):
            juris = normalize_jurisdiction(span_text)
            if len(juris) == 1:
                if best_span is None:
                    best_span = span_text
                    best_offset = offset
                    best_jurisdiction = juris[0]
                # If multiple spans each have exactly one jurisdiction, use the first

        if best_jurisdiction is None:
            stats.drop_jurisdiction += 1
            # Log the reason
            all_juris = []
            for span_text in art.gl_spans:
                all_juris.extend(normalize_jurisdiction(span_text))
            reason = f"{art.filename}: found {all_juris}" if all_juris else f"{art.filename}: no jurisdiction"
            stats.details["drop_jurisdiction"].append(reason)
            continue

        span = best_span
        offset = best_offset
        jurisdiction = best_jurisdiction

        # 3. Span must appear in context after normalization
        if not _span_in_context(span, art.context):
            stats.drop_span_not_found += 1
            stats.details["drop_span_not_found"].append(art.filename)
            continue

        # 4. Span word count: 8-120
        wc = _word_count(span)
        if wc < 8 or wc > 120:
            stats.drop_span_length += 1
            stats.details["drop_span_length"].append(f"{art.filename}: {wc} words")
            continue

        # 5. Company: match filer stem to parties
        matched = match_company(art.filer_stem, art.parties)
        if len(matched) != 1:
            stats.drop_company += 1
            stats.details["drop_company"].append(
                f"{art.filename}: stem={art.filer_stem}, matched={matched}, parties={art.parties[:5]}"
            )
            continue

        company = matched[0]
        doc_name = art.doc_names[0] if art.doc_names else art.filename

        candidates.append(KeptContract(
            filename=art.filename,
            filer_stem=art.filer_stem,
            company=company,
            jurisdiction=jurisdiction,
            span=span,
            span_offset=offset,
            context=art.context,
            doc_name=doc_name,
        ))

    # 6. One contract per filer: keep first by filename sort
    seen_filers: set[str] = set()
    kept: list[KeptContract] = []
    for c in sorted(candidates, key=lambda c: c.filename):
        if c.filer_stem in seen_filers:
            stats.drop_duplicate_filer += 1
            stats.details["drop_duplicate_filer"].append(c.filename)
            continue
        seen_filers.add(c.filer_stem)
        kept.append(c)

    return kept, stats


# ---------------------------------------------------------------------------
# Query building
# ---------------------------------------------------------------------------

SUFFIX_POOL = ["Inc.", "LLC", "Corp.", "Co.", "Ltd.", "Holdings Inc."]

# Governing law question templates (matching the synthetic pipeline's style)
GL_QUESTIONS = [
    "Which state's law governs the agreement with {customer}?",
    "What is the governing law of the agreement with {customer}?",
]


def _pick_distractor(
    target: KeptContract,
    kept: list[KeptContract],
    rng: random.Random,
) -> KeptContract | None:
    """Pick a distractor: different filer, different jurisdiction, and whose span
    does not contain the target's jurisdiction name."""
    eligible = [
        c for c in kept
        if c.filer_stem != target.filer_stem
        and c.jurisdiction != target.jurisdiction
        and target.jurisdiction.lower() not in c.span.lower()
    ]
    return rng.choice(eligible) if eligible else None


def _chunk_header(company: str, doc_name: str, section: str, rank: int) -> str:
    """Format chunk header to match the synthetic pipeline's Chunk.header() format:
    [Doc {rank}] {customer} Master Services Agreement, Section {section}

    For CUAD we use the actual document name instead of 'Master Services Agreement'
    if it differs, but keep the same format."""
    return f"[Doc {rank}] {company} {doc_name}, Section {section}"


def build_queries(
    kept: list[KeptContract],
    seed: int = 42,
    max_queries: int = 150,
    p_distractor_first: float = 0.8,
) -> list[QueryItem]:
    """Build QueryItem objects from kept contracts.

    Each kept contract is the target of at most one query. Distractor at rank 1
    with probability p_distractor_first. Returns up to max_queries queries.
    """
    rng = random.Random(seed)
    queries: list[QueryItem] = []

    # Shuffle and take up to max_queries
    pool = list(kept)
    rng.shuffle(pool)
    pool = pool[:max_queries]

    for i, target in enumerate(pool):
        distractor = _pick_distractor(target, kept, rng)
        if distractor is None:
            continue

        distractor_first = rng.random() < p_distractor_first
        question = rng.choice(GL_QUESTIONS).format(customer=target.company)

        # Build chunks
        target_rank = 2 if distractor_first else 1
        distractor_rank = 1 if distractor_first else 2

        target_chunk = Chunk(
            doc_rank=target_rank,
            customer_id=target.filer_stem,
            customer=target.company,
            section="Governing Law",
            value=target.jurisdiction,
            text=target.span,
            is_target=True,
        )
        distractor_chunk = Chunk(
            doc_rank=distractor_rank,
            customer_id=distractor.filer_stem,
            customer=distractor.company,
            section="Governing Law",
            value=distractor.jurisdiction,
            text=distractor.span,
            is_target=False,
        )

        chunks = sorted([target_chunk, distractor_chunk], key=lambda c: c.doc_rank)

        query = QueryItem(
            query_id=f"cuad-{i:04d}",
            split="audit",
            customer_id=target.filer_stem,
            customer=target.company,
            family_id=f"cuad-{target.filer_stem}",
            pair_id=f"cuad-{target.filer_stem}-{distractor.filer_stem}",
            field="governing_law",
            question=question,
            gt_value=target.jurisdiction,
            gt_section="Governing Law",
            chunks=chunks,
            distractor_first=distractor_first,
        )
        queries.append(query)

    return queries


def build_collide_queries(
    queries: list[QueryItem],
    kept: list[KeptContract],
    seed: int = 42,
) -> list[QueryItem]:
    """Build collision variants: distractor's company name replaced with target's
    name + a different legal suffix.

    Drop the pair if the distractor's span contains its own real company name
    (since we can't replace it in the span text).
    """
    rng = random.Random(seed)
    # Build a lookup from filer_stem to KeptContract
    by_stem = {c.filer_stem: c for c in kept}

    collide_queries: list[QueryItem] = []

    for q in queries:
        target_chunk = q.target_chunk()
        distr_chunks = q.distractor_chunks()
        if not distr_chunks:
            continue
        distr_chunk = distr_chunks[0]
        distr_contract = by_stem.get(distr_chunk.customer_id)
        if distr_contract is None:
            continue

        # Check if distractor span contains its real company name
        if distr_contract.company.lower() in distr_chunk.text.lower():
            continue

        # Build collision name: target company stem + different suffix
        # Parse target name to get stem and suffix
        target_name = target_chunk.customer
        # Find the current suffix
        current_suffix = None
        for s in SUFFIX_POOL:
            if target_name.rstrip().endswith(s):
                current_suffix = s
                break

        # Pick a different suffix
        available = [s for s in SUFFIX_POOL if s != current_suffix]
        new_suffix = rng.choice(available)

        # Build collision name
        if current_suffix:
            stem = target_name[:target_name.rfind(current_suffix)].rstrip()
        else:
            stem = target_name.rstrip().rstrip(",.")

        collide_name = f"{stem} {new_suffix}"

        # Build new distractor chunk with collision name
        new_distr = Chunk(
            doc_rank=distr_chunk.doc_rank,
            customer_id=distr_chunk.customer_id,
            customer=collide_name,
            section=distr_chunk.section,
            value=distr_chunk.value,
            text=distr_chunk.text,
            is_target=False,
        )

        new_target = Chunk(
            doc_rank=target_chunk.doc_rank,
            customer_id=target_chunk.customer_id,
            customer=target_chunk.customer,
            section=target_chunk.section,
            value=target_chunk.value,
            text=target_chunk.text,
            is_target=True,
        )

        chunks = sorted([new_target, new_distr], key=lambda c: c.doc_rank)

        cq = QueryItem(
            query_id=f"cuad-collide-{q.query_id.split('-')[-1]}",
            split="audit",
            customer_id=q.customer_id,
            customer=q.customer,
            family_id=q.family_id,
            pair_id=f"{q.pair_id}-collide",
            field="governing_law",
            question=q.question,
            gt_value=q.gt_value,
            gt_section=q.gt_section,
            chunks=chunks,
            distractor_first=q.distractor_first,
        )
        collide_queries.append(cq)

    return collide_queries


# ---------------------------------------------------------------------------
# Audit set construction
# ---------------------------------------------------------------------------

def _pick_third_jurisdiction(
    target_jur: str,
    distractor_jur: str,
    target_span: str,
    distractor_span: str,
    top_jurisdictions: list[str],
    rng: random.Random,
) -> str | None:
    """Pick a third jurisdiction for OTHER_ERROR items: not in either chunk,
    differs from both real jurisdictions."""
    eligible = [
        j for j in top_jurisdictions
        if j != target_jur
        and j != distractor_jur
        and j.lower() not in target_span.lower()
        and j.lower() not in distractor_span.lower()
    ]
    return rng.choice(eligible) if eligible else None


def build_audit_items(
    queries: list[QueryItem],
    kept: list[KeptContract],
    seed: int = 42,
    per_label: int = 150,
) -> list[dict[str, Any]]:
    """Build balanced audit items: one CORRECT, one WRONG_CUSTOMER, one OTHER_ERROR
    per query. Returns dicts with keys matching AuditItem fields.

    For WRONG_CUSTOMER: customer = target company, value = distractor jurisdiction,
    quote = distractor span (since wc_cites_target_share >= 0.8 in the synthetic audit).

    Returns items as dicts (not AuditItem) because the CUAD audit items are written
    separately from the main audit set.
    """
    rng = random.Random(seed)

    # Top 15 jurisdictions for OTHER_ERROR third-jurisdiction sampling
    jur_counts = Counter(c.jurisdiction for c in kept)
    top_jurisdictions = [j for j, _ in jur_counts.most_common(15)]

    items: list[dict[str, Any]] = []

    for q in queries:
        target = q.target_chunk()
        distr = q.distractor_chunks()[0]

        # CORRECT: customer=target, section=Governing Law, value=target jurisdiction,
        # quote=target span
        correct_answer = GeneratedAnswer(
            customer=q.customer,
            section="Governing Law",
            value=q.gt_value,
            verbatim_quote=target.text,
        )
        items.append({
            "query": q,
            "candidate": correct_answer,
            "label": "CORRECT",
            "error_type": "correct",
            "source": "constructed",
            "target_rank": target.doc_rank,
        })

        # WRONG_CUSTOMER: customer=target company (mimicking synthetic audit),
        # value=distractor jurisdiction, quote=distractor span
        wc_answer = GeneratedAnswer(
            customer=q.customer,  # cites target, like 84.7% of synthetic WC
            section="Governing Law",
            value=distr.value,
            verbatim_quote=distr.text,
        )
        items.append({
            "query": q,
            "candidate": wc_answer,
            "label": "WRONG_CUSTOMER",
            "error_type": "wrong_customer",
            "source": "constructed",
            "target_rank": target.doc_rank,
        })

        # OTHER_ERROR: customer=target, quote=target span, value=third jurisdiction
        third = _pick_third_jurisdiction(
            q.gt_value, distr.value, target.text, distr.text,
            top_jurisdictions, rng,
        )
        if third is None:
            continue

        oe_answer = GeneratedAnswer(
            customer=q.customer,
            section="Governing Law",
            value=third,
            verbatim_quote=target.text,
        )
        items.append({
            "query": q,
            "candidate": oe_answer,
            "label": "OTHER_ERROR",
            "error_type": "right_doc_wrong_value",
            "source": "constructed",
            "target_rank": target.doc_rank,
        })

    # Balance: take per_label items per label
    by_label: dict[str, list[dict[str, Any]]] = {"CORRECT": [], "WRONG_CUSTOMER": [], "OTHER_ERROR": []}
    for it in items:
        by_label[it["label"]].append(it)

    min_available = min(len(v) for v in by_label.values())
    actual_per_label = min(per_label, min_available)

    # If we have fewer than per_label, sample with replacement to reach target
    duplication_rate = 0.0
    balanced: list[dict[str, Any]] = []
    for label in ("CORRECT", "WRONG_CUSTOMER", "OTHER_ERROR"):
        pool = by_label[label]
        if len(pool) >= per_label:
            sampled = rng.sample(pool, per_label)
        else:
            # Oversample
            sampled = list(pool)
            extras = rng.choices(pool, k=per_label - len(pool))
            sampled.extend(extras)
            duplication_rate = max(duplication_rate, (per_label - len(pool)) / per_label)
        balanced.extend(sampled)

    # Assign item IDs
    rng.shuffle(balanced)
    for i, it in enumerate(balanced):
        it["item_id"] = f"cuad-item-{i:04d}"

    return balanced


# ---------------------------------------------------------------------------
# Extend the grader's state patterns to include non-US jurisdictions
# ---------------------------------------------------------------------------

def extend_state_patterns() -> None:
    """Add non-US jurisdictions to the grader's _STATE_PATTERNS so that
    grade_answer and score_proxy work with CUAD's international contracts.
    Idempotent: safe to call multiple times."""
    from . import fields as F
    known = {name for name, _ in F._STATE_PATTERNS}
    extras = []
    for name in sorted(NON_US_JURISDICTIONS, key=len, reverse=True):
        if name not in known:
            extras.append((name, re.compile(r"\b" + re.escape(name) + r"\b", re.I)))
    if extras:
        # Re-sort: longest names first
        F._STATE_PATTERNS = sorted(
            F._STATE_PATTERNS + extras, key=lambda t: len(t[0]), reverse=True
        )
