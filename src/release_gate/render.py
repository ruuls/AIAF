"""Canonical rendering of a candidate answer (Step 3).

Every answer a reviewer sees is rendered into exactly one line:

    Customer: X | Section: Y | Value: Z | Quote: "..."

with no other text, so writing style cannot reveal which model wrote it. Light
canonicalization removes style without changing content: whitespace and quotation marks
are normalized, a "Section"/"Sec."/"§" prefix is dropped from the section, and a value the
grader can parse is shown in the field's canonical display form (so the reviewer sees
exactly the value the grader graded).
"""

from __future__ import annotations

import re

from .fields import FieldSpec, normalize_quote, normalize_text
from .schemas import GeneratedAnswer

_SECTION_NUMBER = re.compile(r"\d+(?:\.\d+)*")


def canonical_section(text: str) -> str:
    clean = normalize_text(text)
    match = _SECTION_NUMBER.search(clean)
    return match.group(0) if match else clean


def canonical_value(text: str, spec: FieldSpec | None) -> str:
    clean = normalize_text(text)
    if spec is None or not clean:
        return clean
    value = spec.extract(clean)
    return spec.show(value) if value is not None else clean


def render_candidate(answer: GeneratedAnswer | None, spec: FieldSpec | None = None) -> str:
    """Render an answer into the canonical one-line template. A missing answer (unparseable
    output) renders with empty fields."""
    if answer is None:
        customer = section = value = quote = ""
    else:
        customer = normalize_text(answer.customer)
        section = canonical_section(answer.section)
        value = canonical_value(answer.value, spec)
        quote = normalize_quote(answer.verbatim_quote)
    return f'Customer: {customer} | Section: {section} | Value: {value} | Quote: "{quote}"'
