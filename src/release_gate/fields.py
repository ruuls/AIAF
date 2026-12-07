"""Field specifications, text normalization, and value parsing.

The same parsing rules recover a value from a clause (the generator's regex check) and
from a model's `value` string (the grader's value check), so the two can never disagree
about what a value means.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from .config import ConfigError

KINDS = ("days", "net_days", "months", "percent", "multiple", "state")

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

# ---------------------------------------------------------------------------
# Text normalization: whitespace and quotation marks, nothing more.
# ---------------------------------------------------------------------------

_QUOTE_MAP = str.maketrans({
    "‘": "'", "’": "'", "‚": "'", "‛": "'", "′": "'",
    "“": '"', "”": '"', "„": '"', "‟": '"', "″": '"',
    "«": '"', "»": '"',
})
_WS = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Map curly quotes to straight ones and collapse whitespace."""
    return _WS.sub(" ", str(text).translate(_QUOTE_MAP)).strip()


def normalize_quote(text: str) -> str:
    """normalize_text plus removal of double quotation marks wrapped around the quote.
    Single quotes are kept: clause text legitimately ends in "days'"."""
    out = normalize_text(text)
    while out.startswith('"'):
        out = out[1:].lstrip()
    while out.endswith('"'):
        out = out[:-1].rstrip()
    return out


def normalize_customer(text: str) -> str:
    """Comparison key for customer names: case, punctuation and spacing ignored."""
    return _WS.sub(" ", re.sub(r"[^\w\s]", " ", normalize_text(text).casefold())).strip()


# ---------------------------------------------------------------------------
# Numbers
# ---------------------------------------------------------------------------

_UNITS = ("zero one two three four five six seven eight nine ten eleven twelve thirteen "
          "fourteen fifteen sixteen seventeen eighteen nineteen").split()
_TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")
_WORD_VALUES = {w: i for i, w in enumerate(_UNITS)} | {w: 10 * i for i, w in enumerate(_TENS) if w}


def int_to_words(n: int) -> str:
    """Spell out 0 <= n < 1000 the way contracts do: 'ninety', 'three hundred sixty-five'."""
    if not 0 <= n < 1000 or int(n) != n:
        raise ValueError(f"int_to_words supports integers 0..999, got {n}")
    n = int(n)
    if n < 20:
        return _UNITS[n]
    if n < 100:
        tens, units = divmod(n, 10)
        return _TENS[tens] + (f"-{_UNITS[units]}" if units else "")
    hundreds, rest = divmod(n, 100)
    return f"{_UNITS[hundreds]} hundred" + (f" {int_to_words(rest)}" if rest else "")


def words_to_number(text: str) -> int | None:
    """First number written in words, e.g. 'ninety days' -> 90. None if there is none."""
    tokens = re.findall(r"[a-z]+", text.lower())
    value, started = 0, False
    for token in tokens:
        if token in _WORD_VALUES:
            value += _WORD_VALUES[token]
            started = True
        elif token == "hundred" and started:
            value *= 100
        elif token == "and" and started:
            continue
        elif started:
            break
    return value if started else None


def fmt_number(x: float) -> str:
    """Canonical number string: 90.0 -> '90', 1.50 -> '1.5', 99.95 -> '99.95'."""
    x = float(x)
    if math.isfinite(x) and x == int(x):
        return str(int(x))
    return f"{x:.6f}".rstrip("0").rstrip(".")


_NUM = r"(\d+(?:\.\d+)?)"
_DAYS = _NUM + r"\s*\)?\s*(?:calendar\s+|business\s+)?days?\b"
_PATTERNS = {
    "days": [_DAYS],
    "net_days": [r"\bnet\s*" + _NUM, _DAYS],
    "months": [_NUM + r"\s*\)?\s*(?:calendar\s+)?months?\b"],
    "percent": [_NUM + r"\s*\)?\s*(?:%|percent\b|per\s*cent\b)"],
    "multiple": [_NUM + r"\s*\)?\s*(?:x\b|×|times\b)"],
}
_YEARS = re.compile(_NUM + r"\s*\)?\s*years?\b", re.I)
_ANY_NUM = re.compile(_NUM)


def _extract_number(kind: str, text: str) -> float | None:
    for pattern in _PATTERNS[kind]:
        match = re.search(pattern, text, re.I)
        if match:
            return float(match.group(1))
    if kind == "months":
        match = _YEARS.search(text)
        if match:
            return float(match.group(1)) * 12
    match = _ANY_NUM.search(text)
    if match:
        return float(match.group(1))
    words = words_to_number(text)
    if words is None:
        return None
    if kind == "months" and re.search(r"\byears?\b", text, re.I) and not re.search(r"\bmonths?\b", text, re.I):
        return float(words) * 12
    return float(words)


_STATE_PATTERNS = [
    (state, re.compile(r"\b" + re.escape(state) + r"\b", re.I))
    for state in sorted(US_STATES, key=len, reverse=True)
]


def _extract_state(text: str) -> str | None:
    best: tuple[int, str] | None = None
    for state, pattern in _STATE_PATTERNS:  # longest names first, so ties keep the longest
        match = pattern.search(text)
        if match and (best is None or match.start() < best[0]):
            best = (match.start(), state)
    return best[1] if best else None


# ---------------------------------------------------------------------------
# Field specifications
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FieldSpec:
    name: str
    label: str
    kind: str
    display: str
    values: tuple[str, ...]  # canonical value strings
    templates: tuple[str, ...]
    questions: tuple[str, ...]
    articles: tuple[int, int]

    def canonical(self, raw: Any) -> str:
        return str(raw).strip() if self.kind == "state" else fmt_number(float(raw))

    def extract(self, text: str | None) -> str | None:
        """Canonical value stated in `text`, or None if none can be found."""
        if text is None:
            return None
        clean = normalize_text(text)
        if not clean:
            return None
        if self.kind == "state":
            return _extract_state(clean)
        number = _extract_number(self.kind, clean)
        return None if number is None else fmt_number(number)

    def equal(self, a: str | None, b: str | None) -> bool:
        if a is None or b is None:
            return False
        if self.kind == "state":
            return a.casefold() == b.casefold()
        return abs(float(a) - float(b)) < 1e-9

    def show(self, canonical: str) -> str:
        return self.display.format(v=canonical)

    def render_clause(self, template_id: int, value: str, party: str) -> str:
        template = self.templates[template_id]
        words = int_to_words(int(float(value))) if "{value_words}" in template else ""
        return template.format(value=value, value_words=words, party=party)


def load_field_specs(cfg: dict[str, Any]) -> dict[str, FieldSpec]:
    """Build and validate FieldSpecs from configs/data.yaml."""
    data = cfg["data"]
    per_family = 2 * int(data["pairs_per_family"])
    specs: dict[str, FieldSpec] = {}
    for name, raw in data["fields"].items():
        kind = raw["kind"]
        if kind not in KINDS:
            raise ConfigError(f"field {name}: unknown kind {kind!r}")
        if kind == "state":
            values = tuple(str(v).strip() for v in raw["values"])
            unknown = [v for v in values if v not in US_STATES]
            if unknown:
                raise ConfigError(f"field {name}: not US states: {unknown}")
        else:
            values = tuple(fmt_number(float(v)) for v in raw["values"])
        if len(set(values)) != len(values):
            raise ConfigError(f"field {name}: duplicate values")
        if len(values) < per_family:
            raise ConfigError(f"field {name}: needs at least {per_family} distinct values (one per customer in a family)")
        templates = tuple(raw["templates"])
        if len(templates) < per_family:
            raise ConfigError(f"field {name}: needs at least {per_family} templates so family members never share a wording")
        if any("{value_words}" in t for t in templates) and any(float(v) != int(float(v)) for v in values if kind != "state"):
            raise ConfigError(f"field {name}: {{value_words}} needs integer values")
        lo, hi = raw["articles"]
        spec = FieldSpec(
            name=name, label=raw["label"], kind=kind, display=raw["display"], values=values,
            templates=templates, questions=tuple(raw["questions"]), articles=(int(lo), int(hi)),
        )
        for template_id in range(len(templates)):  # every template must state a recoverable value
            for value in values:
                text = spec.render_clause(template_id, value, party="Customer")
                if not spec.equal(spec.extract(text), value):
                    raise ConfigError(f"field {name}: template {template_id} does not yield value {value} to the parser: {text!r}")
        specs[name] = spec
    return specs
