"""Field specifications, text normalization, and value parsing.

The same parsing rules recover a value from a clause (the generator's regex check) and
from a model's `value` string (the grader's value check), so the two can never disagree
about what a value means.

A field can state a second value in the same clause (`other_values` in configs/data.yaml):
a different quantity of the same kind, such as the cure period next to the notice period
for convenience. Answering with that number is the wrong-detail error: the right contract,
the wrong value.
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
_DAYS = _NUM + r"\s*\)?\s*-?\s*(?:calendar\s+|business\s+)?days?\b"  # "30 days", "(30) days", "30-day"
_PATTERNS = {
    "days": [_DAYS],
    "net_days": [r"\bnet\s*" + _NUM, _DAYS],
    "months": [_NUM + r"\s*\)?\s*-?\s*(?:calendar\s+)?months?\b"],
    "percent": [_NUM + r"\s*\)?\s*(?:%|percent\b|per\s*cent\b)"],
    "multiple": [_NUM + r"\s*\)?\s*(?:x\b|×|times\b)"],
}
_YEARS = re.compile(_NUM + r"\s*\)?\s*-?\s*years?\b", re.I)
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


def _all_states(text: str) -> list[str]:
    """Every state named in text, in order. Longest names claim their span first, so
    "West Virginia" is not also counted as "Virginia"."""
    taken = [False] * len(text)
    found: list[tuple[int, str]] = []
    for state, pattern in _STATE_PATTERNS:
        for match in pattern.finditer(text):
            if not any(taken[match.start():match.end()]):
                taken[match.start():match.end()] = [True] * (match.end() - match.start())
                found.append((match.start(), state))
    return [state for _, state in sorted(found)]


def _all_numbers(kind: str, text: str) -> list[float]:
    """Every number stated with the field's unit (e.g. "30 days", "1.5%", "2x"), in order.
    Bare numbers such as section numbers are not counted."""
    found: list[tuple[int, float]] = []
    spans: set[int] = set()
    for pattern in _PATTERNS[kind]:
        for match in re.finditer(pattern, text, re.I):
            if match.start(1) not in spans:
                spans.add(match.start(1))
                found.append((match.start(1), float(match.group(1))))
    if kind == "months":
        for match in _YEARS.finditer(text):
            if match.start(1) not in spans:
                spans.add(match.start(1))
                found.append((match.start(1), float(match.group(1)) * 12))
    return [value for _, value in sorted(found)]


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
    # The second quantity some clauses state (empty: one value per clause).
    other_values: tuple[str, ...] = ()
    other_label: str = ""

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

    def extract_all(self, text: str | None) -> list[str]:
        """Every distinct value of this field's kind that `text` states, in order of first
        mention. Only unit-bearing numbers count, so "Section 5.5: 30 days" gives ["30"]."""
        if text is None:
            return []
        clean = normalize_text(text)
        raw = _all_states(clean) if self.kind == "state" else [fmt_number(n) for n in _all_numbers(self.kind, clean)]
        out: list[str] = []
        for value in raw:
            if not any(self.equal(value, seen) for seen in out):
                out.append(value)
        return out

    def mentions(self, text: str | None, value: str) -> bool:
        """Whether `text` states `value` (with the field's unit)."""
        return any(self.equal(v, value) for v in self.extract_all(text))

    def equal(self, a: str | None, b: str | None) -> bool:
        if a is None or b is None:
            return False
        if self.kind == "state":
            return a.casefold() == b.casefold()
        return abs(float(a) - float(b)) < 1e-9

    def show(self, canonical: str) -> str:
        return self.display.format(v=canonical)

    def render_clause(self, template_id: int, value: str, party: str, other: str | None = None) -> str:
        template = self.templates[template_id]
        if "{other" in template and other is None:
            raise ValueError(f"field {self.name}: template {template_id} needs a second value")
        words = int_to_words(int(float(value))) if "{value_words}" in template else ""
        other_words = int_to_words(int(float(other))) if "{other_words}" in template else ""
        return template.format(value=value, value_words=words, party=party, other=other or "",
                               other_words=other_words)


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
        raw_other = raw.get("other_values") or []
        if kind == "state":
            other_values = tuple(str(v).strip() for v in raw_other)
            if any(v not in US_STATES for v in other_values):
                raise ConfigError(f"field {name}: other_values must be US states")
        else:
            other_values = tuple(fmt_number(float(v)) for v in raw_other)
        two = ["{other" in t for t in templates]
        if other_values and not all(two):
            raise ConfigError(f"field {name}: with other_values, every template must state {{other}}")
        if any(two) and not other_values:
            raise ConfigError(f"field {name}: a template uses {{other}} but other_values is empty")
        if other_values and len(other_values) < 2:
            raise ConfigError(f"field {name}: other_values needs at least 2 values so one always differs from the value")
        if any("{other_words}" in t for t in templates) and any(float(v) != int(float(v)) for v in other_values):
            raise ConfigError(f"field {name}: {{other_words}} needs integer other_values")
        lo, hi = raw["articles"]
        spec = FieldSpec(
            name=name, label=raw["label"], kind=kind, display=raw["display"], values=values,
            templates=templates, questions=tuple(raw["questions"]), articles=(int(lo), int(hi)),
            other_values=other_values, other_label=str(raw.get("other_label", "")),
        )
        for template_id in range(len(templates)):  # every template must state recoverable values
            for value in values:
                if not other_values:
                    text = spec.render_clause(template_id, value, party="Customer")
                    if not spec.equal(spec.extract(text), value):
                        raise ConfigError(f"field {name}: template {template_id} does not yield value {value} to the parser: {text!r}")
                    continue
                for other in other_values:
                    if spec.equal(other, value):
                        continue
                    text = spec.render_clause(template_id, value, party="Customer", other=other)
                    stated = spec.extract_all(text)
                    if len(stated) != 2 or not spec.mentions(text, value) or not spec.mentions(text, other):
                        raise ConfigError(f"field {name}: template {template_id} must state exactly {value} and {other} "
                                          f"to the parser, found {stated}: {text!r}")
        specs[name] = spec
    return specs


def draw_other(spec: FieldSpec, value: str, rng: Any) -> str | None:
    """The clause's second value: any of other_values except the clause's own value."""
    if not spec.other_values:
        return None
    return rng.choice([v for v in spec.other_values if not spec.equal(v, value)])
