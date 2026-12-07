"""Step 3 checks for the canonical renderer: one fixed line, no style left over."""

from __future__ import annotations

import re

import pytest

from release_gate.render import canonical_section, render_candidate
from release_gate.schemas import GeneratedAnswer

LINE = re.compile(r'^Customer: (.*) \| Section: (.*) \| Value: (.*) \| Quote: "(.*)"$')


def test_exact_format(specs):
    answer = GeneratedAnswer(customer="Northwind Freight LLC", section="11.2", value="90 days",
                             verbatim_quote="Either party may terminate on ninety (90) days' notice.")
    out = render_candidate(answer, specs["termination_notice"])
    assert out == ('Customer: Northwind Freight LLC | Section: 11.2 | Value: 90 days | '
                   'Quote: "Either party may terminate on ninety (90) days\' notice."')
    assert "\n" not in out and LINE.match(out)


def test_style_does_not_survive_rendering(specs):
    spec = specs["termination_notice"]
    plain = GeneratedAnswer(customer="Northwind Freight LLC", section="11.2", value="90 days",
                            verbatim_quote="upon ninety (90) days' prior written notice")
    styled = GeneratedAnswer(customer="  Northwind   Freight LLC ", section="Section 11.2", value="ninety (90) days",
                             verbatim_quote="“upon ninety (90)\n days’ prior written notice”")
    assert render_candidate(plain, spec) == render_candidate(styled, spec)


@pytest.mark.parametrize("raw,expected", [
    ("11.2", "11.2"), ("Section 11.2", "11.2"), ("Sec. 11.2", "11.2"), ("§ 11.2", "11.2"),
    ("Section 11.2(b)", "11.2"), ("Schedule A", "Schedule A"), ("", ""),
])
def test_canonical_section(raw, expected):
    assert canonical_section(raw) == expected


@pytest.mark.parametrize("field,raw,shown", [
    ("termination_notice", "ninety (90) days", "90 days"),
    ("payment_terms", "Net 30", "net 30 days"),
    ("late_fee", "1.50 percent", "1.5% per month"),
    ("liability_cap", "two times annual fees", "2x annual fees"),
    ("governing_law", "the State of New York", "New York"),
    ("termination_notice", "not stated", "not stated"),
])
def test_values_shown_in_canonical_form(specs, field, raw, shown):
    answer = GeneratedAnswer(customer="A", section="1.1", value=raw, verbatim_quote="q")
    assert LINE.match(render_candidate(answer, specs[field])).group(3) == shown


def test_missing_answer_renders_empty_fields():
    assert render_candidate(None) == 'Customer:  | Section:  | Value:  | Quote: ""'


def test_render_without_spec_keeps_value_text():
    answer = GeneratedAnswer(customer="A", section="2.3", value="ninety days", verbatim_quote="x")
    assert LINE.match(render_candidate(answer)).group(3) == "ninety days"
