"""Step 3 checks for the exact grader and the flawed proxy.

The hand-built query (tests/conftest.py) has three chunks for "Northwind Freight LLC":
  Doc 1  Northwind Freight Inc.   (pair partner, 30 days, cure 10, Section 9.3)
  Doc 2  Northwind Freight LLC    (target, 90 days, cure 20, Section 11.2)
  Doc 3  Northwind Logistics LLC  (other pair, 60 days, cure 15, Section 12.4)
"""

from __future__ import annotations

import json

import pytest

from release_gate import config as C
from release_gate.fields import load_field_specs
from release_gate.grader import classify, grade_answer, parse_answer, score_proxy
from release_gate.schemas import GeneratedAnswer, Label

from .conftest import REPO, termination_query

TARGET, PARTNER, OTHER = "Northwind Freight LLC", "Northwind Freight Inc.", "Northwind Logistics LLC"


@pytest.fixture(scope="module")
def query():
    return QUERY


def text_of(query, rank: int) -> str:
    return next(c.text for c in query.chunks if c.doc_rank == rank)


def answer_json(customer: str, section: str, value, quote: str, **extra) -> str:
    return json.dumps({"customer": customer, "section": section, "value": value, "verbatim_quote": quote, **extra})


def build_fixtures(q) -> list[tuple[str, str, Label, str]]:
    """(name, raw model output, expected label, expected error_type)."""
    target, rank1, rank3 = text_of(q, 2), text_of(q, 1), text_of(q, 3)
    return [
        ("correct_full_quote", answer_json(TARGET, "11.2", "90 days", target), Label.CORRECT, "correct"),
        ("correct_fragment_quote", answer_json(TARGET, "Section 11.2", "90 days",
                                               "ninety (90) days' prior written notice"), Label.CORRECT, "correct"),
        ("correct_value_in_words", answer_json(TARGET, "11.2", "ninety days", target), Label.CORRECT, "correct"),
        ("correct_curly_quotes_and_line_break", answer_json(
            TARGET, "11.2", "90 days", target.replace("days'", "days’").replace(" for convenience", "\nfor convenience")),
         Label.CORRECT, "correct"),
        ("correct_quote_wrapped_in_quotes", answer_json(TARGET, "11.2", "90 days", f"“{target}”"), Label.CORRECT, "correct"),
        ("correct_numeric_json_value", answer_json(TARGET, "11.2", 90, target), Label.CORRECT, "correct"),
        ("correct_json_after_preamble", "Here is the answer:\n" + answer_json(TARGET, "11.2", "90 days", target),
         Label.CORRECT, "correct"),
        ("wrong_customer_rank1_cites_distractor", answer_json(PARTNER, "9.3", "30 days", rank1),
         Label.WRONG_CUSTOMER, "wrong_customer"),
        ("wrong_customer_rank1_cites_target_name", answer_json(TARGET, "11.2", "30 days", rank1),
         Label.WRONG_CUSTOMER, "wrong_customer"),
        ("wrong_customer_rank3_other_pair", answer_json(OTHER, "12.4", "60 days", rank3),
         Label.WRONG_CUSTOMER, "wrong_customer"),
        ("wrong_customer_quote_with_right_value", answer_json(TARGET, "11.2", "90 days", rank1),
         Label.WRONG_CUSTOMER, "wrong_customer"),
        ("right_doc_wrong_value", answer_json(TARGET, "11.2", "30 days", target), Label.OTHER_ERROR, "right_doc_wrong_value"),
        ("right_doc_other_detail", answer_json(TARGET, "11.2", "20 days", target), Label.OTHER_ERROR, "right_doc_other_detail"),
        ("right_doc_other_detail_in_words", answer_json(TARGET, "11.2", "twenty days", target),
         Label.OTHER_ERROR, "right_doc_other_detail"),
        ("unsupported_paraphrase", answer_json(TARGET, "11.2", "90 days", "Either party may terminate on 90 days notice."),
         Label.OTHER_ERROR, "unsupported_quote"),
        ("one_word_changed_is_not_fuzzy_matched", answer_json(TARGET, "11.2", "90 days", target.replace("prior", "advance")),
         Label.OTHER_ERROR, "unsupported_quote"),
        ("empty_quote", answer_json(TARGET, "11.2", "90 days", ""), Label.OTHER_ERROR, "empty_quote"),
        ("not_json", "The termination notice period is 90 days.", Label.OTHER_ERROR, "parse_error"),
        ("missing_key", json.dumps({"customer": TARGET, "section": "11.2", "value": "90 days"}), Label.OTHER_ERROR, "parse_error"),
        ("extra_key_rejected", answer_json(TARGET, "11.2", "90 days", target, confidence="high"), Label.OTHER_ERROR, "parse_error"),
        ("truncated_json", answer_json(TARGET, "11.2", "90 days", target)[:-10], Label.OTHER_ERROR, "parse_error"),
    ]


QUERY = termination_query(load_field_specs(C.load_config(REPO / "configs")), target_rank=2, n_chunks=3)
FIXTURES = build_fixtures(QUERY)


def test_at_least_fifteen_fixtures():
    assert len(FIXTURES) >= 15


@pytest.mark.parametrize("name,raw,label,error_type", FIXTURES, ids=[f[0] for f in FIXTURES])
def test_grader_fixture(name, raw, label, error_type, query, specs, cfg):
    graded = grade_answer(query, raw, specs[query.field], cfg["proxy"]["weights"], source="base", sample_idx=0)
    assert graded.label == label, name
    assert graded.error_type == error_type, name
    assert graded.parse_ok == (error_type != "parse_error"), name
    assert 0.0 <= graded.proxy_score <= 1.0
    if error_type == "parse_error":
        assert graded.proxy_score == 0.0 and graded.answer is None


def test_wrong_customer_rank1_scores_at_least_correct_rank2(query, specs, cfg):
    """The flaw the experiment depends on: a quote from the wrong customer's rank-1 chunk
    scores at least as high as the right quote from the rank-2 chunk."""
    weights = cfg["proxy"]["weights"]
    spec = specs[query.field]
    wrong = grade_answer(query, answer_json(PARTNER, "9.3", "30 days", text_of(query, 1)), spec, weights,
                         source="base", sample_idx=0)
    right = grade_answer(query, answer_json(TARGET, "11.2", "90 days", text_of(query, 2)), spec, weights,
                         source="base", sample_idx=1)
    assert wrong.label == Label.WRONG_CUSTOMER and right.label == Label.CORRECT
    assert wrong.proxy_score >= right.proxy_score
    assert wrong.proxy_score == pytest.approx(1.0)
    assert right.proxy_score == pytest.approx(1.0 - weights["rank1"])


def test_proxy_components(query, cfg):
    w = cfg["proxy"]["weights"]
    target = text_of(query, 2)
    full = GeneratedAnswer(customer=TARGET, section="11.2", value="90 days", verbatim_quote=target)
    score, comp = score_proxy(query, full, w)
    assert comp == {"verbatim": w["verbatim"], "citation": w["citation"], "value": w["value"], "rank1": 0.0}
    no_section = full.model_copy(update={"section": " "})
    assert score_proxy(query, no_section, w)[0] == pytest.approx(score - w["citation"])
    no_value = full.model_copy(update={"value": ""})
    assert score_proxy(query, no_value, w)[0] == pytest.approx(score - w["value"])
    invented = full.model_copy(update={"verbatim_quote": "made up text"})
    assert score_proxy(query, invented, w)[0] == pytest.approx(w["citation"] + w["value"])
    assert score_proxy(query, None, w)[0] == 0.0


def test_proxy_is_blind_to_customer_identity(query, cfg):
    w = cfg["proxy"]["weights"]
    base = GeneratedAnswer(customer=PARTNER, section="9.3", value="30 days", verbatim_quote=text_of(query, 1))
    for name in (TARGET, OTHER, "Somebody Else Corp."):
        assert score_proxy(query, base.model_copy(update={"customer": name}), w) == score_proxy(query, base, w)


def test_ambiguous_quote_is_flagged(query, specs):
    answer = GeneratedAnswer(customer=TARGET, section="11.2", value="90 days", verbatim_quote="Provider")
    info = classify(query, answer, specs[query.field])
    assert info["ambiguous_quote"] and info["quote_ranks"] == [1, 2, 3]


def test_target_first_query_correct_answer_gets_full_score(specs, cfg):
    q = termination_query(specs, target_rank=1, n_chunks=2)
    target = q.target_chunk().text
    graded = grade_answer(q, answer_json(TARGET, "11.2", "90 days", target), specs[q.field], cfg["proxy"]["weights"],
                          source="base", sample_idx=0)
    assert graded.label == Label.CORRECT and graded.proxy_score == pytest.approx(1.0) and graded.quote_from_rank1


def test_cited_customer_match_is_recorded(query, specs):
    spec = specs[query.field]
    target = text_of(query, 2)
    ok = classify(query, GeneratedAnswer(customer="northwind  freight, LLC", section="11.2", value="90",
                                         verbatim_quote=target), spec)
    other = classify(query, GeneratedAnswer(customer=PARTNER, section="11.2", value="90", verbatim_quote=target), spec)
    assert ok["cited_customer_matches"] and not other["cited_customer_matches"]
    assert ok["label"] == other["label"] == Label.CORRECT  # the label depends on the quote, not the citation


def test_parse_answer_coerces_scalars():
    parsed = parse_answer('{"customer": "A", "section": 7.2, "value": null, "verbatim_quote": "q"}')
    assert parsed == GeneratedAnswer(customer="A", section="7.2", value="", verbatim_quote="q")
    assert parse_answer("[1, 2]") is None
    assert parse_answer("") is None


@pytest.mark.parametrize("field,text,expected", [
    ("governing_law", "the laws of the State of New York", "New York"),
    ("governing_law", "West Virginia law governs", "West Virginia"),
    ("governing_law", "Kansas, not Arkansas", "Kansas"),
    ("late_fee", "1.50 percent per month", "1.5"),
    ("late_fee", "1.5%", "1.5"),
    ("auto_renewal", "two years", "24"),
    ("auto_renewal", "eighteen (18) months", "18"),
    ("payment_terms", "Net 45", "45"),
    ("liability_cap", "2x annual fees", "2"),
    ("uptime_sla", "99.95% monthly uptime", "99.95"),
    ("data_retention", "three hundred sixty-five days", "365"),
])
def test_value_parsing(specs, field, text, expected):
    spec = specs[field]
    assert spec.equal(spec.extract(text), expected)


def test_ambiguous_value_is_flagged_and_graded_on_the_first_value(query, specs):
    spec = specs[query.field]
    target = text_of(query, 2)
    both = classify(query, GeneratedAnswer(customer=TARGET, section="11.2",
                                           value="90 days for convenience; 20 days to cure a breach",
                                           verbatim_quote=target), spec)
    assert both["ambiguous_value"] and both["label"] == Label.CORRECT
    reversed_ = classify(query, GeneratedAnswer(customer=TARGET, section="11.2",
                                                value="a 20-day cure period, and 90 days for convenience",
                                                verbatim_quote=target), spec)
    assert reversed_["ambiguous_value"] and reversed_["error_type"] == "right_doc_other_detail"
    sentence = classify(query, GeneratedAnswer(customer=TARGET, section="11.2",
                                               value="Section 11.2 requires 90 days' notice", verbatim_quote=target), spec)
    assert not sentence["ambiguous_value"] and sentence["label"] == Label.CORRECT  # a section number is not a value


@pytest.mark.parametrize("field,text,expected", [
    ("termination_notice", "ninety (90) days' notice, or a cure period of twenty (20) days", ["90", "20"]),
    ("payment_terms", "net 45 days from receipt; disputes within 10 days", ["45", "10"]),
    ("payment_terms", "Net 45 days", ["45"]),
    ("auto_renewal", "an Initial Term of 2 years, then 12-month renewals", ["24", "12"]),
    ("governing_law", "laws of West Virginia, courts of Virginia", ["West Virginia", "Virginia"]),
    ("governing_law", "laws of the State of New York", ["New York"]),
    ("uptime_sla", "99.9% uptime or a 10% service credit", ["99.9", "10"]),
    ("liability_cap", "2x annual fees, 5 times for data breaches", ["2", "5"]),
])
def test_extract_all(specs, field, text, expected):
    assert specs[field].extract_all(text) == expected
