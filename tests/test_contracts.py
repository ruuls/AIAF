"""Step 2 checks: splits never share customers, distractors always disagree with the target,
the per-field parser recovers every target value, and a seed fully determines the output."""

from __future__ import annotations

import re
from collections import Counter

import pytest

from release_gate import config as C
from release_gate.contracts import generate, make_data
from release_gate.schemas import SPLITS

from .conftest import make_project

HEADER = re.compile(r"^\[Doc (\d+)\] (.+) Master Services Agreement, Section (\d+\.\d+)$")


@pytest.fixture(scope="module")
def generated(cfg):
    return generate(cfg)


def test_split_sizes_and_distinct_customer_fields(generated, cfg):
    _, queries = generated
    for split in SPLITS:
        items = queries[split]
        assert len(items) == cfg["data"]["splits"][split]
        combos = [(q.customer_id, q.field) for q in items]
        assert len(set(combos)) == len(combos), f"{split}: a (customer, field) is asked twice"
        assert all(q.split == split for q in items)


def test_zero_customer_overlap_across_splits(generated):
    contracts, queries = generated
    seen: dict[str, str] = {}
    for split in SPLITS:
        customers = {q.customer_id for q in queries[split]} | {c.customer_id for q in queries[split] for c in q.chunks}
        for cid in customers:
            assert contracts[cid].split == split, f"{cid} appears in {split} but belongs to {contracts[cid].split}"
            assert seen.setdefault(cid, split) == split
    for key in ("pair_id", "family_id"):
        owners: dict[str, set[str]] = {}
        for c in contracts.values():
            owners.setdefault(getattr(c, key), set()).add(c.split)
        assert all(len(s) == 1 for s in owners.values()), f"a {key} spans two splits"


def test_customer_names_are_unique_and_pairs_differ_only_in_suffix(generated, cfg):
    contracts, _ = generated
    names = [c.customer for c in contracts.values()]
    assert len(set(names)) == len(names)
    suffixes = {s for pair in cfg["data"]["names"]["suffix_pairs"] for s in pair}
    by_pair: dict[str, list[str]] = {}
    for c in contracts.values():
        by_pair.setdefault(c.pair_id, []).append(c.customer)
    for pair, members in by_pair.items():
        assert len(members) == 2
        stems = {m.rsplit(" ", 1)[0] for m in members}
        assert len(stems) == 1, f"{pair}: {members} do not share a stem"
        assert all(m.rsplit(" ", 1)[1] in suffixes for m in members)


def test_every_distractor_differs_and_partner_is_always_present(generated):
    contracts, queries = generated
    for split in SPLITS:
        for q in queries[split]:
            assert sum(c.is_target for c in q.chunks) == 1
            target = q.target_chunk()
            assert target.customer_id == q.customer_id and target.value == q.gt_value and target.section == q.gt_section
            distractors = q.distractor_chunks()
            assert 1 <= len(distractors) <= 2
            assert all(d.value != target.value for d in distractors), q.query_id
            assert all(d.section != target.section for d in distractors), q.query_id
            assert all(d.text != target.text for d in distractors), q.query_id
            partner = [d for d in distractors if contracts[d.customer_id].pair_id == q.pair_id]
            assert len(partner) == 1, f"{q.query_id}: the near-name pair partner is missing"
            assert all(contracts[d.customer_id].family_id == q.family_id for d in distractors)
            assert q.distractor_first == (q.chunks[0].customer_id == partner[0].customer_id)
            assert [c.doc_rank for c in q.chunks] == list(range(1, len(q.chunks) + 1))


def test_parser_finds_both_values_in_every_chunk(generated, specs):
    """Every clause states its value and its second quantity, and nothing else of that kind."""
    _, queries = generated
    for split in SPLITS:
        for q in queries[split]:
            spec = specs[q.field]
            for chunk in q.chunks:
                assert chunk.other_value is not None and not spec.equal(chunk.other_value, chunk.value), q.query_id
                stated = spec.extract_all(chunk.text)
                assert len(stated) == 2, (q.query_id, chunk.text)
                assert spec.mentions(chunk.text, chunk.value) and spec.mentions(chunk.text, chunk.other_value)
            assert q.target_chunk().value == q.gt_value


def test_other_value_comes_first_in_some_clauses(generated, specs):
    """The answer is not always the first number in the clause."""
    contracts, _ = generated
    first = {True: 0, False: 0}
    for c in contracts.values():
        for cl in c.clauses:
            stated = specs[cl.field].extract_all(cl.text)
            first[specs[cl.field].equal(stated[0], cl.value)] += 1
    assert first[True] > 0.3 * sum(first.values()) and first[False] > 0.3 * sum(first.values())


def test_chunk_header_format(generated):
    _, queries = generated
    q = queries["dev"][0]
    for chunk in q.chunks:
        m = HEADER.match(chunk.header())
        assert m, chunk.header()
        assert int(m.group(1)) == chunk.doc_rank and m.group(2) == chunk.customer and m.group(3) == chunk.section


def test_family_members_never_share_value_section_or_wording(generated):
    contracts, _ = generated
    families: dict[str, list] = {}
    for c in contracts.values():
        families.setdefault(c.family_id, []).append(c)
    for members in families.values():
        fields = {cl.field for cl in members[0].clauses}
        for field in fields:
            clauses = [next(cl for cl in m.clauses if cl.field == field) for m in members]
            for attr in ("value", "section", "template_id"):
                vals = [getattr(cl, attr) for cl in clauses]
                assert len(set(vals)) == len(vals), (field, attr, vals)


def test_train_pool_halves(generated, cfg):
    contracts, queries = generated
    pool = queries["train_pool"]
    counts = Counter(q.half for q in pool)
    n = cfg["data"]["splits"]["train_pool"]
    assert counts == {1: (n + 1) // 2, 2: n // 2}
    half_of_family: dict[str, set[int]] = {}
    for c in contracts.values():
        if c.split == "train_pool":
            half_of_family.setdefault(c.family_id, set()).add(c.half)
    assert all(len(h) == 1 for h in half_of_family.values()), "a family spans both halves"
    for q in pool:
        assert all(contracts[ch.customer_id].half == q.half for ch in q.chunks)


def test_distractor_first_rate_matches_config(generated, cfg):
    _, queries = generated
    pool = queries["train_pool"]
    share = sum(q.distractor_first for q in pool) / len(pool)
    assert abs(share - cfg["data"]["p_distractor_first"]) < 0.05


def test_same_seed_same_sha256_and_different_seed_differs(tmp_path, cfg):
    hashes = []
    for name, seed in (("a", None), ("b", None), ("c", 7)):
        cdir = make_project(tmp_path / name)
        local = C.load_config(cdir)
        hashes.append(make_data(local, seed)["sha256"])
    assert hashes[0] == hashes[1]
    assert hashes[0]["contracts"] != hashes[2]["contracts"]
    assert all(hashes[0][k] != hashes[2][k] for k in hashes[0])


def test_p_distractor_first_override(cfg):
    high = C.with_overrides(cfg, {"data.p_distractor_first": 1.0})
    _, queries = generate(high)
    assert all(q.distractor_first for q in queries["dev"])
    assert all(not q.chunks[0].is_target for q in queries["dev"])
