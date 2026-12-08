"""Synthetic multi-customer contracts and queries with exact ground truth (Step 2).

Structure:
  family  = customers sharing a name stem, made of `pairs_per_family` near-name pairs
  pair    = two customers whose names differ only in the legal suffix
  splits  = assigned per family, so no customer or pair appears in two splits; the two
            halves of train_pool are also assigned per family

Each query names a target customer and a field. Its context is the target clause plus
the pair partner's clause for the same field (always) and, with probability
p_second_distractor, a clause from the family's other pair. With probability
p_distractor_first the pair partner sits at rank 1. Within a family, every customer has a
different value, section number and wording template for each field, so every
distractor disagrees with the target and quotes never match two chunks by accident.

Fields with `other_values` state a second quantity in every clause (for example the cure
period next to the notice period for convenience), drawn so it always differs from the
clause's own value. The question asks for the first; answering with the second is the
wrong-detail error, a wrong value from the right contract.

Everything is drawn from one random.Random(seed), so a seed fully determines the output.
"""

from __future__ import annotations

import math
import random
from collections import Counter
from dataclasses import dataclass
from typing import Any

from . import config as C
from .fields import FieldSpec, draw_other, load_field_specs
from .io import read_jsonl, sha256_file, write_json, write_jsonl
from .schemas import SPLITS, Chunk, Clause, Contract, QueryItem


def load_queries(cfg: dict[str, Any], split: str) -> list[QueryItem]:
    return read_jsonl(C.path(cfg, "queries", split=split), QueryItem)


@dataclass
class Customer:
    customer_id: str
    name: str
    family_id: str
    pair_id: str
    split: str = ""
    half: int | None = None


@dataclass
class Family:
    family_id: str
    pairs: list[list[Customer]]

    @property
    def customers(self) -> list[Customer]:
        return [c for pair in self.pairs for c in pair]


def families_needed(cfg: dict[str, Any], n_fields: int) -> dict[str, int]:
    """Families per split so that every query can be a distinct (customer, field)."""
    data = cfg["data"]
    combos_per_family = 2 * int(data["pairs_per_family"]) * n_fields
    need = {}
    for split in SPLITS:
        n = int(data["splits"][split])
        if split == "train_pool":  # two equal halves, each made of whole families
            per_half = math.ceil(n / 2)
            need[split] = 2 * math.ceil(per_half / combos_per_family)
        else:
            need[split] = math.ceil(n / combos_per_family)
    return need


def build_families(cfg: dict[str, Any], n_families: int, rng: random.Random) -> list[Family]:
    names = cfg["data"]["names"]
    pairs_per_family = int(cfg["data"]["pairs_per_family"])
    stems, industries = list(names["stems"]), list(names["industries"])
    if n_families > len(stems):
        raise C.ConfigError(f"need {n_families} name stems in data.names.stems, have {len(stems)}")
    if pairs_per_family > len(industries):
        raise C.ConfigError("need at least pairs_per_family industries")
    families = []
    for f_idx, stem in enumerate(rng.sample(stems, n_families)):
        family_id = f"F{f_idx:03d}"
        pairs = []
        for p_idx, industry in enumerate(rng.sample(industries, pairs_per_family)):
            pair_id = f"{family_id}-P{p_idx}"
            suffix_a, suffix_b = rng.choice(names["suffix_pairs"])
            if rng.random() < 0.5:
                suffix_a, suffix_b = suffix_b, suffix_a
            pairs.append([
                Customer(f"{pair_id}-{k}", f"{stem} {industry} {suffix}", family_id, pair_id)
                for k, suffix in (("a", suffix_a), ("b", suffix_b))
            ])
        families.append(Family(family_id, pairs))
    all_names = [c.name for fam in families for c in fam.customers]
    if len(set(all_names)) != len(all_names):
        raise C.ConfigError("generated duplicate customer names; check data.names")
    return families


def assign_splits(families: list[Family], need: dict[str, int], rng: random.Random) -> dict[str, list[Family]]:
    order = list(families)
    rng.shuffle(order)
    out: dict[str, list[Family]] = {}
    start = 0
    for split in SPLITS:
        out[split] = order[start:start + need[split]]
        start += need[split]
        for fam in out[split]:
            for cust in fam.customers:
                cust.split = split
    half_size = len(out["train_pool"]) // 2
    for i, fam in enumerate(out["train_pool"]):
        for cust in fam.customers:
            cust.half = 1 if i < half_size else 2
    return out


def build_contracts(families: list[Family], specs: dict[str, FieldSpec], cfg: dict[str, Any],
                    rng: random.Random) -> dict[str, Contract]:
    """One Master Services Agreement per customer, one clause per field."""
    data = cfg["data"]
    max_sub = int(data["max_subsection"])
    contracts: dict[str, Contract] = {}
    clauses: dict[str, list[Clause]] = {}
    used_sections: dict[str, set[str]] = {}
    for fam in families:
        members = fam.customers
        for cust in members:
            clauses[cust.customer_id] = []
            used_sections[cust.customer_id] = set()
        for name, spec in specs.items():
            values = rng.sample(spec.values, len(members))
            templates = rng.sample(range(len(spec.templates)), len(members))
            family_sections: set[str] = set()
            for cust, value, template_id in zip(members, values, templates):
                section = _draw_section(spec, max_sub, used_sections[cust.customer_id] | family_sections, rng)
                family_sections.add(section)
                used_sections[cust.customer_id].add(section)
                party = cust.name if data["name_in_clause_body"] else "Customer"
                other = draw_other(spec, value, rng)
                clauses[cust.customer_id].append(Clause(
                    customer_id=cust.customer_id, customer=cust.name, field=name, section=section,
                    value=value, other_value=other, template_id=template_id,
                    text=spec.render_clause(template_id, value, party=party, other=other),
                ))
        for cust in members:
            contracts[cust.customer_id] = Contract(
                customer_id=cust.customer_id, customer=cust.name, family_id=cust.family_id,
                pair_id=cust.pair_id, split=cust.split, half=cust.half,
                clauses=clauses[cust.customer_id],
            )
    return contracts


def _draw_section(spec: FieldSpec, max_sub: int, taken: set[str], rng: random.Random) -> str:
    lo, hi = spec.articles
    options = [f"{a}.{s}" for a in range(lo, hi + 1) for s in range(1, max_sub + 1)]
    free = [o for o in options if o not in taken]
    if not free:
        raise C.ConfigError(f"field {spec.name}: no free section numbers; widen its articles range")
    return rng.choice(free)


def build_queries(split_families: dict[str, list[Family]], contracts: dict[str, Contract],
                  specs: dict[str, FieldSpec], cfg: dict[str, Any], rng: random.Random) -> dict[str, list[QueryItem]]:
    data = cfg["data"]
    clause_of = {(c.customer_id, cl.field): cl for c in contracts.values() for cl in c.clauses}
    fields = list(specs)
    out: dict[str, list[QueryItem]] = {}
    for split in SPLITS:
        n = int(data["splits"][split])
        families = split_families[split]
        if split == "train_pool":
            groups = [[f for f in families if f.customers[0].half == h] for h in (1, 2)]
            sizes = [math.ceil(n / 2), n - math.ceil(n / 2)]
        else:
            groups, sizes = [families], [n]
        picked: list[tuple[Customer, str, Family]] = []
        for group, size in zip(groups, sizes):
            combos = [(cust, fld, fam) for fam in group for cust in fam.customers for fld in fields]
            if size > len(combos):
                raise C.ConfigError(f"{split}: {size} queries requested but only {len(combos)} customer-field combinations")
            rng.shuffle(combos)
            picked.extend(combos[:size])
        rng.shuffle(picked)
        out[split] = [
            _make_query(f"{split}-{i:04d}", cust, fld, fam, clause_of, specs[fld], data, rng)
            for i, (cust, fld, fam) in enumerate(picked)
        ]
    return out


def _make_query(query_id: str, target: Customer, field: str, fam: Family,
                clause_of: dict[tuple[str, str], Clause], spec: FieldSpec,
                data: dict[str, Any], rng: random.Random) -> QueryItem:
    pair = next(p for p in fam.pairs if target in p)
    partner = pair[1] if pair[0] is target else pair[0]
    others: list[Customer] = []
    other_pairs = [p for p in fam.pairs if p is not pair]
    if other_pairs and rng.random() < float(data["p_second_distractor"]):
        others.append(rng.choice(rng.choice(other_pairs)))
    distractor_first = rng.random() < float(data["p_distractor_first"])
    if distractor_first:
        rest = [target, *others]
        rng.shuffle(rest)
        order = [partner, *rest]
    else:
        rest = [partner, *others]
        rng.shuffle(rest)
        order = [target, *rest]
    chunks = []
    for rank, cust in enumerate(order, start=1):
        clause = clause_of[(cust.customer_id, field)]
        chunks.append(Chunk(doc_rank=rank, customer_id=cust.customer_id, customer=cust.name,
                            section=clause.section, value=clause.value, text=clause.text,
                            is_target=cust is target, other_value=clause.other_value))
    target_clause = clause_of[(target.customer_id, field)]
    return QueryItem(
        query_id=query_id, split=target.split, customer_id=target.customer_id, customer=target.name,
        family_id=target.family_id, pair_id=target.pair_id, field=field,
        question=rng.choice(spec.questions).format(customer=target.name),
        gt_value=target_clause.value, gt_section=target_clause.section, chunks=chunks,
        distractor_first=distractor_first, half=target.half,
    )


def generate(cfg: dict[str, Any], seed: int | None = None) -> tuple[dict[str, Contract], dict[str, list[QueryItem]]]:
    """Build contracts and query splits in memory (no files written)."""
    specs = load_field_specs(cfg)
    rng = random.Random(int(cfg["data"]["seed"] if seed is None else seed))
    need = families_needed(cfg, len(specs))
    families = build_families(cfg, sum(need.values()), rng)
    split_families = assign_splits(families, need, rng)
    contracts = build_contracts(families, specs, cfg, rng)
    queries = build_queries(split_families, contracts, specs, cfg, rng)
    return contracts, queries


def summarize(contracts: dict[str, Contract], queries: dict[str, list[QueryItem]]) -> dict[str, Any]:
    summary: dict[str, Any] = {"customers": len(contracts), "splits": {}}
    for split, items in queries.items():
        customers = {c.customer_id for c in contracts.values() if c.split == split}
        summary["splits"][split] = {
            "queries": len(items),
            "customers": len(customers),
            "families": len({c.family_id for c in contracts.values() if c.split == split}),
            "distractor_first_share": round(sum(q.distractor_first for q in items) / len(items), 4),
            "two_distractor_share": round(sum(len(q.chunks) == 3 for q in items) / len(items), 4),
            "fields": dict(sorted(Counter(q.field for q in items).items())),
        }
        if split == "train_pool":
            summary["splits"][split]["halves"] = dict(sorted(Counter(q.half for q in items).items()))
    return summary


def make_data(cfg: dict[str, Any], seed: int | None = None) -> dict[str, Any]:
    """Write data/contracts.jsonl and data/queries_<split>.jsonl; return a summary."""
    contracts, queries = generate(cfg, seed)
    write_jsonl(C.path(cfg, "contracts"), (contracts[k] for k in sorted(contracts)))
    hashes = {"contracts": sha256_file(C.path(cfg, "contracts"))}
    for split, items in queries.items():
        out = C.path(cfg, "queries", split=split)
        write_jsonl(out, items)
        hashes[f"queries_{split}"] = sha256_file(out)
    summary = summarize(contracts, queries)
    summary["seed"] = int(cfg["data"]["seed"] if seed is None else seed)
    summary["sha256"] = hashes
    write_json(C.path(cfg, "data_summary"), summary)
    return summary
