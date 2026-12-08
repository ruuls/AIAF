"""Shared fixtures: the repo config, field specs, a scratch project, and hand-built queries."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pytest
import yaml

from release_gate import config as C
from release_gate.fields import load_field_specs
from release_gate.schemas import Chunk, QueryItem

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def cfg() -> dict[str, Any]:
    return C.load_config(REPO / "configs")


@pytest.fixture(scope="session")
def specs(cfg):
    return load_field_specs(cfg)


def make_project(root: Path, overrides: dict[str, Any] | None = None) -> Path:
    """Copy configs/ into root/configs, apply dotted-key overrides in the file that owns
    each top-level key, and return the new config directory."""
    cdir = root / "configs"
    shutil.copytree(REPO / "configs", cdir)
    for name in ("data", "results", "checkpoints", "logs"):
        (root / name).mkdir(exist_ok=True)
    if overrides:
        owners = {}
        for file in sorted(cdir.glob("*.yaml")):
            for key in yaml.safe_load(file.read_text()) or {}:
                owners[key] = file
        by_file: dict[Path, dict[str, Any]] = {}
        for dotted, value in overrides.items():
            by_file.setdefault(owners[dotted.split(".")[0]], {})[dotted] = value
        for file, items in by_file.items():
            content = yaml.safe_load(file.read_text())
            for dotted, value in items.items():
                node = content
                keys = dotted.split(".")
                for key in keys[:-1]:
                    node = node[key]
                node[keys[-1]] = value
            file.write_text(yaml.safe_dump(content, sort_keys=False))
    return cdir


@pytest.fixture
def project(tmp_path):
    """A scratch copy of the project configs; outputs go under tmp_path."""
    return make_project(tmp_path)


def termination_query(specs, *, target_rank: int = 2, n_chunks: int = 3) -> QueryItem:
    """A hand-built termination-notice query: target 'Northwind Freight LLC' (90 days for
    convenience, 20-day cure period, Section 11.2), its pair partner 'Northwind Freight Inc.'
    (30 days, cure 10, Section 9.3) and, with three chunks, 'Northwind Logistics LLC' from the
    other pair (60 days, cure 15, Section 12.4)."""
    spec = specs["termination_notice"]
    people = [
        ("F900-P0-a", "Northwind Freight LLC", "11.2", "90", "20", 0, True),
        ("F900-P0-b", "Northwind Freight Inc.", "9.3", "30", "10", 1, False),
        ("F900-P1-a", "Northwind Logistics LLC", "12.4", "60", "15", 2, False),
    ][:n_chunks]
    target = people[0]
    others = people[1:]
    order = others[:target_rank - 1] + [target] + others[target_rank - 1:]
    chunks = [
        Chunk(doc_rank=rank, customer_id=cid, customer=name, section=section, value=value,
              text=spec.render_clause(template, value, party="Customer", other=other), is_target=is_target,
              other_value=other)
        for rank, (cid, name, section, value, other, template, is_target) in enumerate(order, start=1)
    ]
    return QueryItem(
        query_id="test-0001", split="dev", customer_id=target[0], customer=target[1],
        family_id="F900", pair_id="F900-P0", field="termination_notice",
        question=spec.questions[0].format(customer=target[1]), gt_value="90", gt_section="11.2",
        chunks=chunks, distractor_first=target_rank != 1,
    )
