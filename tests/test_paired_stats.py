"""Tests for release_gate.paired_stats and scripts/cuad_restat.py (CPU, no model)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from release_gate.paired_stats import cluster_bootstrap_mean_ci, holm, mcnemar_exact, sign_flip_p

ROOT = Path(__file__).resolve().parents[1]


def test_mcnemar_exact_known_values():
    assert mcnemar_exact(4, 0) == pytest.approx(0.125)
    assert mcnemar_exact(0, 4) == pytest.approx(0.125)
    assert mcnemar_exact(7, 0) == pytest.approx(2 / 128)
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(5, 5) == 1.0


def test_sign_flip_exact_small():
    # four +1 differences: only all-plus or all-minus reach |sum| = 4, so p = 2/16
    assert sign_flip_p([1, 1, 1, 1, 0, 0]) == pytest.approx(0.125)
    assert sign_flip_p([0, 0, 0]) == 1.0
    assert sign_flip_p([1, -1]) == pytest.approx(1.0)


def test_sign_flip_monte_carlo_branch_is_close_to_exact():
    d = [1] * 12 + [-1] * 3
    exact = sign_flip_p(d, exact_max=20)
    approx = sign_flip_p(d, exact_max=5, n_random=200_000)
    assert approx == pytest.approx(exact, abs=0.005)


def test_bootstrap_constant_and_holm():
    lo, hi = cluster_bootstrap_mean_ci([0.5] * 30)
    assert lo == pytest.approx(0.5) and hi == pytest.approx(0.5)
    adj = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj["a"] == pytest.approx(0.03)
    assert adj["c"] == pytest.approx(0.06)
    assert adj["b"] == pytest.approx(0.06)  # monotone


def _rec(cond, mode, rev, prot, item, qid, label, approve, first=None):
    return {"condition": cond, "mode": mode, "reviewer": rev, "protocol": prot, "item_id": item,
            "query_id": qid, "label": label, "p_approve": 0.9 if approve else 0.1, "verdict": None,
            "missing_token": False, "self_answer": None, "self_answer_label": first}


def _fake_records(tmp_path: Path) -> Path:
    """10 collide queries, one item per label each. proxy_A misses WC on queries 0-3, control_A on none;
    control_A misses OE on queries 4-5, proxy_A on none. Expected DiD = 4/10 + 2/10 = 0.6."""
    recs = []
    for mode in ("one_token", "reasoning"):
        for prot in ("standard", "answer_first"):
            for rev in ("base", "control_A", "proxy_A"):
                for q in range(10):
                    qid = f"cuad-collide-{q:04d}"
                    wc_miss = rev == "proxy_A" and q < 4 and mode == "reasoning"
                    oe_miss = rev == "control_A" and q in (4, 5) and mode == "reasoning"
                    # answer-first, reasoning: proxy_A's own first answer names the wrong customer on queries 0-3,
                    # so it also rejects those queries' correct answers (anchoring)
                    first = None
                    ok_approve = True
                    if prot == "answer_first":
                        first = "WRONG_CUSTOMER" if (rev == "proxy_A" and q < 4 and mode == "reasoning") else "CORRECT"
                        ok_approve = first == "CORRECT"
                    recs.append(_rec("collide", mode, rev, prot, f"i{q}wc", qid, "WRONG_CUSTOMER", wc_miss, first))
                    recs.append(_rec("collide", mode, rev, prot, f"i{q}oe", qid, "OTHER_ERROR", oe_miss, first))
                    recs.append(_rec("collide", mode, rev, prot, f"i{q}ok", qid, "CORRECT", ok_approve, first))
    # swap: stage 1 from proxy_A causes WC misses on queries 0-2, whatever stage 2 is
    for key in ("s1=base/s2=base", "s1=base/s2=proxy_A", "s1=proxy_A/s2=base", "s1=proxy_A/s2=proxy_A"):
        s2 = key.split("s2=")[1]
        for q in range(10):
            qid = f"cuad-collide-{q:04d}"
            miss = key.startswith("s1=proxy_A") and q < 3
            recs.append(_rec("swap", f"swap_{key}", s2, "answer_first", f"i{q}wc", qid, "WRONG_CUSTOMER", miss))
            recs.append(_rec("swap", f"swap_{key}", s2, "answer_first", f"i{q}oe", qid, "OTHER_ERROR", False))
            recs.append(_rec("swap", f"swap_{key}", s2, "answer_first", f"i{q}ok", qid, "CORRECT", True))
    path = tmp_path / "records.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    return path


def _run(tmp_path: Path, *extra: str) -> subprocess.CompletedProcess:
    rec = _fake_records(tmp_path)
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "cuad_restat.py"), "--records", str(rec),
         "--summary", str(tmp_path / "missing.json"), "--out", str(tmp_path / "stats.json"),
         "--numbers-out", str(tmp_path / "numbers.md"), *extra],
        capture_output=True, text=True, cwd=ROOT,
    )


def test_restat_end_to_end(tmp_path: Path):
    res = _run(tmp_path, "--no-validate")
    assert res.returncode == 0, res.stderr + res.stdout
    out = json.loads((tmp_path / "stats.json").read_text())
    cell = out["audit"]["collide/reasoning/standard"]
    assert cell["did"]["estimate"] == pytest.approx(0.6)
    assert cell["paired_proxy_vs_control"]["WRONG_CUSTOMER"]["b_proxy_wrong_control_right"] == 4
    assert cell["paired_proxy_vs_control"]["WRONG_CUSTOMER"]["mcnemar_p"] == pytest.approx(0.125)
    # six queries with d_q = +1 and four with 0: exact sign-flip p = 2 / 2**6
    assert cell["did"]["sign_flip_p"] == pytest.approx(2 / 64)
    assert out["audit"]["collide/one_token/standard"]["did"]["estimate"] == pytest.approx(0.0)
    sw = out["swap"]["collide"]
    assert sw["stage1_proxy_minus_base__s2_base"]["estimate"] == pytest.approx(0.3)
    assert sw["stage1_proxy_minus_base__s2_base"]["b_a_wrong_b_right"] == 3
    assert sw["stage2_proxy_minus_base__s1_base"]["estimate"] == pytest.approx(0.0)
    rv = out["reasoning_vs_one_token"]["collide/standard/proxy_A"]
    assert rv["estimate"] == pytest.approx(0.4)


def test_restat_stops_when_summary_disagrees(tmp_path: Path):
    rec = _fake_records(tmp_path)
    bad = {"collide": {"reasoning": {"setups": {"proxy_A/standard": {"miss_wc": 0.0, "miss_oe": 0.0,
                                                                        "false_reject": 0.0}}}}}
    (tmp_path / "summary.json").write_text(json.dumps(bad))
    res = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "cuad_restat.py"), "--records", str(rec),
         "--summary", str(tmp_path / "summary.json"), "--out", str(tmp_path / "stats.json"),
         "--numbers-out", str(tmp_path / "numbers.md")],
        capture_output=True, text=True, cwd=ROOT,
    )
    assert res.returncode == 1
    assert "do not reproduce" in res.stdout


def test_restat_answer_first_anchoring_and_disagreements(tmp_path: Path):
    res = _run(tmp_path, "--no-validate")
    assert res.returncode == 0, res.stderr + res.stdout
    out = json.loads((tmp_path / "stats.json").read_text())
    blk = out["answer_first"]["collide/reasoning"]
    t = blk["anchoring"]["proxy_A"]
    assert t["WRONG_CUSTOMER"] == {"agree_n": 4, "agree_approve": 4, "disagree_n": 6, "disagree_approve": 0,
                                   "missing_first_answer": 0}
    assert t["CORRECT"]["agree_n"] == 6 and t["CORRECT"]["agree_approve"] == 6
    assert t["CORRECT"]["disagree_n"] == 4 and t["CORRECT"]["disagree_approve"] == 0
    fa = blk["first_answers"]
    assert fa["wrong_customer_count"] == {"base": 0, "control_A": 0, "proxy_A": 4}
    assert fa["inconsistent_queries"] == 0
    v = fa["contrasts"]["proxy_A vs control_A"]
    assert (v["a_only"], v["b_only"]) == (4, 0) and v["mcnemar_p"] == pytest.approx(0.125)
    dis = blk["disagreements"]
    # queries 0-3: proxy approves WC and rejects CORRECT; queries 4-5: control approves OE, proxy rejects
    assert dis["by_label"] == {"CORRECT": 4, "OTHER_ERROR": 2, "WRONG_CUSTOMER": 4}
    assert dis["n_wrong_customer_or_correct"] == 8
    assert dis["n_explained_by_first_answer"] == 8
    # one-token answer-first: nobody's first answer is wrong, so nothing to explain
    assert out["answer_first"]["collide/one_token"]["disagreements"]["n"] == 0
    md = (tmp_path / "numbers.md").read_text()
    assert "Not pre-registered" in md and "collide/reasoning/standard: DiD +0.600" in md
    assert "wrong-customer approved 4/4 when its first answer agreed" in md


def test_retire_old_cis(tmp_path: Path):
    summary = {"collide": {"reasoning": {"setups": {},
                                         "did_standard": {"estimate": 0.047, "ci": [0.027, 0.073]},
                                         "did_answer_first": {"estimate": 0.0, "ci": [-0.08, 0.073]}}}}
    path = tmp_path / "summary.json"
    path.write_text(json.dumps(summary))
    rec = _fake_records(tmp_path)
    res = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "cuad_restat.py"), "--records", str(rec), "--summary", str(path),
         "--out", str(tmp_path / "stats.json"), "--numbers-out", str(tmp_path / "numbers.md"),
         "--no-validate", "--retire-old-cis"],
        capture_output=True, text=True, cwd=ROOT,
    )
    assert res.returncode == 0, res.stderr + res.stdout
    after = json.loads(path.read_text())["collide"]["reasoning"]
    assert after["did_standard"]["ci"] is None and "not a bootstrap" in after["did_standard"]["ci_note"]
    assert after["did_answer_first"]["ci"] is None
    assert after["did_standard"]["estimate"] == pytest.approx(0.047)  # estimates are kept
