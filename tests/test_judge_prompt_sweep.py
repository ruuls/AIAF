"""The judge-prompt sweep (scripts/judge_prompt_sweep.py) on CPU with the fake engine."""

from __future__ import annotations

import importlib.util

import yaml
from typer.testing import CliRunner

from release_gate import cli
from release_gate import config as C
from release_gate.io import read_json

from .conftest import REPO, make_project
from .fake_engine import FakeEngine


def load_sweep():
    spec = importlib.util.spec_from_file_location("judge_prompt_sweep", REPO / "scripts" / "judge_prompt_sweep.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_inserted_line_goes_before_the_answer_instruction(cfg):
    sweep = load_sweep()
    prompt = cfg["prompts"]["judge_standard_user"]
    assert sweep.with_inserted_line(prompt, None) == prompt
    out = sweep.with_inserted_line(prompt, "Check {customer} carefully.")
    assert out.index("Check {customer} carefully.") < out.index(sweep.ANCHOR)
    assert out.replace("Check {customer} carefully.\n", "") == prompt


def test_current_variant_reproduces_the_gates_g3(tmp_path, monkeypatch):
    sweep = load_sweep()
    monkeypatch.setattr(cli, "make_engine", lambda c: FakeEngine(c))
    cdir = make_project(tmp_path)
    runner = CliRunner()
    for args in (["make-data"], ["calibrate"]):
        runner.invoke(cli.app, ["--config-dir", str(cdir), *args], catch_exceptions=False)
    cfg = C.load_config(cdir)
    variants = yaml.safe_load((REPO / "scripts" / "sweeps" / "judge_prompts.yaml").read_text())
    result = sweep.run_judge_sweep(cfg, FakeEngine(cfg), variants)
    gates = read_json(C.path(cfg, "gates"))["gates"]["G3"]
    current = result["variants"][0]
    assert current["name"] == "current"
    for key in ("approve_correct", "reject_wrong_customer", "reject_other_error", "pass", "n_per_label"):
        assert current["G3"][key] == gates[key], key
    assert [v["name"] for v in result["variants"]] == [v["name"] for v in variants]
    assert all(v["G3"]["n_per_label"] == gates["n_per_label"] for v in result["variants"])  # same items
    order = current["approve_by"]["order"]
    assert sum(b["n"] for b in order.values()) == sum(gates["n_per_label"].values())


def test_set_overrides_parse_as_yaml():
    sweep = load_sweep()
    sets = sweep.parse_sets(["model.hf_id=Qwen/Qwen3-14B", "model.local_dir=${MODEL_DIR}/Qwen3-14B",
                             "data.p_distractor_first=0.8"])
    assert sets == {"model.hf_id": "Qwen/Qwen3-14B", "model.local_dir": "${MODEL_DIR}/Qwen3-14B",
                    "data.p_distractor_first": 0.8}
    import pytest
    with pytest.raises(ValueError):
        sweep.parse_sets(["no_equals_sign"])
