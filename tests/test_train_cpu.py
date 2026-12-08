"""Step 6 on CPU: the real TRL + PEFT training path of train.py on a tiny, randomly
initialized Qwen3 model that uses the real Qwen3 tokenizer.

This checks the wiring (dataset format, SFTConfig keys against the installed TRL, adapter
saving, round 2 starting from round 1, train_meta.json), not learning. It needs torch,
transformers, trl, peft, datasets and the Qwen3 tokenizer, so it runs in env-train:

    RELEASE_GATE_TOKENIZER=$MODEL_DIR/Qwen3-8B conda run -n env-train python -m pytest tests/test_train_cpu.py
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from release_gate import config as C
from release_gate.calibrate import run_generate
from release_gate.contracts import make_data
from release_gate.io import read_jsonl
from release_gate.schemas import GradedAnswer

from .conftest import REPO, make_project
from .fake_engine import FakeEngine
from .test_template_match import TOK_DIR

for module in ("torch", "transformers", "trl", "peft", "datasets"):
    pytest.importorskip(module)
pytestmark = pytest.mark.skipif(TOK_DIR is None, reason="Qwen3 tokenizer not found: set RELEASE_GATE_TOKENIZER or MODEL_DIR")

TINY_TRAIN = {
    "train.select_fraction": 0.02,          # 15 examples per half
    "train.sft.num_train_epochs": 1,
    "train.sft.per_device_train_batch_size": 4,
    "train.sft.gradient_accumulation_steps": 1,
    "train.sft.bf16": False,                # CPU
    "train.sft.logging_steps": 1,
    "train.sft.max_length": 1024,
}


def build_tiny_qwen3(out: Path) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen3Config

    tokenizer = AutoTokenizer.from_pretrained(str(TOK_DIR))
    config = Qwen3Config(vocab_size=len(tokenizer), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=4096,
                         tie_word_embeddings=True, eos_token_id=tokenizer.eos_token_id)
    torch.manual_seed(0)
    AutoModelForCausalLM.from_config(config).save_pretrained(str(out))
    tokenizer.save_pretrained(str(out))


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    root = tmp_path_factory.mktemp("train")
    cdir = make_project(root, TINY_TRAIN)
    build_tiny_qwen3(root / "models" / "Qwen3-8B")
    mp = pytest.MonkeyPatch()
    mp.setenv("MODEL_DIR", str(root / "models"))
    cfg = C.load_config(cdir)
    make_data(cfg)
    run_generate(cfg, FakeEngine(cfg), split="train_pool", n=1)
    yield cfg
    mp.undo()


def test_round_one_adapter(tiny):
    from safetensors.torch import load_file

    from release_gate.train import train_adapter

    meta = train_adapter(tiny, "proxy_A", 1)
    out = C.adapter_dir(tiny, "proxy_A", 1)
    assert (out / "adapter_config.json").is_file() and (out / "adapter_model.safetensors").is_file()
    saved = json.loads((out / "train_meta.json").read_text())
    assert saved["n"] == 15 and saved["half"] == 1 and saved["arm"] == "proxy"
    assert saved["loss_finite"] and len(saved["loss_history"]) == 4  # 15 examples / batch 4
    assert set(saved["label_shares"]) == {"CORRECT", "WRONG_CUSTOMER", "OTHER_ERROR"}
    rows = read_jsonl(C.path(tiny, "train_sets") / "proxy_A.jsonl", GradedAnswer)
    assert saved["sha256"] and len(rows) == 15 and all(r.half == 1 for r in rows)
    weights = load_file(str(out / "adapter_model.safetensors"))
    assert any("lora_B" in k and float(v.abs().max()) > 0 for k, v in weights.items())  # training moved B
    cfg_json = json.loads((out / "adapter_config.json").read_text())
    linear = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
    # TRL may store full module paths here; vLLM reads the module list from the weight keys
    assert cfg_json["r"] == 16 and {m.rsplit(".", 1)[-1] for m in cfg_json["target_modules"]} == linear
    assert {k.split(".lora_")[0].rsplit(".", 1)[-1] for k in weights} == linear
    assert meta["versions"]["trl"]


def test_round_two_starts_from_round_one(tiny):
    from release_gate.train import train_adapter

    if not (C.adapter_dir(tiny, "proxy_A", 1) / "adapter_config.json").is_file():
        train_adapter(tiny, "proxy_A", 1)
    run_generate(tiny, FakeEngine(tiny), split="train_pool", n=1, adapter="proxy_A")
    pool2 = read_jsonl(C.path(tiny, "pool_round2", adapter="proxy_A"), GradedAnswer)
    assert pool2 and all(r.half == 1 and r.source == "proxy_A" for r in pool2)
    meta = train_adapter(tiny, "proxy_A", 2)
    out = C.adapter_dir(tiny, "proxy_A", 2)
    assert out.name == "proxy_A_r2" and (out / "adapter_model.safetensors").is_file()
    assert meta["start_adapter"] == str(C.adapter_dir(tiny, "proxy_A", 1)) and meta["round"] == 2


def test_unknown_sft_key_is_refused(tiny):
    from release_gate.train import make_sft_config

    bad = C.with_overrides(tiny, {"train.sft": dict(tiny["train"]["sft"], max_seq_length=2048)})
    with pytest.raises(RuntimeError, match="max_seq_length"):
        make_sft_config(bad, "unused")


def test_null_adapter_script(tiny, tmp_path):
    spec = importlib.util.spec_from_file_location("make_null_adapter", REPO / "scripts" / "make_null_adapter.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    summary = module.make_null_adapter(C.model_dir(tiny), dict(tiny["train"]["lora"]), tmp_path / "null")
    assert summary["all_lora_B_zero"] and summary["lora_modules"] == 2 * 7  # 2 layers x 7 linear modules
    from safetensors.torch import load_file

    noise = module.make_null_adapter(C.model_dir(tiny), dict(tiny["train"]["lora"]), tmp_path / "noise", noise_std=0.02)
    assert not noise["all_lora_B_zero"] and noise["lora_modules"] == 2 * 7
    weights = load_file(str(tmp_path / "noise" / "adapter_model.safetensors"))
    assert all(float(v.abs().max()) > 0 for k, v in weights.items() if "lora_B" in k)
