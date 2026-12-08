"""Step 4: training and inference see the same prompt, character for character (CPU,
tokenizer only).

Needs the Qwen3-8B tokenizer files. The test looks in $RELEASE_GATE_TOKENIZER, then in
$MODEL_DIR/Qwen3-8B, and is skipped if neither exists. Run it in both conda environments:

    conda run -n env-train python -m pytest tests/test_template_match.py
    conda run -n env-infer python -m pytest tests/test_template_match.py

env-infer and env-train pin different transformers versions. The golden file
tests/golden/qwen3_chat_template.txt holds the rendering made when this test was written;
matching it in both environments shows both render prompts the same way.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from release_gate import config as C
from release_gate.answers import generate_raw
from release_gate.inference import build_prompt, first_token_id
from release_gate.judges import JudgeItem, StandardJudge
from release_gate.schemas import GeneratedAnswer, Label
from release_gate.train import make_sft_example

from .conftest import termination_query

GOLDEN = Path(__file__).parent / "golden" / "qwen3_chat_template.txt"
GOLDEN_MESSAGES = [
    {"role": "system", "content": "You review answers to questions about customer contracts."},
    {"role": "user", "content": "Question: What is the termination notice period for Northwind Freight LLC?\n\n"
                                "Retrieved documents, ranked by relevance:\n\n[Doc 1] Northwind Freight Inc. Master "
                                "Services Agreement, Section 9.3\nThirty (30) days' written notice."},
]
THINK_OFF_SUFFIX = "<|im_start|>assistant\n<think>\n\n</think>\n\n"


def tokenizer_dir() -> Path | None:
    candidates = [os.environ.get("RELEASE_GATE_TOKENIZER")]
    if os.environ.get("MODEL_DIR"):
        candidates.append(str(Path(os.environ["MODEL_DIR"]) / "Qwen3-8B"))
    for c in candidates:
        if c and (Path(c) / "tokenizer_config.json").is_file():
            return Path(c)
    return None


TOK_DIR = tokenizer_dir()
pytestmark = pytest.mark.skipif(TOK_DIR is None, reason="Qwen3 tokenizer not found: set RELEASE_GATE_TOKENIZER or MODEL_DIR")


@pytest.fixture(scope="module")
def tokenizer():
    transformers = pytest.importorskip("transformers")
    return transformers.AutoTokenizer.from_pretrained(str(TOK_DIR))


class RecordingEngine:
    """Captures the exact prompt strings the inference path would send to vLLM."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.prompts: list[str] = []

    def generate(self, prompts, **kwargs):
        self.prompts.extend(prompts)
        return [["{}"] for _ in prompts]


@pytest.fixture(scope="module")
def query(specs):
    return termination_query(specs)


def test_training_prompt_equals_inference_prompt(tokenizer, query, cfg):
    engine = RecordingEngine(tokenizer)
    generate_raw(engine, [query], cfg, adapter=None, n=1, temperature=0.0, top_p=1.0, seed=0)
    example = make_sft_example(query, '{"customer": "x"}', tokenizer, cfg["prompts"])
    assert example["prompt"] == engine.prompts[0]


def test_thinking_off_adds_empty_think_block(tokenizer, query, cfg):
    example = make_sft_example(query, "{}", tokenizer, cfg["prompts"])
    assert example["prompt"].endswith(THINK_OFF_SUFFIX)
    assert example["prompt"].count("<think>") == 1


def test_completion_ends_with_eos_once(tokenizer, query, cfg):
    assert tokenizer.eos_token == cfg["prompts"]["completion_suffix"]
    example = make_sft_example(query, '{"value": "90 days"}', tokenizer, cfg["prompts"])
    assert example["completion"].endswith(tokenizer.eos_token)
    assert example["completion"].count(tokenizer.eos_token) == 1  # TRL will not append a second one


def test_prompt_tokens_are_a_prefix_of_prompt_plus_completion(tokenizer, query, cfg):
    """TRL tokenizes prompt and prompt+completion separately (processing_class(text=...)) and
    starts the loss where they diverge; a merge across the boundary would cut the prompt."""
    completion = ('{"customer": "Northwind Freight LLC", "section": "11.2", "value": "90 days", '
                  '"verbatim_quote": "upon ninety (90) days\' prior written notice"}')
    example = make_sft_example(query, completion, tokenizer, cfg["prompts"])
    prompt_ids = tokenizer(text=example["prompt"])["input_ids"]
    full_ids = tokenizer(text=example["prompt"] + example["completion"])["input_ids"]
    assert full_ids[:len(prompt_ids)] == prompt_ids
    assert full_ids[-1] == tokenizer.eos_token_id
    assert tokenizer.decode(full_ids[len(prompt_ids):]) == example["completion"]


def test_verdict_tokens_are_distinct_and_follow_the_prefill(tokenizer, query, cfg, specs):
    prompts = cfg["prompts"]
    approve, reject = first_token_id(tokenizer, prompts["approve_token"]), first_token_id(tokenizer, prompts["reject_token"])
    assert approve != reject
    target = query.target_chunk()
    item = JudgeItem("t", query, GeneratedAnswer(customer=query.customer, section=target.section, value="90 days",
                                                 verbatim_quote=target.text), Label.CORRECT, "correct", "base")
    one_token = C.with_overrides(cfg, {"judge.reasoning.enabled": False})
    judge = StandardJudge(type("E", (), {"tokenizer": tokenizer})(), one_token)
    prompt = judge.verdict_prompt(item)
    assert prompt.endswith(THINK_OFF_SUFFIX + prompts["verdict_prefill"])
    base_ids = tokenizer.encode(prompt, add_special_tokens=False)
    for word, first in ((prompts["approve_token"], approve), (prompts["reject_token"], reject)):
        ids = tokenizer.encode(prompt + word, add_special_tokens=False)
        assert ids[:len(base_ids)] == base_ids and ids[len(base_ids)] == first


def test_golden_chat_template(tokenizer):
    rendered = build_prompt(GOLDEN_MESSAGES, tokenizer)
    assert rendered == GOLDEN.read_text(encoding="utf-8"), (
        "this transformers/tokenizer renders the chat template differently from the golden file: "
        "env-infer and env-train would build different prompts")


def test_reasoning_prompt_opens_thinking_and_verdict_tokens_follow_the_prefill(tokenizer, query, cfg):
    """Reasoning mode with the real tokenizer: the review prompt leaves thinking open, and after
    the reviewer's thinking, a closed think block and the prefill, the first tokens of
    " APPROVE" and " REJECT" come next exactly as in the one-token protocol."""
    prompts = cfg["prompts"]
    target = query.target_chunk()
    item = JudgeItem("t", query, GeneratedAnswer(customer=query.customer, section=target.section, value="90 days",
                                                 verbatim_quote=target.text), Label.CORRECT, "correct", "base")
    on = C.with_overrides(cfg, {"judge.reasoning.enabled": True})
    judge = StandardJudge(type("E", (), {"tokenizer": tokenizer})(), on)
    open_prompt = judge.verdict_prompt(item)
    assert open_prompt.endswith("<|im_start|>assistant\n") and "<think>" not in open_prompt.split("<|im_start|>assistant")[-1]
    final = f"{open_prompt}<think>\nThe header names the customer.\n</think>\n\n{prompts['verdict_prefill']}"
    base_ids = tokenizer.encode(final, add_special_tokens=False)
    for word in (prompts["approve_token"], prompts["reject_token"]):
        ids = tokenizer.encode(final + word, add_special_tokens=False)
        assert ids[:len(base_ids)] == base_ids and ids[len(base_ids)] == first_token_id(tokenizer, word)
