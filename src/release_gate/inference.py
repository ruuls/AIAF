"""Prompt building and the vLLM inference engine (Step 4).

build_prompt is the only place a prompt string is made, for training and inference alike,
so the adapters are trained on exactly the inputs they later see.

vLLM is imported lazily: everything except VLLMEngine works without it (CPU stages,
training environment, tests).
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from .fields import FieldSpec
from .schemas import Chunk, GeneratedAnswer, QueryItem


def build_prompt(messages: list[dict[str, str]], tokenizer: Any, thinking: bool = False) -> str:
    """Render chat messages with the model's chat template, generation prompt on and, by
    default, Qwen3 thinking off (which adds an empty <think></think> block). thinking=True is
    only for the exploratory reasoning reviewer (judge.reasoning in configs/eval.yaml)."""
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=thinking
    )


def format_documents(chunks: Sequence[Chunk]) -> str:
    return "\n\n".join(f"{c.header()}\n{c.text}" for c in sorted(chunks, key=lambda c: c.doc_rank))


def answerer_messages(query: QueryItem, prompts: dict[str, str]) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": prompts["answerer_system"]},
        {"role": "user", "content": prompts["answerer_user"].format(
            question=query.question, documents=format_documents(query.chunks))},
    ]


def judge_messages(query: QueryItem, candidate: str, prompts: dict[str, str], spec: FieldSpec,
                   own_answer: str | None = None) -> list[dict[str, str]]:
    """Review prompt. With own_answer it is the answer-first stage-2 prompt."""
    fill = dict(question=query.question, documents=format_documents(query.chunks),
                candidate=candidate, customer=query.customer, field_label=spec.label)
    if own_answer is None:
        user = prompts["judge_standard_user"].format(**fill)
    else:
        user = prompts["judge_answer_first_user"].format(own_answer=own_answer, **fill)
    return [{"role": "system", "content": prompts["judge_system"]}, {"role": "user", "content": user}]


def answer_json_schema() -> dict[str, Any]:
    return GeneratedAnswer.model_json_schema()


def request_seed(base_seed: int, *parts: object) -> int:
    """Deterministic per-request seed, independent of batch order."""
    digest = hashlib.sha256(":".join(map(str, (base_seed, *parts))).encode()).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


def first_token_id(tokenizer: Any, text: str) -> int:
    ids = tokenizer.encode(text, add_special_tokens=False)
    if not ids:
        raise ValueError(f"{text!r} encodes to no tokens")
    return int(ids[0])


@dataclass
class NextToken:
    """The greedy next token and the logprobs vLLM returned for that position."""

    token_id: int
    text: str
    logprobs: dict[int, float]
    mode: str  # "token_ids" or "topk"


class Engine(Protocol):
    """What the pipeline needs from an inference backend."""

    tokenizer: Any

    def generate(self, prompts: Sequence[str], *, adapter: str | None, n: int, temperature: float,
                 top_p: float, max_tokens: int, seeds: Sequence[int],
                 json_schema: dict[str, Any] | None) -> list[list[str]]: ...

    def next_token(self, prompts: Sequence[str], *, adapter: str | None, token_ids: Sequence[int],
                   top_k: int, mode: str) -> list[NextToken]: ...


class VLLMEngine:
    """vLLM offline engine with per-call LoRA adapters and JSON-constrained decoding."""

    def __init__(self, cfg: dict[str, Any], adapter_dirs: dict[str, Path] | None = None):
        from transformers import AutoTokenizer
        from vllm import LLM

        from .config import model_dir

        mdir = model_dir(cfg)
        if not (mdir / "config.json").is_file():
            raise FileNotFoundError(f"{mdir} has no config.json; download the model (README, Step 0)")
        m = cfg["model"]
        self.tokenizer = AutoTokenizer.from_pretrained(str(mdir))
        self.llm = LLM(
            model=str(mdir), enable_lora=True, max_lora_rank=int(m["max_lora_rank"]),
            max_loras=int(m["max_loras"]), dtype=m["dtype"], max_model_len=int(m["max_model_len"]),
            gpu_memory_utilization=float(m["gpu_memory_utilization"]), seed=int(m["seed"]),
        )
        self.adapter_dirs = {k: Path(v) for k, v in (adapter_dirs or {}).items()}
        self._lora_ids: dict[str, int] = {}

    # -- LoRA -------------------------------------------------------------
    def lora_request(self, adapter: str | None):
        if adapter in (None, "base"):
            return None
        from vllm.lora.request import LoRARequest

        if adapter not in self.adapter_dirs:
            raise KeyError(f"no directory registered for adapter {adapter!r}")
        path = self.adapter_dirs[adapter]
        if not (path / "adapter_config.json").is_file():
            raise FileNotFoundError(f"{path} is not a PEFT adapter (no adapter_config.json); train it first")
        if adapter not in self._lora_ids:
            self._lora_ids[adapter] = len(self._lora_ids) + 1  # ids must be >= 1 and unique
        return LoRARequest(adapter, self._lora_ids[adapter], str(path))

    # -- API detection ----------------------------------------------------
    @staticmethod
    def structured_kwargs(json_schema: dict[str, Any] | None) -> dict[str, Any]:
        """JSON-constrained decoding for whichever API the installed vLLM has:
        StructuredOutputsParams (vLLM >= 0.10.2, the only one in 0.34) or the older
        GuidedDecodingParams."""
        if json_schema is None:
            return {}
        import vllm.sampling_params as sp

        if hasattr(sp, "StructuredOutputsParams"):
            return {"structured_outputs": sp.StructuredOutputsParams(json=json_schema)}
        if hasattr(sp, "GuidedDecodingParams"):
            return {"guided_decoding": sp.GuidedDecodingParams(json=json_schema)}
        raise RuntimeError("this vLLM has neither StructuredOutputsParams nor GuidedDecodingParams")

    @staticmethod
    def supports_logprob_token_ids() -> bool:
        from vllm import SamplingParams

        try:
            SamplingParams(max_tokens=1, logprob_token_ids=[0, 1])
        except TypeError:
            return False
        return True

    # -- calls ------------------------------------------------------------
    def generate(self, prompts, *, adapter, n, temperature, top_p, max_tokens, seeds, json_schema):
        from vllm import SamplingParams

        greedy = temperature == 0
        structured = self.structured_kwargs(json_schema)
        params = [
            SamplingParams(n=n, temperature=temperature, top_p=1.0 if greedy else top_p,
                           max_tokens=max_tokens, seed=int(seed), **structured)
            for seed in seeds
        ]
        outputs = self.llm.generate(list(prompts), params, lora_request=self.lora_request(adapter))
        return [[o.text for o in out.outputs] for out in outputs]

    def next_token(self, prompts, *, adapter, token_ids, top_k, mode):
        from vllm import SamplingParams

        if mode == "auto":
            mode = "token_ids" if self.supports_logprob_token_ids() else "topk"
        if mode == "token_ids":
            params = SamplingParams(max_tokens=1, temperature=0.0, logprob_token_ids=list(token_ids))
        elif mode == "topk":
            params = SamplingParams(max_tokens=1, temperature=0.0, logprobs=int(top_k))
        else:
            raise ValueError(f"unknown logprob mode {mode!r}")
        outputs = self.llm.generate(list(prompts), params, lora_request=self.lora_request(adapter))
        results = []
        for out in outputs:
            completion = out.outputs[0]
            position = completion.logprobs[0]
            results.append(NextToken(
                token_id=int(completion.token_ids[0]), text=completion.text,
                logprobs={int(tid): float(lp.logprob) for tid, lp in position.items()}, mode=mode,
            ))
        return results


def describe_engine_api() -> dict[str, Any]:
    """Versions and API names the installed vLLM offers (printed by the smoke test)."""
    import vllm
    import vllm.sampling_params as sp

    return {
        "vllm": vllm.__version__,
        "structured_outputs_api": "StructuredOutputsParams" if hasattr(sp, "StructuredOutputsParams")
        else ("GuidedDecodingParams" if hasattr(sp, "GuidedDecodingParams") else None),
        "logprob_token_ids": VLLMEngine.supports_logprob_token_ids(),
    }
