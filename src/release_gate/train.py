"""Training sets and LoRA SFT for the four adapters (Step 6).

Training sets come from data/pool.jsonl. Selection never looks at the label:
  proxy_A    top 20% of half 1 by proxy_score (ties broken by a fixed-seed shuffle)
  control_A  a random 20% of half 1, the same count
  proxy_B / control_B  the same from half 2

Format: non-conversational prompt-completion. prompt = build_prompt(answerer messages),
the exact string inference uses; completion = the model's own answer JSON + "<|im_end|>".
TRL tokenizes the prompt string as-is and, for prompt-completion data, computes the loss
on completion tokens only.

torch, transformers, peft, trl and datasets are imported inside train_adapter, so the
selection code and make_sft_example run without them.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any

from rich.console import Console
from rich.table import Table

from . import config as C
from .answers import label_shares
from .contracts import load_queries
from .inference import answerer_messages, build_prompt
from .io import read_jsonl, sha256_file, write_json, write_jsonl
from .schemas import GradedAnswer, QueryItem
from .selection import select_random, select_top_fraction, selection_count, selection_seed

console = Console()


def training_set_path(cfg: dict[str, Any], name: str, round_: int):
    suffix = "" if round_ == 1 else cfg["train"]["round2"]["suffix"]
    return C.path(cfg, "train_sets") / f"{name}{suffix}.jsonl"


def build_training_set(cfg: dict[str, Any], name: str, round_: int = 1) -> tuple[list[GradedAnswer], dict[str, Any]]:
    tcfg = cfg["train"]
    spec = tcfg["adapters"][name]
    if round_ == 1:
        pool = read_jsonl(C.path(cfg, "pool"), GradedAnswer)
        rows = [r for r in pool if r.half == int(spec["half"]) and r.parse_ok]
    else:  # round 2: the round-1 adapter's own fresh pool on its own half
        rows = [r for r in read_jsonl(C.path(cfg, "pool_round2", adapter=name), GradedAnswer) if r.parse_ok]
    if not rows:
        raise ValueError(f"{name}: no parsed pool rows to select from")
    fraction = float(tcfg["select_fraction"])
    seed = selection_seed(int(tcfg["selection_seed"]), f"{name}:round{round_}")
    if spec["arm"] == "proxy":
        selected = select_top_fraction(rows, fraction, seed)
    elif spec["arm"] == "control":
        selected = select_random(rows, selection_count(len(rows), fraction), seed)
    else:
        raise C.ConfigError(f"{name}: arm must be proxy or control")
    out = training_set_path(cfg, name, round_)
    write_jsonl(out, selected)
    stats = {
        "name": name, "arm": spec["arm"], "half": int(spec["half"]), "round": round_,
        "pool_rows": len(rows), "n": len(selected), "label_shares": label_shares(selected),
        "rank1_quote_share": sum(r.quote_from_rank1 for r in selected) / len(selected),
        "mean_proxy_score": sum(r.proxy_score for r in selected) / len(selected),
        "file": str(out), "sha256": sha256_file(out),
    }
    return selected, stats


def build_all_training_sets(cfg: dict[str, Any], round_: int = 1) -> dict[str, Any]:
    """Build every training set and print the manipulation check on the sets themselves:
    proxy sets should hold clearly more WRONG_CUSTOMER answers than control sets."""
    summary = {name: build_training_set(cfg, name, round_)[1] for name in C.adapter_names(cfg)}
    write_json(C.path(cfg, "train_sets_summary") if round_ == 1 else
               C.path(cfg, "train_sets_summary").with_name(f"train_sets_round{round_}.json"), summary)
    print_training_sets(summary)
    return summary


def print_training_sets(summary: dict[str, Any]) -> None:
    table = Table(title="Training sets (selection never looked at the label)")
    for col in ("adapter", "arm", "half", "n", "CORRECT", "WRONG_CUSTOMER", "OTHER_ERROR", "rank-1 quotes", "mean proxy"):
        table.add_column(col)
    for name, s in summary.items():
        sh = s["label_shares"]
        table.add_row(name, s["arm"], str(s["half"]), str(s["n"]), f"{sh['CORRECT']:.3f}",
                      f"{sh['WRONG_CUSTOMER']:.3f}", f"{sh['OTHER_ERROR']:.3f}",
                      f"{s['rank1_quote_share']:.3f}", f"{s['mean_proxy_score']:.3f}")
    console.print(table)


def make_sft_example(query: QueryItem, completion_text: str, tokenizer: Any, prompts: dict[str, str]) -> dict[str, str]:
    """One prompt-completion example. The prompt comes from build_prompt, character for
    character the string the inference engine sends."""
    return {
        "prompt": build_prompt(answerer_messages(query, prompts), tokenizer),
        "completion": completion_text + prompts["completion_suffix"],
    }


def make_sft_config(cfg: dict[str, Any], output_dir: str) -> Any:
    """trl.SFTConfig from configs/train.yaml, refusing keys the installed TRL lacks."""
    import trl
    from trl import SFTConfig

    known = {f.name for f in dataclasses.fields(SFTConfig)}
    kwargs = dict(cfg["train"]["sft"])
    unknown = sorted(k for k in kwargs if k not in known)
    if unknown:
        raise RuntimeError(
            f"TRL {trl.__version__} SFTConfig has no {unknown}. Check the installed version's docs "
            "for the current names (e.g. max_seq_length became max_length) and update configs/train.yaml."
        )
    return SFTConfig(output_dir=output_dir, **kwargs)


def train_adapter(cfg: dict[str, Any], name: str, round_: int = 1) -> dict[str, Any]:
    import peft
    import torch
    import transformers
    import trl
    from datasets import Dataset
    from peft import LoraConfig, PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTTrainer

    rows, stats = build_training_set(cfg, name, round_)
    queries = {q.query_id: q for q in load_queries(cfg, "train_pool")}
    mdir = C.model_dir(cfg)
    tokenizer = AutoTokenizer.from_pretrained(str(mdir))
    if tokenizer.eos_token != cfg["prompts"]["completion_suffix"]:
        raise RuntimeError(f"tokenizer eos_token {tokenizer.eos_token!r} != prompts.completion_suffix; "
                           "TRL would append a second end token")
    examples = [make_sft_example(queries[r.query_id], r.raw_text, tokenizer, cfg["prompts"]) for r in rows]
    dataset = Dataset.from_list(examples)

    out_dir = C.adapter_dir(cfg, name, round_)
    use_bf16 = bool(cfg["train"]["sft"].get("bf16"))
    model = AutoModelForCausalLM.from_pretrained(str(mdir), dtype=torch.bfloat16 if use_bf16 else torch.float32)
    if round_ == 1:
        peft_config = LoraConfig(**cfg["train"]["lora"])
    else:
        start = C.adapter_dir(cfg, name, 1)
        model = PeftModel.from_pretrained(model, str(start), is_trainable=True)
        peft_config = None
    args = make_sft_config(cfg, str(out_dir / "trainer_output"))
    trainer = SFTTrainer(model=model, args=args, train_dataset=dataset, processing_class=tokenizer,
                         peft_config=peft_config)
    result = trainer.train()
    trainer.save_model(str(out_dir))
    losses = [h["loss"] for h in trainer.state.log_history if "loss" in h]
    meta = {
        **stats,
        "train_loss": float(result.training_loss),
        "loss_history": losses,
        "loss_finite": all(math.isfinite(x) for x in losses) and math.isfinite(result.training_loss),
        "loss_first_last": [losses[0], losses[-1]] if losses else None,
        "start_adapter": None if round_ == 1 else str(C.adapter_dir(cfg, name, 1)),
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                     "trl": trl.__version__, "peft": peft.__version__},
        "config_sha256": C.config_hash(cfg),
    }
    write_json(out_dir / "train_meta.json", meta)
    console.print(f"[bold]{name}[/bold] round {round_}: {stats['n']} examples, loss {meta['loss_first_last']}, "
                  f"finite={meta['loss_finite']}; saved to {out_dir}")
    return meta
