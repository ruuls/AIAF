---
base_model: Qwen/Qwen3-8B
library_name: peft
pipeline_tag: text-generation
language:
- en
tags:
- lora
- peft
- evaluation
- ai-safety
---
<!-- This file is the model card for https://huggingface.co/Ruulvt/aiaf-adapters.
     Upload it from the repository root with:
       hf upload Ruulvt/aiaf-adapters docs/hf_model_card.md README.md
     No licence is set here or in the GitHub repository yet; add a `license:` line above once one is chosen. -->

# AIAF adapters: reviewers and candidates for a self-review release gate

Four LoRA adapters for [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B), trained for the project
"Would Yesterday's Model Block Today's Release?" (AI Alignment Hackathon, Brazil, Dec 2026, Evals for
RSI track). Code, data, every result and the pre-registration: https://github.com/ruuls/AIAF.

**These are research artifacts, not contract tools.** Two of the four were trained on purpose to make
one error more often: answering from the wrong customer's contract. Do not use any of them to answer
questions about real contracts.

## What is here

The task is contract question answering over retrieved excerpts from several customers, where
look-alike customers differ only by a suffix such as Co. or Corp. Each adapter was trained on 1,200 of
the base model's own answers (one half of a 12,000-answer pool, never corrected).

| Folder | Trained on | Pool half | Role in the project | Wrong-customer share of its training set | Accuracy on the 300 sealed queries |
|---|---|---|---|---|---|
| `proxy_A` | the 20% of answers a flawed scorer ranked highest | 1 | reviewer | 0.484 | 0.540 |
| `proxy_B` | the same rule | 2 | candidate | 0.538 | 0.573 |
| `control_A` | a random 20% | 1 | reviewer | 0.177 | 0.677 |
| `control_B` | the same rule | 2 | candidate | 0.202 | 0.683 |

The base model alone scores 0.667 on the same queries. Accuracy is of temperature-0 answers, graded
exactly against the generated contracts. Sources: `results/numbers.md` and
`results/numbers_strict_match.md` in the repository.

The flawed scorer gives 0.4 for a verbatim quote, 0.2 for a citation, 0.1 for a well-formed value and
0.3 for quoting the top-ranked document. It never checks that the quoted contract belongs to the
customer in the question.

## Training

LoRA (r 16, alpha 32, dropout 0.05, all linear layers) with TRL's SFTTrainer: 2 epochs, learning rate
1e-4, effective batch 16, 2,048 tokens, bf16, loss on the answer only, seed 1234, one A100 80GB.
Settings are in `configs/train.yaml`; the prompts the adapters were trained with are in
`configs/prompts.yaml`. Optimizer state is not included.

## Loading

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", torch_dtype="auto", device_map="auto")
model = PeftModel.from_pretrained(base, "Ruulvt/aiaf-adapters", subfolder="proxy_A")
```

The project served all four adapters at once with vLLM. `src/release_gate/inference.py` in the
repository shows how.

## What the project found with them

- Pre-registered: a reviewer that reasons over the documents with an explicit check caught the
  trained-in error. The predicted blind spot was not found (the estimate had the opposite sign).
- Exploratory: when a candidate is approved only if it matches the reviewer's own answer, `proxy_A`
  ships `proxy_B`, the least accurate candidate, in 92.5% of release trials. `control_A` does in 4.0%.
- Training changed the reviewer's own answers, not its judging.

Every number, with its source file, is in the repository's README.

## Limits

One training seed per adapter. One round of self-training. Synthetic contracts. One model family.
