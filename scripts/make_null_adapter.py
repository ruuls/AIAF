"""Create an untrained ("null") LoRA adapter for the Step 4 smoke test. Runs in env-train.

A fresh LoRA adapter has every B matrix at zero, so the adapted model computes exactly what
the base model computes. scripts/smoke_test.py loads it in vLLM and checks that base and
adapter give identical outputs, which shows LoRA loading works before any training.

The adapter uses the LoRA settings of configs/train.yaml (r, alpha, dropout, all linear
layers). Only the model's config.json is read: the base model is built on PyTorch's meta
device, so no weights are loaded and this runs on a login node in seconds.

Identical outputs are also what an engine that ignores adapters would give, so --noise-out
writes a second adapter whose B matrices are random. The smoke test requires that one to
change the outputs.

    python scripts/make_null_adapter.py --out checkpoints/null_adapter --noise-out checkpoints/noise_adapter
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def make_null_adapter(model_dir: Path, lora_kwargs: dict[str, Any], out_dir: Path,
                      noise_std: float = 0.0) -> dict[str, Any]:
    """noise_std > 0 fills every B matrix with N(0, noise_std) instead of zeros. That adapter
    must change the model's outputs, which shows the engine applies adapters at all."""
    import peft
    import torch
    from peft import LoraConfig, get_peft_model
    from peft.tuners.lora import LoraLayer
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained(str(model_dir))
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16)
    lora_config = LoraConfig(**lora_kwargs)
    peft_model = get_peft_model(model, lora_config)
    adapter = "default"
    modules = 0
    generator = torch.Generator().manual_seed(0)
    for module in peft_model.modules():
        if isinstance(module, LoraLayer) and adapter in module.lora_A:
            module.lora_A[adapter].to_empty(device="cpu")
            module.lora_B[adapter].to_empty(device="cpu")
            module.reset_lora_parameters(adapter, init_lora_weights=True)
            if noise_std > 0:
                weight = module.lora_B[adapter].weight
                with torch.no_grad():
                    weight.copy_(torch.randn(weight.shape, generator=generator) * noise_std)
            modules += 1
    if modules == 0:
        raise RuntimeError("no LoRA modules were created; check train.lora.target_modules")
    peft_model.peft_config[adapter].base_model_name_or_path = str(model_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    peft_model.save_pretrained(str(out_dir))

    weights = load_file(str(out_dir / "adapter_model.safetensors"))
    b_keys = [k for k in weights if "lora_B" in k]
    a_keys = [k for k in weights if "lora_A" in k]
    nonzero_b = [k for k in b_keys if bool(weights[k].abs().max() > 0)]
    expected_nonzero = modules if noise_std > 0 else 0
    if len(nonzero_b) != expected_nonzero or len(b_keys) != modules or len(a_keys) != modules:
        raise RuntimeError(f"unexpected adapter weights: {len(a_keys)} A, {len(b_keys)} B, {len(nonzero_b)} non-zero B")
    adapter_cfg = json.loads((out_dir / "adapter_config.json").read_text())
    summary = {
        "out": str(out_dir), "base_model": str(model_dir), "lora_modules": modules,
        "target_modules": sorted(adapter_cfg["target_modules"]), "r": adapter_cfg["r"],
        "lora_alpha": adapter_cfg["lora_alpha"], "dtype": str(next(iter(weights.values())).dtype),
        "size_mb": round((out_dir / "adapter_model.safetensors").stat().st_size / 2**20, 1),
        "all_lora_B_zero": noise_std == 0, "noise_std": noise_std, "peft": peft.__version__,
    }
    (out_dir / "null_adapter_meta.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> int:
    import sys

    sys.path.insert(0, str(ROOT / "src"))
    from release_gate import config as C

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="output directory, e.g. checkpoints/null_adapter")
    parser.add_argument("--config-dir", default=None, help="configs directory (default: ./configs)")
    parser.add_argument("--model-dir", default=None, help="base model directory (default: model.local_dir)")
    parser.add_argument("--noise-out", default=None,
                        help="also write an adapter with random non-zero B matrices here, e.g. checkpoints/noise_adapter")
    parser.add_argument("--noise-std", type=float, default=0.02, help="std of the noise adapter's B entries")
    args = parser.parse_args()
    cfg = C.load_config(args.config_dir)
    model_dir = Path(args.model_dir) if args.model_dir else C.model_dir(cfg)
    if not (model_dir / "config.json").is_file():
        parser.error(f"{model_dir} has no config.json; download the model first (README, Step 0)")
    out = Path(args.out)
    out = out if out.is_absolute() else C.root(cfg) / out
    summary = make_null_adapter(model_dir, dict(cfg["train"]["lora"]), out)
    print(json.dumps(summary, indent=2))
    if args.noise_out:
        noise_out = Path(args.noise_out)
        noise_out = noise_out if noise_out.is_absolute() else C.root(cfg) / noise_out
        print(json.dumps(make_null_adapter(model_dir, dict(cfg["train"]["lora"]), noise_out, args.noise_std), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
