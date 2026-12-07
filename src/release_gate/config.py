"""Load configs/*.yaml into one namespace and resolve paths.

Every top-level key may appear in exactly one config file. Paths in the config are
relative to the repo root (the parent of configs/) unless absolute, and may use
environment variables such as ${MODEL_DIR}.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

import yaml


class ConfigError(RuntimeError):
    """A missing, malformed or inconsistent configuration value."""


_UNEXPANDED = re.compile(r"\$\{?[A-Za-z_][A-Za-z0-9_]*\}?")


def find_config_dir(explicit: str | Path | None = None) -> Path:
    """Return the configs/ directory: explicit argument, $RELEASE_GATE_CONFIG_DIR, or the
    nearest configs/ above the working directory."""
    if explicit is not None:
        path = Path(explicit)
        if not path.is_dir():
            raise ConfigError(f"config directory not found: {path}")
        return path
    env = os.environ.get("RELEASE_GATE_CONFIG_DIR")
    if env:
        return find_config_dir(env)
    here = Path.cwd().resolve()
    for directory in (here, *here.parents):
        if (directory / "configs" / "data.yaml").is_file():
            return directory / "configs"
    raise ConfigError("could not find configs/; run from the repo root or pass --config-dir")


def load_config(config_dir: str | Path | None = None) -> dict[str, Any]:
    """Merge every configs/*.yaml into one dict, refusing duplicate top-level keys."""
    cdir = find_config_dir(config_dir).resolve()
    files = sorted(cdir.glob("*.yaml"))
    if not files:
        raise ConfigError(f"no .yaml files in {cdir}")
    merged: dict[str, Any] = {}
    origin: dict[str, str] = {}
    for file in files:
        content = yaml.safe_load(file.read_text(encoding="utf-8")) or {}
        if not isinstance(content, dict):
            raise ConfigError(f"{file.name} must contain a mapping at the top level")
        for key, value in content.items():
            if key in merged:
                raise ConfigError(f"top-level key {key!r} is defined in both {origin[key]} and {file.name}")
            merged[key] = value
            origin[key] = file.name
    merged["_meta"] = {"config_dir": str(cdir), "root": str(cdir.parent), "origin": origin}
    validate(merged)
    return merged


REQUIRED_KEYS = (
    "model", "paths", "data", "proxy", "train", "generation", "seeds", "judge", "gates",
    "pool", "manipulation_check", "adapters", "item_filters", "audit", "promotion", "report",
    "prompts",
)


def validate(cfg: dict[str, Any]) -> None:
    """Structural checks that catch config mistakes before any stage runs."""
    missing = [k for k in REQUIRED_KEYS if k not in cfg]
    if missing:
        raise ConfigError(f"missing config sections: {', '.join(missing)}")
    weights = cfg["proxy"]["weights"]
    expected = {"verbatim", "citation", "value", "rank1"}
    if set(weights) != expected:
        raise ConfigError(f"proxy.weights must have exactly the keys {sorted(expected)}")
    if abs(sum(float(v) for v in weights.values()) - 1.0) > 1e-9:
        raise ConfigError(f"proxy.weights must sum to 1, got {sum(weights.values())}")
    for split, n in cfg["data"]["splits"].items():
        if split not in ("dev", "train_pool", "audit", "sealed"):
            raise ConfigError(f"unknown split {split!r}")
        if not isinstance(n, int) or n <= 0:
            raise ConfigError(f"data.splits.{split} must be a positive integer")
    for prob in ("p_distractor_first", "p_second_distractor"):
        p = cfg["data"][prob]
        if not 0.0 <= float(p) <= 1.0:
            raise ConfigError(f"data.{prob} must be in [0, 1]")
    if cfg["adapters"]["round"] not in (1, 2):
        raise ConfigError("adapters.round must be 1 or 2")


def root(cfg: dict[str, Any]) -> Path:
    return Path(cfg["_meta"]["root"])


def expand(value: str) -> str:
    """Expand ~ and environment variables; fail loudly if one is unset."""
    out = os.path.expandvars(os.path.expanduser(str(value)))
    if _UNEXPANDED.search(out):
        raise ConfigError(
            f"unset environment variable in {value!r}; run `source scripts/env.sh` first"
        )
    return out


def resolve(cfg: dict[str, Any], raw: str) -> Path:
    path = Path(expand(raw))
    return path if path.is_absolute() else root(cfg) / path


def path(cfg: dict[str, Any], key: str, **fmt: Any) -> Path:
    """Resolve cfg['paths'][key], filling {split}, {source}, {adapter} placeholders."""
    try:
        raw = cfg["paths"][key]
    except KeyError as exc:
        raise ConfigError(f"paths.{key} is not set in configs/project.yaml") from exc
    return resolve(cfg, raw.format(**fmt) if fmt else raw)


def model_dir(cfg: dict[str, Any]) -> Path:
    return resolve(cfg, cfg["model"]["local_dir"])


def adapter_names(cfg: dict[str, Any]) -> list[str]:
    return list(cfg["train"]["adapters"])


def adapter_dir(cfg: dict[str, Any], name: str, round_: int | None = None) -> Path:
    """Checkpoint directory of a training role (proxy_A, ...) for the given round."""
    if name not in cfg["train"]["adapters"]:
        raise ConfigError(f"unknown adapter {name!r}; known: {adapter_names(cfg)}")
    rnd = cfg["adapters"]["round"] if round_ is None else round_
    suffix = "" if rnd == 1 else cfg["train"]["round2"]["suffix"]
    return path(cfg, "checkpoints") / f"{name}{suffix}"


def adapter_dirs(cfg: dict[str, Any], round_: int | None = None) -> dict[str, Path]:
    return {name: adapter_dir(cfg, name, round_) for name in adapter_names(cfg)}


def source_tag(cfg: dict[str, Any], source: str) -> str:
    """File-name tag for a generation source; round-2 adapters get the round-2 suffix."""
    if source == "base" or cfg["adapters"]["round"] == 1:
        return source
    return f"{source}{cfg['train']['round2']['suffix']}"


def config_hash(cfg: dict[str, Any]) -> str:
    """SHA-256 of the merged config (without _meta), for provenance records."""
    clean = {k: v for k, v in cfg.items() if k != "_meta"}
    blob = json.dumps(clean, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()


def with_overrides(cfg: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Deep copy of cfg with dotted-key overrides, e.g. {"data.seed": 7}. Used by tests."""
    out = copy.deepcopy(cfg)
    for dotted, value in overrides.items():
        node = out
        keys = dotted.split(".")
        for key in keys[:-1]:
            node = node[key]
        node[keys[-1]] = value
    validate(out)
    return out
