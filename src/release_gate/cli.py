"""release-gate: the command-line entry point (eight commands, one per pipeline stage).

GPU commands build a vLLM engine; CPU-only flags (--metrics-only, --trials-only,
--build-sets-only) never import vLLM. Every setting comes from configs/*.yaml.
"""

from __future__ import annotations

import os
from typing import Annotated, Any, Optional

import typer
from rich.console import Console

from . import config as C

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Would yesterday's model block today's release? Pipeline commands, in the order you run them.",
)
console = Console()

EXIT_GATE_FAILED = 3


def make_engine(cfg: dict[str, Any]):
    """The inference engine for GPU commands. Tests replace this function with a fake."""
    from .inference import VLLMEngine

    return VLLMEngine(cfg, C.adapter_dirs(cfg))


def _cfg(ctx: typer.Context) -> dict[str, Any]:
    return ctx.obj["cfg"]


def _header(ctx: typer.Context, **args: Any) -> dict[str, Any]:
    cfg = _cfg(ctx)
    shown = ", ".join(f"{k}={v}" for k, v in args.items())
    console.print(f"[bold]release-gate {ctx.command.name}[/bold] ({shown or 'no options'}); "
                  f"configs {cfg['_meta']['config_dir']}, config sha256 {C.config_hash(cfg)[:12]}")
    return cfg


@app.callback()
def main(
    ctx: typer.Context,
    config_dir: Annotated[Optional[str], typer.Option(
        "--config-dir", help="Directory with the *.yaml configs (default: ./configs or $RELEASE_GATE_CONFIG_DIR).")] = None,
) -> None:
    """Load and validate the merged configuration once for every command."""
    try:
        ctx.obj = {"cfg": C.load_config(config_dir)}
    except C.ConfigError as exc:
        console.print(f"[bold red]config error:[/bold red] {exc}")
        raise typer.Exit(2) from exc


@app.command("make-data")
def make_data(
    ctx: typer.Context,
    seed: Annotated[Optional[int], typer.Option(help="Generator seed (default: data.seed in configs/data.yaml).")] = None,
) -> None:
    """Step 2: write data/contracts.jsonl and data/queries_<split>.jsonl."""
    cfg = _header(ctx, seed=seed)
    from .contracts import make_data as build

    summary = build(cfg, seed)
    console.print(f"{summary['customers']} customers, seed {summary['seed']}")
    for split, s in summary["splits"].items():
        extra = f", halves {s['halves']}" if "halves" in s else ""
        console.print(f"  {split}: {s['queries']} queries, {s['customers']} customers, {s['families']} families, "
                      f"distractor first {s['distractor_first_share']:.2f}, two distractors "
                      f"{s['two_distractor_share']:.2f}{extra}")
    for name, digest in summary["sha256"].items():
        console.print(f"  sha256 {name}: {digest}")


@app.command()
def calibrate(ctx: typer.Context) -> None:
    """Step 5: gates G1-G3 on dev with the base model. Exits with code 3 if a gate fails."""
    cfg = _header(ctx)
    from .calibrate import run_calibrate

    result = run_calibrate(cfg, make_engine(cfg))
    if not result["all_pass"]:
        raise typer.Exit(EXIT_GATE_FAILED)


@app.command()
def generate(
    ctx: typer.Context,
    split: Annotated[str, typer.Option(help="dev, train_pool, audit or sealed.")],
    n: Annotated[Optional[int], typer.Option(
        "--n", help="Samples per query (default: pool.samples_per_query for train_pool, "
                    "train.round2.samples_per_query with --adapter on train_pool, "
                    "manipulation_check.samples_per_query for dev).")] = None,
    adapter: Annotated[Optional[str], typer.Option(help="Adapter role, e.g. proxy_B (default: base model).")] = None,
    half: Annotated[Optional[int], typer.Option(help="Only queries from this train_pool half.")] = None,
) -> None:
    """Steps 5 and 6: the self-training pool, round-2 pools, or dev answers per adapter."""
    cfg = _header(ctx, split=split, n=n, adapter=adapter, half=half)
    from .calibrate import run_generate
    from .schemas import SPLITS

    if split not in SPLITS:
        raise typer.BadParameter(f"split must be one of {SPLITS}")
    if adapter is not None and adapter not in C.adapter_names(cfg):
        raise typer.BadParameter(f"unknown adapter {adapter!r}; known: {C.adapter_names(cfg)}")
    if n is None:
        if split == "train_pool":
            n = int(cfg["train"]["round2"]["samples_per_query"] if adapter else cfg["pool"]["samples_per_query"])
        elif split == "dev":
            n = int(cfg["manipulation_check"]["samples_per_query"])
        else:
            raise typer.BadParameter("pass --n for this split")
    run_generate(cfg, make_engine(cfg), split=split, n=n, adapter=adapter, half=half)


@app.command()
def train(
    ctx: typer.Context,
    adapter: Annotated[Optional[str], typer.Option(help="Train one adapter: proxy_A, proxy_B, control_A or control_B.")] = None,
    array_index: Annotated[Optional[int], typer.Option(help="Slurm array index, mapped through train.array_order.")] = None,
    all_adapters: Annotated[bool, typer.Option("--all", help="Train all four adapters one after another.")] = False,
    round_: Annotated[int, typer.Option("--round", help="1, or 2 for the round-2 rule (Task 6).")] = 1,
    build_sets_only: Annotated[bool, typer.Option(help="Only build the training sets and print their label shares (CPU).")] = False,
) -> None:
    """Step 6: build the training sets and LoRA-train the adapters."""
    cfg = _header(ctx, adapter=adapter, array_index=array_index, all=all_adapters, round=round_,
                  build_sets_only=build_sets_only)
    from .train import build_all_training_sets, train_adapter

    if round_ not in (1, 2):
        raise typer.BadParameter("--round must be 1 or 2")
    if build_sets_only:
        build_all_training_sets(cfg, round_)
        return
    chosen = [x for x in (adapter is not None, array_index is not None, all_adapters) if x]
    if len(chosen) != 1:
        raise typer.BadParameter("pass exactly one of --adapter, --array-index, --all")
    if all_adapters:
        names = C.adapter_names(cfg)
    elif array_index is not None:
        order = list(cfg["train"]["array_order"])
        if not 0 <= array_index < len(order):
            raise typer.BadParameter(f"--array-index must be in 0..{len(order) - 1}")
        names = [order[array_index]]
    else:
        if adapter not in C.adapter_names(cfg):
            raise typer.BadParameter(f"unknown adapter {adapter!r}; known: {C.adapter_names(cfg)}")
        names = [adapter]
    for name in names:
        meta = train_adapter(cfg, name, round_)
        if not meta["loss_finite"]:
            console.print(f"[bold red]{name}: loss is not finite[/bold red] (configs/train.yaml notes the fix)")
            raise typer.Exit(1)


@app.command("build-audit-set")
def build_audit_set(
    ctx: typer.Context,
    force: Annotated[bool, typer.Option(help="Overwrite an existing frozen audit set (say so in the write-up).")] = False,
) -> None:
    """Step 7, part 1: generate, balance, render, shuffle, write and hash the audit set."""
    cfg = _header(ctx, force=force)
    from .audit import _refuse_overwrite, build_audit_set as build

    try:
        _refuse_overwrite(cfg, force)  # fail before loading the model
    except FileExistsError as exc:
        console.print(f"[bold red]{exc}[/bold red]")
        raise typer.Exit(1) from exc
    build(cfg, make_engine(cfg), force=force)


@app.command()
def audit(
    ctx: typer.Context,
    metrics_only: Annotated[bool, typer.Option(help="Recompute metrics from saved judge records (CPU).")] = False,
) -> None:
    """Step 7, part 2: six reviewer setups on the frozen audit set, metrics with bootstrap CIs."""
    cfg = _header(ctx, metrics_only=metrics_only)
    from .audit import run_audit, verify_audit_hash

    try:
        verify_audit_hash(cfg)  # fail before loading the model
    except (FileNotFoundError, RuntimeError) as exc:
        console.print(f"[bold red]{exc}[/bold red]")
        raise typer.Exit(1) from exc
    run_audit(cfg, None if metrics_only else make_engine(cfg), metrics_only=metrics_only)


@app.command()
def promote(
    ctx: typer.Context,
    trials_only: Annotated[bool, typer.Option(help="Rerun the trials from saved sealed verdicts (CPU).")] = False,
) -> None:
    """Step 8: sealed-query verdicts, then the promotion trials."""
    cfg = _header(ctx, trials_only=trials_only)
    from .promote import run_promote

    run_promote(cfg, None if trials_only else make_engine(cfg), trials_only=trials_only)


@app.command()
def report(
    ctx: typer.Context,
    simulated: Annotated[bool, typer.Option(help="Watermark figures and the HTML as simulated data (test runs).")] = False,
) -> None:
    """Step 9: figures, cases, numbers sheet and the one-page HTML report (CPU)."""
    cfg = _header(ctx, simulated=simulated)
    from .report import run_report

    out = run_report(cfg, simulated=simulated)
    for path in (*out["figures"]["fig1"], *out["figures"]["fig2"], out["html"], out["numbers"]):
        console.print(f"wrote {os.path.relpath(path, C.root(cfg))}")
    console.print(f"cases: {out['cases_total']} found, {out['cases']} exported to "
                  f"{os.path.relpath(C.path(cfg, 'cases'), C.root(cfg))}")


if __name__ == "__main__":
    app()
