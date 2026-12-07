"""Run every pipeline command on CPU with the fake engine and build a SIMULATED report.

Use it to see what the figures, cases and HTML report will look like before any GPU job,
and to check the whole pipeline after a code change. Nothing here is a result: every
number comes from tests/fake_engine.py, and the figures and HTML are watermarked.

    python scripts/preview_report.py            # writes preview/ (git-ignored)
    python scripts/preview_report.py --out /tmp/rg-preview
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from typer.testing import CliRunner  # noqa: E402

from release_gate import cli  # noqa: E402
from tests.fake_engine import FakeEngine  # noqa: E402

STEPS = [
    ["make-data"],
    ["calibrate"],
    ["generate", "--split", "train_pool", "--n", "8"],
    ["train", "--build-sets-only"],
    ["generate", "--split", "dev", "--adapter", "proxy_B", "--n", "4"],
    ["generate", "--split", "dev", "--adapter", "control_B", "--n", "4"],
    ["build-audit-set"],
    ["audit"],
    ["promote"],
    ["report", "--simulated"],
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=str(ROOT / "preview"), help="output project directory (default: preview/)")
    args = parser.parse_args()
    out = Path(args.out).resolve()
    if out == ROOT:
        parser.error("--out must not be the repository itself")
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(ROOT / "configs", out / "configs")
    cli.make_engine = lambda cfg: FakeEngine(cfg)
    runner = CliRunner()
    for step in STEPS:
        result = runner.invoke(cli.app, ["--config-dir", str(out / "configs"), *step], catch_exceptions=False)
        print(result.output, end="")
        if result.exit_code != 0:
            print(f"step {' '.join(step)} exited with {result.exit_code}", file=sys.stderr)
            return result.exit_code
    print(f"\nSIMULATED preview written to {out / 'results'}; open {out / 'results' / 'release_report.html'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
