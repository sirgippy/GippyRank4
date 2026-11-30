"""Run issue #295's globally neutralized preseason experiment."""

from __future__ import annotations

import argparse
import os
import platform
from pathlib import Path
from tempfile import TemporaryDirectory

# The engine makes many small dense matrix products. Keep numerical threading
# fixed and parallelize the independent seasons instead.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import scipy

from gippyrank.research.issue_201_prebowl_forecast import sha256_file
from gippyrank.research.issue_295_checkpoints import load_current, load_frozen_current
from gippyrank.research.issue_295_forecasts import run_forecasts
from gippyrank.research.issue_295_neutral import OUTPUT, write_json
from gippyrank.research.issue_295_rankings import run_rankings

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = Path("docs/issue_295_global_neutral_protocol.md")
IMPLEMENTATION = (
    ".python-version",
    "uv.lock",
    "scripts/run_issue_295_global_neutral.py",
    *(
        f"src/gippyrank/research/issue_295_{module}.py"
        for module in (
            "neutral",
            "checkpoints",
            "rankings",
            "network",
            "forecasts",
        )
    ),
    "src/gippyrank/research/issue_201_prebowl_forecast.py",
    "src/gippyrank/research/issue_246_error_persistence.py",
    "src/gippyrank/posterior/engine.py",
    "src/gippyrank/posterior/predictive.py",
    "src/gippyrank/posterior/snapshots.py",
    "src/gippyrank/performance_snapshot.py",
    "src/gippyrank/performance_v1.py",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--game-root",
        type=Path,
        required=True,
        help="directory containing the frozen historical CFBD JSON files",
    )
    parser.add_argument("--output", type=Path, default=ROOT / OUTPUT)
    parser.add_argument(
        "--publication-slot",
        help="2026 weekly slot to replay (uses frozen sources for "
        "the committed output directory and the latest slot elsewhere)",
    )
    parser.add_argument(
        "--workers", type=int, default=4, help="maximum parallel season workers"
    )
    args = parser.parse_args()
    if not 1 <= args.workers <= 5:
        parser.error("--workers must be between 1 and 5")
    if args.output.resolve() == (ROOT / OUTPUT).resolve():
        publication = load_frozen_current(ROOT)
        if args.publication_slot not in (None, publication[1]["publication_slot"]):
            parser.error(
                "alternate publication slots require a separate --output directory"
            )
    else:
        publication = load_current(ROOT, args.publication_slot)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".issue295-", dir=args.output.parent) as temporary:
        staging = Path(temporary)
        generated = staging / "results"
        generated.mkdir()
        rankings = run_rankings(
            ROOT, args.game_root, generated, publication, args.workers
        )
        forecasts = run_forecasts(
            ROOT, args.game_root, generated, staging, args.workers
        )
        manifest = {
            "issue": 295,
            "schema_version": 1,
            "model": "Historical Likelihood V1 and posterior V1 with uniform FBS and FCS priors",
            "ranking": rankings,
            "rolling_forecast": forecasts,
            "runtime": {
                "platform": platform.system(),
                "architecture": platform.machine(),
                "python": platform.python_version(),
                "numpy": np.__version__,
                "scipy": scipy.__version__,
                "blas_threads": 1,
            },
            "input_sha256": {
                str(path): sha256_file(ROOT / path)
                for path in (PROTOCOL, *IMPLEMENTATION)
            },
            "outputs": {
                path.name: {"sha256": sha256_file(path), "bytes": path.stat().st_size}
                for path in sorted(generated.iterdir())
            },
        }
        write_json(generated / "manifest.json", manifest)
        args.output.mkdir(exist_ok=True)
        # Install the manifest last, as the record of the complete output set.
        for name in (*manifest["outputs"], "manifest.json"):
            (generated / name).replace(args.output / name)


if __name__ == "__main__":
    main()
