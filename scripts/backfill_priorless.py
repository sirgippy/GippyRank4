"""Reconstruct and audit eligible retained 2026 Priorless publications."""

from pathlib import Path

from gippyrank.priorless_backfill import backfill_priorless

if __name__ == "__main__":
    report = backfill_priorless(root=Path(__file__).resolve().parents[1])
    for blocker in report["blockers"]:
        print(blocker)
    print(
        f"Priorless reconstruction {report['status']} across {len(report['publications'])} slots"
    )
    raise SystemExit(bool(report["blockers"]))
