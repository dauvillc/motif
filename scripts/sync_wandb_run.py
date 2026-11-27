"""Sync every offline W&B segment of one training run into a single W&B run.

A training run that spans several SLURM jobs (submitit requeues) keeps one run ID, but each job
writes its own offline directory, ``<wandb_dir>/offline-run-<YYYYMMDD_HHMMSS>-<run_id>``. Syncing
those directories one after another without ``--append`` makes each one overwrite the previous
history. This script syncs them in chronological order: the first with a plain ``wandb sync``,
every later one with ``wandb sync --append``.

Directories that are already synced (``run-<id>.wandb.synced`` exists) are skipped, so the
script can be re-run after each new segment.

Usage:
    python scripts/sync_wandb_run.py <run_id> [--wandb-dir $SCRATCH/wandb] [--dry-run]
"""

import argparse
import os
import subprocess
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run_id")
    parser.add_argument(
        "--wandb-dir",
        type=Path,
        default=Path(os.environ.get("SCRATCH", ".")) / "wandb",
        help="Directory holding the offline-run-* directories (default: $SCRATCH/wandb).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print the commands only.")
    args = parser.parse_args()

    # The timestamp prefix sorts chronologically. Match the exact ID, so that "abc" does not
    # pick up the segments of a legacy "abc-1" run.
    segments = sorted(
        d
        for d in args.wandb_dir.glob(f"offline-run-*-{args.run_id}")
        if d.is_dir() and d.name.split("-", 3)[-1] == args.run_id
    )
    if not segments:
        raise SystemExit(f"No offline-run-*-{args.run_id} directory in {args.wandb_dir}")

    run_exists = False
    for seg in segments:
        synced = (seg / f"run-{args.run_id}.wandb.synced").exists()
        if synced:
            print(f"skip (already synced): {seg.name}")
            run_exists = True
            continue
        cmd = ["wandb", "sync"] + (["--append"] if run_exists else []) + [str(seg)]
        print(" ".join(cmd))
        if not args.dry_run:
            subprocess.run(cmd, check=True)
        run_exists = True


if __name__ == "__main__":
    main()
