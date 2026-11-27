"""Sync every offline W&B segment of one training run into a single W&B run, and check it landed.

A training run that spans several SLURM jobs (submitit requeues) keeps one run ID, but each job
writes its own offline directory, ``<wandb_dir>/offline-run-<YYYYMMDD_HHMMSS>-<run_id>``. Syncing
those directories one after another without ``--append`` makes each one overwrite the previous
history. This script syncs them in chronological order: the first with a plain ``wandb sync``,
every later one with ``wandb sync --append``.

``wandb sync`` can fail to upload and still print "done", exit 0 and write the
``run-<id>.wandb.synced`` marker (seen with wandb 0.23.1 locally and on Jean-Zay). So this script
ignores the markers and compares against the server instead, using ``trainer/global_step``
(logged by Lightning's WandbLogger with every metric):

- a segment is skipped only if the server already has its last step;
- after each upload it waits until the server has that last step and still has the first step
  of the earliest segment (an overwrite would drop it). Otherwise it stops with an error.

It can be re-run after each new segment.

Usage:
    python scripts/sync_wandb_run.py <run_id> [--wandb-dir $SCRATCH/wandb]
        [--entity E] [--project P] [--dry-run]
"""

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

STEP_KEY = "trainer/global_step"


def read_segment(wandb_file: Path) -> dict:
    """Return the entity/project and the trainer/global_step range stored in a .wandb file."""
    from wandb.proto import wandb_internal_pb2 as pb
    from wandb.sdk.internal import datastore

    ds = datastore.DataStore()
    ds.open_for_scan(str(wandb_file))
    info: dict = {"entity": None, "project": None, "min": None, "max": None, "rows": 0}
    while (data := ds.scan_data()) is not None:
        rec = pb.Record()
        rec.ParseFromString(data)
        kind = rec.WhichOneof("record_type")
        if kind == "run":
            info["entity"] = rec.run.entity or info["entity"]
            info["project"] = rec.run.project or info["project"]
        elif kind == "history":
            for item in rec.history.item:
                key = item.key or "/".join(item.nested_key)
                if key == STEP_KEY:
                    step = json.loads(item.value_json)
                    info["rows"] += 1
                    info["min"] = step if info["min"] is None else min(info["min"], step)
                    info["max"] = step if info["max"] is None else max(info["max"], step)
    return info


def server_steps(api, path: str) -> tuple[int, int, int] | None:
    """(min, max, row count) of trainer/global_step on the server, or None if no such run."""
    import wandb

    try:
        run = api.run(path)
    except (wandb.errors.CommError, ValueError):
        return None
    steps = [
        row[STEP_KEY]
        for row in run.scan_history(keys=[STEP_KEY], page_size=10_000)
        if row.get(STEP_KEY) is not None
    ]
    if not steps:
        return (-1, -1, 0)
    return (int(min(steps)), int(max(steps)), len(steps))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run_id")
    parser.add_argument(
        "--wandb-dir",
        type=Path,
        default=Path(os.environ.get("SCRATCH", ".")) / "wandb",
        help="Directory holding the offline-run-* directories (default: $SCRATCH/wandb).",
    )
    parser.add_argument("--entity", help="Default: from the offline run, else the API default.")
    parser.add_argument("--project", help="Default: from the offline run.")
    parser.add_argument("--timeout", type=int, default=300, help="Seconds to wait per upload.")
    parser.add_argument("--dry-run", action="store_true", help="Print the plan only.")
    args = parser.parse_args()

    import wandb

    # Older clients (0.23.1) crash printing the "logged in as" banner, because the server
    # returns no viewer flags. The banner is cosmetic; skip it.
    try:
        from wandb.sdk import wandb_login

        wandb_login._WandbLogin._print_logged_in_message = lambda self: None
    except (ImportError, AttributeError):
        pass

    # The timestamp prefix sorts chronologically. Match the exact ID, so that "abc" does not
    # pick up the segments of a legacy "abc-1" run.
    segments = sorted(
        d
        for d in args.wandb_dir.glob(f"offline-run-*-{args.run_id}")
        if d.is_dir() and d.name.split("-", 3)[-1] == args.run_id
    )
    if not segments:
        raise SystemExit(f"No offline-run-*-{args.run_id} directory in {args.wandb_dir}")
    infos = [read_segment(seg / f"run-{args.run_id}.wandb") for seg in segments]

    api = wandb.Api()
    entity = args.entity or next((i["entity"] for i in infos if i["entity"]), None)
    entity = entity or api.default_entity
    project = args.project or next((i["project"] for i in infos if i["project"]), None)
    if project is None:
        raise SystemExit("No project in the offline runs; pass --project.")
    path = f"{entity}/{project}/{args.run_id}"
    first_step = next((i["min"] for i in infos if i["min"] is not None), None)
    print(f"Run {path}: {len(segments)} local segment(s)")

    planned = False  # dry run: an earlier segment would have created the run
    for seg, info in zip(segments, infos):
        label = f"{seg.name} (steps {info['min']}..{info['max']}, {info['rows']} rows)"
        if info["max"] is None:
            print(f"skip, no {STEP_KEY} logged: {label}")
            continue
        server = server_steps(api, path)
        if server is not None and server[1] >= info["max"]:
            print(f"skip, already on the server (up to step {server[1]}): {label}")
            continue
        cmd = ["wandb", "sync", "-e", entity, "-p", project]
        cmd += (["--append"] if server is not None or planned else []) + [str(seg)]
        print(f"upload: {label}\n  {' '.join(cmd)}")
        if args.dry_run:
            planned = True
            continue
        # A stale marker from a failed upload must not make wandb skip the directory.
        (seg / f"run-{args.run_id}.wandb.synced").unlink(missing_ok=True)
        subprocess.run(cmd, check=True)

        deadline = time.monotonic() + args.timeout
        while True:
            server = server_steps(api, path)
            if server is not None and server[1] >= info["max"]:
                break
            if time.monotonic() > deadline:
                (seg / f"run-{args.run_id}.wandb.synced").unlink(missing_ok=True)
                raise SystemExit(
                    f"UPLOAD FAILED for {seg.name}: wandb sync returned, but after "
                    f"{args.timeout}s the server has "
                    f"{'no such run' if server is None else f'steps up to {server[1]}'}"
                    f" instead of step {info['max']}. Removed the .synced marker."
                )
            time.sleep(10)
        if first_step is not None and server[0] > first_step:
            raise SystemExit(
                f"OVERWRITE for {seg.name}: the server's history now starts at step {server[0]}, "
                f"but the first segment starts at {first_step}."
            )
        print(f"  ok: server has steps {server[0]}..{server[1]} ({server[2]} rows)")


if __name__ == "__main__":
    main()
