"""Upload all offline W&B segments of one training run as a single W&B run, by replaying them.

A training run that spans several SLURM jobs (submitit requeues) keeps one run ID, but each job
writes its own offline directory, ``<wandb_dir>/offline-run-<YYYYMMDD_HHMMSS>-<run_id>``.
``wandb sync --append`` cannot join them: each offline segment numbers W&B's row index
(``_step``) from 0, so on the server a later segment overwrites the earlier one (tested on
Jean-Zay with wandb 0.28.0). ``wandb sync`` can also fail silently and still mark a segment as
synced. So this script does not use ``wandb sync``. It reads the segments' history rows and logs
them into one ordinary online run (run it where there is internet, e.g. a Jean-Zay login node).

Which rows are kept:

- A segment that resumed from a checkpoint at global step ``s`` (``resume_global_step``, written
  to the config by ``scripts/train.py``) redid the training from ``s`` on, so rows that earlier
  segments logged at ``trainer/global_step >= s`` are dropped. Segments from before that key
  existed fall back to their first logged step.
- Rows of the newest segment at or beyond the latest checkpoint on disk may still be redone by a
  later resume, so they are held back, unless training has finished (the newest segment logged
  ``val_loss`` for the last epoch, ``trainer.max_epochs - 1``) or ``--finished`` is given.

The kept rows only ever grow at the end, so the script can be re-run at any time. It checks that
the run on the server holds exactly the start of the kept rows (read without wandb's history
cache, see ``server_history``), sends the rest, and checks again that the server has them all.
Anything else stops it with an error.

Only history rows are replayed (losses, learning rates, epoch: all scalars), plus the config and
each segment's console output (``console/<segment>.log``). System metrics are not.

Usage:
    python scripts/sync_wandb_run.py <run_id> [--wandb-dir $SCRATCH/wandb]
        [--checkpoints-dir $SCRATCH/checkpoints] [--entity E] [--project P] [--wandb-id ID]
        [--finished] [--dry-run]
"""

import argparse
import atexit
import json
import os
import shutil
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

STEP_KEY = "trainer/global_step"
# W&B's own bookkeeping columns. They are recomputed by the replaying run, except _timestamp,
# which is passed through so that the rows keep their original wall-clock time.
DROP_KEYS = {"_step", "_runtime"}


@dataclass
class Segment:
    path: Path
    entity: str | None = None
    project: str | None = None
    name: str | None = None
    group: str | None = None
    tags: list = field(default_factory=list)
    notes: str | None = None
    config: dict = field(default_factory=dict)
    rows: list = field(default_factory=list)
    console: list = field(default_factory=list)  # raw stdout/stderr chunks, in order
    truncated: bool = False  # the .wandb file ended mid-record (job still running or killed)

    @property
    def resume_step(self) -> int | None:
        value = self.config.get("resume_global_step")
        return int(value) if value is not None else None

    @property
    def first_step(self) -> int | None:
        return next((r[STEP_KEY] for r in self.rows if STEP_KEY in r), None)


def _set_nested(target: dict, keys: list, value) -> None:
    for key in keys[:-1]:
        target = target.setdefault(key, {})
    target[keys[-1]] = value


def _apply_config(target: dict, config_record) -> None:
    for item in config_record.update:
        keys = [item.key] if item.key else list(item.nested_key)
        if keys and keys[0] != "_wandb":
            _set_nested(target, keys, json.loads(item.value_json))
    for item in config_record.remove:
        keys = [item.key] if item.key else list(item.nested_key)
        if keys and keys[0] in target and len(keys) == 1:
            del target[keys[0]]


def read_segment(seg_dir: Path, run_id: str) -> Segment:
    from wandb.proto import wandb_internal_pb2 as pb
    from wandb.sdk.internal import datastore

    seg = Segment(path=seg_dir)
    ds = datastore.DataStore()
    ds.open_for_scan(str(seg_dir / f"run-{run_id}.wandb"))
    while True:
        try:
            data = ds.scan_data()
        except Exception:  # partial last record: the job is still writing, or was killed
            seg.truncated = True
            break
        if data is None:
            break
        rec = pb.Record()
        rec.ParseFromString(data)
        kind = rec.WhichOneof("record_type")
        if kind == "run":
            run = rec.run
            seg.entity = run.entity or seg.entity
            seg.project = run.project or seg.project
            seg.name = run.display_name or seg.name
            seg.group = run.run_group or seg.group
            seg.tags = list(run.tags) or seg.tags
            seg.notes = run.notes or seg.notes
            _apply_config(seg.config, run.config)
        elif kind == "config":
            _apply_config(seg.config, rec.config)
        elif kind == "history":
            row = {}
            for item in rec.history.item:
                key = item.key or "/".join(item.nested_key)
                if key not in DROP_KEYS:
                    row[key] = json.loads(item.value_json)
            if row:
                seg.rows.append(row)
        elif kind == "output_raw":
            seg.console.append(rec.output_raw.line)
    return seg


def _with_effective_steps(rows: list) -> list:
    """Pair each row with the last trainer/global_step seen so far in its segment (-1 before)."""
    out, last = [], -1
    for row in rows:
        last = row.get(STEP_KEY, last)
        out.append((last, row))
    return out


def latest_checkpoint_step(ckpt_dir: Path) -> int | None:
    import re

    steps = [
        int(m.group(1)) for f in ckpt_dir.glob("*.ckpt") if (m := re.search(r"-step=(\d+)", f.stem))
    ]
    return max(steps) if steps else None


def build_rows(segments: list, watermark: int | None, finished: bool) -> list:
    """The final history: overlaps resolved, provisional rows of the newest segment held back."""
    kept: list = []  # (effective step, row)
    with_rows = [s for s in segments if s.rows]
    for i, seg in enumerate(with_rows):
        if i > 0:
            restart = seg.resume_step if seg.resume_step is not None else seg.first_step
            if restart is not None:
                kept = [(e, r) for e, r in kept if e < restart]
        kept += _with_effective_steps(seg.rows)
    if not finished:
        if watermark is None:
            raise SystemExit(
                "No checkpoint found to tell which rows of the newest segment are final; "
                "pass --checkpoints-dir, or --finished if training is over."
            )
        kept = [(e, r) for e, r in kept if e < watermark]
    return [r for _, r in kept]


def training_finished(segments: list) -> bool:
    last = next((s for s in reversed(segments) if s.rows), None)
    if last is None:
        return False
    max_epochs = last.config.get("trainer", {}).get("max_epochs")
    if max_epochs is None:
        return False
    return any(
        "val_loss" in r and r.get("epoch") is not None and int(r["epoch"]) >= int(max_epochs) - 1
        for r in last.rows
    )


class UnreliableRead(Exception):
    """The server's history and its row counters disagree (e.g. still processing an upload)."""


def server_history(api, path: str) -> list | None:
    """trainer/global_step of every row on the server, in order, or None if no such run.

    wandb 0.28 reads history by downloading parquet files into WANDB_CACHE_DIR (default
    ``~/.cache/wandb``) and reusing them. With a full home directory the files are cut short, and
    the reads silently repeat and skip rows (seen 2026-12-04 on Jean-Zay, home at 3.01 of 3 GiB:
    3,040 or 1,635 rows for a run of 2,092). ``main`` therefore points WANDB_CACHE_DIR at a fresh
    temporary directory, history is read with ``use_cache=False``, and the rows read must be
    exactly the server's rows 0..n-1, where n comes from the server's own row counters.
    """
    import wandb

    try:
        run = api.run(path)
        run.load(force=True)  # wandb.Api caches runs; re-read the counters
    except (wandb.errors.CommError, ValueError):
        return None
    n = run.lastHistoryStep + 1  # lastHistoryStep is -1 for an empty history
    n_count = run._attrs.get("historyLineCount")
    import inspect

    no_cache = (
        {"use_cache": False}
        if "use_cache" in inspect.signature(run.scan_history).parameters
        else {}
    )
    rows = list(run.scan_history(page_size=10_000, **no_cache))
    indices = [row.get("_step") for row in rows]
    if indices != list(range(n)) or (n_count is not None and int(n_count) != n):
        raise UnreliableRead(
            f"{len(rows)} rows read, the server counts {n} (historyLineCount {n_count})"
        )
    return [row.get(STEP_KEY) for row in rows]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run_id")
    scratch = Path(os.environ.get("SCRATCH", "."))
    parser.add_argument("--wandb-dir", type=Path, default=scratch / "wandb")
    parser.add_argument(
        "--checkpoints-dir",
        type=Path,
        default=scratch / "checkpoints",
        help="Holds <run_id>/*.ckpt; the latest one marks the newest segment's final rows.",
    )
    parser.add_argument("--entity", help="Default: from the offline run, else the API default.")
    parser.add_argument("--project", help="Default: from the offline run.")
    parser.add_argument("--finished", action="store_true", help="Training is over: send all rows.")
    parser.add_argument("--timeout", type=int, default=300, help="Seconds to wait for the server.")
    parser.add_argument("--dry-run", action="store_true", help="Print the plan only.")
    parser.add_argument(
        "--wandb-id",
        help="Upload to this W&B run ID instead of run_id (e.g. when the W&B run under run_id "
        "is damaged). Segments and checkpoints are still found by run_id.",
    )
    args = parser.parse_args()

    # A fresh history cache for this invocation only (see server_history), removed at exit.
    cache_dir = tempfile.mkdtemp(prefix="wandb-cache-", dir=os.environ.get("SCRATCH"))
    atexit.register(shutil.rmtree, cache_dir, ignore_errors=True)
    os.environ["WANDB_CACHE_DIR"] = cache_dir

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
    seg_dirs = sorted(
        d
        for d in args.wandb_dir.glob(f"offline-run-*-{args.run_id}")
        if d.is_dir() and d.name.split("-", 3)[-1] == args.run_id
    )
    if not seg_dirs:
        raise SystemExit(f"No offline-run-*-{args.run_id} directory in {args.wandb_dir}")
    segments = [read_segment(d, args.run_id) for d in seg_dirs]

    api = wandb.Api()
    entity = args.entity or next((s.entity for s in segments if s.entity), None)
    entity = entity or api.default_entity
    project = args.project or next((s.project for s in segments if s.project), None)
    if project is None:
        raise SystemExit("No project in the offline runs; pass --project.")
    wandb_id = args.wandb_id or args.run_id
    path = f"{entity}/{project}/{wandb_id}"

    finished = args.finished or training_finished(segments)
    watermark = latest_checkpoint_step(args.checkpoints_dir / args.run_id)
    print(f"Run {path}: {len(segments)} segment(s)")
    for seg in segments:
        steps = [r[STEP_KEY] for r in seg.rows if STEP_KEY in r]
        span = f"steps {min(steps)}..{max(steps)}" if steps else "no steps"
        print(
            f"  {seg.path.name}: {len(seg.rows)} rows, {span}, "
            f"resume_global_step={seg.resume_step}" + (" (file truncated)" if seg.truncated else "")
        )
    print(f"  training finished: {finished}; latest checkpoint step: {watermark}")

    rows = build_rows(segments, watermark, finished)
    try:
        server = server_history(api, path)
    except UnreliableRead as err:
        raise SystemExit(
            f"Unreliable read of the server's history ({err}). Nothing sent; try again later."
        ) from None
    n_server = 0 if server is None else len(server)
    if n_server > len(rows) or (server or []) != [r.get(STEP_KEY) for r in rows[:n_server]]:
        raise SystemExit(
            f"The server run has {n_server} rows that are not the start of the {len(rows)} "
            "replayed rows (was it synced another way?). Nothing sent."
        )
    to_send = rows[n_server:]
    print(f"Final rows: {len(rows)}; on the server: {n_server}; to send: {len(to_send)}")
    if args.dry_run or not to_send:
        return

    first = next(s for s in segments if s.rows)
    config = {}
    for seg in segments:  # later segments' updates (e.g. resume_global_step) win
        config.update(seg.config)
    if wandb_id != args.run_id:
        config["training_run_id"] = args.run_id  # the ID of the checkpoints and offline runs
    settings = wandb.Settings(console="off", x_disable_stats=True)
    run = wandb.init(
        entity=entity,
        project=project,
        id=wandb_id,
        resume="allow",
        # Online even when WANDB_MODE=offline is exported (as on Jean-Zay for training).
        mode="online",
        name=first.name,
        group=first.group,
        tags=first.tags or None,
        notes=first.notes,
        config=config,
        settings=settings,
    )
    # Same metric definitions as Lightning's WandbLogger.
    run.define_metric(STEP_KEY)
    run.define_metric("*", step_metric=STEP_KEY, step_sync=True)
    for row in to_send:
        run.log(row)
    with tempfile.TemporaryDirectory() as tmp:
        for seg in segments:  # offline runs keep the console in the .wandb file, not output.log
            if seg.console:
                dest = Path(tmp) / "console" / f"{seg.path.name}.log"
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text("".join(seg.console))
                run.save(str(dest), base_path=tmp, policy="now")
        run.finish()

    deadline = time.monotonic() + args.timeout
    want = [r.get(STEP_KEY) for r in rows]
    while True:
        try:
            server = server_history(api, path)
            got = "no run" if server is None else f"{len(server)} rows"
        except UnreliableRead as err:  # the server may still be processing the upload
            server, got = None, f"an inconsistent history ({err})"
        if server == want:
            break
        if time.monotonic() > deadline:
            raise SystemExit(
                f"UPLOAD NOT CONFIRMED: the server has {got}, expected {len(want)}. "
                "Re-run later to check (a dry run is enough)."
            )
        time.sleep(10)
    print(f"ok: the server has all {len(want)} rows, in order.")


if __name__ == "__main__":
    main()
