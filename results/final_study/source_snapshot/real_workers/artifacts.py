"""Lossless, bounded-size event archives for Git; verification independent of run()."""
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def iter_event_chunks(directory, **kwargs):
    directory = Path(directory)
    if (directory / "gradient_events.csv").exists():
        yield from pd.read_csv(directory / "gradient_events.csv", chunksize=50000, **kwargs)
    else:
        index = json.loads((directory / "gradient_event_parts/index.json").read_text())
        for part in index["parts"]:
            yield from pd.read_csv(directory / "gradient_event_parts" / part["file"], chunksize=50000, **kwargs)


def snapshot_sources(directory):
    directory = Path(directory)
    config = directory / "experiment_config.json"
    if not config.exists():
        return
    manifest = json.loads(config.read_text())
    root = Path(__file__).resolve().parents[1]
    for name, expected in manifest["source_sha256"].items():
        target = directory / "source_snapshot" / name
        source = target if target.exists() else root / name
        if sha256(source) != expected:
            raise ValueError(f"Source bytes no longer match run manifest: {name}")
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(source.read_bytes())


def archive_events(directory, rows_per_part=50000):
    directory = Path(directory)
    snapshot_sources(directory)
    source = directory / "gradient_events.csv"
    archive = directory / "gradient_event_parts"
    if (archive / "index.json").exists():
        index = json.loads((archive / "index.json").read_text())
        if sha256(source) != index["csv_sha256"]:
            raise ValueError("Existing archive differs; use a new result directory")
        return index
    archive.mkdir(exist_ok=True)
    parts, rows = [], 0
    # CSV values in this schema contain no embedded newlines. Byte-preserving
    # partitioning means restore produces exactly the original CSV, including floats.
    with source.open("rb") as stream:
        header = stream.readline()
        while True:
            lines = []
            for _ in range(rows_per_part):
                line = stream.readline()
                if not line:
                    break
                lines.append(line)
            if not lines:
                break
            path = archive / f"part-{len(parts):04d}.csv.gz"
            with path.open("wb") as dest:
                with gzip.GzipFile(filename="", mode="wb", fileobj=dest, mtime=0) as zipped:
                    zipped.write(header)
                    zipped.writelines(lines)
            parts.append(dict(file=path.name, rows=len(lines), sha256=sha256(path)))
            rows += len(lines)
    index = dict(csv_sha256=sha256(source), rows=rows, parts=parts,
                 format="Each gzip member is a CSV with header; restore omits repeated headers")
    (archive / "index.json").write_text(json.dumps(index, indent=2) + "\n")
    return index


def restore_events(directory):
    directory = Path(directory)
    archive = directory / "gradient_event_parts"
    index = json.loads((archive / "index.json").read_text())
    target = directory / "gradient_events.csv"
    if target.exists():
        if sha256(target) != index["csv_sha256"]:
            raise ValueError("Existing CSV differs; refusing to overwrite")
        return target
    temporary = directory / "gradient_events.csv.restoring"
    with temporary.open("wb") as output:
        for number, part in enumerate(index["parts"]):
            path = archive / part["file"]
            if sha256(path) != part["sha256"]:
                raise ValueError(f"Corrupt event archive: {path}")
            with gzip.open(path, "rb") as source:
                header = source.readline()
                if number == 0:
                    output.write(header)
                for line in source:
                    output.write(line)
    if sha256(temporary) != index["csv_sha256"]:
        raise ValueError("Restored CSV hash mismatch")
    temporary.rename(target)
    return target


def verify(directory):
    directory = Path(directory)
    manifest = json.loads((directory / "experiment_config.json").read_text())
    raw = pd.read_csv(directory / "raw_results.csv")
    history = pd.read_csv(directory / "training_history.csv")
    timing = pd.read_csv(directory / "worker_timing.csv")
    protocols = raw.set_index("run_id")
    totals = {}
    errors = []
    next_tasks = {}
    snapshot_hashes = {}
    snapshot_versions_checked = 0
    current_run = None
    finished_runs = set()
    for frame in iter_event_chunks(directory):
        for run_id, e in frame.groupby("run_id", sort=False):
            protocol = protocols.loc[run_id]
            if protocol.method in {"filtered", "minibatch"} and (e.loc[e.accepted, "staleness"] > protocol.threshold).any():
                errors.append(f"Stale gradient accepted: {run_id}")
            if protocol.method == "sync" and e.loc[e.accepted, "staleness"].ne(0).any():
                errors.append(f"Synchronous snapshot is stale: {run_id}")
            if current_run != run_id:
                if current_run is not None:
                    finished_runs.add(current_run)
                    snapshot_versions_checked += len(snapshot_hashes)
                if run_id in finished_runs:
                    errors.append("Run event blocks are not contiguous")
                snapshot_hashes = {}
                current_run = run_id
            state = totals.setdefault(run_id, dict(computed=0, accepted=0, used_updates=0,
                in_budget=0, stale=0, after=0, compute_seconds=0.0, staleness_sum=0, max_staleness=0))
            group = int(protocol.workers) if protocol.method == "sync" else int(protocol.minibatch_gradients) if protocol.method == "minibatch" else 1
            cumulative = state["accepted"] + e.accepted.astype(int).cumsum()
            if not e.update_applied.eq(e.accepted & cumulative.mod(group).eq(0)).all():
                errors.append(f"Incorrect accepted-gradient grouping: {run_id}")
            previous = np.r_[state["used_updates"], e.version_after.to_numpy()[:-1]]
            if not np.array_equal(e.arrival_version.to_numpy(), previous):
                errors.append(f"Noncontiguous model-version sequence: {run_id}")
            state["computed"] += len(e)
            state["accepted"] += int(e.accepted.sum())
            state["used_updates"] += int(e.update_applied.sum())
            state["in_budget"] += int(e.in_budget.sum())
            state["stale"] += int((e.reason == "stale").sum())
            state["after"] += int((e.reason == "after_budget").sum())
            state["compute_seconds"] += float(e.compute_seconds.sum())
            state["staleness_sum"] += int(e.loc[e.in_budget, "staleness"].sum())
            state["max_staleness"] = max(state["max_staleness"], int(e.loc[e.in_budget, "staleness"].max()) if e.in_budget.any() else 0)
            for row in e[["snapshot_version", "snapshot_sha256"]].drop_duplicates().itertuples(index=False):
                if row.snapshot_version in snapshot_hashes and snapshot_hashes[row.snapshot_version] != row.snapshot_sha256:
                    errors.append("Snapshot version has inconsistent parameter fingerprint")
                snapshot_hashes[row.snapshot_version] = row.snapshot_sha256
            for row in e[["worker_id", "task_id"]].itertuples(index=False, name=None):
                key = (run_id, row[0])
                expected = next_tasks.get(key, 1)
                if row[1] != expected:
                    errors.append("Duplicate, missing, or out-of-order worker task")
                next_tasks[key] = row[1] + 1
        if not (frame.staleness == frame.arrival_version - frame.snapshot_version).all():
            errors.append("Incorrect event staleness")
        if not (frame.version_after == frame.arrival_version + frame.update_applied.astype(int)).all():
            errors.append("Incorrect model-version transition")
        if (frame.accepted & ~frame.in_budget).any():
            errors.append("After-budget gradient applied")
        budgets = frame.run_id.map(protocols.time_budget)
        if (frame.in_budget & frame.arrival_seconds.ge(budgets)).any():
            errors.append("In-budget event timestamp exceeds admission deadline")
        if frame.dispatched_seconds.ge(budgets).any():
            errors.append("Task dispatched at or after admission deadline")
        for run_id, e in frame.groupby("run_id", sort=False):
            threshold = protocols.loc[run_id].threshold
            expected = e.in_budget & (e.staleness.le(threshold) if pd.notna(threshold) else True)
            if not e.accepted.eq(expected).all():
                errors.append(f"Acceptance predicate differs: {run_id}")
        if not (frame.start_seconds <= frame.finish_seconds).all() or not (frame.finish_seconds <= frame.arrival_seconds).all():
            errors.append("Nonmonotonic process timestamps")
    for row in raw.itertuples():
        e = totals[row.run_id]
        pairs = [(row.gradients_computed, e["computed"]), (row.gradients_accepted, e["accepted"]),
                 (row.optimizer_updates, e["used_updates"]), (row.gradients_computed_in_budget, e["in_budget"]),
                 (row.gradients_stale, e["stale"]), (row.gradients_after_budget, e["after"]),
                 (row.gradients_started, e["computed"]),
                 (row.gradients_computed, row.gradients_accepted + row.gradients_discarded),
                 (row.gradients_accepted, row.gradients_used + row.gradients_pending),
                 (row.training_examples_processed, e["computed"] * row.sample_batch_size),
                 (row.optimizer_updates * row.effective_batch_size, row.gradients_used * row.sample_batch_size),
                 (row.max_staleness, e["max_staleness"])]
        if any(a != b for a, b in pairs):
            errors.append(f"Accounting mismatch: {row.run_id}")
        if not np.isclose(row.mean_staleness, e["staleness_sum"] / max(1, e["in_budget"])):
            errors.append(f"Mean staleness mismatch: {row.run_id}")
        if not np.isclose(row.worker_throughput, e["in_budget"] / row.wall_clock_seconds):
            errors.append(f"Throughput denominator mismatch: {row.run_id}")
        final = history[history.run_id == row.run_id].iloc[-1]
        if not np.isclose(row.training_loss, final.training_loss) or row.optimizer_updates != final.optimizer_updates:
            errors.append(f"History endpoint mismatch: {row.run_id}")
        workers = timing[timing.run_id == row.run_id]
        if len(workers) != row.workers or workers.gradients_computed.sum() != e["computed"] or not workers.exitcode.eq(0).all():
            errors.append(f"Worker timing/shutdown mismatch: {row.run_id}")
        if not np.isclose(workers.worker_compute_seconds.sum(), e["compute_seconds"]):
            errors.append(f"Worker computation sum mismatch: {row.run_id}")
    root = Path(__file__).resolve().parents[1]
    def recorded_source(path):
        snapshot = directory / "source_snapshot" / path
        return snapshot if snapshot.exists() else root / path

    mismatches = [path for path, digest in manifest["source_sha256"].items()
                  if sha256(recorded_source(path)) != digest]
    current_differences = [path for path, digest in manifest["source_sha256"].items()
                           if sha256(root / path) != digest]
    # A byte-exact source snapshot keeps older measurements auditable when tooling evolves.
    if mismatches:
        errors.append(f"Experiment source changed since run: {mismatches}")
    if not manifest["complete"] or len(raw) != len(manifest["configurations"]):
        errors.append("Prespecified grid incomplete")
    if raw.run_id.duplicated().any():
        errors.append("Duplicate run IDs")
    from .config import WorkerConfig
    configured = {WorkerConfig(**config).run_id: config for config in manifest["configurations"]}
    if set(configured) != set(raw.run_id):
        errors.append("Measured run IDs do not match the prespecified grid")
    for row in raw.itertuples():
        for key in ("method", "workers", "scenario", "seed", "time_budget", "learning_rate", "sample_batch_size", "minibatch_gradients"):
            if row.run_id in configured and getattr(row, key) != configured[row.run_id][key]:
                errors.append(f"Configuration mismatch: {row.run_id}, {key}")
    from .experiments import aggregate
    expected = aggregate(raw)
    actual = pd.read_csv(directory / "aggregate_results.csv")
    try:
        pd.testing.assert_frame_equal(actual, expected, check_dtype=False, rtol=1e-10, atol=1e-12)
    except AssertionError:
        errors.append("Aggregate CSV differs from independent recalculation")
    index_path = directory / "gradient_event_parts/index.json"
    if index_path.exists():
        index = json.loads(index_path.read_text())
        reconstructed = hashlib.sha256()
        restored_rows, expected_header = 0, None
        for part in index["parts"]:
            part_path = index_path.parent / part["file"]
            if sha256(part_path) != part["sha256"]:
                errors.append(f"Archive checksum failed: {part['file']}")
            with gzip.open(part_path, "rb") as archived:
                header = archived.readline()
                if expected_header is None:
                    expected_header = header
                    reconstructed.update(header)
                elif header != expected_header:
                    errors.append("Archive part header mismatch")
                for block in iter(lambda: archived.read(1024 * 1024), b""):
                    reconstructed.update(block)
                    restored_rows += block.count(b"\n")
        if reconstructed.hexdigest() != index["csv_sha256"]:
            errors.append("Lossless archive reconstruction hash mismatch")
        if restored_rows != index["rows"] or restored_rows != sum(e["computed"] for e in totals.values()):
            errors.append("Archive row count differs from measured events")
        if (directory / "gradient_events.csv").exists() and sha256(directory / "gradient_events.csv") != index["csv_sha256"]:
            errors.append("Archive and original CSV differ")
    report = dict(passed=not errors, runs_checked=len(raw), events_checked=sum(t["computed"] for t in totals.values()),
                  snapshot_versions_checked=snapshot_versions_checked + len(snapshot_hashes), source_hashes_match=not mismatches,
                  current_source_differences=current_differences,
                  errors=errors, checks=["grid completeness", "event uniqueness", "snapshot fingerprints",
                      "staleness arithmetic", "version transitions", "budget exclusion", "event timing",
                      "gradient/example/update accounting", "worker timing and clean exits",
                      "history endpoints", "independent aggregation", "source and archive SHA256",
                      "lossless archive reconstruction"])
    (directory / "artifact_verification.json").write_text(json.dumps(report, indent=2) + "\n")
    if errors:
        raise AssertionError(errors)
    return report
