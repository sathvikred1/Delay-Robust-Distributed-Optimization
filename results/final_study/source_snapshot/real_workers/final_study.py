"""Frozen, resumable final-study protocol. All scientific outcomes come from runs."""
from dataclasses import asdict
import gc
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import tempfile
import time

import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

from .artifacts import sha256, snapshot_sources, verify
from .config import WorkerConfig
from .data import load_dataset
from .engine import run
from .experiments import aggregate, hardware_info

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = [("sync", None), ("async", None), ("filtered", 2),
            ("filtered", 5), ("filtered", 10), ("minibatch", 5)]
SOURCE_PATHS = ["real_workers/config.py", "real_workers/data.py", "real_workers/engine.py",
                "real_workers/final_study.py", "real_workers/experiments.py",
                "real_workers/artifacts.py", "src/objective.py", "src/update_rule.py",
                "run_final_study.py", "requirements.txt"]


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def configuration_grid():
    configs = []
    for regime in ("native", "matched"):
        for scenario in ("natural", "severe"):
            for method, threshold in VARIANTS:
                batch = (128 if method == "sync" else 256 if method == "minibatch" else 1024) if regime == "matched" else 1024
                for seed in range(101, 106):
                    configs.append(WorkerConfig(method, workers=8, scenario=scenario, seed=seed,
                        threshold=threshold, time_budget=10.0, sample_batch_size=batch,
                        evaluation_interval=0.05, evaluation_mode="deferred",
                        study_phase="primary", batch_regime=regime))
    for workers in (1, 2, 4):
        for seed in range(101, 106):
            configs.append(WorkerConfig("async", workers=workers, seed=seed, time_budget=10.0,
                sample_batch_size=1024, evaluation_interval=0.05, evaluation_mode="deferred",
                study_phase="scaling", batch_regime="native"))
    for rate in (0.01, 0.05, 0.1):
        for method, threshold in VARIANTS:
            for seed in (201, 202):
                configs.append(WorkerConfig(method, workers=8, scenario="severe", seed=seed,
                    learning_rate=rate, threshold=threshold, time_budget=3.0,
                    sample_batch_size=128 if method == "sync" else 256 if method == "minibatch" else 1024,
                    evaluation_interval=0.05, evaluation_mode="deferred",
                    study_phase="sensitivity", batch_regime="matched"))
    random.Random(2028).shuffle(configs)
    return configs


def protocol():
    configs = configuration_grid()
    return dict(mode="final-study", protocol_version=1, configurations=[asdict(c) for c in configs],
        planned_runs=len(configs), planned_training_seconds=sum(c.time_budget for c in configs),
        order_seed=2028, primary_learning_rate=0.05,
        timing_policy="handler_admission_v2", evaluation_mode="deferred",
        checkpoint_interval_seconds=0.05, dataset_name="covtype",
        test_policy="Score final primary/scaling models only; sensitivity is validation-only; no outcome-based selection.",
        source_sha256={name:sha256(ROOT/name) for name in SOURCE_PATHS})


def archive_events(frame, folder):
    """Write bounded lossless CSV parts without retaining a giant plain CSV."""
    target = folder / "gradient_event_parts"
    target.mkdir()
    parts, digest = [], hashlib.sha256()
    header = frame.iloc[:0].to_csv(index=False).encode()
    digest.update(header)
    for number, start in enumerate(range(0, len(frame), 50000)):
        body = frame.iloc[start:start+50000].to_csv(index=False, header=False).encode()
        digest.update(body)
        path = target / f"part-{number:04d}.csv.gz"
        with path.open("wb") as stream:
            with gzip.GzipFile(filename="", mode="wb", fileobj=stream, mtime=0, compresslevel=1) as zipped:
                zipped.write(header)
                zipped.write(body)
        parts.append(dict(file=path.name, rows=min(50000,len(frame)-start), sha256=sha256(path)))
    # Preserve a readable CSV header even in a zero-arrival run.
    if not parts:
        path = target / "part-0000.csv.gz"
        with path.open("wb") as stream:
            with gzip.GzipFile(filename="",mode="wb",fileobj=stream,mtime=0,compresslevel=1) as zipped:
                zipped.write(header)
        parts.append(dict(file=path.name,rows=0,sha256=sha256(path)))
    atomic_json(target/"index.json",dict(parts=parts,rows=len(frame),csv_sha256=digest.hexdigest()))


def persist_run(output, config, result, data):
    staging_root = output/"incomplete"
    staging_root.mkdir(exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix=config.run_id+"-",dir=staging_root))
    summary = dict(result.summary,dataset=data.metadata["name"])
    if config.study_phase != "sensitivity":
        logits = data.x_test @ result.final_parameters
        summary.update(test_loss=float(np.mean(np.logaddexp(0,logits)-data.y_test*logits)
                       +0.5*data.problem.l2*np.dot(result.final_parameters[:-1],result.final_parameters[:-1])),
                       test_accuracy=float(np.mean((logits>=0)==data.y_test)))
    else:
        summary.update(test_loss=None,test_accuracy=None)
    atomic_json(folder/"summary.json",summary)
    atomic_json(folder/"config.json",asdict(config))
    for name,frame in [("training_history.csv",result.history),("worker_timing.csv",result.worker_timing)]:
        frame = frame.copy()
        for key in ("run_id","method","method_label","workers","scenario","seed","threshold",
                    "study_phase","batch_regime","learning_rate","sample_batch_size"):
            frame[key] = getattr(config,key)
        frame["dataset"] = data.metadata["name"]
        frame.to_csv(folder/name,index=False)
    np.savez_compressed(folder/"model.npz",parameters=result.final_parameters,
                        checkpoints=result.parameter_history)
    events = result.events.copy()
    events["run_id"] = config.run_id
    archive_events(events,folder)
    files = {str(p.relative_to(folder)):sha256(p) for p in sorted(folder.rglob("*")) if p.is_file()}
    atomic_json(folder/"run_complete.json",dict(run_id=config.run_id,configuration=asdict(config),files=files))
    destination = output/"runs"/config.run_id
    folder.rename(destination)


def validate_completed(folder, config):
    marker = folder/"run_complete.json"
    if not marker.exists():
        raise ValueError(f"Incomplete run directory: {folder}")
    record = json.loads(marker.read_text())
    if record["configuration"] != json.loads(json.dumps(asdict(config))):
        raise ValueError(f"Resume configuration mismatch: {config.run_id}")
    for name,digest in record["files"].items():
        if sha256(folder/name) != digest:
            raise ValueError(f"Resume checksum mismatch: {config.run_id}/{name}")


def export_completed(output, configs):
    rows,histories,timings,models,parts = [],[],[],{},[]
    combined = hashlib.sha256()
    first = True
    total_rows = 0
    for config in configs:
        folder = output/"runs"/config.run_id
        if not (folder/"run_complete.json").exists():
            continue
        rows.append(json.loads((folder/"summary.json").read_text()))
        histories.append(pd.read_csv(folder/"training_history.csv"))
        timings.append(pd.read_csv(folder/"worker_timing.csv"))
        with np.load(folder/"model.npz",allow_pickle=False) as saved:
            models[config.run_id] = saved["parameters"]
        index = json.loads((folder/"gradient_event_parts/index.json").read_text())
        for part in index["parts"]:
            path = folder/"gradient_event_parts"/part["file"]
            with gzip.open(path,"rb") as stream:
                header = stream.readline()
                if first:
                    combined.update(header)
                    first = False
                for block in iter(lambda:stream.read(1024*1024),b""):
                    combined.update(block)
            parts.append(dict(file=os.path.relpath(path,output/"gradient_event_parts"),
                              rows=part["rows"],sha256=part["sha256"]))
            total_rows += part["rows"]
    if not rows:
        return
    raw = pd.DataFrame(rows)
    raw.to_csv(output/"raw_results.csv",index=False)
    pd.concat(histories,ignore_index=True).to_csv(output/"training_history.csv",index=False)
    pd.concat(timings,ignore_index=True).to_csv(output/"worker_timing.csv",index=False)
    aggregate(raw).to_csv(output/"aggregate_results.csv",index=False)
    np.savez_compressed(output/"final_models.npz",**models)
    (output/"gradient_event_parts").mkdir(exist_ok=True)
    atomic_json(output/"gradient_event_parts/index.json",dict(parts=parts,rows=total_rows,
        csv_sha256=combined.hexdigest(),format="Lossless CSV parts; repeated headers omitted on reconstruction"))


def run_study(output, cache_dir="data/cache", resume=False):
    output = Path(output).resolve()
    frozen = protocol()
    config_path = output/"experiment_config.json"
    if config_path.exists():
        if not resume:
            raise FileExistsError("Study exists; use --resume or choose a new output directory")
        manifest = json.loads(config_path.read_text())
        for key in ("configurations","source_sha256","protocol_version"):
            if manifest[key] != frozen[key]:
                raise ValueError(f"Cannot resume a changed study: {key}")
    else:
        if output.exists() and any(output.iterdir()):
            raise FileExistsError("Choose an empty output directory")
        output.mkdir(parents=True,exist_ok=True)
        manifest = dict(frozen,complete=False,completed_runs=0,started_utc=pd.Timestamp.now(tz="UTC").isoformat())
        try:
            manifest["git_commit"] = subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
        except subprocess.CalledProcessError:
            manifest["git_commit"] = "unavailable"
        atomic_json(config_path,manifest)
        atomic_json(output/"hardware_info.json",hardware_info())
        snapshot_sources(output)
    (output/"runs").mkdir(exist_ok=True)
    data = load_dataset("covtype",cache_dir=cache_dir)
    if "dataset" in manifest and manifest["dataset"]["sha256"] != data.metadata["sha256"]:
        raise ValueError("Dataset fingerprint differs from the frozen study")
    manifest["dataset"] = data.metadata
    manifest["complete"] = False
    manifest.pop("error",None)
    atomic_json(config_path,manifest)
    configs = configuration_grid()
    start = time.perf_counter()
    try:
        with threadpool_limits(limits=1):
            for index,config in enumerate(configs,1):
                folder = output/"runs"/config.run_id
                if folder.exists():
                    validate_completed(folder,config)
                    print(f"[{index}/{len(configs)}] verified resume: {config.run_id}",flush=True)
                else:
                    load_before = os.getloadavg()[0]
                    result = run(data.problem,config)
                    result.summary["host_load_1m_before"] = load_before
                    result.summary["host_load_1m_after"] = os.getloadavg()[0]
                    loss = result.summary["training_loss"]
                    persist_run(output,config,result,data)
                    del result
                    gc.collect()
                    print(f"[{index}/{len(configs)}] {config.run_id}: loss={loss:.6f}, elapsed={time.perf_counter()-start:.1f}s",flush=True)
                manifest["completed_runs"] = index
                manifest["elapsed_this_session_seconds"] = time.perf_counter()-start
                atomic_json(config_path,manifest)
    except BaseException as error:
        manifest["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        manifest["elapsed_this_session_seconds"] = time.perf_counter()-start
        atomic_json(config_path,manifest)
    export_completed(output,configs)
    manifest["complete"] = True
    atomic_json(config_path,manifest)
    try:
        audit = verify(output)
    except BaseException as error:
        manifest["complete"] = False
        manifest["error"] = f"Final verification failed: {error}"
        atomic_json(config_path,manifest)
        raise
    print(f"COMPLETE: {output}; {audit['events_checked']:,} events verified",flush=True)
    return output
